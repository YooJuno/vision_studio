// Headless integration tests for the actual C++/Python worker boundary.
// The worker gate below only makes scheduling deterministic; data processing
// still runs through the real Engine and its binary IPC protocol.
#include "backend.hpp"
#include "dataset_capabilities.hpp"
#include "dataset_catalog.hpp"
#include "studio_settings.hpp"
#include <algorithm>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
using studio::Backend;
using studio::Json;
using studio::Snapshot;
namespace fs=std::filesystem;

void Require(bool condition,const std::string&message) {
  if(!condition)throw std::runtime_error(message);
}

template<class Predicate>
std::shared_ptr<const Snapshot> Await(Backend&backend,Predicate predicate,
                                    const std::string&description,
                                    std::chrono::seconds timeout=std::chrono::seconds(15)) {
  const auto deadline=std::chrono::steady_clock::now()+timeout;
  while(std::chrono::steady_clock::now()<deadline) {
    auto state=backend.Get();
    if(predicate(*state))return state;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  const auto state=backend.Get();
  throw std::runtime_error("Timeout: "+description+"; status="+state->status+"; error="+state->error);
}

struct Workspace {
  fs::path root;
  Workspace() {
    const auto nonce=std::chrono::steady_clock::now().time_since_epoch().count();
    root=fs::temp_directory_path()/("vision-studio-backend-"+std::to_string(nonce));
    Require(fs::create_directory(root),"Cannot create fresh test directory");
    fs::create_directory(root/"python");
    fs::create_directory(root/".cache");
    for(const auto&entry:fs::directory_iterator(fs::path(STUDIO_SOURCE_DIR)/"python")) {
      if(entry.is_regular_file()&&entry.path().extension()==".py") {
        auto name=entry.path().filename();
        if(name=="studio_worker.py")name="studio_worker_actual.py";
        fs::copy_file(entry.path(),root/"python"/name);
      }
    }
    std::ofstream wrapper(root/"python"/"studio_worker.py");
    wrapper<<R"PY(import time
from pathlib import Path
import cv2
import numpy as np
from studio_worker_actual import Engine, main

cache = Path(__file__).resolve().parents[1] / ".cache"
fixture = cache.parent / "calibration-fixture"
fixture.mkdir()
for index in range(2):
    ok, png = cv2.imencode(".png", np.full((360, 640, 3), 40 + index * 60, np.uint8))
    assert ok
    (fixture / (str(index) + ".png")).write_bytes(png.tobytes())
original_handle = Engine.handle

def handle_with_gate(self, request):
    if request.get("op") == "vo_start" and (cache / "hold_vo_start").exists():
        (cache / "vo_start_entered").write_text("ready")
        deadline = time.monotonic() + 10
        while (cache / "hold_vo_start").exists():
            if time.monotonic() >= deadline:
                raise ValueError("test gate timed out")
            time.sleep(.005)
    return original_handle(self, request)

Engine.handle = handle_with_gate
main()
)PY";
    Require(bool(wrapper),"Cannot write worker scheduling wrapper");
  }
  ~Workspace(){std::error_code ignored;fs::remove_all(root,ignored);}
};

std::shared_ptr<const Snapshot> OpenDemo(Backend&backend,const std::string&scenario="drive") {
  const auto prior=backend.Get()->source_generation;
  backend.Open("",scenario);
  return Await(backend,[&](const Snapshot&s){
    return !s.busy&&!s.source.empty()&&s.source_generation>prior&&s.pixels&&
      s.source.value("scenario","")==scenario;
  },"open "+scenario);
}

void TicketCompletionAndSemanticRecovery(Backend&backend) {
  auto state=backend.Get();
  const auto generation=state->source_generation;
  const auto ticket=backend.Frame(3,false,"rgb","annotation",generation);
  Require(ticket!=0,"Valid preview did not get a completion ticket");
  state=Await(backend,[&](const Snapshot&s){return s.frame_ticket>=ticket;},"preview completion");
  Require(state->index==3,"Ticket completed with the wrong camera frame");
  Require(state->error.empty(),"Successful preview left an error");
  Require(state->frame.value("view","")=="rgb","RGB preview metadata disagrees");
  const auto tracking=state->frame.at("tracking");
  const auto low_bandwidth=backend.Frame(3,true,"rgb","annotation",generation,640);
  state=Await(backend,[&](const Snapshot&s){return s.frame_ticket>=low_bandwidth;},"bounded preview completion");
  Require(state->frame.value("width",0)==640&&state->pixels->size()==640*360*4,
          "Preview width budget was not carried through IPC");
  Require(state->frame.at("performance").value("frame_cache_hit",false),"Repeated frame was decoded again");
  Require(state->frame.at("performance").value("rpc_total_ms",-1.)>=0,"IPC timing missing");
  Require(state->frame.at("tracking")==tracking,"Display option change altered tracking state");

  const auto invalid=backend.Frame(-1,true,"rgb","annotation",generation);
  Require(invalid>ticket,"Frame tickets are not increasing");
  state=Await(backend,[](const Snapshot&s){return !s.error.empty();},"semantic frame error");
  Require(!state->source.empty(),"A semantic request error discarded the live source");
  Require(state->error.find("Frame outside source")!=std::string::npos,"Wrong semantic error");

  const auto recovered=backend.Frame(4,true,"segmentation","annotation",generation);
  state=Await(backend,[&](const Snapshot&s){return s.frame_ticket>=recovered;},"semantic error recovery");
  Require(state->error.empty(),"Valid reply did not clear semantic error");
  Require(state->index==4,"Recovery displayed the wrong frame");
  Require(state->frame.at("segmentation").value("kind","")=="ground_truth",
          "Annotation segmentation mislabeled as model prediction");
}

void SourceGenerations(Backend&backend) {
  const auto old_generation=backend.Get()->source_generation;
  backend.Open("","lead_departure");
  Require(backend.Frame(95,true,"rgb","annotation",old_generation)==0,
          "An old-source preview was accepted after Open");
  auto state=Await(backend,[&](const Snapshot&s){
    return !s.busy&&!s.source.empty()&&s.source_generation>old_generation&&
      s.source.value("scenario","")=="lead_departure"&&s.pixels;
  },"new source generation");
  Require(state->index==0,"New source did not start at its first frame");
  Require(state->frame.value("scenario","")=="lead_departure","Source/frame generation mismatch");
  Require(state->runs->empty(),"Old runs survived source replacement");
  Require(state->event_log.empty(),"Old event history survived source replacement");
  Require(backend.Frame(9,true,"rgb","annotation",old_generation)==0,
          "Completed source replacement still accepts stale previews");
  const auto ticket=backend.Frame(1,true,"rgb","annotation",state->source_generation);
  state=Await(backend,[&](const Snapshot&s){return s.frame_ticket>=ticket;},"new-generation preview");
  Require(state->index==1,"Current generation did not advance");

  const auto current_generation=state->source_generation;
  const auto current_pixels=state->pixels;
  backend.Open("missing-recording/file.png");
  state=Await(backend,[&](const Snapshot&s){
    return !s.busy&&s.source_generation>current_generation&&!s.error.empty();
  },"failed open retaining the current recording");
  Require(state->source.value("scenario","")=="lead_departure"&&state->index==1&&
          state->pixels==current_pixels,"Failed open discarded the current recording or frame");
  const auto next_ticket=backend.Frame(2,true,"rgb","annotation",state->source_generation);
  Require(next_ticket>0,"Current recording rejected playback after a failed open");
  state=Await(backend,[&](const Snapshot&s){return s.frame_ticket>=next_ticket;},"resume after failed open");
  Require(state->error.empty()&&state->index==2,"Playback did not recover after the failed open");
}

void CalibrationRefresh(Backend&backend,const fs::path&root) {
  backend.Open((root/"calibration-fixture").string());
  auto state=Await(backend,[](const Snapshot&s){return !s.busy&&s.pixels&&s.source.value("count",0)==2;},"calibration fixture open");
  const auto ticket=backend.Frame(1,false,"rgb","annotation",state->source_generation,320);
  state=Await(backend,[&](const Snapshot&s){return s.frame_ticket>=ticket;},"calibration fixture preview");
  const auto prior_revision=state->image_revision;
  const auto path=root/"new-calibration.json";
  {std::ofstream file(path);file<<R"({"width":640,"height":360,"K":[[420,0,320],[0,420,180],[0,0,1]]})";}
  backend.Calibration(path.string());
  state=Await(backend,[&](const Snapshot&s){return !s.busy&&s.image_revision>prior_revision;},"calibration image refresh");
  Require(state->error.empty(),"Calibration refresh failed: "+state->error);
  Require(state->index==1&&state->frame.value("width",0)==320,"Calibration changed selected index/preview size");
  Require(!state->frame.value("overlays",true),"Calibration refresh changed overlay option");
  Require(state->frame.at("camera_calibration").at("K").at(0).at(0)==420,"Old frame calibration survived refresh");
  Require(!state->frame.at("performance").value("frame_cache_hit",true),"Old decoded frame survived calibration change");
}

void DatasetReadiness(const fs::path&root) {
  const auto folder=root/"sample";fs::create_directory(folder);
  Json entry={{"sample_path","sample"},{"sampler","test"}};
  Require(!studio::LocalSampleReady(root,entry),"Partial download directory was marked available");
  auto manifest=[&](const Json&value){std::ofstream file(folder/"SOURCE.json");file<<value;};
  manifest({{"complete",false},{"files",Json::array({{{"path","image.png"}}})}});
  Require(!studio::LocalSampleReady(root,entry),"Incomplete manifest was marked available");
  manifest({{"complete",true},{"files",Json::array({{{"path","image.png"}}})}});
  Require(!studio::LocalSampleReady(root,entry),"Missing sample files were marked available");
  {std::ofstream file(folder/"image.png");file<<"generated test fixture";}
  Require(studio::LocalSampleReady(root,entry),"Complete downloaded sample was hidden");
  manifest({{"complete",true},{"files",Json::array({{{"path","image.png"},{"bytes",9999}}})}});
  Require(!studio::LocalSampleReady(root,entry),"Truncated or size-mismatched sample was marked available");
  manifest({{"files",Json::array({{{"path","sample/image.png"}}})}});entry.erase("sampler");
  Require(studio::LocalSampleReady(root,entry),"Legacy complete sample was hidden");
  manifest({{"complete",true},{"files",Json::array({{{"path","../image.png"}}})}});
  Require(!studio::LocalSampleReady(root,entry),"Escaping sample manifest was accepted");
}

void DatasetCapabilities(const Json& demo) {
  using studio::AssessFeature;
  using studio::CapabilityStatus;
  using studio::DatasetFeature;
  using studio::DatasetInput;
  using studio::ToolContext;
  const auto synthetic=DatasetInput::FromSource(demo);
  Require(AssessFeature(DatasetFeature::Adas,synthetic).status==CapabilityStatus::Ready&&
          AssessFeature(DatasetFeature::BoxAnnotations,synthetic).status==CapabilityStatus::Ready,
          "Demo metadata did not expose synthetic 3D boxes and ego state");

  Json catalog=Json::array();
  for(const auto* name:{"datasets.json","additional_datasets.json"}) {
    std::ifstream file(fs::path(STUDIO_SOURCE_DIR)/"config"/name);
    Json items;file>>items;
    for(const auto& entry:items.at("datasets"))catalog.push_back(entry);
  }
  const auto example=[&](const char* id) {
    const auto it=std::find_if(catalog.begin(),catalog.end(),[&](const Json& entry){
      return studio::DatasetText(entry,"id")==id;
    });
    Require(it!=catalog.end(),std::string("Missing dataset catalog entry ")+id);
    return DatasetInput::FromExample(*it);
  };
  const auto allows=[](DatasetFeature feature,const DatasetInput& input){
    return AssessFeature(feature,input).accepts_dataset();
  };
  const auto camvid=example("camvid_samples");
  Require(allows(DatasetFeature::MaskAnnotations,camvid)&&allows(DatasetFeature::Detection,camvid)&&
          !allows(DatasetFeature::Tracking,camvid)&&!allows(DatasetFeature::Flow,camvid),
          "Independent labeled images were offered to temporal tools");
  const auto raw=example("kitti_raw_0005_120");
  Require(allows(DatasetFeature::Trajectory,raw)&&allows(DatasetFeature::Tracking,raw)&&
          !allows(DatasetFeature::Map3D,raw)&&!allows(DatasetFeature::BoxAnnotations,raw),
          "Monocular KITTI inherited stereo or KITTI Object annotations");
  const auto stereo=example("kitti_stereo_0005_16");
  Require(allows(DatasetFeature::Stereo,stereo)&&allows(DatasetFeature::Map3D,stereo)&&
          AssessFeature(DatasetFeature::Relocalization,stereo).status==CapabilityStatus::Setup&&
          AssessFeature(DatasetFeature::Grid,stereo).status==CapabilityStatus::Setup,
          "Stereo map did not distinguish the landmark and grid prerequisites");
  const auto rgb=example("tum_fr1_xyz");
  const auto rgbd=example("tum_fr3_long_office");
  Require(allows(DatasetFeature::Flow,rgb)&&!allows(DatasetFeature::Tracking,rgb)&&
          !allows(DatasetFeature::Trajectory,rgb)&&!allows(DatasetFeature::Map3D,rgb)&&
          allows(DatasetFeature::Map3D,rgbd),"TUM RGB preview was confused with registered RGB-D");
  const auto avm=example("surround_avm_example");
  Require(allows(DatasetFeature::Surround,avm)&&!allows(DatasetFeature::Detection,avm)&&
          !allows(DatasetFeature::Map3D,avm),"AVM mosaic was offered as a camera or mapping input");

  const auto opened=DatasetInput::FromSource({{"count",3},{"input_path","rgbd.json"},
    {"rgbd_mapping_supported",true},{"mapping_floor_aligned",true},{"consecutive_frames",false},
    {"streams",{{"depth",{{"available",true}}}}}});
  ToolContext prepared;prepared.landmark_map=prepared.occupancy_grid=true;
  Require(opened.can_make_grid&&!opened.temporal()&&
          AssessFeature(DatasetFeature::Grid,opened,prepared).status==CapabilityStatus::Ready&&
          AssessFeature(DatasetFeature::Relocalization,opened,prepared).status==CapabilityStatus::Ready,
          "Opened recording or workspace prerequisites were ignored");
}

void DatasetSettings(const fs::path&root) {
  studio::StudioSettings settings(root);
  settings.dataset_cache=root/fs::u8path(u8"datasets space 한글");
  settings.download_max_bytes=17'000'000;settings.open_after_download=false;
  fs::create_directories(settings.dataset_cache);
  const auto first_path=settings.dataset_cache/fs::u8path(u8"first 녹화.mp4");
  const auto second_path=settings.dataset_cache/"second.mp4";
  {std::ofstream(first_path)<<"original recording";std::ofstream(second_path)<<"another recording";}
  const auto first=first_path.u8string(),second=second_path.u8string();
  Json source={{"synthetic",false},{"input_path",first},{"dataset_format","rgbd_mapping"},{"count",2},
               {"rgbd_mapping_supported",true},{"vo_supported",false}};
  settings.Remember(source);
  source["count"]=3;settings.Remember(source);
  Require(settings.recent.size()==1&&settings.recent.at(0).is_object(),"Recent dataset was not stored as a single object");
  Require(settings.recent.at(0).at("frames")==3,"Reopened dataset metadata was not updated");
  Json stereo={{"input_path",second},{"dataset_format","calibrated_stereo"},{"count",2},
               {"stereo_mapping_supported",true},{"vo_supported",true}};
  settings.Remember(stereo);
  studio::StudioSettings loaded(root);
  Require(loaded.warning.empty(),"Saved settings did not load: "+loaded.warning);
  Require(loaded.dataset_cache==settings.dataset_cache,"Unicode dataset storage path did not round-trip");
  Require(loaded.download_max_bytes==17'000'000&&!loaded.open_after_download,"Download settings were not persisted");
  Require(loaded.recent.size()==2&&loaded.recent.at(1).at("path")==first,"Recent datasets were duplicated or reordered");
  Require(loaded.recent[0].at("mapping_supported")==true&&loaded.recent[0].at("odometry_supported")==true&&
          loaded.recent[1].at("mapping_supported")==true&&loaded.recent[1].at("odometry_supported")==false,
          "Saved recording capabilities did not round-trip as booleans");
  const auto profile=studio::SavedDatasetInput(loaded.recent[1]);
  Require(profile.known&&profile.mapping&&profile.frames==3&&!profile.odometry,
          "Saved recording profile did not retain verified capabilities");
  stereo["count"]=1;loaded.Remember(stereo);
  Require(loaded.recent[0].at("mapping_supported")==false&&loaded.recent[0].at("odometry_supported")==false,
          "Single-frame recording inherited sequence capabilities");
  const auto last=loaded.last_dataset;loaded.Remember({{"synthetic",true}});
  Require(loaded.last_dataset==last,"Synthetic scenario replaced the remembered dataset");
  Require(loaded.Forget(first)&&loaded.last_dataset==second&&fs::is_regular_file(first_path),
          "Removing a saved recording changed the latest path or original file");
  Require(!loaded.Forget(first)&&loaded.recent.size()==1,"Removing an absent recording changed the list");
  Require(studio::StudioSettings(root).recent==loaded.recent,"Removal was not persisted");

  const auto saved_file=loaded.file;
  const auto blocked_parent=root/"settings-parent-blocked";
  {std::ofstream(blocked_parent)<<"Not a directory";}
  loaded.file=blocked_parent/"settings.json";
  const auto previous_records=loaded.recent;
  bool failed=false;
  try {loaded.Forget(second);}catch(const std::exception&){failed=true;}
  Require(failed&&loaded.recent==previous_records&&loaded.last_dataset==second,
          "Failed removal did not restore the saved recording list and latest path");
  failed=false;
  try {loaded.Remember(source);}catch(const std::exception&){failed=true;}
  Require(failed&&loaded.recent==previous_records&&loaded.last_dataset==second,
          "Failed recording save did not restore settings in memory");
  loaded.file=saved_file;
  Require(loaded.Forget(second)&&loaded.last_dataset.empty()&&loaded.recent.empty()&&fs::is_regular_file(second_path),
          "Removing the latest recording did not clear its resume path safely");
  Require(studio::StudioSettings(root).last_dataset.empty(),"Latest path removal was not persisted");

  Json legacy=Json::array();
  legacy.push_back({{"path",first}});
  legacy.push_back({{"path",second},{"format","calibrated_stereo"},{"frames",4},{"mapping_supported","true"}});
  legacy.push_back("legacy-bare-path");
  for(std::size_t i=0;i<studio::MaxSavedRecordings;++i)legacy.push_back({{"path","older-recording-"+std::to_string(i)}});
  {std::ofstream stream(loaded.file);stream<<Json{{"schema_version",1},{"recent",legacy}};}
  studio::StudioSettings older(root);
  Require(older.warning.empty()&&older.recent.size()==studio::MaxSavedRecordings&&older.recent[0].at("path")==first&&
          !older.recent[0].contains("mapping_supported")&&!older.recent[1].contains("mapping_supported")&&
          older.recent[1].at("format")=="calibrated_stereo"&&older.recent[2].at("path")=="legacy-bare-path",
          "Older recording entries were not retained with absent capabilities");
  Require(!studio::SavedDatasetInput(older.recent[1]).known,
          "Older recordings were shown as verified without checking their input");
  const auto oldest=older.recent.back();
  stereo["input_path"]=(settings.dataset_cache/"newest").u8string();older.Remember(stereo);
  Require(older.recent.size()==studio::MaxSavedRecordings&&older.recent.front().at("path")==stereo.at("input_path")&&
          older.recent.back()!=oldest,"Recording limit did not keep the newest entries");
  {std::ofstream stream(loaded.file);stream<<"invalid JSON";}
  studio::StudioSettings corrupt(root);
  Require(!corrupt.warning.empty(),"Corrupt settings did not produce a recoverable warning");
}

void OrderedRunAndUnsampledEvents(Backend&backend) {
  OpenDemo(backend,"lead_departure");
  backend.Run("klt_vo",33,"rgb","annotation",false);
  auto state=Await(backend,[](const Snapshot&s){
    return !s.busy&&!s.runs->empty()&&s.runs->back().complete;
  },"ordered VO export");
  Require(state->error.empty(),"Ordered replay failed: "+state->error);
  const auto&run=state->runs->back();
  Require(run.kind=="vo"&&run.units=="arbitrary","Native VO falsely claims metric scale");
  Require(run.positions->size()==33,"Ordered VO omitted camera frames");
  Require(run.accepted+run.lost==33,"VO accounting does not cover every input frame");
  Require(fs::is_regular_file(fs::path(run.path)/"trajectory.tum"),"TUM export missing");
  Require(fs::is_regular_file(fs::path(run.path)/"run.json"),"Run manifest missing");
  std::ifstream manifest_file(fs::path(run.path)/"run.json");Json manifest;manifest_file>>manifest;
  Require(manifest.at("frames").size()==33,"Manifest lost per-frame status records");
  Require(manifest.value("units","")=="arbitrary","Manifest changed monocular scale");
  bool unsampled_alert=false;
  for(const auto&e:state->event_log) {
    if(e.value("type","")=="lead_departure"&&e.value("timestamp_ns",std::int64_t(-1))==2'900'000'000)
      unsampled_alert=true; // Frame 29 is deliberately not an RGBA preview frame.
  }
  Require(unsampled_alert,"ADAS event on image:false VO frame was lost");
}

void SelectedOdometryRange(Backend&backend) {
  OpenDemo(backend);
  backend.Run("orb_vo",5,"rgb","annotation",true,960,"off",12);
  const auto state=Await(backend,[](const Snapshot&s){
    return !s.busy&&!s.runs->empty()&&s.runs->back().complete;
  },"selected VO range");
  const auto& run=state->runs->back();
  Require(state->error.empty()&&run.first_frame==12&&run.positions->size()==5&&state->index==16,
          "VO did not process the selected original frame range");
  std::ifstream manifest_file(fs::u8path(run.path)/"run.json");Json manifest;manifest_file>>manifest;
  Require(manifest.at("frames").front().at("frame")==12&&manifest.at("frames").back().at("frame")==16,
          "Export did not retain original frame indices");
}

void CancelBeforeFirstFrame(Backend&backend,const fs::path&root) {
  OpenDemo(backend);
  const auto count=backend.Get()->runs->size();
  {std::ofstream hold(root/".cache"/"hold_vo_start");hold<<"hold";}
  backend.Run("orb_vo",8,"rgb","annotation");
  Await(backend,[&](const Snapshot&){return fs::exists(root/".cache"/"vo_start_entered");},
        "estimator start barrier");
  backend.Cancel();
  fs::remove(root/".cache"/"hold_vo_start");
  auto state=Await(backend,[](const Snapshot&s){
    return !s.busy&&s.status=="Cancelled before the first frame";
  },"zero-frame cancellation");
  Require(state->error.empty(),"Zero-frame cancellation became an error");
  Require(state->runs->size()==count,"Empty cancelled run was retained");
  Require(!state->source.empty(),"Cancellation discarded the camera source");
}

void ImportedUnitsAndKind(Backend&backend,const fs::path&root) {
  const auto path=root/"example.tum";
  {std::ofstream out(path);out<<"0 0 0 0 0 0 0 1\n.1 1 0 0 0 0 0 1\n.2 2 0 0 0 0 0 1\n";}
  auto before=backend.Get()->runs->size();
  backend.ImportTum(path.string(),"meters");
  auto state=Await(backend,[&](const Snapshot&s){return s.runs->size()==before+1;},"metric import");
  Require(state->runs->back().kind=="import","Imported poses marked as native VO");
  Require(state->runs->back().units=="meters","Declared metric units were lost");
  Require(state->runs->back().positions->size()==3,"TUM pose rows were dropped");
  before=state->runs->size();
  backend.ImportTum(path.string(),"arbitrary");
  state=Await(backend,[&](const Snapshot&s){return s.runs->size()==before+1;},"arbitrary-unit import");
  Require(state->runs->back().units=="arbitrary","Arbitrary imported scale became metric");
}
} // namespace

int main() {
#ifndef _WIN32
  std::signal(SIGPIPE,SIG_IGN);
#endif
  try {
    Workspace workspace;
    Backend backend(workspace.root);
    auto initial=OpenDemo(backend);
    Require(initial->index==0&&initial->pixels->size()==960*540*4,"Initial camera payload is incomplete");
    Require(initial->frame.at("boxes").size()==3,"Initial known geometry is missing");
    DatasetCapabilities(initial->source);
    TicketCompletionAndSemanticRecovery(backend);
    CalibrationRefresh(backend,workspace.root);
    SourceGenerations(backend);
    OrderedRunAndUnsampledEvents(backend);
    SelectedOdometryRange(backend);
    CancelBeforeFirstFrame(backend,workspace.root);
    ImportedUnitsAndKind(backend,workspace.root);
    DatasetReadiness(workspace.root);
    DatasetSettings(workspace.root);
    std::cout<<"Native backend integration passed (IPC, tickets, generations, recovery, VO, cancellation, units).\n";
    return 0;
  } catch(const std::exception&error) {
    std::cerr<<"Native backend integration: "<<error.what()<<'\n';
    return 1;
  }
}
