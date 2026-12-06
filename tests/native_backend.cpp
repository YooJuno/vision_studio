// Headless integration tests for the actual C++/Python worker boundary.
// The worker gate below only makes scheduling deterministic; data processing
// still runs through the real Engine and its binary IPC protocol.
#include "backend.hpp"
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
from studio_worker_actual import Engine, main

cache = Path(__file__).resolve().parents[1] / ".cache"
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
    TicketCompletionAndSemanticRecovery(backend);
    SourceGenerations(backend);
    OrderedRunAndUnsampledEvents(backend);
    CancelBeforeFirstFrame(backend,workspace.root);
    ImportedUnitsAndKind(backend,workspace.root);
    std::cout<<"Native backend integration passed (IPC, tickets, generations, recovery, VO, cancellation, units).\n";
    return 0;
  } catch(const std::exception&error) {
    std::cerr<<"Native backend integration: "<<error.what()<<'\n';
    return 1;
  }
}
