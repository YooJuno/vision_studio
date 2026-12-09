#include "backend.hpp"
#include "dataset_capabilities.hpp"
#include "dataset_catalog.hpp"
#include "dataset_download.hpp"
#include "studio_settings.hpp"
#include "scene.hpp"
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <algorithm>
#include <cmath>
#include <csignal>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string_view>
#ifdef _WIN32
#include <shobjidl.h>
#include <shellapi.h>
#include <wrl/client.h>
#endif
#ifdef __APPLE__
namespace studio {
std::filesystem::path BrowseForDataset(bool folder,std::string& error);
}
#endif

namespace {
using namespace studio;
using namespace studio::render;
const Color blue{.27f,.75f,.95f,1},green{.38f,.87f,.62f,1},orange{1,.64f,.28f,1};
std::vector<Json> Catalog(const std::filesystem::path&root) {
  std::vector<Json> catalog;
  for(const auto&name:{"algorithms.json","research_perception.json","research_slam.json","research_surround.json"}) {
    std::ifstream file(root/"config"/name);if(!file)continue;
    try{Json data;file>>data;for(auto&entry:data.at("algorithms"))catalog.push_back(entry);}catch(const std::exception&){}
  }
  return catalog;
}
std::vector<Json> Datasets(const std::filesystem::path&root) {
  std::vector<Json> result;
  for(const auto&name:{"datasets.json","additional_datasets.json"}) {
    std::ifstream file(root/"config"/name);if(!file)continue;
    try{Json data;file>>data;for(const auto&e:data.at("datasets"))result.push_back(e);}catch(const std::exception&){}
  }
  return result;
}
void CheckRuntime(const StudioPaths& paths) {
  if (Datasets(paths.resources).empty()) throw std::runtime_error("The dataset catalog is missing");
  Backend backend(paths.resources, paths.python, paths.state);
  backend.Open("");
  backend.Models();
  backend.Workbench({{"action", "scene_open"}, {"path", (paths.resources / "config" / "demo_scene.json").u8string()}});
  backend.Workbench({{"action", "grid_demo"}});
  backend.Workbench({{"action", "plan"}, {"start", {1, 0}}, {"goal", {8, -2}}});
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (std::chrono::steady_clock::now() < deadline) {
    const auto state = backend.Get();
    if (!state->error.empty()) throw std::runtime_error(state->error);
    if (state->pixels && !state->models.empty() && state->workspace_revision == 3) {
      const auto& report = state->workspace->at("report");
      const auto& route = report.at("path_preview");
      if (!route.value("success", false) || route.value("search_backend", "") != "cpp" ||
          report.value("ray_backend", "") != "cpp") {
        throw std::runtime_error("The native path planner returned an invalid result");
      }
      std::cout << "Vision Studio " << STUDIO_VERSION << " "
                << (paths.packaged ? "packaged" : "source") << " runtime OK\n";
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  throw std::runtime_error("Timed out while checking the Python runtime");
}
void Text(const std::string&s){ImGui::TextUnformatted(s.c_str());}
void Muted(const std::string&s){ImGui::PushTextWrapPos(0);ImGui::TextDisabled("%s",s.c_str());ImGui::PopTextWrapPos();}
std::string Field(const Json&j,const char*key,const std::string&fallback="") {
  if(!j.contains(key)||j.at(key).is_null())return fallback;
  return j.at(key).is_string()?j.at(key).get<std::string>():j.at(key).dump();
}
void Grid(Scene&s,double z) {
  Color grid{.19f,.25f,.32f,.6f};
  for(int x=-20;x<=100;x+=5)Line(s,{double(x),-25,z},{double(x),25,z},grid);
  for(int y=-25;y<=25;y+=5)Line(s,{-20,double(y),z},{100,double(y),z},grid);
  Line(s,{0,0,z},{8,0,z},{.82f,.33f,.38f,1});
  Line(s,{0,0,z},{0,8,z},{.35f,.75f,.51f,1});
  Line(s,{0,0,z},{0,0,z+5},{.3f,.56f,.93f,1});
}
Scene Perception(const Snapshot&data,bool tracks,bool landmarks,std::uint64_t revision) {
  Scene scene;scene.revision=revision;
  const bool demo=data.source.value("synthetic",false);double ground=demo?-1.6:0;
  Grid(scene,ground);
  if(demo) {
    Triangle(scene,{-12,-7.2,ground-.02},{85,-7.2,ground-.02},{85,7.2,ground-.02},{.09f,.115f,.14f,1});
    Triangle(scene,{-12,-7.2,ground-.02},{85,7.2,ground-.02},{-12,7.2,ground-.02},{.09f,.115f,.14f,1});
    for(double y:{-5.4,-1.8,1.8,5.4})for(int x=-12;x<85;x+=6)
      Line(scene,{double(x),y,ground+.015},{double(x+3),y,ground+.015},{.61f,.65f,.68f,.85f});
    Box(scene,{0,0,-.8},{4.4,1.8,1.6},0,{.65f,.73f,.8f,1},{.24f,.31f,.39f,.7f});
    if(landmarks)for(int x=-5;x<80;x+=2)for(int z=0;z<8;++z)for(int side:{-1,1})
      scene.points.push_back(V({double(x),side*10.,z-1.5},{.42f,.52f,.61f,.7f}));
  }
  const auto key=tracks&&data.frame.contains("tracks")?"tracks":"boxes";
  if(data.frame.contains(key))for(const auto&box:data.frame.at(key)) {
    auto center=Position(box.at("center")),size=Position(box.at("size"));
    Color color=box.value("class_name","")=="pedestrian"?green:blue;
    if(std::string(key)=="boxes"&&data.frame.contains("events"))for(const auto&event:data.frame.at("events")) {
      const auto id=box.value("track_id","");
      if(!id.empty()&&event.value("object_id","")==id)color=orange;
    }
    Box(scene,center,size,box.value("yaw_rad",0.),color,{color.r,color.g,color.b,.2f});
    Vec3 head{center.x+std::cos(box.value("yaw_rad",0.))*size.x*.6,
              center.y+std::sin(box.value("yaw_rad",0.))*size.x*.6,center.z};
    Line(scene,center,head,color);
  }
  return scene;
}
Scene Odometry(const Snapshot&data,bool metric,std::uint64_t revision) {
  Scene scene;scene.revision=revision;Grid(scene,0);
  const Color colors[]={blue,green,orange,{.75f,.57f,.95f,1}};
  int index=0;
  for(const auto&run:*data.runs) {
    if((run.units=="meters")!=metric)continue;
    Color color=colors[index++%4];
    for(std::size_t i=1;i<run.positions->size();++i)Line(scene,run.positions->at(i-1),run.positions->at(i),color);
    for(std::size_t i=0;i<run.positions->size();i+=8)scene.points.push_back(V(run.positions->at(i),color));
    if(!run.positions->empty())Box(scene,run.positions->back(),{1.2,.65,.5},0,color,{color.r,color.g,color.b,.25f});
  }
  return scene;
}
void Theme() {
  ImGui::StyleColorsDark();auto&s=ImGui::GetStyle();
  s.WindowRounding=0;s.ChildRounding=7;s.FrameRounding=5;s.GrabRounding=5;
  s.WindowPadding={14,12};s.FramePadding={9,6};s.ItemSpacing={10,9};s.ChildBorderSize=1;
  s.Colors[ImGuiCol_WindowBg]={.056f,.067f,.086f,1};
  s.Colors[ImGuiCol_ChildBg]={.073f,.086f,.108f,1};
  s.Colors[ImGuiCol_FrameBg]={.105f,.125f,.155f,1};
  s.Colors[ImGuiCol_Button]={.12f,.16f,.20f,1};
  s.Colors[ImGuiCol_ButtonHovered]={.16f,.26f,.32f,1};
  s.Colors[ImGuiCol_ButtonActive]={.15f,.34f,.42f,1};
  s.Colors[ImGuiCol_Header]={.13f,.29f,.36f,1};
  s.Colors[ImGuiCol_HeaderHovered]={.15f,.34f,.42f,1};
  s.Colors[ImGuiCol_CheckMark]={.28f,.78f,.94f,1};
  s.Colors[ImGuiCol_SliderGrab]={.28f,.78f,.94f,1};
  s.Colors[ImGuiCol_Border]={.17f,.21f,.26f,1};
  s.Colors[ImGuiCol_Text]={.9f,.94f,.98f,1};
  s.Colors[ImGuiCol_TextDisabled]={.56f,.64f,.73f,1};
}
enum class RecordingAction { Preview, Stereo, Surround, Odometry, Mapping };
enum class DatasetPurpose {
  All, Perception, Detection, Segmentation, Tracking, Sequence, Quality, Masks, Boxes,
  Stereo, Odometry, Mapping, Relocalization, Surround, Count
};

constexpr std::array DatasetPurposeFeatures{
  DatasetFeature::Camera,DatasetFeature::Camera,DatasetFeature::Detection,DatasetFeature::Segmentation,
  DatasetFeature::Tracking,DatasetFeature::Flow,DatasetFeature::Quality,DatasetFeature::MaskAnnotations,
  DatasetFeature::BoxAnnotations,DatasetFeature::Stereo,DatasetFeature::Trajectory,DatasetFeature::Map3D,
  DatasetFeature::Relocalization,DatasetFeature::Surround
};
static_assert(DatasetPurposeFeatures.size()==static_cast<std::size_t>(DatasetPurpose::Count));

std::optional<DatasetFeature> PurposeFeature(DatasetPurpose purpose) {
  if(purpose==DatasetPurpose::All)return std::nullopt;
  return DatasetPurposeFeatures[static_cast<std::size_t>(purpose)];
}

const char* PurposeLabel(DatasetPurpose purpose) {
  const auto feature=PurposeFeature(purpose);
  return feature?FeatureName(*feature):"All datasets";
}

DatasetPurpose PurposeFor(DatasetFeature feature) {
  for(std::size_t i=1;i<DatasetPurposeFeatures.size();++i)
    if(DatasetPurposeFeatures[i]==feature)return static_cast<DatasetPurpose>(i);
  return DatasetPurpose::All;
}

constexpr const char* DrivingMapExampleId="kitti_stereo_0005_16";

constexpr int MaxMappingFrames=10000;
constexpr const char* DrivingExampleId="kitti_raw_0005_120";
constexpr const char* AvmExampleId="surround_avm_example";
constexpr const char* RgbdExampleId="redwood_rgbd";

struct Ui {
  int page{},scenario{},method{},limit{100},view{},model{},detector{},avm_mode{},model_selection{},catalog_selection{},dataset_selection{-1},import_units{},preview_width{960};
  bool playing{},overlays{true},tracking{true},landmarks{true},metric{};
  bool needs_frame{},route_dataset{},open_data_panel{},show_examples{},open_feature_guide{};
  DatasetPurpose dataset_purpose{DatasetPurpose::All};
  std::optional<DatasetFeature> opened_feature,download_feature;
  bool focus_data_panel{};
  char dataset_search[128]{};
  std::string dataset_recording_path;
  ImVec2 open_data_anchor{};
  std::uint64_t dataset_open_generation{};
  int dataset_origin_page{};
  std::optional<RecordingAction> open_action,download_action;
  bool avm_calibration{},show_catalog{},show_import_path{},perception_scene{};
  bool open_grid_tools{},open_scene_tools{},open_localization{},open_adas_details{};
  std::string download_to_open;
  int download_destination{-1};
  int avm_camera{};
  bool models_requested{};
  int flow_method{},tracker_2d{},vo_first{},map_first{},map_last{-1},localization_frame{4};
  bool work_fit_pending{true},work_show_preview{};
  char work_path[4096]{},grid_path[4096]{},teacher_camera[4096]{},export_folder[4096]{},landmark_map[4096]{};
  float start_xy[2]{1,0},goal_xy[2]{8,-2},inflation_m{.2f};
  Camera work_camera;
  Texture work_image;
  Scene work_scene;
  std::uint64_t work_uploaded=~std::uint64_t(0),work_built=~std::uint64_t(0);
  int download_budget_mb{160};
  char dataset_folder[4096]{},import_path[4096]{};
  std::string settings_error;
  std::string feature_notice;
  std::string wanted_model,model_after_open;
  std::filesystem::path pending_download_open;
  std::uint64_t download_revision{},remembered_generation=~std::uint64_t(0);
  char calibration[2048]{},trajectory[2048]{},filter[128]{};
  Camera perception_camera,odom_camera;
  Texture image;
  std::uint64_t uploaded=~std::uint64_t(0),built=~std::uint64_t(0),mesh_revision{};
  Scene scene;
  std::vector<bool> local_samples;
  int built_page{-1};bool built_tracking{},built_landmarks{},built_metric{};
  double last_advance{};
  std::size_t fitted_runs{};
  std::uint64_t pending_ticket{},seen_generation=~std::uint64_t(0);
  std::string View()const{return view==1?"segmentation":view==2?"detection":view==3?"surround":view==4?"motion":view==5?"quality":view==6?"stereo":"rgb";}
  std::string Model()const {
    if(view==4)return flow_method?"flow_dis":"flow_farneback";
    if(view==5)return "quality_metrics";
    if(view==6)return "stereo_sgbm";
    if(view==3){const char*modes[]={"avm_feather","avm_feather_gain","avm_hard","avm_coverage","avm_undistorted"};return modes[avm_mode];}
    if(view==2)return detector?"yolox_s":"nanodet";
    return model==1?"pphumanseg":model==2?"deeplabv3_mobilenet":model==3?"segformer_b0_cityscapes":model==4?"twinlitenet":"annotation";
  }
  void SelectModel(const std::string&id) {
    if(id=="nanodet"||id=="yolox_s"){view=2;detector=id=="yolox_s";}
    else {view=1;model=id=="pphumanseg"?1:id=="deeplabv3_mobilenet"?2:id=="segformer_b0_cityscapes"?3:id=="twinlitenet"?4:0;}
    needs_frame=true;
  }
  void Request(Backend&backend,const Snapshot&s,int index) {
    const char* methods[]={"off","iou","kalman_iou"};
    const auto* tracker=tracker_2d&&DatasetInput::FromSource(s.source).temporal()?methods[tracker_2d]:"off";
    pending_ticket=backend.Frame(index,overlays,View(),Model(),s.source_generation,preview_width,{{"tracker_2d",tracker}});
  }
  void Frame(Backend&backend,const Snapshot&s){Request(backend,s,s.index);}
};
bool IsSurround(const Snapshot& s) {
  return Field(s.source,"dataset_format")=="surround_avm";
}
bool SupportsOdometry(const Snapshot& s) {
  return DatasetInput::FromSource(s.source).odometry;
}
void ShowInputIn(Ui& u,int page,int view) {
  u.page=page;
  if(u.view==view)return;
  u.playing=false;
  u.view=view;
  u.needs_frame=true;
}
void OpenDataset(Ui& u,Backend& backend,const Snapshot& s,const std::string& path,int destination=-1,
                 std::optional<RecordingAction> action=std::nullopt,std::optional<DatasetFeature> feature=std::nullopt) {
  if(path.empty())return;
  u.playing=false;
  u.route_dataset=true;
  u.dataset_open_generation=s.source_generation;
  u.dataset_origin_page=destination==-1?u.page:destination;
  u.open_action=action;
  u.opened_feature=feature;
  u.settings_error.clear();
  u.feature_notice.clear();
  backend.Open(path);
}
void ShowDatasetPicker(Ui& u,DatasetPurpose purpose,bool show_examples) {
  u.open_feature_guide=false;
  u.open_data_panel=true;
  u.focus_data_panel=true;
  if(u.dataset_purpose!=purpose) {
    u.dataset_search[0]='\0';
    u.show_catalog=false;
  }
  u.dataset_purpose=purpose;
  u.show_examples=show_examples;
  u.dataset_selection=-1;
  u.dataset_recording_path.clear();
  u.local_samples.clear();
}

bool SupportsMapping(const Snapshot& s) {
  return DatasetInput::FromSource(s.source).mapping;
}

std::string RecordingActionUnavailable(RecordingAction action,const Snapshot& s) {
  DatasetFeature feature=DatasetFeature::Camera;
  switch(action) {
    case RecordingAction::Stereo:feature=DatasetFeature::Stereo;break;
    case RecordingAction::Surround:feature=DatasetFeature::Surround;break;
    case RecordingAction::Mapping:feature=DatasetFeature::Map3D;break;
    case RecordingAction::Odometry:feature=DatasetFeature::Trajectory;break;
    case RecordingAction::Preview:break;
  }
  auto capability=AssessFeature(feature,DatasetInput::FromSource(s.source));
  return capability.accepts_dataset()?std::string{}:std::move(capability.detail);
}

const Json* FindModel(const Snapshot& s,const std::string& id) {
  const auto entry=std::find_if(s.models.begin(),s.models.end(),
    [&](const Json& model){return Field(model,"model")==id;});
  return entry==s.models.end()?nullptr:&*entry;
}

const Json* FindReadyModel(const Snapshot& s,std::string_view task) {
  const auto entry=std::find_if(s.models.begin(),s.models.end(),[&](const Json& model) {
    return DatasetText(model,"task")==task&&DatasetBool(model,"available");
  });
  return entry==s.models.end()?nullptr:&*entry;
}

ToolContext DatasetTools(const Snapshot& s) {
  ToolContext context;
  context.detector=FindReadyModel(s,"detection_2d")!=nullptr;
  context.segmenter=FindReadyModel(s,"segmentation")!=nullptr;
  const auto& workspace=*s.workspace;
  const auto kind=DatasetText(workspace,"kind");
  if(kind=="occupancy_grid")context.occupancy_grid=true;
  context.scene_snapshot=kind=="scene";
  const auto report=workspace.find("report");
  if(kind!="rgbd_mapping"||report==workspace.end()||
      DatasetText(s.source,"input_path").empty()||
      DatasetText(*report,"source_path")!=DatasetText(s.source,"input_path"))return context;
  context.landmark_map=DatasetFrames(*report,"landmark_count")>0;
  const auto grid=report->find("grid_status");
  context.occupancy_grid=grid!=report->end()&&DatasetBool(*grid,"available");
  return context;
}

const char* CapabilityLabel(CapabilityStatus status) {
  switch(status) {
    case CapabilityStatus::Ready:return "Ready";
    case CapabilityStatus::Setup:return "Setup needed";
    case CapabilityStatus::Unknown:return "Check on open";
    default:return "Unavailable";
  }
}

void CapabilityBadge(CapabilityStatus status) {
  const ImVec4 color=status==CapabilityStatus::Ready?ImVec4(.48f,.81f,.64f,1):
    status==CapabilityStatus::Setup?ImVec4(.94f,.73f,.43f,1):ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled);
  ImGui::TextColored(color,"%s",CapabilityLabel(status));
}

std::string DatasetInputSummary(const DatasetInput& input);

void RunRecordingAction(Ui& u,Backend& backend,const Snapshot& s,RecordingAction action) {
  if(auto reason=RecordingActionUnavailable(action,s);!reason.empty()) {u.settings_error=reason;return;}
  u.playing=false;
  switch(action) {
    case RecordingAction::Preview:ShowInputIn(u,0,0);break;
    case RecordingAction::Stereo:ShowInputIn(u,0,6);break;
    case RecordingAction::Surround:ShowInputIn(u,6,3);break;
    case RecordingAction::Odometry: {
      ShowInputIn(u,1,0);
      const int total=s.source.value("count",0);
      u.vo_first=0;
      const int count=std::clamp(u.limit,2,total);
      backend.Run(u.method?"klt_vo":"orb_vo",count,"rgb","annotation",u.overlays,u.preview_width,"off",u.vo_first);
      u.needs_frame=false;
      break;
    }
    case RecordingAction::Mapping: {
      ShowInputIn(u,7,0);
      const int total=s.source.value("count",0);
      u.map_first=0;
      const int count=std::min(MaxMappingFrames,total);
      u.map_last=count-1;
      u.work_fit_pending=true;
      u.work_show_preview=false;
      backend.RunMapping(Field(s.source,"input_path"),u.map_first,count);
      u.needs_frame=false;
      break;
    }
  }
}

void WorkspaceTabs(Ui& u,const Snapshot& s) {
  const bool mapping=u.page==1||u.page==7||u.page==3;
  auto tab=[](const char* label,bool selected) {
    if(selected)ImGui::PushStyleColor(ImGuiCol_Button,{.12f,.32f,.4f,1});
    const bool clicked=ImGui::Button(label);
    if(selected)ImGui::PopStyleColor();
    return clicked;
  };
  ImGui::AlignTextToFramePadding();
  Text("VISION STUDIO");
  ImGui::SameLine();
  if(tab("Camera Viewer",!mapping)) {
    if(IsSurround(s))ShowInputIn(u,6,3);
    else u.page=0;
  }
  ImGui::SameLine();
  if(tab("Mapping",mapping)) {
    u.page=7;
    u.playing=false;
  }
  ImGui::Separator();
  if(u.page==1||u.page==7||u.page==3) {
    if(tab("3D Map",u.page==7))ShowInputIn(u,7,0);
    ImGui::SameLine();
    if(tab("Camera Trajectory",u.page==1)) {
      if(IsSurround(s))u.page=1;
      else ShowInputIn(u,1,0);
    }
    ImGui::SameLine();
    if(tab("Results",u.page==3))u.page=3;
  } else {
    if(tab("Perception",u.page==0))u.page=0;
    ImGui::SameLine();
    if(tab("Surround View",u.page==6)) {
      if(IsSurround(s))ShowInputIn(u,6,3);
      else {u.page=6;u.playing=false;}
    }
    ImGui::SameLine();
    if(tab("Models",u.page==5))u.page=5;
    ImGui::SameLine();
    if(tab("Algorithm library",u.page==2))u.page=2;
  }
  ImGui::Separator();
}
std::string RecordingName(const Snapshot& s,const std::vector<Json>& datasets) {
  const auto path=std::filesystem::u8path(Field(s.source,"input_path"));
  auto name=path.filename().u8string();
  if(name=="rgbd.json"||name=="stereo.json"||name=="surround.json")name=path.parent_path().filename().u8string();
  const auto entry=std::find_if(datasets.begin(),datasets.end(),[&](const Json& item){return Field(item,"id")==name;});
  if(entry!=datasets.end())return Field(*entry,"name",name);
  return name.empty()?Field(s.source,"name","Recording"):name;
}

bool PrimaryButton(const char* label,ImVec2 size={}) {
  ImGui::PushStyleColor(ImGuiCol_Button,{.12f,.32f,.4f,1});
  const bool clicked=ImGui::Button(label,size);
  ImGui::PopStyleColor();
  return clicked;
}

void DatasetBar(Ui& u,const Snapshot& s,const std::vector<Json>& datasets,const DatasetDownloadSnapshot& download) {
  const bool panel_open=u.open_data_panel;
  const auto purpose=u.page==6?DatasetPurpose::Surround:DatasetPurpose::All;
  if(panel_open)ImGui::PushStyleColor(ImGuiCol_Button,{.12f,.32f,.4f,1});
  if(ImGui::Button(s.source.empty()?"Open dataset":"Dataset")) {
    if(panel_open)u.open_data_panel=false;
    else ShowDatasetPicker(u,purpose,u.show_examples||(purpose==DatasetPurpose::Surround&&u.dataset_purpose!=purpose));
  }
  if(panel_open)ImGui::PopStyleColor();
  u.open_data_anchor=ImGui::GetItemRectMin();
  ImGui::SameLine();
  if(ImGui::Button("What can I run?")) {
    u.open_feature_guide=!u.open_feature_guide;
    if(u.open_feature_guide)u.open_data_panel=false;
  }
  ImGui::SameLine();
  ImGui::AlignTextToFramePadding();
  if(s.operation=="open")Muted("Opening dataset...");
  else if(s.source.empty())Muted("No dataset selected");
  else {
    Text(RecordingName(s,datasets));
    const auto path=Field(s.source,"input_path");
    if(!path.empty()&&ImGui::IsItemHovered())ImGui::SetTooltip("%s",path.c_str());
    if(u.page==0&&SupportsMapping(s)) {
      ImGui::SameLine();
      ImGui::BeginDisabled(s.busy);
      if(ImGui::Button("Map recording"))ShowInputIn(u,7,0);
      ImGui::EndDisabled();
    }
  }
  if(download.active||!download.error.empty()) {
    ImGui::SameLine();
    if(ImGui::Button(download.active?"Download progress":"Download failed"))
      ShowDatasetPicker(u,DatasetPurpose::All,true);
  }
}

#ifdef _WIN32
std::filesystem::path BrowseForDataset(bool folder,std::string& error) {
  const auto initialized=CoInitializeEx(nullptr,COINIT_APARTMENTTHREADED|COINIT_DISABLE_OLE1DDE);
  if(FAILED(initialized)&&initialized!=RPC_E_CHANGED_MODE) {
    error="Cannot initialize the Windows file picker.";
    return {};
  }
  std::filesystem::path path;
  {
    Microsoft::WRL::ComPtr<IFileOpenDialog> dialog;
    HRESULT result=CoCreateInstance(CLSID_FileOpenDialog,nullptr,CLSCTX_INPROC_SERVER,IID_PPV_ARGS(&dialog));
    FILEOPENDIALOGOPTIONS options{};
    if(SUCCEEDED(result))result=dialog->GetOptions(&options);
    if(SUCCEEDED(result))result=dialog->SetOptions(options|FOS_FORCEFILESYSTEM|FOS_PATHMUSTEXIST|
        (folder?FOS_PICKFOLDERS:FOS_FILEMUSTEXIST));
    if(SUCCEEDED(result))result=dialog->Show(GetActiveWindow());
    if(SUCCEEDED(result)) {
      Microsoft::WRL::ComPtr<IShellItem> selected;
      result=dialog->GetResult(&selected);
      if(SUCCEEDED(result)) {
        PWSTR selected_path=nullptr;
        result=selected->GetDisplayName(SIGDN_FILESYSPATH,&selected_path);
        if(SUCCEEDED(result))path=selected_path;
        CoTaskMemFree(selected_path);
      }
    }
    if(FAILED(result)&&result!=HRESULT_FROM_WIN32(ERROR_CANCELLED))
      error="Cannot open the Windows file picker. Paste the path or drop the input here.";
  }
  if(SUCCEEDED(initialized))CoUninitialize();
  return path;
}
#endif

void EventFeed(const Snapshot&s) {
  ImGui::SeparatorText("ADAS events");
  if(s.frame.contains("events")&&!s.frame.at("events").empty()) {
    for(const auto&e:s.frame.at("events")) {
      ImGui::TextColored({1,.7f,.35f,1},"%s",Field(e,"type").c_str());
      ImGui::TextWrapped("%s",Field(e,"reason").c_str());
      if(e.contains("ttc_s"))ImGui::Text("TTC %.2f s",e.at("ttc_s").get<double>());
      Muted("Source: "+Field(e,"source"));
    }
  } else Muted("No active event in the displayed frame.");
  if(!s.event_log.empty()) {
    const auto&e=s.event_log.back();ImGui::SeparatorText("Latest recorded event");
    ImGui::TextColored({1,.7f,.35f,1},"%s / %.2f s",Field(e,"type").c_str(),
      e.value("timestamp_ns",std::int64_t(0))/1e9);
    ImGui::TextWrapped("%s",Field(e,"reason").c_str());
    Muted("Recorded from "+Field(e,"source"));
  }
  if(s.frame.contains("event_state")) {
    const auto&state=s.frame.at("event_state");
    if(state.is_object())for(auto it=state.begin();it!=state.end();++it) {
      std::string text=it.key()+": "+(it.value().is_object()?Field(it.value(),"state",Field(it.value(),"status",it.value().dump())):it.value().dump());
      ImGui::TextWrapped("%s",text.c_str());
    }
  }
}
void SameLineIfFits(const char* label);

void SyntheticExample(Ui& u,Backend& backend,const Snapshot& s) {
  if(!ImGui::CollapsingHeader("Synthetic example",ImGuiTreeNodeFlags_SpanLabelWidth))return;
  ImGui::BeginDisabled(s.busy);
  const char* labels[]={"Road geometry","Lead vehicle departure","Rear vehicle approach"};
  const char* ids[]={"drive","lead_departure","rear_approach"};
  ImGui::SetNextItemWidth(-1);
  ImGui::Combo("##Scenario",&u.scenario,labels,3);
  if(ImGui::Button("Load scenario")) {
    u.playing=false;
    backend.Open("",ids[u.scenario]);
    u.perception_camera.target={u.scenario==2?-8.:15.,0,0};
  }
  ImGui::EndDisabled();
}

bool HasAnnotationMasks(const Snapshot& s) {
  return DatasetInput::FromSource(s.source).masks;
}

const char* PerceptionToolLabel(int view) {
  switch(view) {
    case 1:return "Segmentation";
    case 2:return "2D detection";
    case 4:return "Optical flow";
    case 5:return "Image quality";
    case 6:return "Stereo depth";
    default:return "RGB";
  }
}

std::optional<std::string> PerceptionInputIssue(int view,const Snapshot& s) {
  const auto feature=view==4?DatasetFeature::Flow:view==6?DatasetFeature::Stereo:DatasetFeature::Camera;
  auto capability=AssessFeature(feature,DatasetInput::FromSource(s.source));
  if(capability.accepts_dataset())return std::nullopt;
  return std::move(capability.detail);
}

bool PerceptionPreviewSupported(int view,const Snapshot& s) {
  return !PerceptionInputIssue(view,s).has_value();
}

constexpr const char* SegmentationNames[]={"Annotation masks (GT)","PPHumanSeg",
  "DeepLabV3 MobileNet","SegFormer B0","TwinLiteNet"};
constexpr const char* SegmentationIds[]={"annotation","pphumanseg","deeplabv3_mobilenet",
  "segformer_b0_cityscapes","twinlitenet"};
constexpr const char* DetectionNames[]={"NanoDet","YOLOX-s"};

const char* PerceptionToolStatus(int view,const Ui& u,const Snapshot& s) {
  if(PerceptionInputIssue(view,s)) {
    if(view==4)return "Needs a sequence";
    if(view==6)return "Needs stereo";
    return "Needs camera input";
  }
  if(view!=1&&view!=2)return "Ready";
  const int mask=u.model==0&&!HasAnnotationMasks(s)?1:u.model;
  if(view==1&&mask==0)return "Dataset masks";
  const auto* model=FindModel(s,view==1?SegmentationIds[mask]:u.detector?"yolox_s":"nanodet");
  if(!model)return "Checking model";
  if(!model->value("missing_dependencies",Json::array()).empty())return "Needs runtime";
  return model->value("installed",false)?"Ready":"Needs model";
}

void QueuePerceptionFrame(Ui& u,Backend& backend,const Snapshot& s) {
  u.playing=false;
  if(PerceptionInputIssue(u.view,s)) {
    u.needs_frame=false;
    if(Field(s.frame,"view","rgb")!="rgb"||u.pending_ticket)
      u.pending_ticket=backend.Frame(s.index,u.overlays,"rgb","annotation",s.source_generation,u.preview_width);
  } else if(u.view==4&&s.index==0) {
    u.Request(backend,s,1);
    u.needs_frame=false;
  } else {
    u.needs_frame=true;
  }
}

void OpenFeatureWorkspace(Ui& u,Backend& backend,const Snapshot& s,DatasetFeature feature) {
  u.playing=false;
  u.feature_notice.clear();
  const auto input=DatasetInput::FromSource(s.source);
  const auto support=AssessFeature(feature,input,DatasetTools(s));
  if(!support.accepts_dataset()&&(input.surround||feature==DatasetFeature::MaskAnnotations||
      feature==DatasetFeature::BoxAnnotations||feature==DatasetFeature::Adas))u.feature_notice=support.detail;
  switch(feature) {
    case DatasetFeature::Map3D:
    case DatasetFeature::Relocalization:
    case DatasetFeature::Grid:
    case DatasetFeature::Scene:
    case DatasetFeature::Teacher:
      ShowInputIn(u,7,IsSurround(s)?3:0);
      u.open_localization=feature==DatasetFeature::Relocalization;
      u.open_grid_tools=feature==DatasetFeature::Grid;
      u.open_scene_tools=feature==DatasetFeature::Scene||feature==DatasetFeature::Teacher;
      break;
    case DatasetFeature::Trajectory:
      ShowInputIn(u,1,IsSurround(s)?3:0);
      break;
    case DatasetFeature::Surround:
      ShowInputIn(u,6,IsSurround(s)?3:0);
      break;
    default:
      if(IsSurround(s)) {
        u.page=0;
        return;
      }
      u.perception_scene=feature==DatasetFeature::BoxAnnotations||feature==DatasetFeature::Adas;
      if(feature==DatasetFeature::Detection||feature==DatasetFeature::Tracking) {
        if(const auto* current=FindModel(s,u.detector?"yolox_s":"nanodet");!current||!DatasetBool(*current,"available")) {
          if(const auto* model=FindReadyModel(s,"detection_2d"))u.SelectModel(Field(*model,"model"));
        }
        if(feature==DatasetFeature::Tracking&&u.tracker_2d==0)u.tracker_2d=2;
        ShowInputIn(u,0,2);
      } else if(feature==DatasetFeature::Segmentation) {
        if(const auto* current=u.model?FindModel(s,SegmentationIds[u.model]):nullptr;
           !current||!DatasetBool(*current,"available")) {
          u.SelectModel("pphumanseg");
          if(const auto* model=FindReadyModel(s,"segmentation"))u.SelectModel(Field(*model,"model"));
        }
        ShowInputIn(u,0,1);
      } else if(feature==DatasetFeature::MaskAnnotations&&input.masks) {
        u.model=0;
        ShowInputIn(u,0,1);
      } else {
        const int view=feature==DatasetFeature::Flow?4:feature==DatasetFeature::Quality?5:
                       feature==DatasetFeature::Stereo?6:0;
        ShowInputIn(u,0,view);
      }
      if(u.perception_scene)u.overlays=true;
      u.open_adas_details=feature==DatasetFeature::Adas;
      if(input.camera())QueuePerceptionFrame(u,backend,s);
      break;
  }
}

bool PerceptionModelControls(Ui& u,Backend& backend,const Snapshot& s) {
  const bool segmentation=u.view==1;
  bool changed=false;
  ImGui::SetNextItemWidth(-1);
  if(segmentation) {
    if(ImGui::BeginCombo("##SegmentationModel",SegmentationNames[u.model])) {
      for(int i=HasAnnotationMasks(s)?0:1;i<IM_ARRAYSIZE(SegmentationNames);++i) {
        const bool selected=i==u.model;
        if(ImGui::Selectable(SegmentationNames[i],selected)&&!selected) {
          u.model=i;
          changed=true;
        }
        if(selected)ImGui::SetItemDefaultFocus();
      }
      ImGui::EndCombo();
    }
    if(u.model==0)return changed;
  } else {
    changed=ImGui::Combo("##DetectionModel",&u.detector,DetectionNames,IM_ARRAYSIZE(DetectionNames));
  }

  const auto id=u.Model();
  const auto* model=FindModel(s,id);
  if(!model)return changed;
  if(segmentation)Muted(Field(*model,"class_scope"));
  if(!model->value("missing_dependencies",Json::array()).empty()) {
    Muted("This model needs an optional Python runtime.");
    if(ImGui::SmallButton("Copy runtime setup"))
      ImGui::SetClipboardText("python3 -m pip install -r requirements-models.txt");
    const int fallback=segmentation?(HasAnnotationMasks(s)?0:1):0;
    if((segmentation?u.model:u.detector)!=fallback&&
       ImGui::SmallButton(segmentation?(fallback?"Use PPHumanSeg":"Use dataset masks"):"Use NanoDet")) {
      if(segmentation)u.model=fallback;
      else u.detector=fallback;
      changed=true;
    }
  } else if(!model->value("installed",false)&&PrimaryButton("Install and run")) {
    u.perception_scene=false;
    backend.InstallModel(id);
    changed=true;
  }
  return changed;
}

void PerceptionControls(Ui& u,Backend& backend,const Snapshot& s) {
  ImGui::SeparatorText("Camera tools");
  if(!u.feature_notice.empty()) {
    ImGui::TextWrapped("%s",u.feature_notice.c_str());
    if(ImGui::SmallButton("Dismiss"))u.feature_notice.clear();
  }
  ImGui::BeginDisabled(s.busy);
  bool changed=false;
  if(ImGui::BeginTable("Camera tool list",2,ImGuiTableFlags_SizingStretchProp|ImGuiTableFlags_NoPadOuterX)) {
    ImGui::TableSetupColumn("Tool",ImGuiTableColumnFlags_WidthStretch,1.f);
    ImGui::TableSetupColumn("Readiness",ImGuiTableColumnFlags_WidthStretch,.9f);
    for(const int view:{0,2,1,4,5,6}) {
      ImGui::TableNextRow(0,ImGui::GetFrameHeight());
      ImGui::TableNextColumn();
      if(ImGui::Selectable(PerceptionToolLabel(view),u.view==view,ImGuiSelectableFlags_SpanAllColumns)) {
        u.view=view;
        u.perception_scene=false;
        u.feature_notice.clear();
        if(view==1&&u.model==0&&!HasAnnotationMasks(s))u.model=1;
        changed=true;
      }
      if(const auto issue=PerceptionInputIssue(view,s))
        if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",issue->c_str());
      ImGui::TableNextColumn();
      const std::string_view status=PerceptionToolStatus(view,u,s);
      if(status=="Ready"||status=="Dataset masks")
        ImGui::TextColored({.48f,.81f,.64f,1},"%s",status.data());
      else Muted(status.data());
    }
    ImGui::EndTable();
  }
  if(u.view!=0)ImGui::Spacing();
  if(const auto issue=PerceptionInputIssue(u.view,s)) {
    ImGui::TextWrapped("%s",issue->c_str());
    if(u.view==6&&PrimaryButton("Choose stereo dataset"))
      ShowDatasetPicker(u,DatasetPurpose::Stereo,true);
    if(u.view==4&&PrimaryButton("Choose camera sequence"))
      ShowDatasetPicker(u,DatasetPurpose::Sequence,true);
  } else if(u.view==1||u.view==2) {
    if(u.view==1&&u.model==0&&!HasAnnotationMasks(s)) {
      u.model=1;
      changed=true;
    }
    if(PerceptionModelControls(u,backend,s)) {
      u.perception_scene=false;
      changed=true;
    }
  } else if(u.view==4) {
    const char* methods[]={"Farneback","DIS"};
    ImGui::SetNextItemWidth(-1);
    if(ImGui::Combo("##Flow",&u.flow_method,methods,2)) {
      u.perception_scene=false;
      changed=true;
    }
  } else if(u.view==6) {
    Muted("Metric depth from the rectified left and right images.");
    if(ImGui::SmallButton("Change stereo dataset"))
      ShowDatasetPicker(u,DatasetPurpose::Stereo,true);
  }
  if(u.view==2) {
    ImGui::SeparatorText("2D tracking");
    const auto input=DatasetInput::FromSource(s.source);
    if(input.temporal()) {
      const char* tracking[]={"Off","IoU association","Kalman + IoU"};
      ImGui::SetNextItemWidth(-1);
      changed|=ImGui::Combo("##Tracker2D",&u.tracker_2d,tracking,3);
      if(u.tracker_2d)Muted("Play in order to maintain IDs. Seeking resets the tracks.");
    } else {
      Muted(AssessFeature(DatasetFeature::Tracking,input).detail);
      if(ImGui::SmallButton("Find tracking sequences"))
        ShowDatasetPicker(u,DatasetPurpose::Tracking,true);
    }
  }
  if(ImGui::CollapsingHeader("Preview options",ImGuiTreeNodeFlags_SpanLabelWidth)) {
    const char* sizes[]={"640 px","960 px","1280 px","1920 px"};
    const int widths[]={640,960,1280,1920};
    int resolution=u.preview_width<=640?0:u.preview_width<=960?1:u.preview_width<=1280?2:3;
    ImGui::SetNextItemWidth(100.f);
    if(ImGui::Combo("Preview width",&resolution,sizes,4)){u.preview_width=widths[resolution];changed=true;}
    changed|=ImGui::Checkbox("GT boxes / feature tracks",&u.overlays);
    ImGui::Checkbox("Show 3D tracks",&u.tracking);
    if(s.source.value("synthetic",false))ImGui::Checkbox("Synthetic landmarks",&u.landmarks);
  }
  if(changed)QueuePerceptionFrame(u,backend,s);
  ImGui::EndDisabled();
  if(u.perception_scene&&AssessFeature(DatasetFeature::Adas,DatasetInput::FromSource(s.source)).accepts_dataset())
    EventFeed(s);
  SyntheticExample(u,backend,s);
}

void PerceptionResult(Ui& u,const Snapshot& s) {
  if(u.page!=0||u.view==0||PerceptionInputIssue(u.view,s))return;
  if(s.operation=="install") {
    Muted("Installing model weights...");
    return;
  }
  const auto result=s.frame.find(u.View());
  if(result==s.frame.end()||Field(s.frame,"model")!=u.Model()) {
    if(u.pending_ticket||u.needs_frame)Muted("Processing the selected frame...");
    return;
  }
  const auto& info=*result;
  if(!info.value("available",false)) {
    const auto* model=FindModel(s,u.Model());
    if(model&&!model->value("missing_dependencies",Json::array()).empty())
      Muted("Set up the model's runtime in Camera tools.");
    else if(model&&!model->value("installed",false))
      Muted("Install and run the selected model in Camera tools.");
    else if(u.view==6)
      Muted("No valid stereo depth for this frame.");
    else {
      const auto message=Field(info,"error","No result for this frame.");
      ImGui::TextWrapped("%s",message.c_str());
    }
    return;
  }
  if(u.view==1) {
    if(Field(info,"kind")=="ground_truth")Text("Dataset annotation mask");
    else ImGui::Text("%s mask",SegmentationNames[u.model]);
    if(info.contains("classes")&&ImGui::TreeNode("Class legend")) {
      for(const auto& item:info.at("classes")) {
        if(!item.contains("color_rgb")||item.at("color_rgb").size()!=3)continue;
        const auto& rgb=item.at("color_rgb");
        const ImVec4 color{rgb.at(0).get<float>()/255,rgb.at(1).get<float>()/255,rgb.at(2).get<float>()/255,1};
        ImGui::PushID(item.value("id",0));
        ImGui::ColorButton("##ClassColor",color,ImGuiColorEditFlags_NoTooltip,{13,13});
        ImGui::PopID();
        ImGui::SameLine();
        Text(Field(item,"name"));
      }
      ImGui::TreePop();
    }
  } else if(u.view==2) {
    const auto& detections=s.frame.value("detections_2d",Json::array());
    ImGui::Text("%zu detections  |  %s",detections.size(),DetectionNames[u.detector]);
    if(s.frame.contains("tracks_2d")) {
      ImGui::SameLine();
      ImGui::TextDisabled("|  %zu tracks",s.frame.at("tracks_2d").size());
    }
    if(!detections.empty()&&ImGui::TreeNode("Detected objects")) {
      for(const auto& item:detections)
        ImGui::Text("%s  %.0f%%",Field(item,"class_name").c_str(),100.*item.value("confidence",0.));
      ImGui::TreePop();
    }
  } else if(u.view==4) {
    ImGui::Text("Motion  %.2f median  /  %.2f p95 px per frame",
      info.value("median_magnitude_px",0.),info.value("p95_magnitude_px",0.));
  } else if(u.view==5) {
    ImGui::Text("Brightness %.1f  |  Contrast %.1f  |  Sharpness %.1f",
      info.value("mean_luma",0.),info.value("std_luma",0.),info.value("laplacian_variance",0.));
    const auto candidates=info.value("candidates",Json::array());
    if(candidates.empty())Muted("No issues flagged by the image checks.");
    else {
      std::string flags;
      for(const auto& candidate:candidates) {
        if(!flags.empty())flags+="  /  ";
        if(candidate=="low_texture_or_blur_candidate")flags+="Low detail or blur";
        else if(candidate=="underexposure_candidate")flags+="Possibly dark";
        else if(candidate=="overexposure_candidate")flags+="Possibly bright";
        else if(candidate=="unchanged_image_candidate")flags+="Nearly unchanged";
      }
      Muted(flags);
    }
  } else if(u.view==6) {
    ImGui::Text("Median %.2f %s  |  %.0f%% valid pixels",info.value("median",0.),
      info.value("metric_depth",false)?"m":"px",100.*info.value("valid_fraction",0.));
  }
}

void OdometryControls(Ui& u,Backend& backend,const Snapshot& s) {
  ImGui::SeparatorText("Camera trajectory");
  Muted("Estimate how the camera moved through the recording.");
  const int total=s.source.value("count",0);
  ImGui::BeginDisabled(s.busy);
  if(ImGui::SmallButton("Change dataset"))ShowDatasetPicker(u,DatasetPurpose::Odometry,true);
  if(ImGui::CollapsingHeader("Method and frame range",ImGuiTreeNodeFlags_SpanLabelWidth)) {
    const char* methods[]={"ORB + essential matrix","KLT + essential matrix"};
    ImGui::SetNextItemWidth(-1);
    ImGui::Combo("##VO",&u.method,methods,2);
    ImGui::SetNextItemWidth(75.f);
    ImGui::InputInt("Start frame",&u.vo_first,0);
    ImGui::SameLine();
    ImGui::BeginDisabled(s.index>total-2);
    if(ImGui::Button("Use current"))u.vo_first=s.index;
    ImGui::EndDisabled();
    u.vo_first=std::clamp(u.vo_first,0,std::max(0,total-2));
    const int remaining=std::max(2,total-u.vo_first);
    int length=std::clamp(u.limit,2,remaining);
    ImGui::SetNextItemWidth(75.f);
    if(ImGui::InputInt("Frame count",&length,0))u.limit=std::clamp(length,2,remaining);
    ImGui::SameLine();
    if(ImGui::Button("Use all")){u.limit=total;u.vo_first=0;}
  }
  u.vo_first=std::clamp(u.vo_first,0,total-2);
  const int count=std::clamp(u.limit,2,total-u.vo_first);
  ImGui::TextDisabled("Frames %d to %d",u.vo_first,u.vo_first+count-1);
  if(PrimaryButton("Estimate trajectory",{-1,0})) {
    u.playing=false;
    backend.Run(u.method?"klt_vo":"orb_vo",count,"rgb","annotation",u.overlays,u.preview_width,"off",u.vo_first);
  }
  ImGui::EndDisabled();
  if(s.busy&&s.operation=="vo") {
    if(s.total>0) {
      char progress[48]{};
      std::snprintf(progress,sizeof(progress),"%d / %d frames",s.completed,s.total);
      ImGui::ProgressBar(float(s.completed)/s.total,{-1,0},progress);
    }
    if(ImGui::Button("Cancel and save partial run"))backend.Cancel();
  }
  const auto latest=std::find_if(s.runs->rbegin(),s.runs->rend(),[](const RunView& run){return run.kind=="vo"&&!run.path.empty();});
  if(latest!=s.runs->rend()) {
    ImGui::SeparatorText("Latest run");
    ImGui::Text("%s  |  %s",latest->name.c_str(),latest->complete?"Complete":"Partial");
    ImGui::Text("%d valid  |  %d unavailable",latest->accepted,latest->lost);
    ImGui::TextDisabled("Mean VO time %.2f ms",latest->mean_ms);
    if(ImGui::Button("View results"))u.page=3;
  }
  Muted("Monocular scale is arbitrary.");
  if(ImGui::CollapsingHeader("Calibration / trajectory import",ImGuiTreeNodeFlags_SpanLabelWidth)) {
    ImGui::BeginDisabled(s.busy);
    Muted("Intrinsics: "+Field(s.source,"calibration_source"));
    Muted("Clock: "+Field(s.source,"timing_source"));
    ImGui::InputTextWithHint("##Calib","calibration.json",u.calibration,sizeof(u.calibration));
    if(ImGui::Button("Load camera calibration")&&u.calibration[0])backend.Calibration(u.calibration);
    ImGui::InputTextWithHint("##TUM","trajectory.tum",u.trajectory,sizeof(u.trajectory));
    const char* units[]={"Arbitrary scale","Meters (declared by source)"};
    ImGui::Combo("Import units",&u.import_units,units,2);
    if(ImGui::Button("Import TUM")&&u.trajectory[0])
      backend.ImportTum(u.trajectory,u.import_units?"meters":"arbitrary");
    ImGui::EndDisabled();
  }
  SyntheticExample(u,backend,s);
}
void CameraPanel(Ui&u,const Snapshot&s) {
  const bool perception=u.page==0;
  if(!perception)ImGui::Text("Camera  /  %s",Field(s.frame,"camera_view","front").c_str());
  const auto size=ImGui::GetContentRegionAvail();
  if(u.image.handle) {
    const float scale=std::min(size.x/u.image.width,std::max(72.f,size.y-(perception?120.f:135.f))/u.image.height);
    const ImVec2 image_size{u.image.width*scale,u.image.height*scale};
    if(perception)ImGui::SetCursorPosX(ImGui::GetCursorPosX()+std::max(0.f,(size.x-image_size.x)/2.f));
    ImGui::Image(ImTextureID(u.image.handle),image_size);
  } else Muted("Loading camera frame...");
  if(s.source.value("independent_images",false))ImGui::Text("Image %04d",s.index);
  else ImGui::Text("Frame %04d   |   %.3f s",s.index,s.frame.value("relative_time_s",s.frame.value("timestamp_ns",std::int64_t(0))/1e9));
  if(perception)PerceptionResult(u,s);
  if(u.page==1&&s.frame.contains("pose")) {
    const auto& pose=s.frame.at("pose");
    ImGui::Text("Pose %s  |  %d inliers",Field(pose,"status").c_str(),pose.value("inliers",0));
  }
  if(perception&&u.open_adas_details)ImGui::SetNextItemOpen(true,ImGuiCond_Always);
  if(perception&&!ImGui::TreeNode("Camera details"))return;
  if(s.source.contains("streams")&&ImGui::TreeNode("Input and calibration")) {
    const auto&streams=s.source.at("streams");
    for(auto it=streams.begin();it!=streams.end();++it)if(it.value().is_object()) {
      const auto&stream=it.value();
      ImGui::Text("%s: %s",it.key().c_str(),stream.value("available",false)?"available":"absent");
      if(stream.contains("count")){ImGui::SameLine();ImGui::Text("(%s records)",Field(stream,"count").c_str());}
    }
    if(s.frame.contains("camera_calibration")) {
      const auto&cal=s.frame.at("camera_calibration");
      Muted("Original camera: "+Field(cal,"original_camera_model","pinhole"));
      Muted("VO image: "+Field(cal,"processed_camera_model","pinhole"));
      if(cal.contains("error")&&!Field(cal,"error").empty())ImGui::TextWrapped("%s",Field(cal,"error").c_str());
    }
    ImGui::TreePop();
  }
  if(s.frame.contains("performance")&&ImGui::TreeNode("Processing details")) {
    const auto&p=s.frame.at("performance");
    ImGui::Text("Worker %.2f ms  |  RPC %.2f ms",p.value("worker_total_ms",0.),p.value("rpc_total_ms",0.));
    ImGui::Text("RGBA payload %.2f MiB",s.frame.value("image_bytes",0.)/(1024*1024));
    Muted(p.value("frame_cache_hit",false)?"Decoded frame reused":"Frame decoded / generated");
    if(p.contains("stages_ms"))for(auto it=p.at("stages_ms").begin();it!=p.at("stages_ms").end();++it)
      ImGui::Text("%s: %.2f ms",it.key().c_str(),it.value().get<double>());
    Muted("RPC includes worker + IPC. These times exclude GPU completion and display latency.");
    ImGui::Text("Source timestamp: %lld ns",static_cast<long long>(s.frame.value("timestamp_ns",std::int64_t(0))));
    ImGui::TreePop();
  }
  if(perception&&u.open_adas_details)ImGui::SetNextItemOpen(true,ImGuiCond_Always);
  u.open_adas_details=false;
  if(perception&&ImGui::TreeNode("Scene and ADAS")) {
    if(s.frame.contains("ego_speed_mps")&&s.frame.at("ego_speed_mps").is_number())ImGui::Text("Known ego speed: %.2f m/s",s.frame.at("ego_speed_mps").get<double>());
    if(s.source.value("synthetic",false))Muted("Test geometry and GT labels; not AI detection.");
    if(s.frame.contains("tracking")) {
      const auto&t=s.frame.at("tracking");
      if(Field(t,"state")=="suppressed")Muted("Tracking inactive: "+Field(t,"reset_reason"));
      else Muted("Tracker: "+Field(t,"method")+" / "+Field(t,"input_source"));
    }
    EventFeed(s);
    ImGui::SeparatorText("Objects / tracks");
    const auto key=u.tracking&&s.frame.contains("tracks")?"tracks":"boxes";
    if(s.frame.contains(key)&&ImGui::BeginTable("ObjectList",3,ImGuiTableFlags_RowBg|ImGuiTableFlags_BordersInnerH)) {
      ImGui::TableSetupColumn("ID");ImGui::TableSetupColumn("Class");ImGui::TableSetupColumn("Forward [m]");ImGui::TableHeadersRow();
      for(const auto&box:s.frame.at(key)) {
        ImGui::TableNextRow();ImGui::TableNextColumn();auto id=Field(box,"track_id");Text(id.empty()?"GT annotation":id);
        ImGui::TableNextColumn();Text(Field(box,"class_name"));
        ImGui::TableNextColumn();if(box.contains("center"))ImGui::Text("%.2f",box.at("center").at(0).get<double>());
      }
      ImGui::EndTable();
    }
    ImGui::TreePop();
  }
  if(perception)ImGui::TreePop();
}

void DrawSceneViewport(Renderer& renderer,const Scene& scene,Camera& camera,ImVec2 area,float minimum_distance) {
  if(area.x<=0||area.y<=0)return;
  const auto origin=ImGui::GetCursorScreenPos();
  ImGui::InvisibleButton("##SceneViewport",area,ImGuiButtonFlags_MouseButtonLeft|
    ImGuiButtonFlags_MouseButtonRight|ImGuiButtonFlags_MouseButtonMiddle);
  ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
  const auto& input=ImGui::GetIO();
  if(ImGui::IsItemActive()) {
    const bool left=ImGui::IsMouseDragging(ImGuiMouseButton_Left,0.f);
    const bool pan=ImGui::IsMouseDragging(ImGuiMouseButton_Right,0.f)||
      ImGui::IsMouseDragging(ImGuiMouseButton_Middle,0.f)||(left&&(camera.top||input.KeyShift));
    if(pan) {
      PanCamera(camera,input.MouseDelta.x,input.MouseDelta.y,area.y);
      ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
    } else if(left) {
      camera.yaw-=input.MouseDelta.x*.006f;
      camera.pitch=std::clamp(camera.pitch+input.MouseDelta.y*.006f,.08f,1.5f);
    }
  }
  if(ImGui::IsItemHovered()&&input.MouseWheel!=0)
    camera.distance=std::clamp(camera.distance*std::pow(.9f,input.MouseWheel),minimum_distance,2000.f);
  if(!ImGui::IsItemVisible())return;
  const auto texture=renderer.Draw(scene,camera,int(area.x*input.DisplayFramebufferScale.x),
                                    int(area.y*input.DisplayFramebufferScale.y));
  ImGui::GetWindowDrawList()->AddImage(ImTextureID(texture.handle),origin,
    {origin.x+area.x,origin.y+area.y},{0,1},{1,0});
}

void SceneViewportHelp(const Camera& camera) {
  Muted(camera.top?"Left or right drag to pan  |  Wheel to zoom":
    "Left drag to orbit  |  Right drag to pan  |  Wheel to zoom");
}

void ScenePanel(Ui&u,const Snapshot&s,Renderer&renderer) {
  const bool odometry=u.page==1;
  Text(odometry?"3D TRAJECTORIES  /  SLAM & ODOMETRY":"3D ENVIRONMENT  /  CAMERA FLU");
  auto&camera=odometry?u.odom_camera:u.perception_camera;
  auto fit=[&] {
    camera=Camera{};
    if(!odometry)return;
    Vec3 lo{},hi{};bool any=false;
    for(const auto&run:*s.runs)if((run.units=="meters")==u.metric)for(auto p:*run.positions) {
      if(!any){lo=hi=p;any=true;}
      lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
      hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
    }
    if(any){camera.target=Scale(Add(lo,hi),.5);camera.distance=float(std::max({hi.x-lo.x,hi.y-lo.y,hi.z-lo.z,10.})*1.8);}
  };
  if(odometry&&!s.busy&&u.fitted_runs!=s.runs->size()){fit();u.fitted_runs=s.runs->size();}
  if(ImGui::Button(camera.top?"Perspective":"Top view"))camera.top=!camera.top;
  ImGui::SameLine();
  if(ImGui::Button("Fit view"))fit();
  if(odometry){ImGui::SameLine();if(ImGui::Checkbox("Metric trajectories",&u.metric))fit();}
  SceneViewportHelp(camera);
  auto area=ImGui::GetContentRegionAvail();area.y=std::max(120.f,area.y-(odometry?106.f:36.f));
  if(u.built!=s.scene_revision||u.built_page!=u.page||u.built_tracking!=u.tracking||u.built_landmarks!=u.landmarks||u.built_metric!=u.metric) {
    u.scene=odometry?Odometry(s,u.metric,++u.mesh_revision):Perception(s,u.tracking,u.landmarks,++u.mesh_revision);
    u.built=s.scene_revision;u.built_page=u.page;u.built_tracking=u.tracking;u.built_landmarks=u.landmarks;u.built_metric=u.metric;
  }
  DrawSceneViewport(renderer,u.scene,camera,area,3.f);
  if(odometry) {
    Muted(u.metric?"Declared meters / explicit offline alignment":"Native monocular VO units / arbitrary scale");
  } else Muted(s.source.value("synthetic",false)?"Synthetic metric scene; box inputs are GT annotations.":
    !s.frame.contains("boxes")||s.frame.at("boxes").empty()?"No 3D annotations in this input; grid is a reference plane.":
    "Metric annotations in camera FLU; grid is a reference plane.");
}
void PerceptionPanel(Ui&u,Backend& backend,const Snapshot&s,Renderer& renderer,float body) {
  const auto streams=s.source.value("streams",Json::object());
  const bool has_scene=s.source.value("synthetic",false)||
    streams.value("box_ground_truth",Json::object()).value("available",false)||
    !s.frame.value("boxes",Json::array()).empty();
  if(!ImGui::BeginTable("PerceptionWorkspace",2,ImGuiTableFlags_Resizable))return;
  ImGui::TableSetupColumn("Tools",ImGuiTableColumnFlags_WidthFixed,
                          std::clamp(ImGui::GetContentRegionAvail().x*.24f,224.f,304.f));
  ImGui::TableSetupColumn("Output",ImGuiTableColumnFlags_WidthStretch);
  ImGui::TableNextColumn();
  ImGui::BeginChild("PerceptionTools",{0,body-4},true);
  Muted(DatasetInputSummary(DatasetInput::FromSource(s.source)));
  PerceptionControls(u,backend,s);
  ImGui::EndChild();
  ImGui::TableNextColumn();
  ImGui::BeginChild("PerceptionOutput",{0,body-4},true);
  bool show_scene=has_scene&&u.perception_scene;
  ImGui::AlignTextToFramePadding();
  Text(show_scene?"3D annotations":
    PerceptionPreviewSupported(u.view,s)?PerceptionToolLabel(u.view):"RGB preview");
  if(has_scene) {
    ImGui::SameLine();
    if(ImGui::SmallButton(show_scene?"Camera result":"3D annotations"))u.perception_scene=show_scene=!show_scene;
  }
  if(show_scene)ScenePanel(u,s,renderer);else CameraPanel(u,s);
  ImGui::EndChild();
  ImGui::EndTable();
}

void PlaybackTransport(Ui&u,Backend&backend,const Snapshot&s) {
  const int last=s.source.value("count",1)-1;
  const bool stills=s.source.value("independent_images",false);
  const auto request=[&](int index) {
    if(u.page==0&&!PerceptionPreviewSupported(u.view,s))
      u.pending_ticket=backend.Frame(index,u.overlays,"rgb","annotation",s.source_generation,u.preview_width);
    else u.Request(backend,s,index);
  };
  const auto seek=[&](int index) {
    u.playing=false;
    request(index);
  };
  ImGui::BeginDisabled(s.busy);
  if(!stills) {
    if(ImGui::Button(u.playing?"Pause":"Play")) {
      u.playing=!u.playing;
      u.last_advance=glfwGetTime();
      if(u.playing&&s.index>=last)request(0);
    }
    ImGui::SameLine();
  }
  ImGui::BeginDisabled(s.index<=0||u.pending_ticket);
  if(ImGui::Button("Prev"))seek(s.index-1);
  ImGui::EndDisabled();
  ImGui::SameLine();
  ImGui::BeginDisabled(s.index>=last||u.pending_ticket);
  if(ImGui::Button("Next"))seek(s.index+1);
  ImGui::EndDisabled();
  ImGui::SameLine();
  const auto time_width=ImGui::CalcTextSize("0000.000 s").x+ImGui::GetStyle().ItemSpacing.x;
  ImGui::SetNextItemWidth(std::max(70.f,ImGui::GetContentRegionAvail().x-(stills?0.f:time_width)));
  int index=s.index;
  if(ImGui::SliderInt("##Timeline",&index,0,last,stills?"Image %04d":u.page==6?"Group %04d":"Frame %04d"))
    seek(index);
  if(!stills) {
    ImGui::SameLine();
    ImGui::Text("%.3f s",s.frame.value("relative_time_s",s.frame.value("timestamp_ns",std::int64_t(0))/1e9));
  }
  ImGui::EndDisabled();
  if(u.playing&&!s.busy&&!u.pending_ticket&&glfwGetTime()-u.last_advance>=1/std::max(1.,s.source.value("fps",10.))) {
    if(s.index<last)request(s.index+1);
    else u.playing=false;
    u.last_advance=glfwGetTime();
  }
}

void OpenExample(Ui& u,Backend& backend,const Snapshot& s,const Json& entry,
                 const StudioSettings& settings,DatasetDownload& downloader,int destination,
                 std::optional<RecordingAction> action=std::nullopt,
                 std::optional<std::uint64_t> download_limit=std::nullopt,
                 std::optional<DatasetFeature> feature=std::nullopt) {
  const auto folder=CachedDatasetPath(settings.dataset_cache,entry);
  if(LocalSampleReadyAt(folder,entry)) {
    OpenDataset(u,backend,s,folder.u8string(),destination,action,feature);
  } else if(downloader.Start(Field(entry,"id"),settings.dataset_cache,
                             download_limit.value_or(settings.download_max_bytes))) {
    u.download_to_open=Field(entry,"id");
    u.download_destination=destination;
    u.download_action=action;
    u.download_feature=feature;
    u.settings_error.clear();
  } else {
    u.settings_error="Could not start this example. Check the download settings.";
  }
}

void ExampleButton(Ui& u,Backend& backend,const Snapshot& s,const std::vector<Json>& datasets,
                   const StudioSettings& settings,DatasetDownload& downloader,const DatasetDownloadSnapshot& download,
                   const char* id,const char* label,const char* description,int destination,RecordingAction action) {
  const auto example=std::find_if(datasets.begin(),datasets.end(),[id](const Json& entry){return Field(entry,"id")==id;});
  if(example==datasets.end())return;
  ImGui::BeginDisabled(s.busy||download.active);
  if(PrimaryButton(label))OpenExample(u,backend,s,*example,settings,downloader,destination,action);
  ImGui::EndDisabled();
  if(description&&ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))ImGui::SetTooltip("%s",description);
}

constexpr const char* AvmCameraIds[]={"front","back","left","right"};
constexpr const char* AvmCameraLabels[]={"Front","Back","Left","Right"};

void AvmCoverageDiagram(const Json& surround,const Json& cameras,int selected) {
  const auto& canvas=surround.at("canvas_size");
  const float width=canvas.at(0).get<float>(),height=canvas.at(1).get<float>();
  const float scale=std::min(std::min(ImGui::GetContentRegionAvail().x,260.f)/width,240.f/height);
  const auto origin=ImGui::GetCursorScreenPos();
  auto point=[&](float x,float y){return ImVec2{origin.x+x*scale,origin.y+y*scale};};
  auto* draw=ImGui::GetWindowDrawList();
  draw->AddRectFilled(origin,point(width,height),IM_COL32(23,31,43,255));
  ImVec2 centers[4];
  const auto draw_region=[&](int camera) {
    const auto& roi=cameras.at(AvmCameraIds[camera]).at("roi");
    const float x=roi.at(0).get<float>(),y=roi.at(1).get<float>();
    const float w=roi.at(2).get<float>(),h=roi.at(3).get<float>();
    const bool active=camera==selected;
    draw->AddRectFilled(point(x,y),point(x+w,y+h),active?IM_COL32(54,171,200,120):IM_COL32(81,113,143,75));
    draw->AddRect(point(x,y),point(x+w,y+h),active?IM_COL32(114,225,245,255):IM_COL32(110,149,175,210));
    centers[camera]=point(x+w/2,y+h/2);
  };
  for(int i=0;i<4;++i)if(i!=selected)draw_region(i);
  draw_region(selected);

  const auto& vehicle=surround.at("vehicle_rect");
  draw->AddRectFilled(point(vehicle.at(0),vehicle.at(1)),point(vehicle.at(2),vehicle.at(3)),IM_COL32(11,16,25,255));
  for(int i=0;i<4;++i) {
    const auto size=ImGui::CalcTextSize(AvmCameraLabels[i]);
    draw->AddText({centers[i].x-size.x/2,centers[i].y-size.y/2},IM_COL32_WHITE,AvmCameraLabels[i]);
  }
  ImGui::Dummy({width*scale,height*scale});
  ImGui::TextDisabled("%.0f x %.0f px",width,height);
}

void CalibrationMatrix(const char* name,const Json& values) {
  Text(name);
  ImGui::PushID(name);
  if(ImGui::BeginTable("Values",3,ImGuiTableFlags_SizingFixedFit|ImGuiTableFlags_RowBg)) {
    for(const auto& row:values) {
      ImGui::TableNextRow();
      for(const auto& value:row) {
        ImGui::TableNextColumn();
        ImGui::Text("%.6g",value.get<double>());
      }
    }
    ImGui::EndTable();
  }
  ImGui::PopID();
}

void SameLineIfFits(const char* label) {
  const float needed=ImGui::CalcTextSize(label).x+2.f*ImGui::GetStyle().FramePadding.x;
  const float end=ImGui::GetItemRectMax().x+ImGui::GetStyle().ItemSpacing.x+needed;
  if(end<=ImGui::GetCursorScreenPos().x+ImGui::GetContentRegionAvail().x)ImGui::SameLine();
}

void AvmCalibration(Ui& u,const Snapshot& s) {
  const auto& calibration=s.source.at("camera_calibration");
  const auto& surround=s.source.at("surround");
  const auto& cameras=calibration.at("cameras");
  ImGui::SeparatorText("Camera calibration");
  ImGui::SetNextItemWidth(142.f);
  ImGui::Combo("Camera",&u.avm_camera,AvmCameraLabels,4);
  const auto& camera=cameras.at(AvmCameraIds[u.avm_camera]);
  const auto& size=camera.at("resolution");
  const auto& k=camera.at("K");
  const auto values=[&]{
    ImGui::Text("%s  /  %d x %d px",Field(camera,"model").c_str(),size.at(0).get<int>(),size.at(1).get<int>());
    ImGui::Text("Focal length  %.2f, %.2f px",k.at(0).at(0).get<double>(),k.at(1).at(1).get<double>());
    ImGui::Text("Principal point  %.2f, %.2f px",k.at(0).at(2).get<double>(),k.at(1).at(2).get<double>());
    ImGui::Text("Canvas rotation  %d deg",camera.at("rotation_deg").get<int>());
    if(ImGui::TreeNode("Matrices and distortion")) {
      CalibrationMatrix("Camera matrix K",k);
      CalibrationMatrix("Ground projection H",camera.at("project_matrix"));
      std::ostringstream distortion;
      distortion.precision(5);
      distortion<<"Distortion D";
      for(const auto& coefficient:camera.at("D"))distortion<<"  "<<coefficient.get<double>();
      Muted(distortion.str());
      ImGui::TreePop();
    }
    if(ImGui::SmallButton("Copy camera calibration"))ImGui::SetClipboardText(camera.dump(2).c_str());
  };
  if(ImGui::GetContentRegionAvail().x>=420.f&&ImGui::BeginTable("CalibrationLayout",2,ImGuiTableFlags_BordersInnerV)) {
    ImGui::TableSetupColumn("Ground canvas",ImGuiTableColumnFlags_WidthFixed,198.f);
    ImGui::TableSetupColumn("Selected camera",ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableNextColumn();
    AvmCoverageDiagram(surround,cameras,u.avm_camera);
    ImGui::TableNextColumn();
    values();
    ImGui::EndTable();
  } else {
    values();
    AvmCoverageDiagram(surround,cameras,u.avm_camera);
  }
}

void AvmResultDetails(const Snapshot& s) {
  ImGui::SeparatorText("Surround details");
  Muted("Ground-plane projection in pixels");
  const auto info=s.frame.find("surround");
  if(info==s.frame.end()||!info->is_object())return;
  const auto canvas_pixels=info->value("canvas_pixels",0);
  if(canvas_pixels>0)ImGui::Text("Observed canvas  %.1f%%",100.*info->value("covered_pixels",0)/canvas_pixels);
  if(info->value("synchronization_verified",false)) {
    ImGui::Text("Recorded group skew  %.3f ms",info->value("skew_ns",std::int64_t(0))/1e6);
    if(info->contains("timestamps_ns")&&info->at("timestamps_ns").is_object()&&ImGui::TreeNode("Camera timestamps")) {
      Muted(Field(*info,"clock_domain"));
      const auto& stamps=info->at("timestamps_ns");
      for(auto it=stamps.begin();it!=stamps.end();++it)
        ImGui::Text("%s  %s ns",it.key().c_str(),it.value().dump().c_str());
      ImGui::TreePop();
    }
  } else Muted("Capture timing is unavailable for this group.");
  if(Field(s.frame,"model")=="avm_feather_gain"&&info->contains("exposure_gains")&&ImGui::TreeNode("Exposure gains")) {
    const auto& gains=info->at("exposure_gains");
    for(int i=0;i<4;++i)ImGui::Text("%s  %.3f",AvmCameraLabels[i],gains.value(AvmCameraIds[i],1.));
    ImGui::TreePop();
  }
  if(s.frame.contains("performance")&&ImGui::TreeNode("Processing details")) {
    const auto& performance=s.frame.at("performance");
    ImGui::Text("Worker  %.2f ms",performance.value("worker_total_ms",0.));
    if(info->value("render_cache_hit",false))Muted("Rendered image reused");
    if(performance.contains("stages_ms")) {
      const auto& stages=performance.at("stages_ms");
      for(auto it=stages.begin();it!=stages.end();++it)ImGui::Text("%s  %.2f ms",it.key().c_str(),it.value().get<double>());
    }
    ImGui::Text("Cache  %.1f MiB",performance.value("cache_bytes",0.)/(1024*1024));
    ImGui::TreePop();
  }
}

void SurroundPanel(Ui& u,Backend& backend,const Snapshot& s,const std::vector<Json>& datasets,
                   const StudioSettings& settings,DatasetDownload& downloader,const DatasetDownloadSnapshot& download) {
  const bool available=IsSurround(s);
  if(!available) {
    if(s.operation=="open")Muted("Opening dataset...");
    else if(s.source.empty())Muted("Select a calibrated four-camera dataset to build a surround view.");
    else Muted("Surround view needs calibrated front, rear, left and right cameras.");
    const char* example_label=download.active&&download.dataset_id==AvmExampleId?
        "Preparing surround example...":"Try surround example";
    ExampleButton(u,backend,s,datasets,settings,downloader,download,AvmExampleId,
      example_label,"Four real fisheye camera images with calibration. About 6 MB on first use.",
      6,RecordingAction::Surround);
    SameLineIfFits("Choose dataset");
    ImGui::BeginDisabled(s.busy);
    if(ImGui::Button("Choose dataset"))ShowDatasetPicker(u,DatasetPurpose::Surround,true);
    ImGui::EndDisabled();
    return;
  }

  const auto path=Field(s.source,"input_path");
  const int count=s.source.value("count",0);
  const auto input_status=s.operation=="open"?std::string("Opening dataset..."):
      std::string("Ready  /  4 calibrated cameras  /  ")+std::to_string(count)+(count==1?" group":" groups");
  Muted(input_status);

  const auto render_current=[&]{
    u.playing=false;
    u.view=3;
    u.needs_frame=false;
    u.Frame(backend,s);
  };
  const bool has_result=s.pixels&&u.image.handle&&Field(s.frame,"view")=="surround";
  const bool updating=u.pending_ticket&&s.error.empty()&&!s.busy&&!u.playing;
  const char* build_label=updating?"Building...":has_result?"Rebuild surround view":"Build surround view";
  const char* modes[]={"Feather blend","Feather + exposure","Hard seams","Coverage","Undistorted inputs"};
  ImGui::BeginDisabled(s.busy);
  ImGui::SetNextItemWidth(std::min(190.f,ImGui::GetContentRegionAvail().x));
  if(ImGui::Combo("##SurroundMode",&u.avm_mode,modes,5))render_current();
  if(ImGui::IsItemHovered())ImGui::SetTooltip("Stitching and inspection modes");
  SameLineIfFits(build_label);
  ImGui::BeginDisabled(updating);
  if(PrimaryButton(build_label))render_current();
  ImGui::EndDisabled();
  ImGui::EndDisabled();

  const bool has_calibration=s.source.contains("camera_calibration")&&s.source.contains("surround")&&
      s.source.at("camera_calibration").contains("cameras")&&s.source.at("camera_calibration").at("cameras").size()==4&&
      s.source.at("surround").contains("canvas_size")&&s.source.at("surround").contains("vehicle_rect");
  if(has_calibration) {
    SameLineIfFits("Calibration");
    const bool open_calibration=ImGui::Button("Calibration")||u.avm_calibration;
    const auto calibration_anchor=ImGui::GetItemRectMax();
    if(open_calibration) {
      ImGui::OpenPopup("SurroundCalibration");
      u.avm_calibration=false;
    }
    if(ImGui::IsPopupOpen("SurroundCalibration")) {
      const auto display=ImGui::GetIO().DisplaySize;
      const float width=std::clamp(display.x-24.f,140.f,555.f);
      ImGui::SetNextWindowSize({width,0},ImGuiCond_Always);
      ImGui::SetNextWindowPos({std::max(8.f,std::min(calibration_anchor.x,display.x-width-8.f)),
                                calibration_anchor.y+4.f},ImGuiCond_Appearing);
    }
    if(ImGui::BeginPopup("SurroundCalibration")) {
      AvmCalibration(u,s);
      ImGui::EndPopup();
    }
  }

  SameLineIfFits("Details");
  if(ImGui::Button("Details"))ImGui::OpenPopup("SurroundDetails");
  if(ImGui::BeginPopup("SurroundDetails")) {
    AvmResultDetails(s);
    ImGui::Spacing();
    ImGui::BeginDisabled(s.busy);
    const char* widths[]={"960 px","1280 px","1920 px"};
    int width=u.preview_width<=960?0:u.preview_width<=1280?1:2;
    ImGui::SetNextItemWidth(108.f);
    if(ImGui::Combo("Preview width",&width,widths,3)) {
      u.preview_width=width==0?960:width==1?1280:1920;
      render_current();
    }
    if(ImGui::SmallButton("Reload dataset")&&!path.empty()) {
      OpenDataset(u,backend,s,path,6,RecordingAction::Surround);
      ImGui::CloseCurrentPopup();
    }
    if(ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))ImGui::SetTooltip("Read camera images and calibration from disk again");
    ImGui::EndDisabled();
    ImGui::EndPopup();
  }

  if(Field(s.frame,"model")=="avm_coverage")Muted("Dark areas are unseen. Green shows one camera and blue shows camera overlap.");
  if(ImGui::BeginChild("SurroundImage",{0,0},ImGuiChildFlags_Borders,ImGuiWindowFlags_NoScrollbar)) {
    if(has_result&&u.image.width>0&&u.image.height>0) {
      const auto area=ImGui::GetContentRegionAvail();
      const float scale=std::min(area.x/u.image.width,area.y/u.image.height);
      if(scale>0.f) {
        const auto width=u.image.width*scale;
        ImGui::SetCursorPosX(ImGui::GetCursorPosX()+(area.x-width)/2);
        ImGui::Image(ImTextureID(u.image.handle),{width,u.image.height*scale});
      }
    } else if(s.error.empty())Muted(updating||s.busy?"Building surround view...":"Build the selected group to view the result.");
  }
  ImGui::EndChild();
}
void FitWorkbenchView(Ui& u) {
  Vec3 lo{},hi{};
  bool any=false;
  const auto include=[&](const std::vector<Vertex>& vertices) {
    for(const auto& p:vertices) {
      if(!any){lo=hi={p.x,p.y,p.z};any=true;}
      lo={std::min(lo.x,double(p.x)),std::min(lo.y,double(p.y)),std::min(lo.z,double(p.z))};
      hi={std::max(hi.x,double(p.x)),std::max(hi.y,double(p.y)),std::max(hi.z,double(p.z))};
    }
  };
  include(u.work_scene.lines);
  include(u.work_scene.points);
  if(!any)return;
  u.work_camera.target=Scale(Add(lo,hi),.5);
  u.work_camera.distance=float(std::max({hi.x-lo.x,hi.y-lo.y,hi.z-lo.z,1.})*1.4);
}

void WorkbenchPanel(Ui& u,Backend& backend,const Snapshot& s,Renderer& renderer,
                    const std::vector<Json>& datasets,const StudioSettings& settings,
                    DatasetDownload& downloader,const DatasetDownloadSnapshot& download) {
  const auto& workspace=*s.workspace;
  const auto active_path=Field(s.source,"input_path");
  const bool can_map=SupportsMapping(s);
  const int frames=s.source.value("count",0);
  const Json empty=Json::object();
  const auto& saved_report=workspace.contains("report")?workspace.at("report"):empty;
  const auto saved_kind=Field(workspace,"kind","empty");
  const auto map_path=Field(saved_report,"source_path");
  const bool stale_map=saved_kind=="rgbd_mapping"&&(active_path.empty()||map_path!=active_path);
  const auto kind=stale_map?"empty":saved_kind;
  const auto& report=stale_map?empty:saved_report;
  const bool has_session=kind=="rgbd_mapping";
  const bool has_cloud=has_session&&report.value("cloud_points",0)>0;
  const bool has_landmarks=has_session&&DatasetFrames(report,"landmark_count")>0;
  const bool can_step=has_session&&report.contains("next_frame")&&!report.at("next_frame").is_null();
  const auto grid=report.value("grid_status",Json::object());
  const bool has_grid=kind=="occupancy_grid"||(grid.is_object()&&grid.value("available",false));
  const auto exports=report.value("exports",Json::object());

  const float controls_width=std::clamp(ImGui::GetContentRegionAvail().x*.29f,210.f,278.f);
  if(!ImGui::BeginTable("WorkbenchColumns",2,ImGuiTableFlags_Resizable))return;
  ImGui::TableSetupColumn("Controls",ImGuiTableColumnFlags_WidthFixed,controls_width);
  ImGui::TableSetupColumn("Map and trajectory",ImGuiTableColumnFlags_WidthStretch);
  const auto request=[&](Json r) {
    if(u.export_folder[0])r["output_dir"]=u.export_folder;
    const auto action=Field(r,"action");
    if(action=="mapping_open"||action=="scene_open"||action=="scene_demo"||action=="grid_open"||action=="grid_demo") {
      u.work_fit_pending=true;
      u.work_show_preview=false;
    }
    if(action=="localize"||action=="plan")u.work_show_preview=true;
    u.playing=false;
    backend.Workbench(std::move(r));
  };

  ImGui::TableNextColumn();
  ImGui::BeginChild("WorkbenchTools",{0,0},true);
  ImGui::SeparatorText("Dataset");
  if(s.source.empty())Muted("No recording selected");
  else {
    const auto name=RecordingName(s,datasets);
    ImGui::TextWrapped("%s",name.c_str());
    ImGui::TextDisabled("%d frames",frames);
  }
  if(can_map) {
    Muted(s.source.value("stereo_mapping_supported",false)?"Calibrated stereo":"Registered RGB-D");
    ImGui::BeginDisabled(s.busy);
    if(ImGui::SmallButton("Change dataset"))ShowDatasetPicker(u,DatasetPurpose::Mapping,true);
    ImGui::Spacing();
    u.map_first=std::clamp(u.map_first,0,frames-2);
    const auto clamp_last=[&] {
      const int max_last=std::min(frames-1,u.map_first+MaxMappingFrames-1);
      u.map_last=u.map_last<0?max_last:std::clamp(u.map_last,u.map_first+1,max_last);
    };
    clamp_last();
    if(ImGui::CollapsingHeader("Frame range",ImGuiTreeNodeFlags_SpanLabelWidth)) {
      ImGui::SetNextItemWidth(64.f);
      ImGui::InputInt("First",&u.map_first,0);
      u.map_first=std::clamp(u.map_first,0,frames-2);
      ImGui::SameLine();
      ImGui::SetNextItemWidth(64.f);
      ImGui::InputInt("Last",&u.map_last,0);
      clamp_last();
      if(ImGui::Button(frames<=MaxMappingFrames?"Use all":"First 10,000")) {
        u.map_first=0;
        u.map_last=std::min(frames,MaxMappingFrames)-1;
      }
      SameLineIfFits("Start at current");
      if(ImGui::Button("Start at current")) {
        const int length=u.map_last-u.map_first+1;
        u.map_first=std::min(s.index,frames-2);
        u.map_last=std::min(frames-1,u.map_first+length-1);
      }
      if(ImGui::SmallButton("Start frame-by-frame"))
        request({{"action","mapping_open"},{"path",active_path},{"first_frame",u.map_first},
                 {"max_frames",u.map_last-u.map_first+1}});
      SameLineIfFits("Next frame");
      ImGui::BeginDisabled(!can_step);
      if(ImGui::SmallButton("Next frame"))request({{"action","mapping_step"}});
      ImGui::EndDisabled();
    }
    const int count=u.map_last-u.map_first+1;
    ImGui::TextDisabled("%d frames selected",count);
    if(PrimaryButton("Build 3D map",{-1,0})) {
      u.playing=false;
      u.work_fit_pending=true;
      u.work_show_preview=false;
      backend.RunMapping(active_path,u.map_first,count);
    }
    ImGui::EndDisabled();
    if(s.busy&&s.operation=="mapping") {
      char status[48]{};
      std::snprintf(status,sizeof(status),"%d / %d frames",s.completed,s.total);
      ImGui::ProgressBar(s.total?float(s.completed)/s.total:0.f,{-1,0},status);
      if(ImGui::Button("Stop mapping"))backend.Cancel();
    }
  }

  if(has_session&&report.value("processed_frames",0)>0) {
    ImGui::SeparatorText("Map result");
    const int first=report.value("first_frame",0);
    const int last=report.value("last_frame",first);
    ImGui::Text("Frames %d to %d",first,last);
    ImGui::Text("%d / %d processed",report.value("processed_frames",0),last-first+1);
    ImGui::Text("%d poses   %d points",report.value("accepted_poses",0),report.value("cloud_points",0));
    ImGui::BeginDisabled(s.busy||!has_cloud);
    if(ImGui::Button("Save map and trajectory",{-1,0}))request({{"action","mapping_export"}});
    ImGui::EndDisabled();
    const auto directory=Field(exports,"directory");
    if(!directory.empty()) {
      Muted(directory);
      if(ImGui::Button("Copy saved folder"))ImGui::SetClipboardText(directory.c_str());
#ifdef _WIN32
      SameLineIfFits("Open saved folder");
      if(ImGui::Button("Open saved folder")) {
        const auto path=std::filesystem::u8path(directory);
        ShellExecuteW(GetActiveWindow(),L"explore",path.c_str(),nullptr,nullptr,SW_SHOWNORMAL);
      }
#endif
    }
    if(ImGui::CollapsingHeader("Export location",ImGuiTreeNodeFlags_SpanLabelWidth)) {
      ImGui::SetNextItemWidth(-1);
      ImGui::InputTextWithHint("##MapExportPath","Default: .cache/exports",u.export_folder,sizeof(u.export_folder));
    }
  }
  if(can_map) {
    if(u.open_localization) {
      ImGui::SetNextItemOpen(true);
      u.open_localization=false;
    }
    if(ImGui::CollapsingHeader("Relocalization",ImGuiTreeNodeFlags_SpanLabelWidth)) {
      if(!has_landmarks)Muted("Build a 3D map to estimate a query frame's pose against its landmarks.");
      ImGui::SetNextItemWidth(80);
      ImGui::InputInt("Query frame",&u.localization_frame);
      u.localization_frame=std::clamp(u.localization_frame,0,frames-1);
      if(ImGui::TreeNode("Saved landmarks (optional)")) {
        ImGui::SetNextItemWidth(-1);
        ImGui::InputTextWithHint("##LandmarkMap","Saved map folder",u.landmark_map,sizeof(u.landmark_map));
        ImGui::TreePop();
      }
      ImGui::BeginDisabled(s.busy||!has_session||(!has_landmarks&&!u.landmark_map[0]));
      if(ImGui::Button("Locate frame"))request({{"action","localize"},{"index",u.localization_frame},{"map_path",u.landmark_map}});
      ImGui::EndDisabled();
      if(report.contains("localization")) {
        const auto& localization=report.at("localization");
        ImGui::Text("Frame %d  |  %s",localization.value("query_frame",0),
                    localization.value("pose_valid",false)?"Located":"No reliable pose");
        ImGui::TextDisabled("%d inliers",localization.value("inliers",0));
      }
    }
  }
  ImGui::BeginDisabled(s.busy);
  if(u.open_grid_tools) {
    ImGui::SetNextItemOpen(true);
    u.open_grid_tools=false;
  }
  const auto grid_flags=ImGuiTreeNodeFlags_SpanLabelWidth|(has_grid?ImGuiTreeNodeFlags_DefaultOpen:0);
  if(ImGui::CollapsingHeader("Occupancy grid / A*",grid_flags)) {
    if(!has_grid)Muted(AssessFeature(DatasetFeature::Grid,DatasetInput::FromSource(s.source)).detail);
    if(ImGui::Button("Generated grid example"))request({{"action","grid_demo"}});
    ImGui::SetNextItemWidth(-1);
    const bool submit=ImGui::InputTextWithHint("##GridPath","ROS map YAML path",u.grid_path,sizeof(u.grid_path),
                                             ImGuiInputTextFlags_EnterReturnsTrue);
    ImGui::BeginDisabled(!u.grid_path[0]);
    if((ImGui::Button("Open ROS map YAML")||submit)&&u.grid_path[0])
      request({{"action","grid_open"},{"path",u.grid_path}});
    ImGui::EndDisabled();
    if(report.contains("path_preview")) {
      const auto& route=report.at("path_preview");
      Muted(route.value("success",false)?"Route found. Inspect the grid preview.":
        Field(route,"reason","No route found."));
    }
    ImGui::BeginDisabled(!has_grid);
    ImGui::SetNextItemWidth(-1);ImGui::InputFloat2("Start [m]",u.start_xy);
    ImGui::SetNextItemWidth(-1);ImGui::InputFloat2("Goal [m]",u.goal_xy);
    ImGui::SetNextItemWidth(80);
    ImGui::InputFloat("Robot radius [m]",&u.inflation_m,.05f);
    u.inflation_m=std::clamp(u.inflation_m,0.f,5.f);
    if(ImGui::Button("Preview A* route"))request({{"action","plan"},{"start",{u.start_xy[0],u.start_xy[1]}},
                                                  {"goal",{u.goal_xy[0],u.goal_xy[1]}},{"inflation_m",u.inflation_m}});
    if(ImGui::Button("Export Nav2 map"))request({{"action","grid_export"}});
    ImGui::EndDisabled();
  }
  if(u.open_scene_tools) {
    ImGui::SetNextItemOpen(true);
    u.open_scene_tools=false;
  }
  if(ImGui::CollapsingHeader("Scene import and teacher boxes",ImGuiTreeNodeFlags_SpanLabelWidth)) {
    ImGui::SetNextItemWidth(-1);
    ImGui::InputTextWithHint("##WorkbenchPath","Scene JSON path",u.work_path,sizeof(u.work_path));
    if(ImGui::Button("Generated scene example"))request({{"action","scene_demo"}});
    if(ImGui::Button("Open SceneSnapshot")&&u.work_path[0])request({{"action","scene_open"},{"path",u.work_path}});
    ImGui::BeginDisabled(kind!="scene");
    if(ImGui::Button("Export scene JSON"))request({{"action","scene_export"}});
    ImGui::SetNextItemWidth(-1);
    ImGui::InputTextWithHint("##TeacherCamera","Calibrated camera JSON",u.teacher_camera,sizeof(u.teacher_camera));
    if(ImGui::Button("Project teacher boxes")&&u.teacher_camera[0])request({{"action","teacher_project"},{"path",u.teacher_camera}});
    if(ImGui::Button("Export unreviewed candidates"))request({{"action","teacher_export"}});
    ImGui::EndDisabled();
  }
  ImGui::EndDisabled();
  if(!report.empty()&&ImGui::CollapsingHeader("Technical details",ImGuiTreeNodeFlags_SpanLabelWidth))
    ImGui::TextWrapped("%s",report.dump(2).c_str());
  ImGui::EndChild();

  ImGui::TableNextColumn();
  ImGui::BeginChild("WorkbenchScene",{0,0},true);
  ImGui::SeparatorText(kind=="scene"?"3D scene":kind=="occupancy_grid"?"Occupancy grid":"3D map");
  if(!can_map&&kind=="empty") {
    if(s.operation=="open")Muted("Loading the selected dataset...");
    else {
      Muted(AssessFeature(DatasetFeature::Map3D,DatasetInput::FromSource(s.source)).detail);
      ImGui::Spacing();
      ExampleButton(u,backend,s,datasets,settings,downloader,download,RgbdExampleId,
        "Try indoor mapping","Five RGB-D frames. Downloads about 4 MB if needed.",7,RecordingAction::Mapping);
      SameLineIfFits("Try driving mapping");
      ExampleButton(u,backend,s,datasets,settings,downloader,download,DrivingMapExampleId,
        "Try driving mapping","Sixteen calibrated stereo pairs. Downloads about 32 MB if needed.",7,RecordingAction::Mapping);
      SameLineIfFits("Choose mapping dataset");
      ImGui::BeginDisabled(s.busy);
      if(ImGui::Button("Choose mapping dataset"))ShowDatasetPicker(u,DatasetPurpose::Mapping,true);
      ImGui::EndDisabled();
      if(SupportsOdometry(s)) {
        ImGui::Spacing();
        Muted("The current recording can estimate a camera trajectory.");
        ImGui::BeginDisabled(s.busy);
        if(ImGui::Button("Run trajectory with current dataset"))RunRecordingAction(u,backend,s,RecordingAction::Odometry);
        ImGui::EndDisabled();
      }
    }
    ImGui::EndChild();
    ImGui::EndTable();
    return;
  }
  if(!stale_map&&u.work_built!=s.workspace_revision) {
    const bool was_empty=u.work_scene.lines.empty()&&u.work_scene.points.empty();
    u.work_scene={};u.work_scene.revision=++u.mesh_revision;
    const auto& primitives=workspace.contains("primitives")?workspace.at("primitives"):empty;
    auto color=[](const Json&item){const auto c=item.value("color_rgb",Json::array({70,190,240}));
      return Color{c.at(0).get<float>()/255,c.at(1).get<float>()/255,c.at(2).get<float>()/255,1};};
    for(const auto&line:primitives.value("lines",Json::array()))Line(u.work_scene,Position(line.at("start")),Position(line.at("end")),color(line));
    for(const auto&point:primitives.value("points",Json::array()))u.work_scene.points.push_back(V(Position(point.at("position")),color(point)));
    const int edges[][2]={{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}};
    for(const auto&box:primitives.value("boxes",Json::array()))if(box.contains("corners"))
      for(const auto&edge:edges)Line(u.work_scene,Position(box.at("corners").at(edge[0])),Position(box.at("corners").at(edge[1])),color(box));
    if((was_empty||u.work_fit_pending)&&(!u.work_scene.lines.empty()||!u.work_scene.points.empty())) {
      FitWorkbenchView(u);
      u.work_fit_pending=false;
    }
    u.work_built=s.workspace_revision;
  }
  if(u.work_image.handle&&kind!="empty"&&(!has_session||report.value("processed_frames",0)>0)) {
    const bool grid_preview=has_grid&&Field(workspace,"preview_kind")!="frame";
    if(kind!="occupancy_grid"&&ImGui::SmallButton(u.work_show_preview?"Show 3D map":grid_preview?"Show grid preview":"Show frame preview"))
      u.work_show_preview=!u.work_show_preview;
    if(u.work_show_preview||kind=="occupancy_grid") {
      if(!grid_preview&&report.contains("localization"))
        ImGui::TextDisabled("Query frame %d",report.at("localization").value("query_frame",0));
      else if(!grid_preview&&report.contains("preview_frame"))ImGui::TextDisabled("Frame %d",report.at("preview_frame").get<int>());
      const auto size=ImGui::GetContentRegionAvail();
      const float scale=std::min(size.x/u.work_image.width,std::max(1.f,size.y)/u.work_image.height);
      ImGui::Image(ImTextureID(u.work_image.handle),{u.work_image.width*scale,u.work_image.height*scale});
      ImGui::EndChild();
      ImGui::EndTable();
      return;
    }
    ImGui::SameLine();
  }
  if(!stale_map&&(!u.work_scene.lines.empty()||!u.work_scene.points.empty())) {
    if(ImGui::Button(u.work_camera.top?"Perspective":"Top view"))u.work_camera.top=!u.work_camera.top;
    ImGui::SameLine();
    if(ImGui::Button("Fit map"))FitWorkbenchView(u);
    auto area=ImGui::GetContentRegionAvail();
    area.y=std::max(100.f,area.y-28.f);
    DrawSceneViewport(renderer,u.work_scene,u.work_camera,area,.3f);
    SceneViewportHelp(u.work_camera);
  } else if(s.busy&&s.operation=="mapping")Muted("Building the point cloud and camera path...");
  else if(can_map)Muted("Select Build 3D map to see the point cloud and trajectory here.");
  ImGui::EndChild();
  ImGui::EndTable();
}

void Research(Ui&u,const std::vector<Json>&catalog) {
  ImGui::InputTextWithHint("##ResearchFilter","Filter: segmentation, SLAM, depth, tracking...",u.filter,sizeof(u.filter));
  ImGui::Text("%zu algorithm / research entries",catalog.size());
  if(ImGui::BeginTable("ResearchColumns",2,ImGuiTableFlags_Resizable)) {
    ImGui::TableSetupColumn("Catalog",ImGuiTableColumnFlags_WidthFixed,420);ImGui::TableSetupColumn("Details");
    ImGui::TableNextColumn();ImGui::BeginChild("ResearchList",{0,0},true);
    for(std::size_t i=0;i<catalog.size();++i) {
      auto text=Field(catalog[i],"name")+" "+Field(catalog[i],"task")+" "+Field(catalog[i],"kind");
      auto query=std::string(u.filter);std::transform(text.begin(),text.end(),text.begin(),[](unsigned char c){return char(std::tolower(c));});
      std::transform(query.begin(),query.end(),query.begin(),[](unsigned char c){return char(std::tolower(c));});
      if(!query.empty()&&text.find(query)==std::string::npos)continue;
      if(ImGui::Selectable((Field(catalog[i],"name")+"##"+std::to_string(i)).c_str(),u.catalog_selection==int(i)))u.catalog_selection=int(i);
    }
    ImGui::EndChild();ImGui::TableNextColumn();ImGui::BeginChild("ResearchDetails",{0,0},true);
    if(!catalog.empty()) {
      const auto&e=catalog[std::clamp(u.catalog_selection,0,int(catalog.size()-1))];
      Text(Field(e,"name"));ImGui::Separator();Text("Task: "+Field(e,"task",Field(e,"kind")));
      Text("Status: "+Field(e,"status",Field(e,"runtime")));
      ImGui::TextWrapped("%s",Field(e,"notes","See upstream requirements before configuring this engine.").c_str());
      if(e.contains("sensors"))Text("Sensors: "+e.at("sensors").dump());
      if(e.contains("license"))ImGui::TextWrapped("%s",("License: "+Field(e,"license")).c_str());
      for(const auto&key:{"paper_url","code_url","upstream"})if(e.contains(key)&&!Field(e,key).empty()) {
        ImGui::Separator();ImGui::TextWrapped("%s",Field(e,key).c_str());
        if(ImGui::Button((std::string("Copy ")+key).c_str()))ImGui::SetClipboardText(Field(e,key).c_str());
      }
      if(e.contains("weights")){ImGui::SeparatorText("Weights");ImGui::TextWrapped("%s",e.at("weights").dump(2).c_str());}
      ImGui::Separator();Muted("A research entry does not mean its engine is installed.");
    }
    ImGui::EndChild();ImGui::EndTable();
  }
}
void SaveDatasetStorage(Ui&u,StudioSettings&settings) {
  const auto path=std::filesystem::u8path(u.dataset_folder);
  if(!path.is_absolute())throw std::runtime_error("Choose an absolute dataset storage path");
  std::filesystem::create_directories(path);
  settings.dataset_cache=std::filesystem::weakly_canonical(path);
  settings.download_max_bytes=std::uint64_t(u.download_budget_mb)*1'000'000;
  settings.Save();u.local_samples.clear();u.settings_error.clear();
  std::snprintf(u.dataset_folder,sizeof(u.dataset_folder),"%s",settings.dataset_cache.u8string().c_str());
}
std::string DownloadSize(std::uint64_t bytes) {
  char text[32]{};
  if(bytes>=1'000'000'000)std::snprintf(text,sizeof(text),"%.2f GB",bytes/1e9);
  else std::snprintf(text,sizeof(text),"%.0f MB",std::ceil(bytes/1e6));
  return text;
}

bool DatasetMatchesSearch(std::string text,const char* search) {
  if(!search[0])return true;
  std::string query(search);
  const auto lower=[](unsigned char byte){return byte<128?char(std::tolower(byte)):char(byte);};
  std::transform(text.begin(),text.end(),text.begin(),lower);
  std::transform(query.begin(),query.end(),query.begin(),lower);
  return text.find(query)!=std::string::npos;
}

const char* DatasetFormatLabel(const std::string& format) {
  if(format=="rgbd_manifest"||format=="rgbd_mapping")return "Registered RGB-D";
  if(format=="calibrated_stereo")return "Calibrated stereo";
  if(format=="surround_avm")return "Four surround cameras";
  if(format=="kitti_raw")return "Road camera sequence";
  if(format=="tum_rgbd")return "TUM camera sample";
  if(format=="camvid"||format=="kitti_object")return "Annotated images";
  if(format=="video")return "Video";
  if(format=="image_sequence")return "Image sequence";
  return "Recording";
}

bool ExampleFitsDatasetPurpose(const Json& entry,DatasetPurpose purpose) {
  const auto feature=PurposeFeature(purpose);
  return !feature||AssessFeature(*feature,DatasetInput::FromExample(entry)).accepts_dataset();
}

const char* SuggestedDataset(DatasetPurpose purpose) {
  switch(purpose) {
    case DatasetPurpose::Masks:return "camvid_samples";
    case DatasetPurpose::Boxes:return "kitti_object_single";
    case DatasetPurpose::Stereo:return DrivingMapExampleId;
    case DatasetPurpose::Mapping:
    case DatasetPurpose::Relocalization:return RgbdExampleId;
    case DatasetPurpose::Surround:return AvmExampleId;
    default:return DrivingExampleId;
  }
}

std::string SavedDatasetLabel(const Json& entry) {
  const auto path=Field(entry,"path");
  const auto name=std::filesystem::u8path(path).filename().u8string();
  return Field(entry,"name",name.empty()?path:name);
}

bool IsExampleDatasetPath(const std::filesystem::path& source,const std::filesystem::path& cache,const Json& entry) {
  if(source.empty())return false;
  const auto folder=CachedDatasetPath(cache,entry).lexically_normal();
  if(folder.empty())return false;
  if(source==folder)return true;
  if(source.parent_path()!=folder)return false;
  const auto manifest=source.filename().u8string();
  return manifest=="rgbd.json"||manifest=="stereo.json"||manifest=="surround.json";
}

bool NetworkDatasetPath(const std::filesystem::path& source) {
#ifdef _WIN32
  const auto& native=source.native();
  return native.rfind(L"\\\\",0)==0||native.rfind(L"//",0)==0;
#else
  (void)source;
  return false;
#endif
}

bool SavedDatasetMissing(const std::string& path) {
  const auto source=std::filesystem::u8path(path);
  // Disconnected network shares must not block redraws of the recording list.
  if(NetworkDatasetPath(source))return false;
  std::error_code error;
  return std::filesystem::status(source,error).type()==std::filesystem::file_type::not_found;
}

const char* SavedDatasetCompatibility(const Json& entry,DatasetPurpose purpose) {
  const auto feature=PurposeFeature(purpose);
  if(!feature)return "Saved";
  const auto support=AssessFeature(*feature,SavedDatasetInput(entry));
  if(support.status==CapabilityStatus::Unknown)return "Check on open";
  return support.accepts_dataset()?"Compatible":"Other workspace";
}

bool DatasetListRow(const std::string& name,const std::string& state,bool selected) {
  ImGui::TableNextRow();
  ImGui::TableSetColumnIndex(0);
  const bool clicked=ImGui::Selectable(name.c_str(),selected);
  if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",name.c_str());
  ImGui::TableSetColumnIndex(1);
  if(state=="Current")ImGui::TextColored({.37f,.78f,.91f,1},"%s",state.c_str());
  else if(state=="On disk"||state=="Compatible")ImGui::TextColored({.48f,.81f,.64f,1},"%s",state.c_str());
  else ImGui::TextDisabled("%s",state.c_str());
  return clicked;
}

std::string DatasetInputSummary(const DatasetInput& input) {
  if(!input.known)return "Streams and calibration will be checked on open.";
  if(!input.present)return "No dataset open";
  std::string summary=std::to_string(input.frames)+(input.frames==1?" frame":" frames");
  if(input.surround)summary+=" / Four calibrated cameras";
  else if(input.stereo)summary+=" / Calibrated stereo";
  else if(input.depth)summary+=" / RGB-D";
  else summary+=" / RGB";
  if(!input.surround&&!input.stereo) {
    if(input.independent&&input.frames>1)summary+=" / Independent images";
    else if(input.sparse)summary+=" / Sparse sequence";
    else if(input.temporal())summary+=" / Consecutive frames";
  }
  if(input.masks)summary+=" / Pixel labels";
  if(input.boxes)summary+=" / 3D box labels";
  return summary;
}

void DatasetCapabilityDetails(const DatasetInput& input,ToolContext context,std::optional<DatasetFeature> selected) {
  Muted(DatasetInputSummary(input));
  if(selected) {
    const auto capability=AssessFeature(*selected,input,context);
    CapabilityBadge(capability.status);
    ImGui::SameLine();
    ImGui::TextUnformatted(FeatureName(*selected));
    Muted(capability.detail);
  } else if(input.present) {
    std::string ready;
    int count=0;
    for(const auto feature:{DatasetFeature::Surround,DatasetFeature::Stereo,DatasetFeature::Map3D,
        DatasetFeature::BoxAnnotations,DatasetFeature::MaskAnnotations,DatasetFeature::Trajectory,
        DatasetFeature::Tracking,DatasetFeature::Flow}) {
      if(AssessFeature(feature,input,context).status!=CapabilityStatus::Ready)continue;
      if(!ready.empty())ready+=" / ";
      ready+=FeatureName(feature);
      if(++count==3)break;
    }
    if(!ready.empty())Muted("Ready for "+ready);
  }
  if(!input.known||!input.present)return;
  if(ImGui::TreeNode("Tools and requirements")) {
    for(std::size_t i=0;i<DatasetFeatureNames.size();++i) {
      const auto feature=static_cast<DatasetFeature>(i);
      if(feature==selected)continue;
      const auto capability=AssessFeature(feature,input,context);
      ImGui::TextUnformatted(FeatureName(feature));
      SameLineIfFits(CapabilityLabel(capability.status));
      CapabilityBadge(capability.status);
      Muted(capability.detail);
    }
    ImGui::TreePop();
  }
}

void OpenSyntheticFeature(Ui& u,Backend& backend,const Snapshot& s,DatasetFeature feature) {
  u.scenario=feature==DatasetFeature::Adas?1:0;
  u.perception_camera={};
  u.playing=false;
  u.route_dataset=true;
  u.dataset_open_generation=s.source_generation;
  u.dataset_origin_page=0;
  u.open_action.reset();
  u.opened_feature=feature;
  u.open_feature_guide=false;
  backend.Open("",u.scenario==1?"lead_departure":"drive");
}

void DatasetFeatureGuide(Ui& u,Backend& backend,const Snapshot& s,const std::vector<Json>& datasets) {
  const auto input=DatasetInput::FromSource(s.source);
  const auto context=DatasetTools(s);
  ImGui::TextWrapped("%s",input.present?RecordingName(s,datasets).c_str():"No dataset open");
  if(input.present) {
    auto summary=DatasetInputSummary(input);
    if(!input.independent&&input.frames>1)
      summary+=input.recorded_clock?" / Recorded timestamps":" / No recorded capture clock";
    Muted(summary);
  }
  if(PrimaryButton("Browse datasets by tool"))ShowDatasetPicker(u,DatasetPurpose::All,true);
  ImGui::Spacing();
  ImGui::PushStyleVar(ImGuiStyleVar_CellPadding,{6,5});
  if(ImGui::BeginTable("DatasetCapabilities",4,ImGuiTableFlags_BordersInnerH|ImGuiTableFlags_RowBg)) {
    ImGui::TableSetupColumn("Tool",ImGuiTableColumnFlags_WidthFixed,160.f);
    ImGui::TableSetupColumn("Status",ImGuiTableColumnFlags_WidthFixed,105.f);
    ImGui::TableSetupColumn("What it needs",ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("##Action",ImGuiTableColumnFlags_WidthFixed,137.f);
    ImGui::TableHeadersRow();
    for(std::size_t i=0;i<DatasetFeatureNames.size();++i) {
      const auto feature=static_cast<DatasetFeature>(i);
      const auto capability=AssessFeature(feature,input,context);
      const bool adas_demo=feature==DatasetFeature::Adas&&!capability.accepts_dataset();
      const bool find_dataset=!capability.accepts_dataset()&&!adas_demo;
      ImGui::PushID(int(i));
      ImGui::TableNextRow();
      ImGui::TableSetColumnIndex(0);ImGui::TextWrapped("%s",FeatureName(feature));
      ImGui::TableSetColumnIndex(1);CapabilityBadge(capability.status);
      ImGui::TableSetColumnIndex(2);ImGui::TextWrapped("%s",capability.detail.c_str());
      ImGui::TableSetColumnIndex(3);
      ImGui::BeginDisabled(s.busy&&!find_dataset);
      const char* label=adas_demo?"Open ADAS demo":find_dataset?"Find dataset":
        feature==DatasetFeature::Grid?"Open grid tools":"Open tool";
      if(ImGui::SmallButton(label)) {
        if(adas_demo)OpenSyntheticFeature(u,backend,s,DatasetFeature::Adas);
        else if(find_dataset)ShowDatasetPicker(u,PurposeFor(feature),true);
        else {
          OpenFeatureWorkspace(u,backend,s,feature);
          u.open_feature_guide=false;
        }
      }
      ImGui::EndDisabled();
      ImGui::PopID();
    }
    ImGui::EndTable();
  }
  ImGui::PopStyleVar();
}

void DatasetDownloadStatus(const DatasetDownloadSnapshot& download,DatasetDownload& downloader,
                           const std::vector<Json>& datasets) {
  if(!download.active&&download.error.empty()&&!download.cancelled)return;
  const auto entry=std::find_if(datasets.begin(),datasets.end(),[&](const Json& row){
    return Field(row,"id")==download.dataset_id;
  });
  const auto name=entry==datasets.end()?download.dataset_id:Field(*entry,"name");
  ImGui::TextWrapped("%s",name.c_str());
  if(!download.error.empty()) {
    ImGui::TextWrapped("%s",download.error.c_str());
  } else if(!download.message.empty())Muted(download.message);
  if(!download.active)return;
  const auto progress=download.files_total?double(download.files_done)/download.files_total:
      download.total_known&&download.total_bytes?double(download.downloaded_bytes)/download.total_bytes:0.;
  char received[40]{};
  std::snprintf(received,sizeof(received),"%.1f MB received",download.downloaded_bytes/1e6);
  ImGui::ProgressBar(float(std::clamp(progress,0.,1.)),{std::max(50.f,ImGui::GetContentRegionAvail().x-145.f),0},received);
  SameLineIfFits("Cancel download");
  ImGui::BeginDisabled(download.phase=="cancelling");
  if(ImGui::Button("Cancel download"))downloader.Cancel();
  ImGui::EndDisabled();
}

void DatasetStorageSettings(Ui& u,StudioSettings& settings,bool downloading) {
  if(!ImGui::CollapsingHeader("Download settings",ImGuiTreeNodeFlags_SpanLabelWidth))return;
  ImGui::BeginDisabled(downloading);
  ImGui::SetNextItemWidth(std::max(85.f,ImGui::GetContentRegionAvail().x-155.f));
  ImGui::InputTextWithHint("##DatasetFolder","Dataset storage folder",u.dataset_folder,sizeof(u.dataset_folder));
  SameLineIfFits("Save storage");
  if(ImGui::Button("Save storage")) {
    try{SaveDatasetStorage(u,settings);}catch(const std::exception& e){u.settings_error=e.what();}
  }
  ImGui::SetNextItemWidth(110.f);
  ImGui::InputInt("Download limit (MB)",&u.download_budget_mb);
  u.download_budget_mb=std::clamp(u.download_budget_mb,1,MaxDatasetDownloadMb);
  if(ImGui::IsItemDeactivatedAfterEdit()) {
    settings.download_max_bytes=std::uint64_t(u.download_budget_mb)*1'000'000;
    try{settings.Save();u.settings_error.clear();}catch(const std::exception& e){u.settings_error=e.what();}
  }
  ImGui::EndDisabled();
  if(ImGui::Checkbox("Open dataset when ready",&settings.open_after_download)) {
    try{settings.Save();u.settings_error.clear();}catch(const std::exception& e){u.settings_error=e.what();}
  }
#ifdef _WIN32
  SameLineIfFits("Open storage folder");
  if(ImGui::Button("Open storage folder")) {
    try {
      std::filesystem::create_directories(settings.dataset_cache);
      const auto result=ShellExecuteW(GetActiveWindow(),L"explore",settings.dataset_cache.c_str(),nullptr,nullptr,SW_SHOWNORMAL);
      if(reinterpret_cast<INT_PTR>(result)<=32)throw std::runtime_error("Could not open the dataset storage folder.");
      u.settings_error.clear();
    }catch(const std::exception& e){u.settings_error=e.what();}
  }
#endif
}

void DatasetLibrary(Ui& u,Backend& backend,const Snapshot& s,StudioSettings& settings,DatasetDownload& downloader,
                    const DatasetDownloadSnapshot& download,const std::vector<Json>& datasets) {
  const auto current_path=Field(s.source,"input_path");
  ImGui::AlignTextToFramePadding();
  ImGui::TextUnformatted("Find datasets for");
  ImGui::SameLine();
  ImGui::SetNextItemWidth(std::min(245.f,ImGui::GetContentRegionAvail().x));
  if(ImGui::BeginCombo("##DatasetPurpose",PurposeLabel(u.dataset_purpose))) {
    for(int i=0;i<int(DatasetPurpose::Count);++i) {
      const auto purpose=static_cast<DatasetPurpose>(i);
      if(ImGui::Selectable(PurposeLabel(purpose),u.dataset_purpose==purpose)&&purpose!=u.dataset_purpose) {
        u.dataset_purpose=purpose;
        u.dataset_selection=-1;
        u.dataset_recording_path.clear();
        u.show_catalog=false;
      }
    }
    ImGui::EndCombo();
  }
  const auto feature=PurposeFeature(u.dataset_purpose);
  const auto current_tools=DatasetTools(s);
  const ToolContext example_tools{current_tools.detector,current_tools.segmenter};
  const auto open_recording=[&](const std::string& path){OpenDataset(u,backend,s,path,-1,{},feature);};
  const auto use_current=[&] {
    if(feature)OpenFeatureWorkspace(u,backend,s,*feature);
    u.open_data_panel=false;
  };
  const auto current_label=feature?"Use for selected tool":"Use current dataset";
  const float header_end=ImGui::GetCursorScreenPos().x+ImGui::GetContentRegionAvail().x;
  const auto tab=[](const char* label,bool selected) {
    if(selected)ImGui::PushStyleColor(ImGuiCol_Button,{.12f,.32f,.4f,1});
    const bool clicked=ImGui::Button(label);
    if(selected)ImGui::PopStyleColor();
    return clicked;
  };
  if(tab("My recordings",!u.show_examples))u.show_examples=false;
  SameLineIfFits("Examples");
  if(tab("Examples",u.show_examples))u.show_examples=true;
  SameLineIfFits("Import");
  ImGui::BeginDisabled(s.busy);
  if(ImGui::Button("Import"))ImGui::OpenPopup("Dataset import");
  const float import_right=ImGui::GetItemRectMax().x;
  if(ImGui::BeginPopup("Dataset import")) {
#if defined(_WIN32)||defined(__APPLE__)
    if(ImGui::MenuItem("Open file"))open_recording(BrowseForDataset(false,u.settings_error).u8string());
    if(ImGui::MenuItem("Open folder"))open_recording(BrowseForDataset(true,u.settings_error).u8string());
#endif
    if(ImGui::MenuItem(u.show_import_path?"Hide path":"Enter path"))u.show_import_path=!u.show_import_path;
    ImGui::EndPopup();
  }
  ImGui::EndDisabled();

  const bool show_reference_option=u.show_examples&&u.dataset_purpose==DatasetPurpose::All;
  const bool has_search=u.dataset_search[0]!='\0';
  const float clear_width=has_search?ImGui::CalcTextSize("Clear").x+24.f:0.f;
  const float reference_width=show_reference_option?ImGui::CalcTextSize("Reference datasets").x+52.f:0.f;
  if(header_end-import_right>=175.f+clear_width+reference_width)ImGui::SameLine();
  const float search_width=ImGui::GetContentRegionAvail().x;
  const bool reference_inline=show_reference_option&&search_width>reference_width+clear_width+120.f;
  ImGui::SetNextItemWidth(std::max(65.f,search_width-clear_width-(reference_inline?reference_width:0.f)));
  ImGui::InputTextWithHint("##DatasetSearch","Search datasets",u.dataset_search,sizeof(u.dataset_search));
  if(has_search) {
    SameLineIfFits("Clear");
    if(ImGui::Button("Clear"))u.dataset_search[0]='\0';
  }
  if(show_reference_option) {
    if(reference_inline)ImGui::SameLine();
    ImGui::Checkbox("Reference datasets",&u.show_catalog);
  }

  if(u.show_import_path) {
    ImGui::BeginDisabled(s.busy);
    ImGui::SetNextItemWidth(std::max(80.f,ImGui::GetContentRegionAvail().x-100.f));
    const bool submit=ImGui::InputTextWithHint("##DatasetImportPath","File or folder path",u.import_path,
                                              sizeof(u.import_path),ImGuiInputTextFlags_EnterReturnsTrue);
    SameLineIfFits("Open path");
    if(ImGui::Button("Open path")||submit) {
      std::string path=u.import_path;
      if(path.size()>=2&&path.front()=='"'&&path.back()=='"')path=path.substr(1,path.size()-2);
      open_recording(path);
    }
    ImGui::EndDisabled();
  }
  DatasetDownloadStatus(download,downloader,datasets);

  if(u.local_samples.size()!=datasets.size()) {
    u.local_samples.clear();
    for(const auto& entry:datasets)u.local_samples.push_back(
        LocalSampleReadyAt(CachedDatasetPath(settings.dataset_cache,entry),entry));
  }
  const auto& recordings=settings.recent;
  const auto example_ready=[&](std::size_t i){return u.local_samples[i];};
  const auto example_current=[&](const Json& entry){
    return IsExampleDatasetPath(std::filesystem::u8path(current_path).lexically_normal(),settings.dataset_cache,entry);
  };
  const auto cached_recording=[&](const std::string& path) {
    const auto source=std::filesystem::u8path(path).lexically_normal();
    for(std::size_t i=0;i<datasets.size();++i)
      if(example_ready(i)&&IsExampleDatasetPath(source,settings.dataset_cache,datasets[i]))return true;
    return false;
  };
  const auto example_status=[&](const Json& entry,std::size_t i) -> std::string {
    if(example_ready(i))return example_current(entry)?"Current":"On disk";
    if(!entry.contains("sampler"))return "Reference";
    const auto bytes=entry.value("download_estimate_bytes",std::uint64_t(0));
    return bytes?DownloadSize(bytes):"Download";
  };
  const auto entry_at=[&](std::size_t i)->const Json&{return u.show_examples?datasets[i]:recordings.at(i);};

  std::vector<std::size_t> visible;
  std::optional<std::size_t> selected,current,suggested,on_disk;
  for(std::size_t i=0,count=u.show_examples?datasets.size():recordings.size();i<count;++i) {
    const auto& entry=entry_at(i);
    const auto path=Field(entry,"path");
    if(!u.show_examples&&(path.empty()||cached_recording(path)))continue;
    const auto name=u.show_examples?Field(entry,"name"):SavedDatasetLabel(entry);
    const auto format=Field(entry,"format");
    if(!DatasetMatchesSearch(name+" "+format+" "+DatasetFormatLabel(format)+" "+
        Field(entry,u.show_examples?"id":"path"),u.dataset_search))continue;
    if(u.show_examples) {
      if(!ExampleFitsDatasetPurpose(entry,u.dataset_purpose))continue;
      if(!example_ready(i)&&!entry.contains("sampler")&&!feature&&!(show_reference_option&&u.show_catalog))continue;
      if(int(i)==u.dataset_selection)selected=i;
      if(example_current(entry))current=i;
      if(DatasetText(entry,"id")==SuggestedDataset(u.dataset_purpose))suggested=i;
      if(!on_disk&&example_ready(i))on_disk=i;
    } else {
      if(std::string_view(SavedDatasetCompatibility(entry,u.dataset_purpose))=="Other workspace")continue;
      if(path==u.dataset_recording_path)selected=i;
      if(path==current_path)current=i;
    }
    visible.push_back(i);
  }
  if(!selected&&!visible.empty()) {
    if(current)selected=current;
    else if(suggested&&example_ready(*suggested))selected=suggested;
    else selected=on_disk.value_or(suggested.value_or(visible.front()));
  }

  const bool side_by_side=ImGui::GetContentRegionAvail().x>=605.f;
  const float row_height=ImGui::GetTextLineHeightWithSpacing();
  const float wanted_height=row_height*float(visible.size())+28.f;
  const float available_height=ImGui::GetContentRegionAvail().y-(side_by_side?55.f:145.f);
  const float list_height=std::min(std::clamp(wanted_height,110.f,328.f),std::max(84.f,available_height));
  const auto draw_rows=[&]{
    const bool child_visible=ImGui::BeginChild("DatasetRows",{0,list_height},ImGuiChildFlags_Borders);
    if(child_visible&&ImGui::BeginTable("Datasets",2,ImGuiTableFlags_SizingStretchProp)) {
      ImGui::TableSetupColumn("Dataset",ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableSetupColumn("Status",ImGuiTableColumnFlags_WidthFixed,ImGui::CalcTextSize("Other workspace").x);
      for(const auto i:visible) {
        const auto& entry=entry_at(i);
        const auto path=Field(entry,"path");
        const auto label=u.show_examples?Field(entry,"name"):SavedDatasetLabel(entry);
        const auto status=u.show_examples?example_status(entry,i):path==current_path?"Current":
            SavedDatasetMissing(path)?"Missing":SavedDatasetCompatibility(entry,u.dataset_purpose);
        ImGui::PushID(int(i));
        if(DatasetListRow(label,status,selected==i)) {
          selected=i;
          if(u.show_examples)u.dataset_selection=int(i);
          else u.dataset_recording_path=path;
        }
        ImGui::PopID();
      }
      ImGui::EndTable();
    }
    ImGui::EndChild();
  };
  const auto draw_details=[&]{
    if(!selected)return;
    const auto i=*selected;
    const auto& entry=entry_at(i);
    if(!u.show_examples) {
      const auto path=Field(entry,"path");
      const auto name=SavedDatasetLabel(entry);
      ImGui::TextWrapped("%s",name.c_str());
      const bool current=path==current_path;
      const bool missing=!current&&SavedDatasetMissing(path);
      ImGui::BeginDisabled(s.busy||missing);
      if(PrimaryButton(current?current_label:missing?"Missing recording":"Open recording")) {
        if(current)use_current();
        else open_recording(path);
      }
      ImGui::EndDisabled();
      SameLineIfFits("Remove from list");
      if(ImGui::SmallButton("Remove from list")) {
        try {
          if(settings.Forget(path))u.dataset_recording_path.clear();
          u.settings_error.clear();
        }
        catch(const std::exception& e){u.settings_error=e.what();}
      }
      if(ImGui::IsItemHovered())ImGui::SetTooltip("Keeps the files on disk");
      DatasetCapabilityDetails(current?DatasetInput::FromSource(s.source):SavedDatasetInput(entry),
        current?current_tools:example_tools,feature);
      if(ImGui::TreeNode("File location")) {
        Muted(path);
        ImGui::TreePop();
      }
      return;
    }

    const auto name=Field(entry,"name");
    const auto homepage=Field(entry,"homepage");
    const auto status=example_status(entry,i);
    ImGui::TextWrapped("%s",name.c_str());
    Muted(std::string(DatasetFormatLabel(Field(entry,"format")))+"  /  "+status);
    const bool available=example_ready(i);
    if(available||entry.contains("sampler")) {
      const auto suggested=std::min(entry.value("download_budget_bytes",std::uint64_t(0)),MaxDatasetDownloadBytes);
      const bool one_time_budget=!available&&suggested>settings.download_max_bytes;
      const bool current=available&&example_current(entry);
      const char* label=current?current_label:available?"Open example":"Download and open";
      ImGui::BeginDisabled(s.busy||(!current&&download.active));
      ImGui::PushStyleColor(ImGuiCol_Button,{.12f,.32f,.4f,1});
      if(ImGui::Button(label)) {
        if(current)use_current();
        else OpenExample(u,backend,s,entry,settings,downloader,-1,{},
                         one_time_budget?std::optional(suggested):std::nullopt,feature);
      }
      ImGui::PopStyleColor();
      ImGui::EndDisabled();
      if(one_time_budget)Muted("Allows up to "+DownloadSize(suggested)+" for this download.");
    } else {
      if(!homepage.empty()&&ImGui::Button("Copy source link"))ImGui::SetClipboardText(homepage.c_str());
      Muted("Get the files from the official source, then use Import.");
    }
    const bool current=available&&example_current(entry);
    DatasetCapabilityDetails(current?DatasetInput::FromSource(s.source):DatasetInput::FromExample(entry),
      current?current_tools:example_tools,feature);
    if(ImGui::TreeNode("Source details")) {
      const auto notes=Field(entry,"notes");
      const auto license=Field(entry,"license");
      if(!notes.empty())Muted(notes);
      if(!license.empty())Muted(license);
      if((available||entry.contains("sampler"))&&!homepage.empty()&&ImGui::Button("Copy source link"))
        ImGui::SetClipboardText(homepage.c_str());
      ImGui::TreePop();
    }
  };

  if(visible.empty()) {
    if(u.dataset_search[0])Muted("No datasets match your search.");
    else if(u.show_examples)Muted("No examples for the selected tool.");
    else {
      Muted(feature?"No compatible recordings saved for this tool.":"Use Import to open a recording.");
      if(ImGui::Button("See compatible examples"))u.show_examples=true;
    }
  } else if(side_by_side&&ImGui::BeginTable("DatasetSelection",2,ImGuiTableFlags_BordersInnerV)) {
    ImGui::TableSetupColumn("List",ImGuiTableColumnFlags_WidthStretch,1.5f);
    ImGui::TableSetupColumn("Details",ImGuiTableColumnFlags_WidthStretch,1.f);
    ImGui::TableNextColumn();
    draw_rows();
    ImGui::TableNextColumn();
    draw_details();
    ImGui::EndTable();
  } else {
    draw_rows();
    draw_details();
  }
  if(feature==DatasetFeature::BoxAnnotations&&u.show_examples) {
    ImGui::BeginDisabled(s.busy);
    if(ImGui::SmallButton("Try synthetic 3D boxes"))OpenSyntheticFeature(u,backend,s,*feature);
    ImGui::EndDisabled();
  }
  if(!u.settings_error.empty())ImGui::TextWrapped("%s",u.settings_error.c_str());
  if(u.show_examples&&!visible.empty())Muted("On disk means the example has downloaded. Select it to check its tools.");
  DatasetStorageSettings(u,settings,download.active);
}
void Models(Ui&u,Backend&backend,const Snapshot&s) {
  if(s.models.empty()) {
    Muted("Checking model weights and runtimes...");
    ImGui::BeginDisabled(s.busy);
    if(ImGui::Button("Refresh status"))backend.Models();
    ImGui::EndDisabled();
    return;
  }
  if(!u.wanted_model.empty()) {
    for(std::size_t i=0;i<s.models.size();++i)
      if(Field(s.models.at(i),"model")==u.wanted_model)u.model_selection=int(i);
    u.wanted_model.clear();
  }

  const auto has_missing_runtime=[](const Json& value) {
    return value.contains("missing_dependencies")&&!value.at("missing_dependencies").empty();
  };
  const auto model_status=[&](const Json& value) {
    if(value.value("available",false))return "Ready";
    if(!value.value("installed",false))return "Weights required";
    if(has_missing_runtime(value))return "Runtime required";
    return "Unavailable";
  };

  const float width=std::min(ImGui::GetContentRegionAvail().x,920.f);
  if(!ImGui::BeginTable("ModelColumns",2,ImGuiTableFlags_Resizable|ImGuiTableFlags_BordersInnerV,{width,0}))return;
  ImGui::TableSetupColumn("Models",ImGuiTableColumnFlags_WidthFixed,std::min(305.f,width*.42f));
  ImGui::TableSetupColumn("Details");
  ImGui::TableNextColumn();
  ImGui::SeparatorText("Choose a model");
  const auto selected=std::clamp(u.model_selection,0,int(s.models.size()-1));
  for(std::size_t i=0;i<s.models.size();++i) {
    const auto& model=s.models.at(i);
    const auto name=Field(model,"name");
    if(ImGui::Selectable((name+"##"+Field(model,"model")).c_str(),selected==int(i)))u.model_selection=int(i);
    if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",name.c_str());
    Muted(model_status(model));
  }
  ImGui::Spacing();
  ImGui::BeginDisabled(s.busy);
  if(ImGui::Button("Refresh status"))backend.Models();
  ImGui::EndDisabled();

  ImGui::TableNextColumn();
  const auto& entry=s.models.at(std::clamp(u.model_selection,0,int(s.models.size()-1)));
  const auto model_id=Field(entry,"model");
  const bool installed=entry.value("installed",false);
  const bool available=entry.value("available",false);
  const bool missing_runtime=has_missing_runtime(entry);
  const bool can_use_input=!s.source.empty()&&!IsSurround(s);
  ImGui::TextWrapped("%s",Field(entry,"name").c_str());
  const auto scope=Field(entry,"class_scope");
  if(!scope.empty())Muted(scope);
  ImGui::Separator();
  if(available)ImGui::TextColored({.38f,.87f,.62f,1},"Ready to run");
  else ImGui::TextColored({.96f,.72f,.35f,1},"%s",model_status(entry));
  if(s.operation=="install")Muted(s.status);

  if(!installed) {
    ImGui::BeginDisabled(s.busy);
    ImGui::PushStyleColor(ImGuiCol_Button,{.12f,.32f,.4f,1});
    if(ImGui::Button("Install weights"))backend.InstallModel(model_id);
    ImGui::PopStyleColor();
    ImGui::EndDisabled();
    SameLineIfFits("Download");
    ImGui::TextDisabled("%.2f MB",entry.value("download_bytes",0.)/1e6);
  } else {
    if(available) {
      ImGui::BeginDisabled(s.busy);
      ImGui::PushStyleColor(ImGuiCol_Button,{.12f,.32f,.4f,1});
      if(can_use_input) {
        if(ImGui::Button("Use in Perception")) {
          u.SelectModel(model_id);
          u.playing=false;
          u.page=0;
        }
      } else if(ImGui::Button("Open camera input")) {
        u.model_after_open=model_id;
        ShowDatasetPicker(u,DatasetPurpose::All,u.show_examples);
      }
      ImGui::PopStyleColor();
      ImGui::EndDisabled();
      if(!can_use_input)Muted("Choose a camera recording or a single image.");
    }
    ImGui::BeginDisabled(s.busy);
    if(ImGui::Button("Verify weights"))backend.InstallModel(model_id);
    ImGui::EndDisabled();
  }

  if(missing_runtime) {
    std::string required="Install runtime packages";
    for(const auto& dependency:entry.at("missing_dependencies"))required+="  "+dependency.get<std::string>();
    Muted(required);
    if(ImGui::Button("Copy runtime setup"))ImGui::SetClipboardText("python3 -m pip install -r requirements-models.txt");
  }
  if(!available&&installed&&!missing_runtime&&!Field(entry,"error").empty())Muted(Field(entry,"error"));

  if(ImGui::CollapsingHeader("Technical details",ImGuiTreeNodeFlags_SpanLabelWidth)) {
    Text(Field(entry,"task")=="detection_2d"?"2D detection":"Segmentation");
    if(entry.contains("provider"))Muted("Runtime: "+Field(entry,"provider"));
    if(entry.contains("preprocessing"))Muted(Field(entry,"preprocessing"));
    ImGui::Text("Weight size: %.2f MB",entry.value("download_bytes",0.)/1e6);
    ImGui::TextWrapped("%s",Field(entry,"license").c_str());
    const auto upstream=Field(entry,"upstream");
    if(!upstream.empty()) {
      Muted(upstream);
      if(ImGui::Button("Copy model source"))ImGui::SetClipboardText(upstream.c_str());
    }
  }
  ImGui::EndTable();
}
void ResultsPanel(Ui& u,const Snapshot& s,Backend& backend,const std::vector<Json>& datasets) {
  ImGui::SeparatorText("Results");
  const auto& workspace=*s.workspace;
  const auto report=workspace.value("report",Json::object());
  const bool has_map=Field(workspace,"kind")=="rgbd_mapping"&&
    Field(report,"source_path")==Field(s.source,"input_path")&&report.value("processed_frames",0)>0;
  if(has_map) {
    Text(RecordingName(s,datasets));
    ImGui::Text("%d mapped frames   %d valid poses   %d points",report.value("processed_frames",0),
                report.value("accepted_poses",0),report.value("cloud_points",0));
    if(PrimaryButton("View 3D map"))ShowInputIn(u,7,0);
  }
  if(s.runs->empty()) {
    if(!has_map) {
      Muted("Build a 3D map or estimate a camera trajectory to see a result.");
      if(PrimaryButton("Open 3D Map"))ShowInputIn(u,7,0);
      SameLineIfFits("Open Camera Trajectory");
      if(ImGui::Button("Open Camera Trajectory"))ShowInputIn(u,1,0);
    }
    return;
  }
  ImGui::SeparatorText("Camera trajectories");
  for(std::size_t i=0;i<s.runs->size();++i) {
    const auto&r=s.runs->at(i);ImGui::PushID(int(i));ImGui::SeparatorText(r.name.c_str());
    ImGui::Text("%zu poses  |  %s  |  %s",r.positions->size(),r.units.c_str(),r.complete?"complete":"partial / running");
    if(r.kind=="vo") {
      if(!r.positions->empty())ImGui::Text("Frames %d to %d",r.first_frame,r.first_frame+int(r.positions->size())-1);
      ImGui::Text("Accepted %d  |  unavailable %d  |  VO compute avg %.2f ms",r.accepted,r.lost,r.mean_ms);
    }
    else Muted(r.kind=="alignment"?"Offline aligned positions / see comparison report":"Imported pose rows / no native VO compute measurement");
    if(!r.path.empty()){ImGui::TextWrapped("%s",r.path.c_str());if(ImGui::Button("Copy run path"))ImGui::SetClipboardText(r.path.c_str());}
    ImGui::PopID();
  }
  if(!s.alignment.empty()){ImGui::SeparatorText("Explicit offline alignment");ImGui::TextWrapped("%s",s.alignment.dump(2).c_str());}
  if(s.source.value("synthetic",false)&&ImGui::CollapsingHeader("Synthetic comparison",ImGuiTreeNodeFlags_SpanLabelWidth)) {
    ImGui::BeginDisabled(s.busy);
    if(ImGui::Button("Align trajectory to ground truth"))backend.AlignDemo();
    ImGui::EndDisabled();
  }
}
} // namespace

int main(int argc,char**argv) {
  try {
#ifndef _WIN32
    std::signal(SIGPIPE,SIG_IGN);
#endif
    std::string input,scenario="drive",auto_vo,screenshot,initial_view="rgb",initial_model="annotation",dataset_cache_arg,download_dataset,scene_input,rgbd_input,tracker_method="off";
    int quit_after=0,start_frame=0,run_frames=100,preview_width=960,download_limit_mb=0,map_frames=4,map_start=0,localize_index=-1;
    bool odometry=false,library=false,dataset_library=false,model_library=false,surround=false,explicit_demo=false,workbench=false,nav_demo=false,runtime_check=false,explicit_view=false,avm_calibration_view=false,guide_view=false;
    for(int i=1;i<argc;++i) {
      std::string a=argv[i];auto value=[&]{if(i+1>=argc)throw std::runtime_error("Missing argument after "+a);return std::string(argv[++i]);};
      if(a=="--help"){std::cout<<"vision_studio [--version] [--runtime-check] [--demo] [--input PATH] [--scenario drive|lead_departure|rear_approach] [--frame N] [--auto-vo orb_vo|klt_vo] [--frames N] [--view workbench|surround|odometry|motion|quality|stereo|segmentation|detection|rgb|library|datasets|models|compatibility|surround-calibration] [--preview-width 320..1920] [--model MODEL_ID] [--tracker2d off|iou|kalman_iou] [--scene PATH] [--map-recording PATH --map-start N --map-frames N --localize-frame N] [--nav-demo] [--download-dataset ID] [--dataset-cache PATH] [--download-max-mb 1.."<<MaxDatasetDownloadMb<<"] [--screenshot PATH.ppm] [--quit-after N]\n";return 0;}
      if(a=="--version"){std::cout<<"Vision Studio " STUDIO_VERSION "\n";return 0;}
      if(a=="--runtime-check"){runtime_check=true;continue;}
      if(a=="--input")input=value();else if(a=="--scenario")scenario=value();else if(a=="--frame")start_frame=std::stoi(value());
      else if(a=="--auto-vo")auto_vo=value();else if(a=="--frames")run_frames=std::max(2,std::stoi(value()));
      else if(a=="--view"){explicit_view=true;auto v=value();odometry=v=="odometry";library=v=="library";dataset_library=v=="datasets";model_library=v=="models";surround=v=="surround"||v=="surround-calibration";avm_calibration_view=v=="surround-calibration";workbench=v=="workbench";guide_view=v=="compatibility";initial_view=surround?"surround":v=="segmentation"||v=="detection"||v=="motion"||v=="quality"||v=="stereo"?v:"rgb";}
      else if(a=="--preview-width")preview_width=std::clamp(std::stoi(value()),320,1920);
      else if(a=="--segmentation-model"||a=="--model")initial_model=value();
      else if(a=="--download-dataset")download_dataset=value();
      else if(a=="--dataset-cache")dataset_cache_arg=value();
      else if(a=="--download-max-mb")download_limit_mb=std::clamp(std::stoi(value()),1,MaxDatasetDownloadMb);
      else if(a=="--scene")scene_input=value();else if(a=="--map-recording"||a=="--map-rgbd")rgbd_input=value();
      else if(a=="--map-start")map_start=std::max(0,std::stoi(value()));
      else if(a=="--map-frames")map_frames=std::clamp(std::stoi(value()),2,MaxMappingFrames);
      else if(a=="--localize-frame")localize_index=std::max(0,std::stoi(value()));
      else if(a=="--nav-demo")nav_demo=true;else if(a=="--tracker2d")tracker_method=value();
      else if(a=="--screenshot")screenshot=value();else if(a=="--quit-after")quit_after=std::stoi(value());
      else if(a=="--demo")explicit_demo=true;
      else throw std::runtime_error("Unknown argument: "+a);
    }
    const auto paths = StudioPaths::Resolve();
    paths.ShareStateWithWorkers();
    if (runtime_check) {
      CheckRuntime(paths);
      return 0;
    }
    workbench=workbench||nav_demo||!scene_input.empty()||!rgbd_input.empty();
    if(input.empty()&&!rgbd_input.empty())input=rgbd_input;
    if(workbench&&input.empty())explicit_demo=true;
    if(tracker_method!="off"&&tracker_method!="iou"&&tracker_method!="kalman_iou")throw std::runtime_error("Unknown 2D tracker");
    const std::vector<std::string> model_ids={"annotation","pphumanseg","deeplabv3_mobilenet","segformer_b0_cityscapes","twinlitenet","nanodet","yolox_s","avm_feather","avm_feather_gain","avm_hard","avm_coverage","avm_undistorted","flow_dis","flow_farneback","quality_metrics","stereo_sgbm"};
    if(std::find(model_ids.begin(),model_ids.end(),initial_model)==model_ids.end())throw std::runtime_error("Unknown model: "+initial_model);
    const bool avm_model=initial_model.rfind("avm_",0)==0;
    if(avm_model&&!surround)throw std::runtime_error("AVM algorithms need --view surround");
    if(surround&&initial_model!="annotation"&&!avm_model)throw std::runtime_error("Surround view needs an AVM algorithm, not a 2D model");
    const bool detector_model=initial_model=="nanodet"||initial_model=="yolox_s";
    if(initial_view=="segmentation"&&detector_model)throw std::runtime_error("A 2D detector needs --view detection");
    if(initial_view=="detection"&&initial_model!="annotation"&&!detector_model)throw std::runtime_error("Detection view needs nanodet or yolox_s");
    if(!glfwInit())throw std::runtime_error("Cannot initialize GLFW");
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR,3);glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR,2);
    glfwWindowHint(GLFW_OPENGL_PROFILE,GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT,GL_TRUE);
#endif
    GLFWwindow*window=glfwCreateWindow(1540,920,"Vision Studio",nullptr,nullptr);
    if(!window){glfwTerminate();throw std::runtime_error("Cannot create OpenGL 3.2 window");}
    glfwMakeContextCurrent(window);glfwSwapInterval(1);
    auto renderer=CreateOpenGLRenderer();
    IMGUI_CHECKVERSION();ImGui::CreateContext();auto&io=ImGui::GetIO();io.ConfigFlags|=ImGuiConfigFlags_NavEnableKeyboard;
    static const ImWchar text_ranges[]={0x0020,0x00FF,0x2000,0x206F,0};
    for(const auto&font:{"/System/Library/Fonts/Supplemental/Arial.ttf","C:/Windows/Fonts/segoeui.ttf","/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"}) {
      if(std::filesystem::exists(font)){io.Fonts->AddFontFromFileTTF(font,16.f,nullptr,text_ranges);break;}
    }
#ifdef _WIN32
    const auto korean_font=EnvironmentPath("WINDIR")/"Fonts"/"malgun.ttf";
    if(std::filesystem::is_regular_file(korean_font)) {
      ImFontConfig fallback;
      fallback.MergeMode=true;
      if(io.Fonts->Fonts.empty())io.Fonts->AddFontDefault();
      io.Fonts->AddFontFromFileTTF(korean_font.u8string().c_str(),16.f,&fallback,io.Fonts->GetGlyphRangesKorean());
    }
#endif
    Theme();ImGui_ImplGlfw_InitForOpenGL(window,true);ImGui_ImplOpenGL3_Init("#version 150");
    const auto& root = paths.resources;
    StudioSettings settings(paths.state);
    const auto imgui_settings = (paths.state / ".cache" / "imgui.ini").u8string();
    if (paths.packaged) io.IniFilename = imgui_settings.c_str();
    if(!dataset_cache_arg.empty()) {
      settings.dataset_cache=std::filesystem::absolute(std::filesystem::u8path(dataset_cache_arg)).lexically_normal();
      std::filesystem::create_directories(settings.dataset_cache);settings.Save();
    }
    if(download_limit_mb){settings.download_max_bytes=std::uint64_t(download_limit_mb)*1'000'000;settings.Save();}
    if(input.empty()&&!explicit_demo&&download_dataset.empty()&&!settings.last_dataset.empty()) {
      const auto last=std::filesystem::u8path(settings.last_dataset);
      std::error_code error;
      if(!NetworkDatasetPath(last)&&std::filesystem::exists(last,error))input=settings.last_dataset;
    }
    const bool dataset_home=input.empty()&&!explicit_demo&&!explicit_view&&download_dataset.empty()&&!workbench&&auto_vo.empty();
    Backend backend(root,paths.python,paths.state);
    if(!dataset_home)backend.Open(input,scenario);
    DatasetDownload downloader(root,paths.python,{},paths.state);
    auto catalog=Catalog(root);auto datasets=Datasets(root);Ui u;u.page=workbench?7:surround?6:model_library?5:library?2:odometry?1:0;u.preview_width=preview_width;
    struct DropContext { Ui& ui; Backend& backend; } drop{u,backend};
    glfwSetWindowUserPointer(window,&drop);
    glfwSetDropCallback(window,[](GLFWwindow*w,int count,const char**paths) {
      if(count<=0)return;
      auto& context=*static_cast<DropContext*>(glfwGetWindowUserPointer(w));
      const auto feature=context.ui.open_data_panel?PurposeFeature(context.ui.dataset_purpose):std::nullopt;
      OpenDataset(context.ui,context.backend,*context.backend.Get(),paths[0],-1,{},feature);
    });
    u.avm_calibration=avm_calibration_view;
    const bool has_local_recording=std::any_of(settings.recent.begin(),settings.recent.end(),[&](const Json& recording) {
      const auto path=std::filesystem::u8path(Field(recording,"path")).lexically_normal();
      return !path.empty()&&std::none_of(datasets.begin(),datasets.end(),[&](const Json& entry) {
        return IsExampleDatasetPath(path,settings.dataset_cache,entry);
      });
    });
    u.show_examples=dataset_library||!has_local_recording||!download_dataset.empty();
    u.open_data_panel=dataset_library||!download_dataset.empty();
    u.open_feature_guide=guide_view;
    std::snprintf(u.work_path,sizeof(u.work_path),"%s",scene_input.c_str());
    std::snprintf(u.dataset_folder,sizeof(u.dataset_folder),"%s",settings.dataset_cache.u8string().c_str());
    u.download_budget_mb=int(settings.download_max_bytes/1'000'000);u.settings_error=settings.warning;
    if(!download_dataset.empty()) {
      const auto entry=std::find_if(datasets.begin(),datasets.end(),[&](const Json&e){return Field(e,"id")==download_dataset&&e.contains("sampler");});
      if(entry==datasets.end())throw std::runtime_error("Dataset has no automatic downloader: "+download_dataset);
      u.dataset_selection=int(entry-datasets.begin());settings.open_after_download=true;
      if(!downloader.Start(download_dataset,settings.dataset_cache,settings.download_max_bytes))throw std::runtime_error("Could not start dataset download");
    }
    u.view=surround?3:initial_view=="segmentation"?1:initial_view=="detection"?2:initial_view=="motion"?4:initial_view=="quality"?5:initial_view=="stereo"?6:0;
    u.flow_method=initial_model=="flow_dis";u.tracker_2d=tracker_method=="kalman_iou"?2:tracker_method=="iou"?1:0;
    if(localize_index>=0) {
      u.localization_frame=localize_index;
      u.open_localization=true;
    }
    u.avm_mode=initial_model=="avm_feather_gain"?1:initial_model=="avm_hard"?2:initial_model=="avm_coverage"?3:initial_model=="avm_undistorted"?4:0;
    u.model=initial_model=="pphumanseg"?1:initial_model=="deeplabv3_mobilenet"?2:initial_model=="segformer_b0_cityscapes"?3:initial_model=="twinlitenet"?4:0;
    u.detector=initial_model=="yolox_s";u.limit=run_frames;
    if(model_library)u.wanted_model=initial_model;
    u.scenario=scenario=="lead_departure"?1:scenario=="rear_approach"?2:0;
    if(u.scenario==2)u.perception_camera.target={-8,0,0};
    bool frame_requested=false,vo_requested=false,work_requested=false;int ready_frames=0;const double opened_at=glfwGetTime();
    const bool workbench_start_task=workbench&&(!rgbd_input.empty()||nav_demo||!scene_input.empty()||explicit_demo);
    const int expected_workspace=!rgbd_input.empty()?2+(localize_index>=0):nav_demo?2:workbench_start_task?1:0;
    while(!glfwWindowShouldClose(window)) {
      glfwPollEvents();auto state=backend.Get();const auto&s=*state;const auto download=downloader.Get();
      if(u.download_revision!=download.revision) {
        u.download_revision=download.revision;
        if(!download.active) {
          u.local_samples.clear();
          const bool direct_request=!u.download_to_open.empty()&&download.dataset_id==u.download_to_open;
          if(download.complete&&(settings.open_after_download||direct_request))u.pending_download_open=download.result_path;
          if(direct_request)u.download_to_open.clear();
          if(!direct_request||!download.complete) {
            u.download_destination=-1;
            u.download_action.reset();
            u.download_feature.reset();
          }
        }
      }
      if(!u.pending_download_open.empty()&&!s.busy) {
        if(download_dataset.empty())
          OpenDataset(u,backend,s,u.pending_download_open.u8string(),u.download_destination,u.download_action,u.download_feature);
        else {
          backend.Open(u.pending_download_open.u8string());u.playing=false;
          u.page=odometry?1:0;u.open_data_panel=false;
        }
        u.pending_download_open.clear();
        u.download_destination=-1;
        u.download_action.reset();
        u.download_feature.reset();
        continue;
      }
      if(!s.busy&&s.error.empty()&&!s.source.empty()&&u.remembered_generation!=s.source_generation) {
        u.remembered_generation=s.source_generation;
        try{settings.Remember(s.source);}catch(const std::exception&e){u.settings_error=e.what();}
      }
      if(!s.source.empty()&&u.seen_generation!=s.source_generation) {
        u.seen_generation=s.source_generation;
        u.playing=false;
        u.pending_ticket=0;
        u.needs_frame=false;
        if(s.error.empty()) {
          u.vo_first=0;u.map_first=0;u.map_last=-1;u.work_show_preview=false;u.perception_scene=false;
          u.needs_frame=u.view||!u.overlays||u.preview_width!=960;
        }
        const bool opened_in_ui=u.route_dataset&&u.dataset_open_generation!=s.source_generation&&s.error.empty();
        const auto chosen_feature=opened_in_ui?u.opened_feature:std::nullopt;
        if(opened_in_ui) {
          if(chosen_feature)OpenFeatureWorkspace(u,backend,s,*chosen_feature);
          else if(u.open_action&&RecordingActionUnavailable(*u.open_action,s).empty())
            RunRecordingAction(u,backend,s,*u.open_action);
          else if(u.dataset_origin_page==7)ShowInputIn(u,7,0);
          else if(u.dataset_origin_page==1)ShowInputIn(u,1,0);
          else if(u.dataset_origin_page==6)ShowInputIn(u,6,IsSurround(s)?3:0);
          else if(IsSurround(s))ShowInputIn(u,6,3);
          else if(!u.model_after_open.empty()&&(u.dataset_origin_page==5||u.page==5)) {
            u.SelectModel(u.model_after_open);
            ShowInputIn(u,0,u.view);
          } else ShowInputIn(u,0,u.view==3||!PerceptionPreviewSupported(u.view,s)?0:u.view);
          u.model_after_open.clear();
          u.open_action.reset();
          u.opened_feature.reset();
          u.open_data_panel=false;
          u.route_dataset=false;
        }
        if(s.error.empty()) {
          if(IsSurround(s)) {
            u.view=3;u.needs_frame=true;
            if(u.page==0&&!chosen_feature)u.page=6;
          } else if(u.view==3) {
            u.view=0;u.needs_frame=true;
          }
          if(u.page==0&&u.view==1&&u.model==0&&!HasAnnotationMasks(s))u.model=1;
          if(u.page==0&&!IsSurround(s)&&!chosen_feature) {
            if(auto issue=PerceptionInputIssue(u.view,s)) {
              if(!opened_in_ui&&quit_after>0)throw std::runtime_error(*issue);
              u.needs_frame=false;
            } else if(u.view==4&&!u.pending_ticket) {
              if(!opened_in_ui&&start_frame<=0)start_frame=1;
              else if(opened_in_ui)QueuePerceptionFrame(u,backend,s);
            }
          }
        }
      }
      if(u.pending_ticket&&s.frame_ticket>=u.pending_ticket)u.pending_ticket=0;
      if(!s.error.empty()){
        u.playing=false;u.pending_ticket=0;
        if(u.route_dataset&&u.dataset_open_generation!=s.source_generation)u.route_dataset=false;
      }
      if((u.open_data_panel||u.open_feature_guide||u.page==5||(u.page==0&&!s.source.empty()&&!IsSurround(s)))&&
          !s.busy&&!u.models_requested) {
        backend.Models();
        u.models_requested=true;
      }
      if(!s.busy&&!s.source.empty()&&(download_dataset.empty()||(download.complete&&Field(s.source,"input_path")==download.result_path.u8string()))) {
        if(!frame_requested&&start_frame>0) {
          const auto index=std::clamp(start_frame,0,s.source.value("count",1)-1);
          if(u.page==0&&!PerceptionPreviewSupported(u.view,s))
            u.pending_ticket=backend.Frame(index,u.overlays,"rgb","annotation",s.source_generation,u.preview_width);
          else u.Request(backend,s,index);
          frame_requested=true;
          u.needs_frame=false;
        }
        else if(!vo_requested&&!auto_vo.empty()&&!u.pending_ticket){backend.Run(auto_vo,run_frames,u.View(),u.Model(),u.overlays,u.preview_width,tracker_method);vo_requested=true;u.needs_frame=false;}
        else if(u.needs_frame&&!u.pending_ticket){u.Frame(backend,s);u.needs_frame=false;}
        else if(workbench_start_task&&!work_requested&&!u.pending_ticket) {
          work_requested=true;
          if(!rgbd_input.empty()) {
            const int available=s.source.value("count",0);
            if(map_start>=available||available-map_start<2)
              throw std::runtime_error("Select a map start with two or more frames remaining");
            const int count=std::min(map_frames,available-map_start);
            u.map_first=map_start;
            u.map_last=map_start+count-1;
            backend.RunMapping(Field(s.source,"input_path",rgbd_input),map_start,count);
            if(localize_index>=0)backend.Workbench({{"action","localize"},{"index",localize_index}});
          } else if(nav_demo) {
            backend.Workbench({{"action","grid_demo"}});
            backend.Workbench({{"action","plan"},{"start",{1,0}},{"goal",{8,-2}},{"inflation_m",.2}});
          } else backend.Workbench(scene_input.empty()?Json{{"action","scene_demo"}}:Json{{"action","scene_open"},{"path",scene_input}});
        }
      }
      ImGui_ImplOpenGL3_NewFrame();ImGui_ImplGlfw_NewFrame();ImGui::NewFrame();
      if(s.pixels&&u.uploaded!=s.image_revision){u.image=renderer->UploadImage(*s.pixels,s.frame.value("width",0),s.frame.value("height",0));u.uploaded=s.image_revision;}
      if(!s.pixels){u.image={};u.uploaded=~std::uint64_t(0);}
      if(u.work_uploaded!=s.workspace_revision) {
        u.work_image=s.workspace_pixels?renderer->UploadImage(*s.workspace_pixels,s.workspace_width,s.workspace_height,1):Texture{};
        u.work_uploaded=s.workspace_revision;
      }
      ImGui::SetNextWindowPos({0,0});ImGui::SetNextWindowSize(io.DisplaySize);
      ImGui::Begin("Vision Studio shell",nullptr,ImGuiWindowFlags_NoDecoration|ImGuiWindowFlags_NoMove|ImGuiWindowFlags_NoSavedSettings);
      WorkspaceTabs(u,s);
#if defined(_WIN32)||defined(__APPLE__)
#ifdef __APPLE__
      constexpr auto open_shortcut=ImGuiMod_Super|ImGuiKey_O;
#else
      constexpr auto open_shortcut=ImGuiMod_Ctrl|ImGuiKey_O;
#endif
      if(!s.busy&&ImGui::Shortcut(open_shortcut))
        OpenDataset(u,backend,s,BrowseForDataset(false,u.settings_error).u8string(),-1,{},
          u.open_data_panel?PurposeFeature(u.dataset_purpose):std::nullopt);
#endif
      const bool has_timeline=s.source.value("count",0)>1&&((u.page==0&&!IsSurround(s))||
        (u.page==1&&SupportsOdometry(s))||(u.page==6&&IsSurround(s)));
      const bool has_status=s.busy||!s.error.empty();
      const float footer=ImGui::GetFrameHeightWithSpacing()*(has_timeline?2.f:1.f)+
                         (has_status?ImGui::GetTextLineHeightWithSpacing():0.f)+ImGui::GetStyle().ItemSpacing.y;
      const float body=std::max(120.f,ImGui::GetContentRegionAvail().y-footer);
      ImGui::BeginChild("Body",{0,body},false);
      if(u.page==2)Research(u,catalog);
      else if(u.page==3)ResultsPanel(u,s,backend,datasets);
      else if(u.page==5)Models(u,backend,s);
      else if(u.page==6)SurroundPanel(u,backend,s,datasets,settings,downloader,download);
      else if(u.page==7)WorkbenchPanel(u,backend,s,*renderer,datasets,settings,downloader,download);
      else if(u.page==1&&!SupportsOdometry(s)) {
        ImGui::SeparatorText("Camera trajectory");
        const auto input=DatasetInput::FromSource(s.source);
        Muted(AssessFeature(DatasetFeature::Trajectory,input).detail);
        if(input.mapping) {
          ImGui::BeginDisabled(s.busy);
          if(PrimaryButton("Open metric camera trajectory"))OpenFeatureWorkspace(u,backend,s,DatasetFeature::Map3D);
          ImGui::EndDisabled();
        }
        ExampleButton(u,backend,s,datasets,settings,downloader,download,DrivingExampleId,
          "Try driving trajectory","A sequence of 120 camera frames. Downloads about 120 MB if needed.",1,RecordingAction::Odometry);
        SameLineIfFits("Choose dataset");
        ImGui::BeginDisabled(s.busy);
        if(ImGui::Button("Choose dataset"))ShowDatasetPicker(u,DatasetPurpose::Odometry,true);
        ImGui::EndDisabled();
      } else if(u.page==0&&(s.source.empty()||IsSurround(s))) {
        ImGui::SeparatorText("Perception");
        if(IsSurround(s)) {
          if(!u.feature_notice.empty())Muted(u.feature_notice);
          Muted("The current dataset has four calibrated cameras for Surround View.");
          if(PrimaryButton("Open Surround View"))ShowInputIn(u,6,3);
          SameLineIfFits("Choose camera dataset");
          if(ImGui::Button("Choose camera dataset"))ShowDatasetPicker(u,DatasetPurpose::Perception,true);
        } else {
          Muted("Open a camera dataset to see which tools can run on it.");
          if(PrimaryButton("Choose camera dataset"))ShowDatasetPicker(u,DatasetPurpose::Perception,true);
          SameLineIfFits("Try driving example");
          ExampleButton(u,backend,s,datasets,settings,downloader,download,DrivingExampleId,
            "Try driving example","A sequence of 120 camera frames. Downloads about 120 MB if needed.",0,RecordingAction::Preview);
          ImGui::SeparatorText("Start with a tool");
          for(const auto purpose:{DatasetPurpose::Detection,DatasetPurpose::Stereo,DatasetPurpose::Mapping,DatasetPurpose::Surround}) {
            if(purpose!=DatasetPurpose::Detection)SameLineIfFits(PurposeLabel(purpose));
            if(ImGui::Button(PurposeLabel(purpose)))ShowDatasetPicker(u,purpose,true);
          }
        }
      } else if(u.page==0) {
        PerceptionPanel(u,backend,s,*renderer,body);
      } else {
        if(ImGui::BeginTable("Workspace",3,ImGuiTableFlags_Resizable)) {
          ImGui::TableSetupColumn("Controls",ImGuiTableColumnFlags_WidthFixed,280);
          ImGui::TableSetupColumn("Camera",ImGuiTableColumnFlags_WidthStretch,1);
          ImGui::TableSetupColumn("Scene",ImGuiTableColumnFlags_WidthStretch,1.15f);
          ImGui::TableNextColumn();
          ImGui::BeginChild("Controls",{0,body-4},true);
          OdometryControls(u,backend,s);
          ImGui::EndChild();
          ImGui::TableNextColumn();
          ImGui::BeginChild("Camera",{0,body-4},true);
          CameraPanel(u,s);
          ImGui::EndChild();
          ImGui::TableNextColumn();
          ImGui::BeginChild("Scene",{0,body-4},true);
          ScenePanel(u,s,*renderer);
          if(!s.busy&&s.source.value("synthetic",false)&&!s.runs->empty()) {
            if(ImGui::Button("Run explicit Sim3 comparison")){backend.AlignDemo();u.metric=true;}
          }
          ImGui::EndChild();
          ImGui::EndTable();
        }
      }
      ImGui::EndChild();
      DatasetBar(u,s,datasets,download);
      if(has_timeline)PlaybackTransport(u,backend,s);
      else u.playing=false;
      if(!s.error.empty())ImGui::TextColored({1,.48f,.43f,1},"%s",s.error.c_str());
      else if(s.busy)Muted(s.status);
      ImGui::End();
      if(u.open_feature_guide) {
        ImGui::SetNextWindowPos({io.DisplaySize.x*.5f,io.DisplaySize.y*.5f},ImGuiCond_Appearing,{.5f,.5f});
        ImGui::SetNextWindowSize({std::min(1070.f,io.DisplaySize.x-24.f),std::min(664.f,io.DisplaySize.y-36.f)},ImGuiCond_Always);
        if(ImGui::Begin("What can I run?",&u.open_feature_guide,
            ImGuiWindowFlags_NoSavedSettings|ImGuiWindowFlags_NoResize|ImGuiWindowFlags_NoCollapse))
          DatasetFeatureGuide(u,backend,s,datasets);
        ImGui::End();
      }
      if(u.open_data_panel) {
        const float width=std::min(810.f,io.DisplaySize.x-24.f);
        const float preferred_height=u.show_import_path||download.active?640.f:570.f;
        const float height=std::min(preferred_height,std::max(160.f,u.open_data_anchor.y-70.f));
        ImGui::SetNextWindowPos({u.open_data_anchor.x,u.open_data_anchor.y-6.f},ImGuiCond_Always,{0.f,1.f});
        ImGui::SetNextWindowSize({width,height},ImGuiCond_Always);
        if(u.focus_data_panel){ImGui::SetNextWindowFocus();u.focus_data_panel=false;}
        if(ImGui::Begin("Datasets###OpenData",&u.open_data_panel,
            ImGuiWindowFlags_NoMove|ImGuiWindowFlags_NoResize|ImGuiWindowFlags_NoSavedSettings|ImGuiWindowFlags_NoCollapse))
          DatasetLibrary(u,backend,s,settings,downloader,download,datasets);
        ImGui::End();
      }
      ImGui::Render();int w=0,h=0;glfwGetFramebufferSize(window,&w,&h);renderer->BeginWindow(w,h);
      ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
      const bool requested_frame_ready=start_frame<=0||s.index==std::clamp(start_frame,0,s.source.value("count",1)-1)||!auto_vo.empty();
      const bool requested_run_ready=auto_vo.empty()||(vo_requested&&!s.runs->empty()&&s.runs->back().complete);
      const bool requested_download_ready=download_dataset.empty()||(download.complete&&!download.active&&
        Field(s.source,"input_path")==download.result_path.u8string());
      if((s.pixels||dataset_home)&&!s.busy&&!u.pending_ticket&&!u.needs_frame&&s.error.empty()&&requested_frame_ready&&requested_run_ready&&requested_download_ready&&s.workspace_revision>=std::uint64_t(expected_workspace)&&(!(model_library||guide_view)||!s.models.empty()))++ready_frames;else ready_frames=0;
      if(quit_after>0&&ready_frames>=quit_after) {
        if(!screenshot.empty())renderer->Screenshot(screenshot,w,h);
        glfwSetWindowShouldClose(window,GL_TRUE);
      }
      if(quit_after>0&&!s.busy&&!s.error.empty())throw std::runtime_error(s.error);
      if(quit_after>0&&!download_dataset.empty()&&!download.active&&!download.error.empty())throw std::runtime_error(download.error);
      if(quit_after>0&&glfwGetTime()-opened_at>(download_dataset.empty()&&rgbd_input.empty()?60:1800))throw std::runtime_error("Timed out waiting for camera/download/run readiness: "+s.error);
      glfwSwapBuffers(window);
    }
    renderer.reset();ImGui_ImplOpenGL3_Shutdown();ImGui_ImplGlfw_Shutdown();ImGui::DestroyContext();
    glfwDestroyWindow(window);glfwTerminate();return 0;
  } catch(const std::exception&e){std::cerr<<"Vision Studio: "<<e.what()<<'\n';return 1;}
}
