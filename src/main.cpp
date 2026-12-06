#include "backend.hpp"
#include "dataset_catalog.hpp"
#include "dataset_download.hpp"
#include "input_file_picker.hpp"
#include "studio_settings.hpp"
#include "scene.hpp"
#ifdef _WIN32
#include "windows_file_picker.hpp"
#endif
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <imgui_stdlib.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <csignal>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <utility>

namespace {
using namespace studio;
using namespace studio::render;
const Color blue{.27f,.75f,.95f,1},green{.38f,.87f,.62f,1},orange{1,.64f,.28f,1};
std::vector<Json> Catalog(const std::filesystem::path&root) {
  std::vector<Json> catalog;
  for(const auto&name:{"algorithms.json","research_perception.json","research_slam.json","research_surround.json"}) {
    std::ifstream file(root/"config"/name);if(!file)continue;
    try {
      Json data;
      file >> data;
      for (const auto& entry : data.at("algorithms")) {
        const auto id = entry.value("id", "");
        const auto previous = std::find_if(catalog.begin(), catalog.end(), [&](const Json& item) {
          return !id.empty() && item.value("id", "") == id;
        });
        if (previous == catalog.end()) catalog.push_back(entry);
        else previous->update(entry);
      }
    } catch (const std::exception&) {}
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
#ifdef _WIN32
void FitWindowToDesktop(GLFWwindow* window) {
  auto* monitor = glfwGetPrimaryMonitor();
  if (!monitor) return;
  int x, y, work_width, work_height;
  glfwGetMonitorWorkarea(monitor, &x, &y, &work_width, &work_height);
  int left, top, right, bottom;
  glfwGetWindowFrameSize(window, &left, &top, &right, &bottom);
  int width, height;
  glfwGetWindowSize(window, &width, &height);
  const int available_width = work_width - left - right;
  const int available_height = work_height - top - bottom;
  if (available_width < 1 || available_height < 1) return;
  width = std::min(width, available_width);
  height = std::min(height, available_height);
  glfwSetWindowSize(window, width, height);
  glfwSetWindowPos(window, x + left + (available_width - width) / 2,
                   y + top + (available_height - height) / 2);
}
#endif
struct Ui {
  int page{},scenario{},method{},limit{100},view{},model{},detector{},avm_mode{},model_selection{},catalog_selection{},dataset_selection{},import_units{},preview_width{960};
  int catalog_task{}, catalog_availability{}, dataset_open_page{};
  bool playing{},overlays{true},tracking{true},landmarks{true},metric{};
  bool needs_frame{};
  bool models_requested{};
  int flow_method{},tracker_2d{},mapping_frames{4},localization_frame{4};
  char work_path[4096]{},teacher_camera[4096]{},export_folder[4096]{},landmark_map[4096]{};
  float start_xy[2]{1,0},goal_xy[2]{8,-2},inflation_m{.2f};
  Camera work_camera;
  Texture work_image;
  Scene work_scene;
  std::uint64_t work_uploaded=~std::uint64_t(0),work_built=~std::uint64_t(0);
  int download_budget_mb{160};
  char dataset_folder[4096]{};
  std::string source, import_path, camera_input_error;
#ifndef _WIN32
  InputFilePicker input_picker;
#endif
  std::string settings_error;
  std::string wanted_model;
  std::filesystem::path pending_download_open;
  int download_open_page{-1}, pending_dataset_page{};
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
  void Request(Backend&backend,const Snapshot&s,int index){const char*methods[]={"off","iou","kalman_iou"};
    pending_ticket=backend.Frame(index,overlays,View(),Model(),s.source_generation,preview_width,{{"tracker_2d",methods[tracker_2d]}});}
  void Frame(Backend&backend,const Snapshot&s){Request(backend,s,s.index);}
};
bool OpenCameraInput(Ui& u, Backend& backend, const Snapshot& state, std::string& path,
                     const char* hint, bool folder_only = false) {
  ImGui::BeginDisabled(state.busy);
  bool submit = false;
  bool pick_file = false;
  if (!folder_only) {
    pick_file = ImGui::Button("Open file...");
    ImGui::SameLine();
  }
  const bool pick_folder = ImGui::Button("Open folder...");
  if (pick_file || pick_folder) {
    u.camera_input_error.clear();
#ifdef _WIN32
    try {
      const auto selected = PickCameraInput(glfwGetCurrentContext(), pick_folder);
      if (selected) {
        path = selected->u8string();
        submit = true;
      }
    } catch (const std::exception& error) {
      u.camera_input_error = error.what();
    }
#else
    const auto mode = folder_only ? InputFilePicker::Mode::Surround
      : pick_folder ? InputFilePicker::Mode::Folder : InputFilePicker::Mode::File;
    const auto current_input = Field(state.source, "input_path");
    u.input_picker.Open(mode, path.empty() || folder_only ? current_input : path);
#endif
  }
#ifndef _WIN32
  if (const auto selected = u.input_picker.Draw()) {
    path = selected->u8string();
    submit = true;
  }
#endif
  bool paste_path = true;
  if (folder_only) paste_path = ImGui::TreeNode("Enter a folder path");
  if (paste_path) {
    ImGui::SetNextItemWidth(-1);
    submit |= ImGui::InputTextWithHint("##CameraPath", hint, &path, ImGuiInputTextFlags_EnterReturnsTrue);
    ImGui::BeginDisabled(path.empty());
    submit |= ImGui::Button("Open path", {-1, 0});
    ImGui::EndDisabled();
    if (folder_only) ImGui::TreePop();
  }
  ImGui::EndDisabled();
  if (!u.camera_input_error.empty()) ImGui::TextWrapped("%s", u.camera_input_error.c_str());
  if (!submit || path.empty()) return false;

#ifdef _WIN32
  // Explorer's Copy as path includes surrounding quotes.
  if (path.size() >= 2 && path.front() == '"' && path.back() == '"') {
    path = path.substr(1, path.size() - 2);
  }
#endif
  if (path.empty()) return false;
  if (folder_only) {
    auto folder = std::filesystem::u8path(path);
    if (folder.filename() == "surround.json") folder = folder.parent_path();
    if (!HasSurroundManifest(folder)) {
      u.camera_input_error = "Choose the folder that contains surround.json.";
      return false;
    }
    path = folder.u8string();
  }
  u.camera_input_error.clear();
  u.playing = false;
  backend.Open(path);
  return true;
}
void RefreshLocalSamples(Ui& u, const StudioSettings& settings, const std::vector<Json>& datasets) {
  u.local_samples.clear();
  for (const auto& entry : datasets)
    u.local_samples.push_back(LocalSampleReadyAt(CachedDatasetPath(settings.dataset_cache, entry), entry));
}

void StartCatalogDownload(Ui& u, DatasetDownload& downloader, const StudioSettings& settings,
                          const Json& entry, int open_page) {
  if (downloader.Start(Field(entry, "id"), settings.dataset_cache, settings.download_max_bytes)) {
    u.download_open_page = open_page;
    u.settings_error.clear();
  } else {
    const auto download = downloader.Get();
    u.settings_error = download.error.empty() ? "A dataset download is already running." : download.error;
  }
}

void DrawDownloadProgress(const DatasetDownloadSnapshot& download, DatasetDownload& downloader) {
  if (download.active) {
    const bool cancelling = download.phase == "cancelling";
    const float progress = download.files_total
      ? std::clamp(float(download.files_done) / download.files_total, 0.f, 1.f)
      : -float(ImGui::GetTime());
    ImGui::ProgressBar(progress, {std::min(340.f, ImGui::GetContentRegionAvail().x), 0},
                       cancelling ? "Stopping download..." : "Downloading and verifying...");
    ImGui::BeginDisabled(cancelling);
    if (ImGui::Button("Cancel download")) downloader.Cancel();
    ImGui::EndDisabled();
    return;
  }
  if (!download.error.empty()) {
    const bool storage_busy = download.error.find("Another download owns") != std::string::npos;
    ImGui::PushStyleColor(ImGuiCol_Text, {1, .48f, .43f, 1});
    ImGui::TextWrapped("%s", storage_busy ? "Another download is using this folder. Wait, then try again."
                                        : download.error.c_str());
    ImGui::PopStyleColor();
    if (storage_busy) ImGui::SetItemTooltip("%s", download.error.c_str());
  } else if (download.cancelled) {
    Muted("Download cancelled. Completed files can be reused.");
  }
}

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
void OdometryControls(Ui& u, Backend& backend, const Snapshot& s) {
  ImGui::SeparatorText("Dataset odometry");
  if (u.page == 1) {
    Muted("Replay recorded frames and watch the trajectory build.");
    if (ImGui::Button("Choose dataset", {-1, 0})) {
      u.dataset_open_page = 1;
      u.page = 4;
    }
  }
  const char* methods[] = {"ORB + essential matrix", "KLT + essential matrix"};
  ImGui::SetNextItemWidth(-1);
  ImGui::Combo("##VO", &u.method, methods, 2);
  Text("Frames to process");
  ImGui::SetNextItemWidth(-1);
  ImGui::InputInt("##FrameLimit", &u.limit);
  const int frame_count = s.source.value("count", 0);
  u.limit = frame_count >= 2 ? std::clamp(u.limit, 2, frame_count) : std::max(2, u.limit);
  const bool vo_supported = s.source.value("vo_supported", true) && frame_count >= 2;
  ImGui::BeginDisabled(s.busy || s.source.empty() || !vo_supported);
  if (ImGui::Button("Run dataset odometry", {-1, 0})) {
    const char* trackers[] = {"off", "iou", "kalman_iou"};
    u.playing = false;
    u.metric = false;
    backend.Run(u.method ? "klt_vo" : "orb_vo", u.limit, u.View(), u.Model(), u.overlays,
                u.preview_width, trackers[u.tracker_2d]);
  }
  ImGui::EndDisabled();
  if (!s.source.empty() && !vo_supported) {
    Muted(Field(s.source, "vo_unavailable_reason", s.source.value("independent_images", false)
      ? "Independent images have no temporal VO sequence."
      : frame_count < 2 ? "VO needs at least two temporal camera frames."
      : "VO needs a supported, calibrated pinhole camera. Inspect calibration metadata."));
  }
  if (s.busy && s.operation == "vo") {
    if (ImGui::Button("Cancel / save partial run", {-1, 0})) backend.Cancel();
    if (s.total > 0) ImGui::ProgressBar(float(s.completed) / s.total, {-1, 0});
  }
  Muted("Monocular VO: arbitrary scale, no loop closure.");
}

void Sidebar(Ui&u,Backend&backend,const Snapshot&s) {
  const bool odometry_page = u.page == 1;
  if (odometry_page) OdometryControls(u, backend, s);
  ImGui::SeparatorText("Camera data");
  Muted("You can also drop an image, video or dataset folder here.");
  OpenCameraInput(u, backend, s, u.source, "Paste a file or folder path");
  ImGui::BeginDisabled(s.busy);
  const char*scenarios[]={"Road geometry","Lead vehicle departure","Rear vehicle approach"};
  ImGui::SetNextItemWidth(-1);
  if(ImGui::Combo("##Scenario",&u.scenario,scenarios,3)) {
    const char*ids[]={"drive","lead_departure","rear_approach"};u.playing=false;backend.Open("",ids[u.scenario]);u.built=~std::uint64_t(0);
    u.perception_camera.target={u.scenario==2?-8.:15.,0,0};
  }
  if(ImGui::Button("Load synthetic scenario",{-1,0})) {
    const char*ids[]={"drive","lead_departure","rear_approach"};u.playing=false;backend.Open("",ids[u.scenario]);
  }
  ImGui::EndDisabled();
  if(!s.source.empty()) {
    ImGui::TextWrapped("%s",Field(s.source,"name").c_str());
    if(s.source.value("independent_images",false))ImGui::Text("%d samples  |  no recorded clock",s.source.value("count",0));
    else ImGui::Text("%d frames  |  %.2f Hz",s.source.value("count",0),s.source.value("fps",0.));
    if(s.source.contains("dataset_format"))Muted("Format: "+Field(s.source,"dataset_format"));
    if(s.source.value("synthetic",false))ImGui::TextColored({.96f,.72f,.35f,1},"SYNTHETIC / GT ANNOTATIONS");
    else Muted("Camera input / imported annotations");
    if(s.source.contains("scenario_note"))Muted(Field(s.source,"scenario_note"));
    Muted("No learned 3D detector is connected.");
  }
  if(Field(s.source,"dataset_format")=="surround_avm") {
    Muted("This input contains four calibrated cameras and a ground-plane AVM.");
    if(ImGui::Button("Open Surround view",{-1,0}))u.page=6;
    return;
  }
  ImGui::SeparatorText("Vision layers");
  ImGui::BeginDisabled(s.busy);
  bool changed=ImGui::Checkbox("GT boxes / feature tracks",&u.overlays);
  ImGui::Checkbox("Tracking output",&u.tracking);
  ImGui::Checkbox("Synthetic scene landmarks",&u.landmarks);
  ImGui::SetNextItemWidth(-1);const char*views[]={"Camera RGB","Segmentation overlay","2D detection predictions","Dense optical flow","Image quality metrics","Stereo depth (SGBM)"};
  int selected=u.view>=4?u.view-1:std::min(u.view,2);
  if(ImGui::Combo("##ImageView",&selected,views,6)){u.view=selected>=3?selected+1:selected;changed=true;}
  ImGui::SetNextItemWidth(-1);
  const char*resolutions[]={"Preview: 640 px","Preview: 960 px","Preview: 1280 px"};
  int resolution=u.preview_width<=640?0:u.preview_width<=960?1:2;
  if(ImGui::Combo("##PreviewWidth",&resolution,resolutions,3)){u.preview_width=resolution==0?640:resolution==1?960:1280;changed=true;}
  if(u.view==1) {
    ImGui::SetNextItemWidth(-1);
    const char*models[]={"Annotation masks (GT)","PPHumanSeg (person/background)","DeepLabV3 MobileNet (VOC21)","SegFormer B0 (Cityscapes19)","TwinLiteNet (road / lane)"};
    changed|=ImGui::Combo("##SegModel",&u.model,models,5);
    if(u.model&&ImGui::Button("Install optional segmentation weights",{-1,0})){backend.InstallSegmentation(u.Model());u.needs_frame=true;}
  } else if(u.view==2) {
    ImGui::SetNextItemWidth(-1);const char*detectors[]={"NanoDet (COCO80)","YOLOX-s (COCO80)"};
    changed|=ImGui::Combo("##Detector",&u.detector,detectors,2);
    if(ImGui::Button("Install detector weights",{-1,0})){backend.InstallModel(u.Model());u.needs_frame=true;}
    const char*trackers[]={"Tracking off","IoU association","Kalman + IoU association"};
    ImGui::SetNextItemWidth(-1);changed|=ImGui::Combo("##Tracker2D",&u.tracker_2d,trackers,3);
    Muted("Sequential frames preserve IDs. Seeking resets tracker state.");
  } else if(u.view==4) {
    const char*flows[]={"Farneback dense flow","DIS dense flow"};
    ImGui::SetNextItemWidth(-1);changed|=ImGui::Combo("##Flow",&u.flow_method,flows,2);
    Muted("Previous to current frame, pixels/frame; image motion is not vehicle speed.");
  } else if(u.view==5) {
    Muted("Brightness, clipping and blur heuristics. Inspect thresholds for the camera and scene.");
  } else if(u.view==6) {
    Muted("Requires calibrated, synchronized stereo.json input. Depth units: meters.");
    if(!s.source.value("stereo_supported",false))Muted("Choose the KITTI stereo example in Datasets.");
  }
  if(changed&&!s.source.empty())u.Frame(backend,s);
  ImGui::EndDisabled();
  if(s.frame.contains("segmentation")) {
    const auto&seg=s.frame.at("segmentation");
    ImGui::TextWrapped("%s",("Segmentation: "+Field(seg,"kind")+" / "+Field(seg,"source")).c_str());
    if(seg.contains("error"))ImGui::TextWrapped("%s",Field(seg,"error").c_str());
    if(seg.value("cache_hit",false))Muted("Segmentation: cached mask");
    else if(seg.contains("processing_ms"))ImGui::Text("Seg compute: %.1f ms",seg.at("processing_ms").get<double>());
  }
  if(s.frame.contains("detection")) {
    const auto&det=s.frame.at("detection");
    Muted("2D detector: "+Field(det,"model",Field(det,"source")));
    if(det.contains("error"))ImGui::TextWrapped("%s",Field(det,"error").c_str());
    else if(det.value("cache_hit",false))Muted("Detection: cached predictions");
    else ImGui::Text("Detector compute: %.1f ms",det.value("processing_ms",0.));
  }
  if (!odometry_page) OdometryControls(u, backend, s);
  if(ImGui::CollapsingHeader("Calibration / trajectory import")) {
    ImGui::TextWrapped("%s",("Intrinsics: "+Field(s.source,"calibration_source")).c_str());
    ImGui::TextWrapped("%s",("Clock: "+Field(s.source,"timing_source")).c_str());
    ImGui::InputTextWithHint("##Calib","calibration.json",u.calibration,sizeof(u.calibration));
    if(ImGui::Button("Load camera calibration")&&u.calibration[0])backend.Calibration(u.calibration);
    ImGui::InputTextWithHint("##TUM","trajectory.tum",u.trajectory,sizeof(u.trajectory));
    const char*units[]={"Arbitrary scale","Meters (declared by source)"};
    ImGui::Combo("Import units",&u.import_units,units,2);
    if(ImGui::Button("Import TUM")&&u.trajectory[0])backend.ImportTum(u.trajectory,u.import_units?"meters":"arbitrary");
  }
}
void ImageToolResult(const Snapshot& s, int view) {
  const char* keys[] = {"motion", "quality", "stereo"};
  const auto tool = s.frame.find(keys[view - 4]);
  if (tool == s.frame.end()) {
    if (s.error.empty()) Muted("Waiting for the selected image analysis...");
    return;
  }
  if (!tool->value("available", false)) {
    Muted(Field(*tool, "error", "No result for this frame."));
  } else if (view == 4) {
    ImGui::Text("Frames %04d to %04d", tool->value("reference_index", s.index - 1), s.index);
    ImGui::Text("Median motion: %.1f px/frame    95th percentile: %.1f px/frame",
                tool->value("median_magnitude_px", 0.), tool->value("p95_magnitude_px", 0.));
    Muted("Color shows direction. Brightness shows relative motion magnitude.");
  } else if (view == 5) {
    ImGui::Text("Mean brightness: %.1f / 255    Dark: %.1f%%    Bright: %.1f%%",
                tool->value("mean_luma", 0.), 100 * tool->value("dark_fraction", 0.),
                100 * tool->value("bright_fraction", 0.));
    ImGui::Text("Sharpness (Laplacian variance): %.1f", tool->value("laplacian_variance", 0.));
    const auto& candidates = tool->at("candidates");
    if (candidates.empty()) Muted("No quality warnings for this frame.");
    else {
      const std::pair<const char*, const char*> labels[] = {
        {"low_texture_or_blur_candidate", "Low texture or possible blur"},
        {"underexposure_candidate", "Possible underexposure"},
        {"overexposure_candidate", "Possible overexposure"},
        {"unchanged_image_candidate", "Little change from the previous frame"},
      };
      for (const auto& [key, label] : labels) {
        if (std::find(candidates.begin(), candidates.end(), key) != candidates.end())
          ImGui::BulletText("%s", label);
      }
    }
  } else {
    const bool metric = tool->value("metric_depth", false);
    ImGui::Text("Valid pixels: %.1f%%    Median %s: %.1f %s",
                100 * tool->value("valid_fraction", 0.), metric ? "depth" : "disparity",
                tool->value("median", 0.), metric ? "m" : "px");
    const auto& range = tool->at("visualization_range");
    ImGui::Text("Color range: %.0f to %.0f %s", range.at(0).get<double>(), range.at(1).get<double>(),
                metric ? "m" : "px");
    Muted(metric ? "Depth along the left camera's optical axis. Black pixels have no estimate."
                 : "Color shows horizontal disparity. Black pixels have no estimate.");
  }
  if (ImGui::CollapsingHeader("Image analysis details"))
    ImGui::TextWrapped("%s", tool->dump(2).c_str());
}

void CameraPanel(Ui&u,const Snapshot&s) {
  const bool image_tool = u.page == 0 && u.view >= 4;
  ImGui::Text("CAMERA  /  %s",Field(s.frame,"camera_view","front").c_str());
  const auto shown_view = Field(s.frame, "view", "rgb");
  ImGui::SameLine();
  const char* tool_names[] = {"Dense optical flow", "Image quality", "Stereo depth"};
  Muted(image_tool ? tool_names[u.view - 4] :
        shown_view == "detection" ? "2D model predictions" : shown_view);
  const auto area = ImGui::GetContentRegionAvail();
  float width = std::max(1.f, area.x);
  if (image_tool && u.image.handle) {
    const float max_height = std::max(area.y - 190.f, 80.f);
    width = std::min(width, max_height * u.image.width / u.image.height);
  }
  if(u.image.handle)ImGui::Image(ImTextureID(u.image.handle),{width,width*float(u.image.height)/u.image.width});
  else {ImGui::Dummy({width,width*.5625f});Muted("Waiting for the camera worker...");}
  if(s.source.value("independent_images",false))ImGui::Text("Sample %04d  |  independent still image",s.index);
  else ImGui::Text("Frame %04d   |   %.3f s",s.index,s.frame.value("relative_time_s",s.frame.value("timestamp_ns",std::int64_t(0))/1e9));
  if (image_tool) ImageToolResult(s, u.view);
  if(s.source.contains("streams")&&ImGui::CollapsingHeader("Dataset streams / calibration")) {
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
    Muted("Built-in VO processes the selected camera. IMU, depth and GT availability describes the dataset records.");
  }
  if(s.frame.contains("performance")&&ImGui::CollapsingHeader("Frame processing / transfer")) {
    const auto&p=s.frame.at("performance");
    ImGui::Text("Worker %.2f ms  |  RPC %.2f ms",p.value("worker_total_ms",0.),p.value("rpc_total_ms",0.));
    ImGui::Text("RGBA payload %.2f MiB",s.frame.value("image_bytes",0.)/(1024*1024));
    Muted(p.value("frame_cache_hit",false)?"Decoded frame reused":"Frame decoded / generated");
    if(p.contains("stages_ms"))for(auto it=p.at("stages_ms").begin();it!=p.at("stages_ms").end();++it)
      ImGui::Text("%s: %.2f ms",it.key().c_str(),it.value().get<double>());
    Muted("RPC includes worker + IPC. These times exclude GPU completion and display latency.");
    ImGui::Text("Source timestamp: %lld ns",static_cast<long long>(s.frame.value("timestamp_ns",std::int64_t(0))));
  }
  if (image_tool) return;
  if(s.frame.contains("segmentation")&&shown_view=="segmentation") {
    const auto&seg=s.frame.at("segmentation");
    ImGui::TextWrapped("%s",("Semantic "+Field(seg,"kind")+": "+Field(seg,"source")).c_str());
    if(seg.contains("class_scope"))Muted(Field(seg,"class_scope"));
    if(seg.contains("classes")&&ImGui::CollapsingHeader("Segmentation label legend")) {
      for(const auto&item:seg.at("classes"))if(item.contains("color_rgb")&&item.at("color_rgb").size()==3) {
        const auto&rgb=item.at("color_rgb");ImVec4 color{rgb.at(0).get<float>()/255,rgb.at(1).get<float>()/255,rgb.at(2).get<float>()/255,1};
        ImGui::ColorButton(("##Class"+Field(item,"id")).c_str(),color,ImGuiColorEditFlags_NoTooltip,{14,14});
        ImGui::SameLine();Text(Field(item,"name"));
      }
    }
  }
  if(s.frame.contains("detection")) {
    const auto&det=s.frame.at("detection");
    if(det.value("available",false)) {
      Text("2D predictions: "+Field(det,"model"));
      Muted("Pixel boxes and class confidence; no metric distance or 3D geometry.");
    } else if(det.contains("error"))ImGui::TextWrapped("%s",Field(det,"error").c_str());
    if(s.frame.contains("detections_2d")&&ImGui::BeginTable("Detections2D",2,ImGuiTableFlags_RowBg)) {
      ImGui::TableSetupColumn("Predicted class");ImGui::TableSetupColumn("Confidence");ImGui::TableHeadersRow();
      for(const auto&item:s.frame.at("detections_2d")) {
        ImGui::TableNextRow();ImGui::TableNextColumn();Text(Field(item,"class_name"));
        ImGui::TableNextColumn();ImGui::Text("%.2f",item.value("confidence",0.));
      }
      ImGui::EndTable();
    }
  }
  if(s.frame.contains("ego_speed_mps")&&s.frame.at("ego_speed_mps").is_number())ImGui::Text("Known ego speed: %.2f m/s",s.frame.at("ego_speed_mps").get<double>());
  if (s.frame.contains("tracking_2d")) {
    const auto& tracking = s.frame.at("tracking_2d");
    if (tracking.value("available", false)) {
      ImGui::Text("2D tracks: %d active", tracking.value("active_tracks", 0));
      if (ImGui::CollapsingHeader("Track IDs and states") &&
          ImGui::BeginTable("TrackStates", 3, ImGuiTableFlags_RowBg)) {
        ImGui::TableSetupColumn("Track ID");
        ImGui::TableSetupColumn("Class");
        ImGui::TableSetupColumn("State");
        ImGui::TableHeadersRow();
        for (const auto& item : s.frame.at("tracks_2d")) {
          ImGui::TableNextRow();
          ImGui::TableNextColumn(); Text(Field(item, "track_id"));
          ImGui::TableNextColumn(); Text(Field(item, "class_name"));
          ImGui::TableNextColumn(); Text(Field(item, "status"));
        }
        ImGui::EndTable();
      }
    } else Muted("2D tracking unavailable: " + Field(tracking, "reset_reason", "no ordered input"));
    if (ImGui::CollapsingHeader("Tracking details"))
      ImGui::TextWrapped("%s", tracking.dump(2).c_str());
  }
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
  Muted("Left drag: orbit  |  right drag: pan  |  wheel: zoom");
  auto area=ImGui::GetContentRegionAvail();area.y=std::max(120.f,area.y-(odometry?106.f:36.f));
  const auto io=ImGui::GetIO();
  if(u.built!=s.scene_revision||u.built_page!=u.page||u.built_tracking!=u.tracking||u.built_landmarks!=u.landmarks||u.built_metric!=u.metric) {
    u.scene=odometry?Odometry(s,u.metric,++u.mesh_revision):Perception(s,u.tracking,u.landmarks,++u.mesh_revision);
    u.built=s.scene_revision;u.built_page=u.page;u.built_tracking=u.tracking;u.built_landmarks=u.landmarks;u.built_metric=u.metric;
  }
  const auto texture=renderer.Draw(u.scene,camera,int(area.x*io.DisplayFramebufferScale.x),int(area.y*io.DisplayFramebufferScale.y));
  ImGui::Image(ImTextureID(texture.handle),area,{0,1},{1,0});
  if(ImGui::IsItemHovered()) {
    if(ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
      camera.yaw-=io.MouseDelta.x*.006f;camera.pitch=std::clamp(camera.pitch+io.MouseDelta.y*.006f,.08f,1.5f);
    }
    if(ImGui::IsMouseDragging(ImGuiMouseButton_Right)) {
      camera.target.x+=io.MouseDelta.y*camera.distance*.002;
      camera.target.y+=io.MouseDelta.x*camera.distance*.002;
    }
    camera.distance=std::clamp(camera.distance*std::pow(.9f,io.MouseWheel),3.f,2000.f);
  }
  if(odometry) {
    Muted(u.metric?"Declared meters / explicit offline alignment":"Native monocular VO units / arbitrary scale");
  } else Muted(s.source.value("synthetic",false)?"Synthetic metric scene; box inputs are GT annotations.":
    !s.frame.contains("boxes")||s.frame.at("boxes").empty()?"No 3D annotations in this input; grid is a reference plane.":
    "Metric annotations in camera FLU; grid is a reference plane.");
}
void SurroundPanel(Ui& u, Backend& backend, const Snapshot& s, const StudioSettings& settings,
                   DatasetDownload& downloader, const DatasetDownloadSnapshot& download,
                   const std::vector<Json>& datasets) {
  ImGui::SeparatorText("Surround view");
  const bool available=Field(s.source,"dataset_format")=="surround_avm";
  if(!available) {
    const auto example = std::find_if(datasets.begin(), datasets.end(), [](const Json& entry) {
      return Field(entry, "id") == "surround_avm_example";
    });
    const float available_width = ImGui::GetContentRegionAvail().x;
    const bool side_by_side = available_width >= 850.f;
    const float panel_width = std::min(500.f, side_by_side
      ? (available_width - ImGui::GetStyle().ItemSpacing.x) * .5f : available_width);
    constexpr auto card = ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY;
    ImGui::BeginChild("SurroundExample", {panel_width, 0}, card);
    ImGui::SeparatorText("Try an example");
    Text("Four cameras, one overhead view");
    Muted("Front, rear, left and right fisheye images with calibration. About 5.5 MB.");
    if (example != datasets.end()) {
      if (u.local_samples.size() != datasets.size()) RefreshLocalSamples(u, settings, datasets);
      const auto index = static_cast<std::size_t>(example - datasets.begin());
      const auto example_path = CachedDatasetPath(settings.dataset_cache, *example);
      const bool cached = u.local_samples[index];
      ImGui::BeginDisabled(s.busy || (!cached && download.active));
      ImGui::PushStyleColor(ImGuiCol_Button, {.12f, .32f, .4f, 1});
      const float action_width = std::min(260.f, ImGui::GetContentRegionAvail().x);
      if (ImGui::Button(cached ? "Open AVM example" : "Download and open AVM example", {action_width, 0})) {
        if (cached && LocalSampleReadyAt(example_path, *example)) {
          u.playing = false;
          backend.Open(example_path.u8string());
        } else {
          u.local_samples[index] = false;
          StartCatalogDownload(u, downloader, settings, *example, 6);
        }
      }
      ImGui::PopStyleColor();
      ImGui::EndDisabled();
    } else {
      Muted("The AVM example is unavailable in this dataset catalog.");
    }
    if (download.active || download.dataset_id == "surround_avm_example") DrawDownloadProgress(download, downloader);
    if (s.busy && s.operation == "open") Muted("Opening camera input...");
    if (!u.settings_error.empty()) Muted(u.settings_error);

    ImGui::EndChild();
    if (side_by_side) ImGui::SameLine();
    ImGui::BeginChild("SurroundLocal", {panel_width, 0}, card);
    ImGui::SeparatorText("Open your own dataset");
    Muted("Choose the folder that contains surround.json, its camera images and calibration files.");
    OpenCameraInput(u, backend, s, u.source, "Folder containing surround.json", true);
    ImGui::EndChild();
    return;
  }
  if(!ImGui::BeginTable("SurroundWorkspace",2,ImGuiTableFlags_Resizable))return;
  ImGui::TableSetupColumn("Settings",ImGuiTableColumnFlags_WidthFixed,270);
  ImGui::TableSetupColumn("AVM",ImGuiTableColumnFlags_WidthStretch);
  ImGui::TableNextColumn();ImGui::BeginChild("SurroundControls",{0,0},true);
  Text("Stitching mode");
  const char*modes[]={"Feather blend","Feather + exposure gains","Hard seams (baseline)","Coverage diagnostic","Rectified inputs + AVM"};
  ImGui::BeginDisabled(s.busy);
  ImGui::SetNextItemWidth(-1);
  if(ImGui::Combo("##AVMMode",&u.avm_mode,modes,5)){u.view=3;u.Frame(backend,s);}
  ImGui::EndDisabled();
  if(u.avm_mode==3)Muted("Coverage: dark = unobserved, green = one camera, blue = two cameras.");
  ImGui::SeparatorText("Current dataset");
  ImGui::Text("4 cameras | %d image sets",s.source.value("count",0));
  Muted(Field(s.source,"name"));
  if (ImGui::CollapsingHeader("Change dataset")) {
    Muted("Choose another folder that contains surround.json.");
    OpenCameraInput(u, backend, s, u.source, "Folder containing surround.json", true);
    if (ImGui::Button("Browse sample datasets", {-1, 0})) {
      u.dataset_open_page = 0;
      u.page = 4;
    }
  }
  const auto info=s.frame.value("surround",Json::object());
  if(ImGui::CollapsingHeader("Calibration and preview")) {
    ImGui::BeginDisabled(s.busy);
    const char* resolutions[] = {"Preview: 960 px", "Preview: 1280 px", "Preview: 1920 px"};
    int resolution = u.preview_width <= 960 ? 0 : u.preview_width <= 1280 ? 1 : 2;
    ImGui::SetNextItemWidth(-1);
    if (ImGui::Combo("##AVMResolution", &resolution, resolutions, 3)) {
      u.preview_width = resolution == 0 ? 960 : resolution == 1 ? 1280 : 1920;
      u.view = 3;
      u.Frame(backend, s);
    }
    if (ImGui::Button("Reload images / calibration", {-1, 0})) {
      u.playing = false;
      backend.Open(Field(s.source, "input_path"));
    }
    ImGui::EndDisabled();
    Muted(Field(s.source, "input_path"));
    Muted("Flat-ground projection. Canvas units: pixels.");
    Muted("The EGO rectangle marks unobserved vehicle space.");
    if (info.value("synchronization_verified", false)) {
      Muted("Recorded per-camera group times");
      ImGui::Text("Group skew: %.3f ms", info.value("skew_ns", std::int64_t(0)) / 1e6);
      Muted("Clock: " + Field(info, "clock_domain"));
    } else {
      Muted("Example still group: original capture times and synchronization are unverified.");
    }
    if (info.contains("timestamps_ns") && info.at("timestamps_ns").is_object()) {
      const auto& stamps = info.at("timestamps_ns");
      for (auto it = stamps.begin(); it != stamps.end(); ++it)
        ImGui::TextWrapped("%s: %s ns", it.key().c_str(), it.value().dump().c_str());
    }
    if (info.contains("exposure_gains")) {
      ImGui::SeparatorText("Exposure gains");
      const auto& gains = info.at("exposure_gains");
      for (auto it = gains.begin(); it != gains.end(); ++it)
        ImGui::Text("%s: %.3f", it.key().c_str(), it.value().get<double>());
    }
  }
  if(s.frame.contains("performance")&&ImGui::CollapsingHeader("Processing details")) {
    const auto&p=s.frame.at("performance");
    ImGui::Text("Worker: %.2f ms",p.value("worker_total_ms",0.));
    Muted(info.value("render_cache_hit",false)?"Same group / rendered image reused":"AVM output computed");
    if(p.contains("stages_ms"))for(auto it=p.at("stages_ms").begin();it!=p.at("stages_ms").end();++it)
      ImGui::Text("%s: %.2f ms",it.key().c_str(),it.value().get<double>());
    ImGui::Text("Array cache: %.1f MiB",p.value("cache_bytes",0.)/(1024*1024));
    Muted("Repeated still previews are not a live-camera FPS benchmark.");
  }
  ImGui::EndChild();
  ImGui::TableNextColumn();ImGui::BeginChild("SurroundImage",{0,0},true);
  if(u.image.handle) {
    auto area=ImGui::GetContentRegionAvail();
    float scale=std::min(area.x/float(u.image.width),area.y/float(u.image.height));
    ImGui::Image(ImTextureID(u.image.handle),{u.image.width*scale,u.image.height*scale});
  } else Muted("Waiting for AVM projection...");
  ImGui::EndChild();ImGui::EndTable();
}
void WorkbenchPanel(Ui&u,Backend&backend,const Snapshot&s,Renderer&renderer) {
  const auto&workspace=*s.workspace;
  const std::string kind=Field(workspace,"kind","empty");
  Text(kind == "rgbd_mapping" ? "SCENE / MAPS  /  RGB-D mapping" : "SCENE / MAPS");
  if(!ImGui::BeginTable("WorkbenchColumns",3,ImGuiTableFlags_Resizable))return;
  ImGui::TableSetupColumn("Tools",ImGuiTableColumnFlags_WidthFixed,300);
  ImGui::TableSetupColumn("Metric scene",ImGuiTableColumnFlags_WidthStretch,1.2f);
  ImGui::TableSetupColumn("Image and report",ImGuiTableColumnFlags_WidthStretch,1);
  auto request=[&](Json r){if(u.export_folder[0])r["output_dir"]=u.export_folder;u.playing=false;backend.Workbench(std::move(r));};
  ImGui::TableNextColumn();ImGui::BeginChild("WorkbenchTools",{0,0},true);
  ImGui::SetNextItemWidth(-1);ImGui::InputTextWithHint("##WorkbenchPath","Scene JSON / RGB-D folder / map YAML",u.work_path,sizeof(u.work_path));
  ImGui::BeginDisabled(s.busy);
  ImGui::SeparatorText("3D perception results");
  if(ImGui::Button("Generated scene example",{-1,0}))request({{"action","scene_demo"}});
  if(ImGui::Button("Open SceneSnapshot",{-1,0})&&u.work_path[0])request({{"action","scene_open"},{"path",u.work_path}});
  Muted("Metric boxes, vector polylines and occupied voxel centers. Source and model provenance are retained.");
  if(ImGui::Button("Export scene JSON",{-1,0}))request({{"action","scene_export"}});
  ImGui::SeparatorText("RGB-D odometry & 3D map");
  if(ImGui::Button("Use active RGB-D input",{-1,0}))std::snprintf(u.work_path,sizeof(u.work_path),"%s",Field(s.source,"input_path").c_str());
  ImGui::SetNextItemWidth(90);ImGui::InputInt("Map frames",&u.mapping_frames);u.mapping_frames=std::clamp(u.mapping_frames,2,500);
  if(ImGui::Button("Build RGB-D map",{-1,0})&&u.work_path[0])request({{"action","mapping_run"},{"path",u.work_path},{"max_frames",u.mapping_frames}});
  if(ImGui::Button("Open for stepping")&&u.work_path[0])request({{"action","mapping_open"},{"path",u.work_path},{"max_frames",500}});
  ImGui::SameLine();if(ImGui::Button("Step"))request({{"action","mapping_step"}});
  if(ImGui::Button("Export PLY / TUM / landmark map",{-1,0}))request({{"action","mapping_export"}});
  Muted("ORB + depth + PnP; meters. No loop closure or automatic relocalization.");
  ImGui::SetNextItemWidth(90);ImGui::InputInt("Query frame",&u.localization_frame);u.localization_frame=std::max(0,u.localization_frame);
  ImGui::SetNextItemWidth(-1);ImGui::InputTextWithHint("##LandmarkMap","Saved map folder (blank: current map)",u.landmark_map,sizeof(u.landmark_map));
  if(ImGui::Button("Locate image in landmark map",{-1,0}))request({{"action","localize"},{"index",u.localization_frame},{"map_path",u.landmark_map}});
  ImGui::SeparatorText("2D occupancy & planning");
  if(ImGui::Button("Generated grid example",{-1,0}))request({{"action","grid_demo"}});
  if(ImGui::Button("Open ROS map YAML",{-1,0})&&u.work_path[0])request({{"action","grid_open"},{"path",u.work_path}});
  ImGui::SetNextItemWidth(-1);ImGui::InputFloat2("Start [m]",u.start_xy);
  ImGui::SetNextItemWidth(-1);ImGui::InputFloat2("Goal [m]",u.goal_xy);
  ImGui::SetNextItemWidth(80);ImGui::InputFloat("Robot radius [m]",&u.inflation_m,.05f);u.inflation_m=std::clamp(u.inflation_m,0.f,5.f);
  if(ImGui::Button("Preview A* route",{-1,0}))request({{"action","plan"},{"start",{u.start_xy[0],u.start_xy[1]}},{"goal",{u.goal_xy[0],u.goal_xy[1]}},{"inflation_m",u.inflation_m}});
  if(ImGui::Button("Export Nav2 PGM / YAML",{-1,0}))request({{"action","grid_export"}});
  Muted("Unknown cells block the path. Grid creation requires metric depth, gravity alignment and a known floor.");
  Muted("Offline path preview; robot commands are not sent.");
  ImGui::SeparatorText("LiDAR teacher projection");
  ImGui::SetNextItemWidth(-1);ImGui::InputTextWithHint("##TeacherCamera","Calibrated camera JSON",u.teacher_camera,sizeof(u.teacher_camera));
  if(ImGui::Button("Project teacher boxes",{-1,0})&&u.teacher_camera[0])request({{"action","teacher_project"},{"path",u.teacher_camera}});
  if(ImGui::Button("Export unreviewed candidates",{-1,0}))request({{"action","teacher_export"}});
  Muted("Requires imported teacher predictions, camera calibration and verified geometry. Candidates remain unreviewed.");
  ImGui::SeparatorText("Export folder");
  ImGui::SetNextItemWidth(-1);ImGui::InputTextWithHint("##WorkbenchExports","Default: .cache/exports",u.export_folder,sizeof(u.export_folder));
  ImGui::EndDisabled();ImGui::EndChild();
  ImGui::TableNextColumn();ImGui::BeginChild("WorkbenchScene",{0,0},true);
  Text("3D SCENE  /  "+Field(workspace.value("primitives",Json::object()),"frame_id","no scene"));
  if(u.work_built!=s.workspace_revision) {
    u.work_scene={};u.work_scene.revision=++u.mesh_revision;
    const auto primitives=workspace.value("primitives",Json::object());
    auto color=[](const Json&item){const auto c=item.value("color_rgb",Json::array({70,190,240}));
      return Color{c.at(0).get<float>()/255,c.at(1).get<float>()/255,c.at(2).get<float>()/255,1};};
    for(const auto&line:primitives.value("lines",Json::array()))Line(u.work_scene,Position(line.at("start")),Position(line.at("end")),color(line));
    for(const auto&point:primitives.value("points",Json::array()))u.work_scene.points.push_back(V(Position(point.at("position")),color(point)));
    const int edges[][2]={{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}};
    for(const auto&box:primitives.value("boxes",Json::array()))if(box.contains("corners"))
      for(const auto&edge:edges)Line(u.work_scene,Position(box.at("corners").at(edge[0])),Position(box.at("corners").at(edge[1])),color(box));
    Vec3 lo{},hi{};bool any=false;
    auto bounds=[&](const std::vector<Vertex>&v){for(const auto&p:v){Vec3 q{p.x,p.y,p.z};if(!any){lo=hi=q;any=true;}
      lo={std::min(lo.x,q.x),std::min(lo.y,q.y),std::min(lo.z,q.z)};hi={std::max(hi.x,q.x),std::max(hi.y,q.y),std::max(hi.z,q.z)};}};
    bounds(u.work_scene.lines);bounds(u.work_scene.points);
    if(any){u.work_camera.target=Scale(Add(lo,hi),.5);u.work_camera.distance=float(std::max({hi.x-lo.x,hi.y-lo.y,hi.z-lo.z,1.})*1.25);}
    u.work_built=s.workspace_revision;
  }
  if(ImGui::Button(u.work_camera.top?"Perspective":"Top view"))u.work_camera.top=!u.work_camera.top;
  ImGui::SameLine();Muted("Drag to orbit / pan, wheel to zoom");
  auto area=ImGui::GetContentRegionAvail();area.y=std::max(100.f,area.y-38);
  const auto io=ImGui::GetIO();const auto texture=renderer.Draw(u.work_scene,u.work_camera,int(area.x*io.DisplayFramebufferScale.x),int(area.y*io.DisplayFramebufferScale.y));
  ImGui::Image(ImTextureID(texture.handle),area,{0,1},{1,0});
  if(ImGui::IsItemHovered()) {
    if(ImGui::IsMouseDragging(ImGuiMouseButton_Left)){u.work_camera.yaw-=io.MouseDelta.x*.006f;u.work_camera.pitch=std::clamp(u.work_camera.pitch+io.MouseDelta.y*.006f,.08f,1.5f);}
    if(ImGui::IsMouseDragging(ImGuiMouseButton_Right)){u.work_camera.target.x+=io.MouseDelta.y*u.work_camera.distance*.002;u.work_camera.target.y+=io.MouseDelta.x*u.work_camera.distance*.002;}
    u.work_camera.distance=std::clamp(u.work_camera.distance*std::pow(.9f,io.MouseWheel),.3f,2000.f);
  }
  Muted("Metric geometry / occupancy shown as voxel centers.");ImGui::EndChild();
  ImGui::TableNextColumn();ImGui::BeginChild("WorkbenchReport",{0,0},true);
  const auto report = workspace.find("report");
  if (kind == "rgbd_mapping" && report != workspace.end()) {
    ImGui::SeparatorText("RGB-D map");
    ImGui::Text("Poses: %d / %d    Map points: %d", report->value("accepted_poses", 0),
                report->value("processed_frames", 0), report->value("cloud_points", 0));
    const auto localization = report->find("localization");
    if (localization != report->end()) {
      const int frame = localization->value("query_frame", 0);
      if (localization->value("pose_valid", false)) {
        ImGui::Text("Frame %d localized    %d inlier matches", frame, localization->value("inliers", 0));
        ImGui::Text("Reprojection error: %.2f px", localization->value("reprojection_rmse_px", 0.));
      } else {
        ImGui::TextWrapped("Frame %d could not be localized (%s).", frame,
                           Field(*localization, "status", "no estimate").c_str());
      }
    }
  } else Text("IMAGE / GRID / RESULT");
  if(u.work_image.handle){const float width=ImGui::GetContentRegionAvail().x;
    ImGui::Image(ImTextureID(u.work_image.handle),{width,width*u.work_image.height/u.work_image.width});}
  if (report != workspace.end()) {
    if (kind != "rgbd_mapping" || ImGui::CollapsingHeader("Mapping details"))
      ImGui::TextWrapped("%s", report->dump(2).c_str());
  }
  else Muted("Choose a scene, RGB-D dataset or generated grid example.");
  ImGui::EndChild();ImGui::EndTable();
}
enum CatalogTask {
  AllTasks, OdometryTask, Detection2DTask, Detection3DTask, TrackingTask, SegmentationTask,
  LaneTask, DepthTask, MappingTask, SurroundTask, OtherTask,
};
constexpr const char* catalog_tasks[] = {
  "All tasks", "Odometry & SLAM", "2D object detection", "3D object detection", "Object tracking",
  "Segmentation", "Lanes & drivable area", "Depth & 3D geometry", "BEV, mapping & planning",
  "Surround view", "Other",
};

CatalogTask GetCatalogTask(const std::string& task) {
  if (task == "slam" || task.find("odometry") != std::string::npos) return OdometryTask;
  if (task == "object_detection_2d") return Detection2DTask;
  if (task.rfind("object_detection_", 0) == 0) return Detection3DTask;
  if (task.find("segmentation") != std::string::npos) return SegmentationTask;
  if (task.find("tracking") != std::string::npos) return TrackingTask;
  if (task.find("lane") != std::string::npos) return LaneTask;
  if (task.find("depth") != std::string::npos) return DepthTask;
  if (task.find("surround") != std::string::npos) return SurroundTask;
  if (task.find("bev") != std::string::npos || task.find("occupancy") != std::string::npos ||
      task.find("mapping") != std::string::npos || task.find("planning") != std::string::npos) return MappingTask;
  return OtherTask;
}

enum CatalogAvailability { AnyAvailability, BuiltIn, Adapter, ExternalEngine, ImportOnly, ResearchReference };
const struct {
  const char* label;
  const char* description;
  ImVec4 color;
} catalog_availability[] = {
  {"Any status", "", {}},
  {"Built in", "Runs inside Vision Studio.", {.38f,.87f,.62f,1}},
  {"Adapter", "Model integration is available. Check the runtime and weights in Models.", {.41f,.76f,.96f,1}},
  {"External", "Requires a separate engine and its own setup.", {1,.73f,.42f,1}},
  {"Import only", "View a trajectory computed elsewhere from a TUM pose file.", {.76f,.68f,.96f,1}},
  {"Research", "Paper and code reference.", {.65f,.70f,.78f,1}},
};

CatalogAvailability GetCatalogAvailability(const Json& entry) {
  const auto runtime = Field(entry, "runtime");
  const auto status = Field(entry, "status");
  if (runtime == "builtin" || status == "builtin") return BuiltIn;
  if (runtime == "external") return ExternalEngine;
  if (runtime == "import") return ImportOnly;
  if (status == "adapter_example") return Adapter;
  return ResearchReference;
}

std::string CatalogSearchText(std::string text) {
  std::replace(text.begin(), text.end(), '_', ' ');
  std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  return text;
}

void CatalogDetails(Ui& u, const Json& entry) {
  ImGui::TextWrapped("%s", Field(entry, "name").c_str());
  const auto availability = GetCatalogAvailability(entry);
  const auto& status = catalog_availability[availability];
  ImGui::TextColored(status.color, "%s", status.label);
  Muted(status.description);
  const auto id = Field(entry, "id");
  if (id == "orb_vo" || id == "klt_vo" || availability == ImportOnly) {
    if (ImGui::Button("Open Odometry / SLAM")) {
      if (id == "orb_vo" || id == "klt_vo") u.method = id == "klt_vo";
      u.page = 1;
    }
  } else if (availability == Adapter && ImGui::Button("Check model in Models")) {
    u.wanted_model = id;
    u.page = 5;
  }

  ImGui::SeparatorText("Task");
  const auto task = Field(entry, "task", Field(entry, "kind"));
  Text(catalog_tasks[GetCatalogTask(task)]);
  auto task_detail = task;
  std::replace(task_detail.begin(), task_detail.end(), '_', ' ');
  if (!task_detail.empty()) Muted(task_detail == "slam" ? "SLAM" : task_detail);

  if (entry.contains("notes")) {
    ImGui::SeparatorText("Notes");
    const auto& notes = entry.at("notes");
    if (notes.is_array()) {
      for (const auto& note : notes) {
        if (!note.is_string()) continue;
        ImGui::Bullet();
        ImGui::TextWrapped("%s", note.get_ref<const std::string&>().c_str());
      }
    } else ImGui::TextWrapped("%s", Field(entry, "notes").c_str());
  }
  if (entry.contains("sensors")) Muted("Inputs: " + Field(entry, "sensors"));
  if (entry.contains("license")) Muted("License: " + Field(entry, "license"));
  if (entry.contains("weights")) {
    ImGui::SeparatorText("Weights");
    ImGui::TextWrapped("%s", entry.at("weights").dump(2).c_str());
  }
  const char* keys[] = {"paper_url", "code_url", "upstream"};
  const char* labels[] = {"Copy paper link", "Copy code link", "Copy upstream link"};
  bool show_links = false;
  for (int i = 0; i < 3; ++i) {
    const auto url = Field(entry, keys[i]);
    if (url.empty()) continue;
    if (!show_links) ImGui::SeparatorText("Sources");
    show_links = true;
    if (ImGui::Button(labels[i])) ImGui::SetClipboardText(url.c_str());
    ImGui::SetItemTooltip("%s", url.c_str());
  }
}

void Research(Ui& u, const std::vector<Json>& catalog) {
  const float width = ImGui::GetContentRegionAvail().x;
  ImGui::SetNextItemWidth(std::min(390.f, width));
  ImGui::InputTextWithHint("##ResearchFilter", "Search algorithms", u.filter, sizeof(u.filter));
  if (width >= 800.f) ImGui::SameLine();
  ImGui::SetNextItemWidth(std::min(215.f, width));
  ImGui::Combo("##CatalogTask", &u.catalog_task, catalog_tasks, static_cast<int>(std::size(catalog_tasks)));
  if (width >= 410.f) ImGui::SameLine();
  ImGui::SetNextItemWidth(std::min(170.f, width));
  if (ImGui::BeginCombo("##CatalogAvailability", catalog_availability[u.catalog_availability].label)) {
    for (int i = 0; i < static_cast<int>(std::size(catalog_availability)); ++i) {
      const bool selected = u.catalog_availability == i;
      if (ImGui::Selectable(catalog_availability[i].label, selected)) u.catalog_availability = i;
      if (selected) ImGui::SetItemDefaultFocus();
    }
    ImGui::EndCombo();
  }

  const auto query = CatalogSearchText(u.filter);
  std::array<std::vector<int>, std::size(catalog_tasks)> groups;
  bool selection_visible = false;
  int first_match = -1;
  for (int i = 0; i < static_cast<int>(catalog.size()); ++i) {
    const auto& entry = catalog[i];
    const auto task = Field(entry, "task", Field(entry, "kind"));
    const auto group = GetCatalogTask(task);
    const auto availability = GetCatalogAvailability(entry);
    if (u.catalog_task != AllTasks && group != u.catalog_task) continue;
    if (u.catalog_availability != AnyAvailability && availability != u.catalog_availability) continue;
    if (!query.empty()) {
      const auto text = CatalogSearchText(Field(entry, "name") + " " + task + " " +
        catalog_tasks[group] + " " + catalog_availability[availability].label);
      if (text.find(query) == std::string::npos) continue;
    }
    groups[group].push_back(i);
    if (first_match < 0) first_match = i;
    if (u.catalog_selection == i) selection_visible = true;
  }
  if (first_match < 0) {
    Muted(catalog.empty() ? "No algorithms are available." : "No algorithms match these filters.");
    if (!catalog.empty() && ImGui::Button("Clear filters")) {
      u.filter[0] = '\0';
      u.catalog_task = AllTasks;
      u.catalog_availability = AnyAvailability;
    }
    return;
  }
  if (!selection_visible) u.catalog_selection = first_match;

  if (!ImGui::BeginTable("ResearchColumns", 2, ImGuiTableFlags_Resizable)) return;
  ImGui::TableSetupColumn("Catalog", ImGuiTableColumnFlags_WidthFixed, std::min(430.f, width * .5f));
  ImGui::TableSetupColumn("Details");
  ImGui::TableNextColumn();
  ImGui::BeginChild("ResearchList", {0, 0}, ImGuiChildFlags_Borders,
                    ImGuiWindowFlags_AlwaysVerticalScrollbar);
  const bool filtered = !query.empty() || u.catalog_task != AllTasks || u.catalog_availability != AnyAvailability;
  ImGui::PushID(filtered ? "filtered" : "all");
  for (int group = 1; group < static_cast<int>(groups.size()); ++group) {
    const auto& rows = groups[group];
    if (rows.empty()) continue;
    ImGui::PushID(group);
    const auto heading = std::string(catalog_tasks[group]) + "  (" + std::to_string(rows.size()) + ")###task";
    const bool default_open = filtered || group == OdometryTask;
    if (ImGui::CollapsingHeader(heading.c_str(), default_open ? ImGuiTreeNodeFlags_DefaultOpen : 0) &&
        ImGui::BeginTable("Entries", 2, ImGuiTableFlags_SizingStretchProp)) {
      ImGui::TableSetupColumn("Algorithm", ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableSetupColumn("Status", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("Import only").x);
      for (const int index : rows) {
        const auto& entry = catalog[index];
        const auto& availability = catalog_availability[GetCatalogAvailability(entry)];
        const auto name = Field(entry, "name");
        ImGui::PushID(index);
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        if (ImGui::Selectable(name.c_str(), u.catalog_selection == index, ImGuiSelectableFlags_SpanAllColumns))
          u.catalog_selection = index;
        ImGui::SetItemTooltip("%s", name.c_str());
        ImGui::TableSetColumnIndex(1);
        ImGui::TextColored(availability.color, "%s", availability.label);
        ImGui::PopID();
      }
      ImGui::EndTable();
    }
    ImGui::PopID();
  }
  ImGui::PopID();
  ImGui::EndChild();
  ImGui::TableNextColumn();
  ImGui::BeginChild("ResearchDetails", {0, 0}, true);
  CatalogDetails(u, catalog[u.catalog_selection]);
  ImGui::EndChild();
  ImGui::EndTable();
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
void DatasetLibrary(Ui&u,Backend&backend,const Snapshot&s,StudioSettings&settings,DatasetDownload&downloader,
                    const DatasetDownloadSnapshot&download,const std::vector<Json>&datasets) {
  ImGui::SeparatorText("Datasets");
  const float width = ImGui::GetContentRegionAvail().x;
  if (ImGui::Button("Open local data")) ImGui::OpenPopup("Import dataset");
  if (width >= 275.f) ImGui::SameLine();
  if (ImGui::Button("Storage settings")) ImGui::OpenPopup("Dataset storage settings");
  const float popup_width = std::min(500.f, width);
  ImGui::SetNextWindowSize({popup_width, 0}, ImGuiCond_Appearing);
  if (ImGui::BeginPopup("Import dataset")) {
    if (OpenCameraInput(u, backend, s, u.import_path, "Paste an existing dataset path")) {
      u.page = u.dataset_open_page;
      ImGui::CloseCurrentPopup();
    }
    if (!settings.recent.empty() && ImGui::TreeNode("Recent datasets")) {
      for (const auto& recent : settings.recent) {
        const auto path = Field(recent, "path");
        ImGui::PushID(path.c_str());
        ImGui::BeginDisabled(s.busy);
        if (ImGui::Selectable(std::filesystem::u8path(path).filename().u8string().c_str())) {
          u.playing = false;
          backend.Open(path);
          u.page = u.dataset_open_page;
          ImGui::CloseCurrentPopup();
        }
        ImGui::EndDisabled();
        ImGui::SetItemTooltip("%s", path.c_str());
        ImGui::PopID();
      }
      ImGui::TreePop();
    }
    ImGui::EndPopup();
  }
  ImGui::SetNextWindowSize({popup_width, 0}, ImGuiCond_Appearing);
  if (ImGui::BeginPopup("Dataset storage settings")) {
    ImGui::BeginDisabled(download.active);
    ImGui::SetNextItemWidth(std::min(480.f, ImGui::GetContentRegionAvail().x));
    ImGui::InputTextWithHint("##DatasetFolder", "Dataset storage folder", u.dataset_folder, sizeof(u.dataset_folder));
    ImGui::SetNextItemWidth(120);
    ImGui::InputInt("Download limit [MB]", &u.download_budget_mb);
    u.download_budget_mb = std::clamp(u.download_budget_mb, 1, 250);
    // A budget edit takes effect immediately, while the folder is committed by Save.
    if (ImGui::IsItemDeactivatedAfterEdit()) {
      settings.download_max_bytes = std::uint64_t(u.download_budget_mb) * 1'000'000;
      try { settings.Save(); u.settings_error.clear(); }
      catch (const std::exception& error) { u.settings_error = error.what(); }
    }
    if (ImGui::Button("Save storage settings")) {
      try { SaveDatasetStorage(u, settings); }
      catch (const std::exception& error) { u.settings_error = error.what(); }
    }
    ImGui::EndDisabled();
    if (ImGui::Checkbox("Open dataset when ready", &settings.open_after_download)) {
      try { settings.Save(); u.settings_error.clear(); }
      catch (const std::exception& error) { u.settings_error = error.what(); }
    }
    if (ImGui::Button("Refresh local samples")) RefreshLocalSamples(u, settings, datasets);
    ImGui::EndPopup();
  }
  if (!u.settings_error.empty()) ImGui::TextWrapped("%s", u.settings_error.c_str());
  if (datasets.empty()) { Muted("No sample datasets are available."); return; }
  if (u.local_samples.size() != datasets.size()) RefreshLocalSamples(u, settings, datasets);
  if(ImGui::BeginTable("DatasetColumns",2,ImGuiTableFlags_Resizable)) {
    ImGui::TableSetupColumn("Datasets",ImGuiTableColumnFlags_WidthFixed,std::min(430.f, width * .5f));
    ImGui::TableSetupColumn("Details");
    ImGui::TableNextColumn();ImGui::BeginChild("DatasetList",{0,0},true);
    if (ImGui::BeginTable("DatasetRows", 2, ImGuiTableFlags_SizingStretchProp)) {
      ImGui::TableSetupColumn("Dataset", ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableSetupColumn("Status", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("Downloading").x);
      for (int i = 0; i < static_cast<int>(datasets.size()); ++i) {
        const auto& entry = datasets[i];
        const auto name = Field(entry, "name");
        ImGui::PushID(i);
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        if (ImGui::Selectable(name.c_str(), u.dataset_selection == i, ImGuiSelectableFlags_SpanAllColumns))
          u.dataset_selection = i;
        ImGui::SetItemTooltip("%s", name.c_str());
        ImGui::TableSetColumnIndex(1);
        if (download.active && Field(entry, "id") == download.dataset_id)
          ImGui::TextColored({.41f,.76f,.96f,1}, "Downloading");
        else if (u.local_samples[i]) ImGui::TextColored({.38f,.87f,.62f,1}, "Ready");
        else ImGui::TextDisabled("%s", entry.contains("sampler") ? "Sample" : "Reference");
        ImGui::PopID();
      }
      ImGui::EndTable();
    }
    ImGui::EndChild();ImGui::TableNextColumn();ImGui::BeginChild("DatasetDetails",{0,0},true);
    const int selected = std::clamp(u.dataset_selection, 0, static_cast<int>(datasets.size()) - 1);
    const auto& e = datasets[selected];
    const bool same_download = Field(e, "id") == download.dataset_id;
    const auto path=CachedDatasetPath(settings.dataset_cache,e);
    const bool available=u.local_samples[selected];
    ImGui::TextWrapped("%s", Field(e, "name").c_str());
    ImGui::Spacing();
    if(available) {
      ImGui::BeginDisabled(s.busy);
      if(ImGui::Button("Open local sample")) {
        if(LocalSampleReadyAt(path,e)){u.playing=false;backend.Open(path.u8string());u.page=u.dataset_open_page;}
        else u.local_samples[selected]=false;
      }
      ImGui::EndDisabled();
    } else if (e.contains("sampler")) {
      ImGui::BeginDisabled(download.active);
      if(ImGui::Button(settings.open_after_download ? "Download and open" : "Download sample"))
        StartCatalogDownload(u, downloader, settings, e, settings.open_after_download ? u.dataset_open_page : -1);
      ImGui::EndDisabled();
      if(e.contains("download_estimate_bytes"))
        ImGui::TextDisabled("Approx. %.1f MB", e.at("download_estimate_bytes").get<double>() / 1e6);
    } else {
      Muted("Open the dataset from its official source, then use Open local data.");
    }
    if (same_download || download.active) DrawDownloadProgress(download, downloader);
    ImGui::Spacing();
    if (ImGui::CollapsingHeader("Dataset details")) {
      Text("Format: "+Field(e,"format"));
      Text("Task: "+Field(e,"task"));
      if(e.contains("sensors"))ImGui::TextWrapped("Sensors: %s",Field(e,"sensors").c_str());
      if(e.contains("license"))ImGui::TextWrapped("License: %s",Field(e,"license").c_str());
      if(e.contains("notes"))ImGui::TextWrapped("%s",Field(e,"notes").c_str());
      if (available) {
        ImGui::TextWrapped("%s", path.u8string().c_str());
        if (e.contains("sampler")) {
          ImGui::BeginDisabled(download.active);
          if (ImGui::Button("Verify cached dataset")) StartCatalogDownload(u, downloader, settings, e, -1);
          ImGui::EndDisabled();
        }
      }
      if (!Field(e, "homepage").empty()) {
        ImGui::TextWrapped("%s", Field(e,"homepage").c_str());
        if(ImGui::Button("Copy source URL"))ImGui::SetClipboardText(Field(e,"homepage").c_str());
      }
    }
    ImGui::EndChild();ImGui::EndTable();
  }
}
void Models(Ui&u,Backend&backend,const Snapshot&s) {
  ImGui::SeparatorText("Models");
  ImGui::BeginDisabled(s.busy);
  if(ImGui::Button("Refresh model status"))backend.Models();
  ImGui::EndDisabled();
  if(s.models.empty()){Muted("Checking model weights and optional runtimes...");return;}
  if(!u.wanted_model.empty()) {
    for(std::size_t i=0;i<s.models.size();++i)if(Field(s.models.at(i),"model")==u.wanted_model)u.model_selection=int(i);
    u.wanted_model.clear();
  }
  if(ImGui::BeginTable("ModelColumns",2,ImGuiTableFlags_Resizable)) {
    ImGui::TableSetupColumn("Models",ImGuiTableColumnFlags_WidthFixed,340);ImGui::TableSetupColumn("Details");
    ImGui::TableNextColumn();ImGui::BeginChild("ModelsList",{0,0},true);
    for(std::size_t i=0;i<s.models.size();++i) {
      const auto&entry=s.models.at(i);
      if(ImGui::Selectable((Field(entry,"name")+"##"+Field(entry,"model")).c_str(),u.model_selection==int(i)))u.model_selection=int(i);
    }
    ImGui::EndChild();ImGui::TableNextColumn();ImGui::BeginChild("ModelDetails",{0,0},true);
    const auto&entry=s.models.at(std::clamp(u.model_selection,0,int(s.models.size()-1)));
    ImGui::TextWrapped("%s", Field(entry,"name").c_str());
    ImGui::Text("Weights: %.2f MB",entry.value("download_bytes",0.)/1e6);
    if(entry.value("installed",false))ImGui::TextColored({.38f,.87f,.62f,1},"Weights verified");
    else Muted("Weights are missing or did not pass verification.");
    ImGui::BeginDisabled(s.busy);
    if(ImGui::Button(entry.value("installed",false)?"Verify model weights":"Install model weights"))
      backend.InstallModel(Field(entry,"model"));
    ImGui::EndDisabled();
    const bool avm_input=Field(s.source,"dataset_format")=="surround_avm";
    ImGui::BeginDisabled(s.busy||!entry.value("available",false)||s.source.empty()||avm_input);
    if(ImGui::Button("Use model in perception")){u.SelectModel(Field(entry,"model"));u.playing=false;u.page=0;}
    ImGui::EndDisabled();
    if(entry.contains("missing_dependencies")&&!entry.at("missing_dependencies").empty()) {
      ImGui::TextWrapped("Additional runtime required: %s",entry.at("missing_dependencies").dump().c_str());
      if(ImGui::Button("Copy optional runtime setup"))ImGui::SetClipboardText("python3 -m pip install -r requirements-models.txt");
    }
    if(entry.contains("provider"))Muted("Runtime: "+Field(entry,"provider"));
    if(entry.contains("preprocessing"))ImGui::TextWrapped("Input: %s",Field(entry,"preprocessing").c_str());
    ImGui::SeparatorText("Task");
    ImGui::TextWrapped("%s",Field(entry,"task").c_str());
    ImGui::TextWrapped("%s",Field(entry,"class_scope").c_str());
    if(ImGui::CollapsingHeader("License and source")) {
      ImGui::TextWrapped("%s",Field(entry,"license").c_str());
      ImGui::TextWrapped("%s",Field(entry,"upstream").c_str());
      if(ImGui::Button("Copy model source"))ImGui::SetClipboardText(Field(entry,"upstream").c_str());
    }
    if(avm_input)Muted("Open an individual camera image for 2D perception. AVM is a ground-plane composite.");
    ImGui::Separator();Muted("2D detectors output pixel boxes. Segmentation outputs image labels. Neither produces metric 3D distance by itself.");
    ImGui::EndChild();ImGui::EndTable();
  }
}
void Reports(const Snapshot&s,Backend&backend) {
  Text("Saved experiments / native trajectory units");
  for(std::size_t i=0;i<s.runs->size();++i) {
    const auto&r=s.runs->at(i);ImGui::PushID(int(i));ImGui::SeparatorText(r.name.c_str());
    ImGui::Text("%zu poses  |  %s  |  %s",r.positions->size(),r.units.c_str(),r.complete?"complete":"partial / running");
    if(r.kind=="vo")ImGui::Text("Accepted %d  |  unavailable %d  |  VO compute avg %.2f ms",r.accepted,r.lost,r.mean_ms);
    else Muted(r.kind=="alignment"?"Offline aligned positions / see comparison report":"Imported pose rows / no native VO compute measurement");
    if(!r.path.empty()){ImGui::TextWrapped("%s",r.path.c_str());if(ImGui::Button("Copy run path"))ImGui::SetClipboardText(r.path.c_str());}
    ImGui::PopID();
  }
  if(!s.alignment.empty()){ImGui::SeparatorText("Explicit offline alignment");ImGui::TextWrapped("%s",s.alignment.dump(2).c_str());}
  ImGui::BeginDisabled(s.busy||s.runs->empty()||!s.source.value("synthetic",false));
  if(ImGui::Button("Align latest VO to synthetic GT (Sim3)"))backend.AlignDemo();
  ImGui::EndDisabled();
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
  try {
#ifndef _WIN32
    std::signal(SIGPIPE,SIG_IGN);
#endif
    std::string input,scenario="drive",auto_vo,screenshot,initial_view="rgb",initial_model="annotation",dataset_cache_arg,download_dataset,scene_input,rgbd_input,tracker_method="off";
    int quit_after=0,start_frame=0,run_frames=100,preview_width=960,download_limit_mb=0,map_frames=4,localize_index=-1;
    bool odometry=false,library=false,dataset_library=false,model_library=false,surround=false,explicit_demo=false,workbench=false,nav_demo=false,runtime_check=false;
    const auto argument = [&](int index) { return std::filesystem::path(argv[index]).u8string(); };
    for(int i=1;i<argc;++i) {
      const auto a=argument(i);auto value=[&]{if(i+1>=argc)throw std::runtime_error("Missing argument after "+a);return argument(++i);};
      if(a=="--help"){std::cout<<"vision_studio [--version] [--runtime-check] [--demo] [--input PATH] [--scenario drive|lead_departure|rear_approach] [--frame N] [--auto-vo orb_vo|klt_vo] [--frames N] [--view workbench|surround|odometry|motion|quality|stereo|segmentation|detection|rgb|library|datasets|models] [--preview-width 320..1920] [--model MODEL_ID] [--tracker2d off|iou|kalman_iou] [--scene PATH] [--map-rgbd PATH --map-frames N --localize-frame N] [--nav-demo] [--download-dataset ID] [--dataset-cache PATH] [--download-max-mb 1..250] [--screenshot PATH.ppm] [--quit-after N]\n";return 0;}
      if(a=="--version"){std::cout<<"Vision Studio " STUDIO_VERSION "\n";return 0;}
      if(a=="--runtime-check"){runtime_check=true;continue;}
      if(a=="--input")input=value();else if(a=="--scenario")scenario=value();else if(a=="--frame")start_frame=std::stoi(value());
      else if(a=="--auto-vo")auto_vo=value();else if(a=="--frames")run_frames=std::max(2,std::stoi(value()));
      else if(a=="--view"){auto v=value();odometry=v=="odometry";library=v=="library";dataset_library=v=="datasets";model_library=v=="models";surround=v=="surround";workbench=v=="workbench";initial_view=surround?"surround":v=="segmentation"||v=="detection"||v=="motion"||v=="quality"||v=="stereo"?v:"rgb";}
      else if(a=="--preview-width")preview_width=std::clamp(std::stoi(value()),320,1920);
      else if(a=="--segmentation-model"||a=="--model")initial_model=value();
      else if(a=="--download-dataset")download_dataset=value();
      else if(a=="--dataset-cache")dataset_cache_arg=value();
      else if(a=="--download-max-mb")download_limit_mb=std::clamp(std::stoi(value()),1,250);
      else if(a=="--scene")scene_input=value();else if(a=="--map-rgbd")rgbd_input=value();
      else if(a=="--map-frames")map_frames=std::clamp(std::stoi(value()),2,500);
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
#ifdef _WIN32
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
#endif
    GLFWwindow*window=glfwCreateWindow(1540,920,"Vision Studio",nullptr,nullptr);
    if(!window){glfwTerminate();throw std::runtime_error("Cannot create OpenGL 3.2 window");}
#ifdef _WIN32
    FitWindowToDesktop(window);
    glfwShowWindow(window);
#endif
    glfwMakeContextCurrent(window);glfwSwapInterval(1);
    auto renderer=CreateOpenGLRenderer();
    IMGUI_CHECKVERSION();ImGui::CreateContext();auto&io=ImGui::GetIO();io.ConfigFlags|=ImGuiConfigFlags_NavEnableKeyboard;
    static const ImWchar text_ranges[]={0x0020,0x00FF,0x2000,0x206F,0};
    for(const auto&font:{"/System/Library/Fonts/Supplemental/Arial.ttf","C:/Windows/Fonts/segoeui.ttf","/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"}) {
      if(std::filesystem::exists(font)){io.Fonts->AddFontFromFileTTF(font,16.f,nullptr,text_ranges);break;}
    }
#ifdef _WIN32
    const auto korean_font = EnvironmentPath("WINDIR") / "Fonts" / "malgun.ttf";
    if (std::filesystem::is_regular_file(korean_font)) {
      if (io.Fonts->Fonts.empty()) io.Fonts->AddFontDefault();
      ImFontConfig fallback;
      fallback.MergeMode = true;
      io.Fonts->AddFontFromFileTTF(korean_font.u8string().c_str(), 16.f, &fallback,
                                  io.Fonts->GetGlyphRangesKorean());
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
    if(input.empty()&&!explicit_demo&&download_dataset.empty()&&!settings.last_dataset.empty()&&
      std::filesystem::exists(std::filesystem::u8path(settings.last_dataset)))input=settings.last_dataset;
    Backend backend(root,paths.python,paths.state);backend.Open(input,scenario);
    DatasetDownload downloader(root,paths.python,{},paths.state);
    glfwSetWindowUserPointer(window,&backend);
    glfwSetDropCallback(window,[](GLFWwindow*w,int count,const char**paths){if(count>0)static_cast<Backend*>(glfwGetWindowUserPointer(w))->Open(paths[0]);});
    auto catalog=Catalog(root);auto datasets=Datasets(root);Ui u;u.page=workbench?7:surround?6:model_library?5:dataset_library?4:library?2:odometry?1:0;u.preview_width=preview_width;
    u.dataset_open_page = odometry ? 1 : 0;
    std::snprintf(u.work_path,sizeof(u.work_path),"%s",(!rgbd_input.empty()?rgbd_input:!scene_input.empty()?scene_input:(settings.dataset_cache/"redwood_rgbd").u8string()).c_str());
    std::snprintf(u.dataset_folder,sizeof(u.dataset_folder),"%s",settings.dataset_cache.u8string().c_str());
    u.download_budget_mb=int(settings.download_max_bytes/1'000'000);u.settings_error=settings.warning;
    for(std::size_t i=0;i<datasets.size();++i)if(datasets[i].value("default_dataset",false))u.dataset_selection=int(i);
    if(!download_dataset.empty()) {
      const auto entry=std::find_if(datasets.begin(),datasets.end(),[&](const Json&e){return Field(e,"id")==download_dataset&&e.contains("sampler");});
      if(entry==datasets.end())throw std::runtime_error("Dataset has no automatic downloader: "+download_dataset);
      u.dataset_selection=int(entry-datasets.begin());
      u.page = surround ? 6 : 4;
      StartCatalogDownload(u, downloader, settings, *entry, surround ? 6 : u.dataset_open_page);
      if (!u.settings_error.empty()) throw std::runtime_error(u.settings_error);
    }
    u.view=surround?3:initial_view=="segmentation"?1:initial_view=="detection"?2:initial_view=="motion"?4:initial_view=="quality"?5:initial_view=="stereo"?6:0;
    u.flow_method=initial_model=="flow_dis";u.tracker_2d=tracker_method=="kalman_iou"?2:tracker_method=="iou"?1:0;
    u.mapping_frames=map_frames;if(localize_index>=0)u.localization_frame=localize_index;
    u.avm_mode=initial_model=="avm_feather_gain"?1:initial_model=="avm_hard"?2:initial_model=="avm_coverage"?3:initial_model=="avm_undistorted"?4:0;
    u.model=initial_model=="pphumanseg"?1:initial_model=="deeplabv3_mobilenet"?2:initial_model=="segformer_b0_cityscapes"?3:initial_model=="twinlitenet"?4:0;
    u.detector=initial_model=="yolox_s";u.limit=run_frames;
    if(model_library)u.wanted_model=initial_model;
    u.scenario=scenario=="lead_departure"?1:scenario=="rear_approach"?2:0;
    if(u.scenario==2)u.perception_camera.target={-8,0,0};
    bool frame_requested=false,vo_requested=false,work_requested=false;int ready_frames=0;const double opened_at=glfwGetTime();
    const int expected_workspace=!rgbd_input.empty()?1+(localize_index>=0):nav_demo?2:workbench?1:0;
    while(!glfwWindowShouldClose(window)) {
#ifdef _WIN32
      const double frame_started = glfwGetTime();
#endif
      glfwPollEvents();auto state=backend.Get();const auto&s=*state;const auto download=downloader.Get();
      if(u.download_revision!=download.revision) {
        u.download_revision=download.revision;
        if(!download.active) {
          u.local_samples.clear();
          if (download.complete && u.download_open_page >= 0) {
            u.pending_download_open = download.result_path;
            u.pending_dataset_page = u.download_open_page;
          }
          u.download_open_page = -1;
        }
      }
      if(!u.pending_download_open.empty()&&!s.busy) {
        backend.Open(u.pending_download_open.u8string());u.pending_download_open.clear();u.playing=false;u.page=u.pending_dataset_page;
        continue;
      }
      if(!s.busy&&!s.source.empty()&&u.remembered_generation!=s.source_generation) {
        u.remembered_generation=s.source_generation;
        try{settings.Remember(s.source);}catch(const std::exception&e){u.settings_error=e.what();}
      }
      if(!s.source.empty()&&u.seen_generation!=s.source_generation) {
        u.seen_generation=s.source_generation;u.playing=false;u.pending_ticket=0;u.needs_frame=u.view||!u.overlays||u.preview_width!=960;
        if(Field(s.source,"dataset_format")=="surround_avm") {
          u.view=3;u.needs_frame=true;
          if(u.page==0||u.page==1||u.page==6)u.page=6;
        } else if(u.view==3){u.view=0;u.needs_frame=true;if(u.page==6&&!surround)u.page=0;}
      }
      if(u.pending_ticket&&s.frame_ticket>=u.pending_ticket)u.pending_ticket=0;
      if(!s.error.empty()){u.playing=false;u.pending_ticket=0;}
      if(u.page==5&&!u.models_requested){backend.Models();u.models_requested=true;}
      if(!s.busy&&!s.source.empty()&&(download_dataset.empty()||(download.complete&&Field(s.source,"input_path")==download.result_path.u8string()))) {
        if(!frame_requested&&start_frame>0){u.Request(backend,s,std::clamp(start_frame,0,s.source.value("count",1)-1));frame_requested=true;u.needs_frame=false;}
        else if(!vo_requested&&!auto_vo.empty()&&!u.pending_ticket){backend.Run(auto_vo,run_frames,u.View(),u.Model(),u.overlays,u.preview_width,tracker_method);vo_requested=true;u.needs_frame=false;}
        else if(u.needs_frame&&!u.pending_ticket){u.Frame(backend,s);u.needs_frame=false;}
        else if(workbench&&!work_requested&&!u.pending_ticket) {
          work_requested=true;
          if(!rgbd_input.empty()) {
            backend.Workbench({{"action","mapping_run"},{"path",rgbd_input},{"max_frames",map_frames}});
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
      const auto input_path = Field(s.source, "input_path");
      auto input_name = input_path.empty() ? Field(s.source, "name")
        : std::filesystem::u8path(input_path).filename().u8string();
      if (u.page == 7) {
        input_name.clear();
        if (Field(*s.workspace, "kind") == "rgbd_mapping") {
          const auto& source = s.workspace->at("report").at("source");
          input_name = std::filesystem::u8path(Field(source, "manifest")).parent_path().filename().u8string();
        }
      }
      const auto subtitle = input_name.empty()
        ? std::string(u.page == 7 ? "" : "Choose a dataset to get started") : "Input: " + input_name;
      const float header_width = ImGui::GetContentRegionAvail().x;
      Text("VISION STUDIO");
      if (!subtitle.empty()) {
        if (header_width >= 180.f + ImGui::CalcTextSize(subtitle.c_str()).x) ImGui::SameLine(180);
        Muted(subtitle);
      }
      const struct { const char* label; int page; } pages[] = {
        {"Perception", 0}, {"Odometry / SLAM", 1}, {"Surround view", 6}, {"Scene / maps", 7},
        {"Datasets", 4}, {"Models", 5}, {"Algorithm library", 2}, {"Experiments", 3},
      };
      const auto& style = ImGui::GetStyle();
      const float header_right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
      for (std::size_t i = 0; i < std::size(pages); ++i) {
        const auto& tab = pages[i];
        const float button_width = ImGui::CalcTextSize(tab.label).x + 2 * style.FramePadding.x;
        const float spacing = i == 4 ? 2 * style.ItemSpacing.x : style.ItemSpacing.x;
        if (i && ImGui::GetItemRectMax().x + spacing + button_width <= header_right)
          ImGui::SameLine(0, spacing);
        const bool selected=u.page==tab.page;
        if(selected)ImGui::PushStyleColor(ImGuiCol_Button,{.12f,.32f,.4f,1});
        if (ImGui::Button(tab.label)) {
          if (tab.page == 4 && u.page != 4) u.dataset_open_page = u.page == 1 ? 1 : 0;
          u.page = tab.page;
        }
        if(selected)ImGui::PopStyleColor();}
      ImGui::Separator();
      const bool timeline = s.source.value("count", 0) > 1 &&
        (u.page == 0 || u.page == 1 || (u.page == 6 && Field(s.source, "dataset_format") == "surround_avm"));
      const bool download_notice = download.active && u.page != 4 && u.page != 6;
      const float footer = (timeline ? 86.f : 48.f) + (download_notice ? 26.f : 0.f)
        + (s.error.empty() ? 0.f : 26.f);
      const float body = std::max(5.f, ImGui::GetContentRegionAvail().y - footer);
      ImGui::BeginChild("Body",{0,body},false);
      if(u.page==2)Research(u,catalog);
      else if(u.page==3)Reports(s,backend);
      else if(u.page==4)DatasetLibrary(u,backend,s,settings,downloader,download,datasets);
      else if(u.page==5)Models(u,backend,s);
      else if(u.page==6)SurroundPanel(u,backend,s,settings,downloader,download,datasets);
      else if(u.page==7)WorkbenchPanel(u,backend,s,*renderer);
      else {
        const bool show_scene = u.page == 1 || u.view < 4;
        if (ImGui::BeginTable(show_scene ? "Workspace" : "ImageAnalysisWorkspace",
                              show_scene ? 3 : 2, ImGuiTableFlags_Resizable)) {
          ImGui::TableSetupColumn("Controls", ImGuiTableColumnFlags_WidthFixed,
                                  std::clamp(header_width * .24f, 180.f, 280.f));
          ImGui::TableSetupColumn("Camera", ImGuiTableColumnFlags_WidthStretch, 1);
          if (show_scene) ImGui::TableSetupColumn("Scene", ImGuiTableColumnFlags_WidthStretch, 1.15f);
          ImGui::TableNextColumn();
          ImGui::BeginChild("Controls", {0, body - 4}, true);
          Sidebar(u, backend, s);
          ImGui::EndChild();
          ImGui::TableNextColumn();
          // Reserve the gutter so fitting the preview to its width can't toggle vertical overflow.
          ImGui::BeginChild("Camera", {0, body - 4}, ImGuiChildFlags_Borders,
                            ImGuiWindowFlags_AlwaysVerticalScrollbar);
          CameraPanel(u, s);
          ImGui::EndChild();
          if (show_scene) {
            ImGui::TableNextColumn();
            ImGui::BeginChild("Scene", {0, body - 4}, true);
            ScenePanel(u, s, *renderer);
            if (u.page == 1 && !s.busy && s.source.value("synthetic", false) && !s.runs->empty()) {
              if (ImGui::Button("Run explicit Sim3 comparison")) { backend.AlignDemo(); u.metric = true; }
            }
            ImGui::EndChild();
          }
          ImGui::EndTable();
        }
      }
      ImGui::EndChild();
      if (!timeline) u.playing = false;
      if(timeline) {
      ImGui::BeginDisabled(s.busy||s.source.empty());
      ImGui::BeginDisabled(s.source.value("independent_images",false));
      if(ImGui::Button(u.playing?"Pause":"Play")){u.playing=!u.playing;u.last_advance=glfwGetTime();}
      ImGui::EndDisabled();
      ImGui::SameLine();ImGui::SetNextItemWidth(std::max(100.f,ImGui::GetContentRegionAvail().x-160));
      int index=s.index;if(ImGui::SliderInt("##Timeline",&index,0,std::max(0,s.source.value("count",1)-1),"Frame %04d")) {
        u.playing=false;u.Request(backend,s,index);
      }
      ImGui::SameLine();
      if(s.source.value("independent_images",false))Text("no clock");
      else ImGui::Text("%.3f s",s.frame.value("relative_time_s",s.frame.value("timestamp_ns",std::int64_t(0))/1e9));
      ImGui::EndDisabled();
      if(u.playing&&!s.busy&&!u.pending_ticket&&glfwGetTime()-u.last_advance>=1/std::max(1.,s.source.value("fps",10.))) {
        if(s.index+1<s.source.value("count",0))u.Request(backend,s,s.index+1);else u.playing=false;
        u.last_advance=glfwGetTime();
      }
      }
      if(!s.error.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, {1,.48f,.43f,1});
        ImGui::TextWrapped("%s", s.error.c_str());
        ImGui::PopStyleColor();
      } else {
        Muted(s.status);ImGui::SameLine();Muted("| OpenGL / "+std::string(renderer->Device()));
      }
      if(download_notice)ImGui::Text("Dataset %s: %s / %.1f MB",download.dataset_id.c_str(),download.phase.c_str(),download.downloaded_bytes/1e6);
      ImGui::End();
      ImGui::Render();int w=0,h=0;glfwGetFramebufferSize(window,&w,&h);renderer->BeginWindow(w,h);
      ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
      const bool requested_frame_ready=start_frame<=0||s.index==std::clamp(start_frame,0,s.source.value("count",1)-1)||!auto_vo.empty();
      const bool requested_run_ready=auto_vo.empty()||(vo_requested&&!s.runs->empty()&&s.runs->back().complete);
      const bool requested_download_ready=download_dataset.empty()||(download.complete&&!download.active&&
        Field(s.source,"input_path")==download.result_path.u8string());
      if(s.pixels&&!s.busy&&!u.pending_ticket&&!u.needs_frame&&s.error.empty()&&requested_frame_ready&&requested_run_ready&&requested_download_ready&&s.workspace_revision>=std::uint64_t(expected_workspace)&&(!model_library||!s.models.empty()))++ready_frames;else ready_frames=0;
      if(quit_after>0&&ready_frames>=quit_after) {
        if(!screenshot.empty())renderer->Screenshot(std::filesystem::u8path(screenshot),w,h);
        glfwSetWindowShouldClose(window,GL_TRUE);
      }
      if(quit_after>0&&!s.busy&&!s.error.empty())throw std::runtime_error(s.error);
      if(quit_after>0&&!download_dataset.empty()&&!download.active&&!download.error.empty())throw std::runtime_error(download.error);
      if(quit_after>0&&glfwGetTime()-opened_at>(download_dataset.empty()?60:1800))throw std::runtime_error("Timed out waiting for camera/download/run readiness: "+s.error);
      glfwSwapBuffers(window);
#ifdef _WIN32
      // Some Windows OpenGL drivers return immediately from SwapBuffers even with vsync requested.
      const bool active = u.playing || s.busy || download.active || ImGui::IsAnyMouseDown() || ImGui::IsAnyItemActive();
      const double interval = active ? 1.0 / 60.0 : 1.0 / 20.0;
      const double remaining = interval - (glfwGetTime() - frame_started);
      if (remaining > 0 && !glfwWindowShouldClose(window)) glfwWaitEventsTimeout(remaining);
#endif
    }
    renderer.reset();ImGui_ImplOpenGL3_Shutdown();ImGui_ImplGlfw_Shutdown();ImGui::DestroyContext();
    glfwDestroyWindow(window);glfwTerminate();return 0;
  } catch(const std::exception&e){std::cerr<<"Vision Studio: "<<e.what()<<'\n';return 1;}
}
