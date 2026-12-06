#include "backend.hpp"
#include "dataset_catalog.hpp"
#include "scene.hpp"
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <algorithm>
#include <cmath>
#include <csignal>
#include <cctype>
#include <fstream>
#include <iostream>
#include <sstream>

namespace {
using namespace studio;
using namespace studio::render;
const Color blue{.27f,.75f,.95f,1},green{.38f,.87f,.62f,1},orange{1,.64f,.28f,1};
std::vector<Json> Catalog(const std::filesystem::path&root) {
  std::vector<Json> catalog;
  for(const auto&name:{"algorithms.json","research_perception.json","research_slam.json"}) {
    std::ifstream file(root/"config"/name);if(!file)continue;
    try{Json data;file>>data;for(auto&entry:data.at("algorithms"))catalog.push_back(entry);}catch(const std::exception&){}
  }
  return catalog;
}
std::vector<Json> Datasets(const std::filesystem::path&root) {
  std::ifstream file(root/"config"/"datasets.json");
  if(!file)return {};
  try{Json data;file>>data;return data.at("datasets").get<std::vector<Json>>();}
  catch(const std::exception&){return {};}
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
struct Ui {
  int page{},scenario{},method{},limit{100},view{},model{},catalog_selection{},dataset_selection{},import_units{},preview_width{960};
  bool playing{},overlays{true},tracking{true},landmarks{true},metric{};
  bool needs_frame{};
  char source[2048]{},calibration[2048]{},trajectory[2048]{},filter[128]{};
  Camera perception_camera,odom_camera;
  Texture image;
  std::uint64_t uploaded=~std::uint64_t(0),built=~std::uint64_t(0),mesh_revision{};
  Scene scene;
  std::vector<bool> local_samples;
  int built_page{-1};bool built_tracking{},built_landmarks{},built_metric{};
  double last_advance{};
  std::size_t fitted_runs{};
  std::uint64_t pending_ticket{},seen_generation=~std::uint64_t(0);
  std::string View()const{return view?"segmentation":"rgb";}
  std::string Model()const{return model==1?"pphumanseg":model==2?"deeplabv3_mobilenet":"annotation";}
  void Request(Backend&backend,const Snapshot&s,int index){pending_ticket=backend.Frame(index,overlays,View(),Model(),s.source_generation,preview_width);}
  void Frame(Backend&backend,const Snapshot&s){Request(backend,s,s.index);}
};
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
void Sidebar(Ui&u,Backend&backend,const Snapshot&s) {
  ImGui::SeparatorText("Camera data");
  Muted("Drop a video or image folder into this window.");
  ImGui::SetNextItemWidth(-1);ImGui::InputTextWithHint("##Source","Video / KITTI / EuRoC / TUM RGB-D",u.source,sizeof(u.source));
  ImGui::BeginDisabled(s.busy);
  if(ImGui::Button("Open camera data",{-1,0})&&u.source[0]){u.playing=false;backend.Open(u.source);}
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
  ImGui::SeparatorText("Vision layers");
  ImGui::BeginDisabled(s.busy);
  bool changed=ImGui::Checkbox("Image boxes / feature tracks",&u.overlays);
  ImGui::Checkbox("Tracking output",&u.tracking);
  ImGui::Checkbox("Synthetic scene landmarks",&u.landmarks);
  ImGui::SetNextItemWidth(-1);const char*views[]={"Camera RGB","Segmentation overlay"};
  changed|=ImGui::Combo("##ImageView",&u.view,views,2);
  ImGui::SetNextItemWidth(-1);
  const char*resolutions[]={"Preview: 640 px","Preview: 960 px","Preview: 1280 px"};
  int resolution=u.preview_width<=640?0:u.preview_width<=960?1:2;
  if(ImGui::Combo("##PreviewWidth",&resolution,resolutions,3)){u.preview_width=resolution==0?640:resolution==1?960:1280;changed=true;}
  if(u.view) {
    ImGui::SetNextItemWidth(-1);
    const char*models[]={"Annotation masks (GT)","PPHumanSeg (person/background)","DeepLabV3 MobileNet (21 VOC classes)"};
    changed|=ImGui::Combo("##SegModel",&u.model,models,3);
    if(u.model&&ImGui::Button("Install optional segmentation weights",{-1,0})){backend.InstallSegmentation(u.Model());u.needs_frame=true;}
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
  ImGui::SeparatorText("Ordered VO experiment");
  const char*methods[]={"ORB + essential matrix","KLT + essential matrix"};
  ImGui::SetNextItemWidth(-1);ImGui::Combo("##VO",&u.method,methods,2);
  Text("Frames to process");ImGui::SetNextItemWidth(-1);ImGui::InputInt("##FrameLimit",&u.limit);
  u.limit=std::clamp(u.limit,2,std::max(2,s.source.value("count",100)));
  const bool vo_supported=s.source.value("vo_supported",true)&&s.source.value("count",0)>=2;
  ImGui::BeginDisabled(s.busy||s.source.empty()||!vo_supported);
  if(ImGui::Button("Run ordered sequence",{-1,0})) {
    u.playing=false;backend.Run(u.method?"klt_vo":"orb_vo",u.limit,u.View(),u.Model(),u.overlays,u.preview_width);
  }
  ImGui::EndDisabled();
  if(!s.source.empty()&&!vo_supported)Muted(Field(s.source,"vo_unavailable_reason",s.source.value("independent_images",false)?
    "Independent images have no temporal VO sequence.":s.source.value("count",0)<2?
    "VO needs at least two temporal camera frames.":"VO needs a supported, calibrated pinhole camera. Inspect calibration metadata."));
  if(s.busy&&s.operation=="vo"&&ImGui::Button("Cancel / save partial run",{-1,0}))backend.Cancel();
  if(s.busy&&s.operation=="vo"&&s.total>0)ImGui::ProgressBar(float(s.completed)/s.total,{-1,0});
  Muted("Monocular VO: arbitrary scale, no loop closure.");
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
void CameraPanel(Ui&u,const Snapshot&s) {
  ImGui::Text("CAMERA  /  %s",Field(s.frame,"camera_view","front").c_str());
  ImGui::SameLine();Muted(Field(s.frame,"view","rgb")=="segmentation"?"segmentation":"RGB + annotations");
  auto size=ImGui::GetContentRegionAvail();float width=size.x;
  if(u.image.handle)ImGui::Image(ImTextureID(u.image.handle),{width,width*float(u.image.height)/u.image.width});
  else {ImGui::Dummy({width,width*.5625f});Muted("Waiting for the camera worker...");}
  if(s.source.value("independent_images",false))ImGui::Text("Sample %04d  |  independent still image",s.index);
  else ImGui::Text("Frame %04d   |   %.3f s",s.index,s.frame.value("relative_time_s",s.frame.value("timestamp_ns",std::int64_t(0))/1e9));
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
  if(s.frame.contains("segmentation")&&Field(s.frame,"view","rgb")=="segmentation") {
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
void Research(Ui&u,const std::vector<Json>&catalog) {
  ImGui::InputTextWithHint("##ResearchFilter","Filter: segmentation, SLAM, depth, tracking...",u.filter,sizeof(u.filter));
  ImGui::Text("%zu algorithm / research entries",catalog.size());
  if(ImGui::BeginTable("ResearchColumns",2,ImGuiTableFlags_Resizable)) {
    ImGui::TableSetupColumn("Catalog",ImGuiTableColumnFlags_WidthFixed,340);ImGui::TableSetupColumn("Details");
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
void DatasetLibrary(Ui&u,Backend&backend,const Snapshot&s,const std::filesystem::path&root,const std::vector<Json>&datasets) {
  Text("DATASET LIBRARY");
  Muted("Small local excerpts for input validation. Full benchmark datasets remain separate downloads.");
  if(datasets.empty()){Muted("No dataset catalog found.");return;}
  if(ImGui::Button("Refresh local samples")||u.local_samples.size()!=datasets.size()) {
    u.local_samples.clear();for(const auto&e:datasets)u.local_samples.push_back(LocalSampleReady(root,e));
  }
  if(ImGui::BeginTable("DatasetColumns",2,ImGuiTableFlags_Resizable)) {
    ImGui::TableSetupColumn("Datasets",ImGuiTableColumnFlags_WidthFixed,340);ImGui::TableSetupColumn("Details");
    ImGui::TableNextColumn();ImGui::BeginChild("DatasetList",{0,0},true);
    for(std::size_t i=0;i<datasets.size();++i) {
      if(ImGui::Selectable((Field(datasets[i],"name")+"##Dataset"+std::to_string(i)).c_str(),u.dataset_selection==int(i)))u.dataset_selection=int(i);
    }
    ImGui::EndChild();ImGui::TableNextColumn();ImGui::BeginChild("DatasetDetails",{0,0},true);
    const auto&e=datasets[std::clamp(u.dataset_selection,0,int(datasets.size()-1))];
    Text(Field(e,"name"));ImGui::Separator();
    Text("Format: "+Field(e,"format"));Text("Task: "+Field(e,"task"));
    if(e.contains("sensors"))Text("Sensors: "+e.at("sensors").dump());
    ImGui::TextWrapped("License: %s",Field(e,"license").c_str());
    ImGui::TextWrapped("%s",Field(e,"notes").c_str());
    const auto relative=Field(e,"sample_path");const auto path=root/relative;
    const bool available=u.local_samples[std::clamp(u.dataset_selection,0,int(datasets.size()-1))];
    if(available) {
      ImGui::TextColored({.38f,.87f,.62f,1},"Local sample available");
      ImGui::TextWrapped("%s",path.string().c_str());
      ImGui::BeginDisabled(s.busy);
      if(ImGui::Button("Open local sample")) {
        if(LocalSampleReady(root,e)){u.playing=false;backend.Open(path.string());u.page=0;}
        else u.local_samples[std::clamp(u.dataset_selection,0,int(datasets.size()-1))]=false;
      }
      ImGui::EndDisabled();
    } else Muted("Sample is missing or incomplete. Fetch it, then refresh local samples.");
    const auto command=Field(e,"download_command");
    if(!command.empty()) {
      ImGui::SeparatorText("Fetch sample from the project directory");
      ImGui::TextWrapped("%s",command.c_str());
      if(ImGui::Button("Copy fetch command"))ImGui::SetClipboardText(command.c_str());
    }
    ImGui::SeparatorText("Official source");ImGui::TextWrapped("%s",Field(e,"homepage").c_str());
    if(ImGui::Button("Copy source URL"))ImGui::SetClipboardText(Field(e,"homepage").c_str());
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

int main(int argc,char**argv) {
  try {
#ifndef _WIN32
    std::signal(SIGPIPE,SIG_IGN);
#endif
    std::string input,scenario="drive",auto_vo,screenshot,initial_view="rgb",initial_model="annotation";
    int quit_after=0,start_frame=0,run_frames=100,preview_width=960;bool odometry=false,library=false,dataset_library=false;
    for(int i=1;i<argc;++i) {
      std::string a=argv[i];auto value=[&]{if(i+1>=argc)throw std::runtime_error("Missing argument after "+a);return std::string(argv[++i]);};
      if(a=="--help"){std::cout<<"vision_studio [--demo] [--input PATH] [--scenario drive|lead_departure|rear_approach] [--frame N] [--auto-vo orb_vo|klt_vo] [--frames N] [--view odometry|segmentation|rgb|library|datasets] [--preview-width 320..1920] [--segmentation-model annotation|pphumanseg|deeplabv3_mobilenet] [--screenshot PATH.ppm] [--quit-after N]\n";return 0;}
      if(a=="--input")input=value();else if(a=="--scenario")scenario=value();else if(a=="--frame")start_frame=std::stoi(value());
      else if(a=="--auto-vo")auto_vo=value();else if(a=="--frames")run_frames=std::max(2,std::stoi(value()));
      else if(a=="--view"){auto v=value();odometry=v=="odometry";library=v=="library";dataset_library=v=="datasets";initial_view=v=="segmentation"?"segmentation":"rgb";}
      else if(a=="--preview-width")preview_width=std::clamp(std::stoi(value()),320,1920);
      else if(a=="--segmentation-model")initial_model=value();
      else if(a=="--screenshot")screenshot=value();else if(a=="--quit-after")quit_after=std::stoi(value());
      else if(a!="--demo")throw std::runtime_error("Unknown argument: "+a);
    }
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
    Theme();ImGui_ImplGlfw_InitForOpenGL(window,true);ImGui_ImplOpenGL3_Init("#version 150");
    const std::filesystem::path root=STUDIO_SOURCE_DIR;Backend backend(root);backend.Open(input,scenario);
    glfwSetWindowUserPointer(window,&backend);
    glfwSetDropCallback(window,[](GLFWwindow*w,int count,const char**paths){if(count>0)static_cast<Backend*>(glfwGetWindowUserPointer(w))->Open(paths[0]);});
    auto catalog=Catalog(root);auto datasets=Datasets(root);Ui u;u.page=dataset_library?4:library?2:odometry?1:0;u.preview_width=preview_width;
    u.view=initial_view=="segmentation";u.model=initial_model=="pphumanseg"?1:initial_model=="deeplabv3_mobilenet"?2:0;u.limit=run_frames;
    u.scenario=scenario=="lead_departure"?1:scenario=="rear_approach"?2:0;
    if(u.scenario==2)u.perception_camera.target={-8,0,0};
    bool frame_requested=false,vo_requested=false;int ready_frames=0;const double opened_at=glfwGetTime();
    while(!glfwWindowShouldClose(window)) {
      glfwPollEvents();auto state=backend.Get();const auto&s=*state;
      if(u.seen_generation!=s.source_generation) {
        u.seen_generation=s.source_generation;u.playing=false;u.pending_ticket=0;u.needs_frame=u.view||!u.overlays||u.preview_width!=960;
      }
      if(u.pending_ticket&&s.frame_ticket>=u.pending_ticket)u.pending_ticket=0;
      if(!s.error.empty()){u.playing=false;u.pending_ticket=0;}
      if(!s.busy&&!s.source.empty()) {
        if(!frame_requested&&start_frame>0){u.Request(backend,s,std::clamp(start_frame,0,s.source.value("count",1)-1));frame_requested=true;u.needs_frame=false;}
        else if(!vo_requested&&!auto_vo.empty()&&!u.pending_ticket){backend.Run(auto_vo,run_frames,u.View(),u.Model(),u.overlays,u.preview_width);vo_requested=true;u.needs_frame=false;}
        else if(u.needs_frame&&!u.pending_ticket){u.Frame(backend,s);u.needs_frame=false;}
      }
      ImGui_ImplOpenGL3_NewFrame();ImGui_ImplGlfw_NewFrame();ImGui::NewFrame();
      if(s.pixels&&u.uploaded!=s.image_revision){u.image=renderer->UploadImage(*s.pixels,s.frame.value("width",0),s.frame.value("height",0));u.uploaded=s.image_revision;}
      if(!s.pixels){u.image={};u.uploaded=~std::uint64_t(0);}
      ImGui::SetNextWindowPos({0,0});ImGui::SetNextWindowSize(io.DisplaySize);
      ImGui::Begin("Vision Studio shell",nullptr,ImGuiWindowFlags_NoDecoration|ImGuiWindowFlags_NoMove|ImGuiWindowFlags_NoSavedSettings);
      Text("VISION STUDIO");ImGui::SameLine(180);Muted("Camera perception  /  3D inspection  /  ADAS experiments");
      const char*pages[]={"Perception","Odometry / SLAM","Algorithm library","Experiments","Datasets"};
      for(int i=0;i<5;++i){if(i)ImGui::SameLine();const bool selected=u.page==i;
        if(selected)ImGui::PushStyleColor(ImGuiCol_Button,{.12f,.32f,.4f,1});
        if(ImGui::Button(pages[i]))u.page=i;if(selected)ImGui::PopStyleColor();}
      ImGui::Separator();
      float body=std::max(200.f,ImGui::GetContentRegionAvail().y-86);
      ImGui::BeginChild("Body",{0,body},false);
      if(u.page==2)Research(u,catalog);
      else if(u.page==3)Reports(s,backend);
      else if(u.page==4)DatasetLibrary(u,backend,s,root,datasets);
      else if(ImGui::BeginTable("Workspace",3,ImGuiTableFlags_Resizable)) {
        ImGui::TableSetupColumn("Controls",ImGuiTableColumnFlags_WidthFixed,280);
        ImGui::TableSetupColumn("Camera",ImGuiTableColumnFlags_WidthStretch,1);
        ImGui::TableSetupColumn("Scene",ImGuiTableColumnFlags_WidthStretch,1.15f);
        ImGui::TableNextColumn();ImGui::BeginChild("Controls",{0,body-4},true);Sidebar(u,backend,s);ImGui::EndChild();
        ImGui::TableNextColumn();ImGui::BeginChild("Camera",{0,body-4},true);CameraPanel(u,s);ImGui::EndChild();
        ImGui::TableNextColumn();ImGui::BeginChild("Scene",{0,body-4},true);ScenePanel(u,s,*renderer);
        if(u.page==1&&!s.busy&&s.source.value("synthetic",false)&&!s.runs->empty()) {
          if(ImGui::Button("Run explicit Sim3 comparison")){backend.AlignDemo();u.metric=true;}
        }
        ImGui::EndChild();ImGui::EndTable();
      }
      ImGui::EndChild();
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
      if(!s.error.empty())ImGui::TextColored({1,.48f,.43f,1},"%s",s.error.c_str());
      else Muted(s.status);
      ImGui::SameLine();Muted("| OpenGL / "+std::string(renderer->Device()));
      ImGui::End();
      ImGui::Render();int w=0,h=0;glfwGetFramebufferSize(window,&w,&h);renderer->BeginWindow(w,h);
      ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
      const bool requested_frame_ready=start_frame<=0||s.index==std::clamp(start_frame,0,s.source.value("count",1)-1)||!auto_vo.empty();
      const bool requested_run_ready=auto_vo.empty()||(vo_requested&&!s.runs->empty()&&s.runs->back().complete);
      if(s.pixels&&!s.busy&&!u.pending_ticket&&!u.needs_frame&&s.error.empty()&&requested_frame_ready&&requested_run_ready)++ready_frames;else ready_frames=0;
      if(quit_after>0&&ready_frames>=quit_after) {
        if(!screenshot.empty())renderer->Screenshot(screenshot,w,h);
        glfwSetWindowShouldClose(window,GL_TRUE);
      }
      if(quit_after>0&&!s.busy&&!s.error.empty())throw std::runtime_error(s.error);
      if(quit_after>0&&glfwGetTime()-opened_at>60)throw std::runtime_error("Timed out waiting for camera/run readiness: "+s.error);
      glfwSwapBuffers(window);
    }
    renderer.reset();ImGui_ImplOpenGL3_Shutdown();ImGui_ImplGlfw_Shutdown();ImGui::DestroyContext();
    glfwDestroyWindow(window);glfwTerminate();return 0;
  } catch(const std::exception&e){std::cerr<<"Vision Studio: "<<e.what()<<'\n';return 1;}
}
