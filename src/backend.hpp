#pragma once
#include "model_process.hpp"
#include "scene.hpp"
#include "studio_paths.hpp"
#include <nlohmann/json.hpp>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <chrono>
#include <cstdlib>
#include <stdexcept>

namespace studio {
using Json=nlohmann::json;
inline Vec3 Position(const Json&v){return {v.at(0).get<double>(),v.at(1).get<double>(),v.at(2).get<double>()};}
struct RunView {
  std::string name,units{"arbitrary"},path,kind{"vo"};
  std::shared_ptr<const std::vector<Vec3>> positions=std::make_shared<std::vector<Vec3>>();
  double mean_ms{};
  int accepted{},lost{},first_frame{};
  bool complete{};
};
struct Snapshot {
  Json source=Json::object(),frame=Json::object(),alignment=Json::object();
  Json models=Json::array();
  Json event_log=Json::array();
  std::shared_ptr<const Json> workspace=std::make_shared<Json>(Json::object());
  std::shared_ptr<const std::vector<std::uint8_t>> workspace_pixels;
  int workspace_width{},workspace_height{};
  std::uint64_t workspace_revision{};
  std::shared_ptr<const std::vector<std::uint8_t>> pixels;
  std::shared_ptr<const std::vector<RunView>> runs=std::make_shared<std::vector<RunView>>();
  std::string status{"Starting camera worker..."},error,operation;
  std::uint64_t image_revision{},scene_revision{},frame_ticket{},source_generation{};
  int index{},completed{},total{};
  bool busy{};
};
class Backend {
  struct TransportFailure:std::runtime_error{using std::runtime_error::runtime_error;};
  struct Reply{Json meta;std::shared_ptr<const std::vector<std::uint8_t>> pixels;};
  struct Job {std::function<void()> action;bool preview{};};
  runtime::ModelProcess process_;
  std::mutex process_lifecycle_;
  mutable std::mutex mutex_;
  std::condition_variable condition_;
  std::deque<Job> jobs_;
  std::shared_ptr<const Snapshot> snapshot_=std::make_shared<Snapshot>();
  std::thread thread_;
  std::atomic<bool> cancel_{false};
  std::atomic<bool> stopping_{false};
  std::atomic<std::uint64_t> generation_{0},ticket_{0};
  std::filesystem::path root_, python_, state_;

  template<class F>void Publish(F f) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto next=std::make_shared<Snapshot>(*snapshot_);f(*next);snapshot_=next;
  }
  void Enqueue(std::function<void()> fn,bool preview=false) {
    {std::lock_guard<std::mutex> lock(mutex_);
      if(preview) for(auto it=jobs_.begin();it!=jobs_.end();) {
        if(it->preview)it=jobs_.erase(it);else ++it;
      }
      jobs_.push_back({std::move(fn),preview});}
    condition_.notify_one();
  }
  void StartProcess() {
    process_.Open(python_, {"-B", root_/"python"/"studio_worker.py"}, state_/".cache"/"worker.log");
  }
  Reply Exchange(const Json&request) {
    const auto started=std::chrono::steady_clock::now();
    const auto wire=request.dump();if(wire.size()>1024*1024)throw std::runtime_error("Request too large");
#ifndef _WIN32
    const auto op=request.value("op","");
    process_.SetDeadline(std::chrono::seconds(op=="install_segmentation"||op=="install_model"?180:45));
#endif
    std::array<unsigned char,4> header{};
    for(int i=0;i<4;++i)header[i]=static_cast<unsigned char>((wire.size()>>(i*8))&255);
    process_.Write(header.data(),4);process_.Write(wire.data(),wire.size());process_.Read(header.data(),4);
    std::uint32_t size=0;for(int i=0;i<4;++i)size|=std::uint32_t(header[i])<<(i*8);
    if(!size||size>16*1024*1024)throw std::runtime_error("Invalid worker response");
    std::string json(size,'\0');process_.Read(json.data(),size);Reply reply{Json::parse(json),{}};
    const std::size_t bytes=reply.meta.value("image_bytes",std::size_t(0));
    if(bytes>64*1024*1024)throw std::runtime_error("Worker image too large");
    if(bytes) {
      const auto w=reply.meta.value("width",0),h=reply.meta.value("height",0);
      if(w<=0||h<=0||std::size_t(w)*h*4!=bytes)throw std::runtime_error("Worker image dimensions disagree");
      auto pixels=std::make_shared<std::vector<std::uint8_t>>(bytes);process_.Read(pixels->data(),bytes);reply.pixels=pixels;
    }
    if(reply.meta.contains("performance"))reply.meta["performance"]["rpc_total_ms"]=
      std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
    return reply;
  }
  Reply Rpc(const Json&request) {
    Reply reply;
    try{reply=Exchange(request);}
    catch(const std::exception&e){throw TransportFailure(e.what());}
    if(!reply.meta.value("ok",false))throw std::runtime_error(reply.meta.value("error","Camera worker failed"));
    return reply;
  }
  static void ApplyWorkspace(Snapshot& s,const Reply& reply) {
    const auto& workspace=reply.meta.at("workspace");
    const bool kind_changed=s.workspace->value("kind","")!=workspace.value("kind","");
    s.workspace=std::make_shared<Json>(workspace);
    if(reply.pixels||kind_changed) {
      s.workspace_pixels=reply.pixels;
      s.workspace_width=reply.meta.value("width",0);
      s.workspace_height=reply.meta.value("height",0);
    }
    ++s.workspace_revision;
  }
  void CaptureEvents(const Reply&r) {
    if(!r.meta.contains("events")||r.meta.at("events").empty())return;
    Publish([&](Snapshot&s){
      for(const auto&e:r.meta.at("events")) {
        bool duplicate=false;
        for(const auto&old:s.event_log)if(old.value("timestamp_ns",std::int64_t(-1))==e.value("timestamp_ns",std::int64_t(-2))&&
          old.value("type","")==e.value("type","")&&old.value("object_id","")==e.value("object_id",""))duplicate=true;
        if(!duplicate)s.event_log.push_back(e);
      }
      while(s.event_log.size()>100)s.event_log.erase(s.event_log.begin());
    });
  }
  void Display(const Reply&r,std::uint64_t ticket=0) {
    CaptureEvents(r);
    if(!r.pixels)return;
    Publish([&](Snapshot&s){s.frame=r.meta;s.pixels=r.pixels;s.index=r.meta.value("index",0);
      if(ticket)s.frame_ticket=ticket;s.error.clear();++s.image_revision;++s.scene_revision;});
  }
  void Loop() {
    for(;;) {
      Job job;
      {std::unique_lock<std::mutex> lock(mutex_);condition_.wait(lock,[&]{return stopping_||!jobs_.empty();});
        if(stopping_)return;job=std::move(jobs_.front());jobs_.pop_front();}
      try{job.action();}
      catch(const TransportFailure&e){
        const auto next_generation=++generation_;
        {std::lock_guard<std::mutex> lock(mutex_);jobs_.clear();}
        std::string error=std::string("Worker transport reset: ")+e.what();
        try{std::lock_guard<std::mutex> lock(process_lifecycle_);
          process_.Close();if(!stopping_)StartProcess();}
        catch(const std::exception&restart){error+="; restart failed: "+std::string(restart.what());}
        Publish([&](Snapshot&s){s.source=Json::object();s.frame=Json::object();s.pixels.reset();
          s.runs=std::make_shared<std::vector<RunView>>();s.event_log=Json::array();s.busy=false;s.operation.clear();
          s.error=error;s.status="Reopen camera data after worker reset";s.source_generation=next_generation;++s.scene_revision;});
      }
      catch(const std::exception&e){Publish([&](Snapshot&s){s.error=e.what();s.status="Operation failed";s.busy=false;s.operation.clear();});}
    }
  }
public:
  explicit Backend(std::filesystem::path root, std::filesystem::path python = {},
                   std::filesystem::path state = {})
    : root_(std::move(root)), python_(python.empty() ? DefaultPython() : std::move(python)),
      state_(state.empty() ? root_ : std::move(state)) {
    std::filesystem::create_directories(state_/".cache");
    StartProcess();
    thread_=std::thread([this]{Loop();});
  }
  ~Backend() {
    {std::lock_guard<std::mutex> lock(mutex_);stopping_=true;jobs_.clear();}
    cancel_=true;{std::lock_guard<std::mutex> lock(process_lifecycle_);process_.Kill();}
    condition_.notify_all();if(thread_.joinable())thread_.join();process_.Close();
  }
  std::shared_ptr<const Snapshot> Get()const{std::lock_guard<std::mutex> lock(mutex_);return snapshot_;}
  void Cancel(){cancel_=true;}
  void Open(const std::string&path,const std::string&scenario="drive") {
    Cancel();const auto generation=++generation_;
    {std::lock_guard<std::mutex> lock(mutex_);jobs_.clear();}
    Enqueue([=] {
      if(generation!=generation_)return;
      Publish([&](Snapshot&s){s.busy=true;s.operation="open";s.error.clear();s.status="Opening camera data...";});
      Reply r;
      try {
        r=Rpc(path.empty()?Json{{"op","demo"},{"scenario",scenario}}:Json{{"op","open"},{"path",path}});
      } catch(const TransportFailure&) {
        throw;
      } catch(const std::exception& error) {
        if(generation!=generation_)return;
        Publish([&](Snapshot&s){
          s.source_generation=generation;s.busy=false;s.operation.clear();
          s.error=error.what();s.status="Could not open input";
        });
        return;
      }
      if(generation!=generation_)return;
      Publish([&](Snapshot&s){
        s.source=Json::object();s.frame=Json::object();s.pixels.reset();s.event_log=Json::array();
        s.runs=std::make_shared<std::vector<RunView>>();s.source_generation=generation;++s.scene_revision;
      });
      auto first=Rpc({{"op","frame"},{"index",0},{"overlays",true}});
      if(generation!=generation_)return;
      Publish([&](Snapshot&s){s.source=r.meta.at("source");s.frame=first.meta;s.pixels=first.pixels;
        s.alignment=Json::object();s.completed=0;s.index=0;s.error.clear();s.busy=false;s.operation.clear();
        s.status="Ready";++s.image_revision;++s.scene_revision;});
    });
  }
  std::uint64_t Frame(int index,bool overlays,const std::string&view,const std::string&model,std::uint64_t generation,int preview_width=960,const Json&options=Json::object()) {
    if(generation!=generation_)return 0;
    const auto ticket=++ticket_;
    Enqueue([=]{if(generation!=generation_)return;
      Json request={{"op","frame"},{"index",index},{"overlays",overlays},
                   {"view",view},{"model",model},{"segmentation_model",model},{"preview_width",preview_width}};
      if(options.contains("tracker_2d"))request["tracker_2d"]=options.at("tracker_2d");
      Display(Rpc(request),ticket);},true);
    return ticket;
  }
  void Calibration(const std::string&path) {
    Enqueue([=]{
      auto previous=Get();
      Publish([&](Snapshot&s){s.busy=true;s.operation="calibration";s.error.clear();s.status="Loading camera calibration...";});
      auto r=Rpc({{"op","calibration"},{"path",path}});
      Publish([&](Snapshot&s){s.source=r.meta.at("source");s.frame=Json::object();s.pixels.reset();
        s.status="Refreshing calibrated camera image...";++s.scene_revision;});
      const auto&frame=previous->frame;
      auto refreshed=Rpc({{"op","frame"},{"index",previous->index},
        {"overlays",frame.value("overlays",true)},{"view",frame.value("view","rgb")},
        {"segmentation_model",frame.value("segmentation_model","annotation")},
        {"preview_width",frame.value("performance",Json::object()).value("preview_width",960)}});
      Display(refreshed);
      Publish([&](Snapshot&s){s.busy=false;s.operation.clear();s.error.clear();s.status="Calibration loaded / image refreshed";});
    });
  }
  void Models() {
    Enqueue([this]{auto reply=Rpc({{"op","model_catalog"}});
      Publish([&](Snapshot&s){s.models=reply.meta.at("models");});});
  }
  void Workbench(Json request) {
    request["op"]="workbench";
    Enqueue([=]{
      const auto action=request.value("action","");
      Publish([&](Snapshot&s){
        s.busy=true;s.operation="workbench";s.error.clear();
        s.status=action=="mapping_export"?"Saving map...":"Processing workbench data...";
      });
      const auto reply=Rpc(request);
      Publish([&](Snapshot&s){
        ApplyWorkspace(s,reply);
        s.busy=false;s.operation.clear();s.status=action=="mapping_export"?"Map saved":"Workbench result ready";
      });
    });
  }
  void RunMapping(const std::string& path,int first_frame,int count) {
    const auto generation=Get()->source_generation;
    if(generation!=generation_)return;
    cancel_=false;
    Enqueue([=] {
      if(generation!=generation_)return;
      Publish([&](Snapshot&s){
        s.busy=true;s.operation="mapping";s.error.clear();s.status="Building 3D map...";
        s.completed=0;s.total=count;
      });
      const auto opened=Rpc({{"op","workbench"},{"action","mapping_open"},{"path",path},
                             {"first_frame",first_frame},{"max_frames",count}});
      if(generation!=generation_)return;
      Publish([&](Snapshot&s){ApplyWorkspace(s,opened);});
      int processed=0;
      std::string mapping_error;
      try {
        while(processed<count&&!cancel_&&generation==generation_) {
          const auto batch=Rpc({{"op","workbench"},{"action","mapping_advance"},
                                {"frames",std::min(4,count-processed)}});
          const int next=batch.meta.at("processed_frames").get<int>();
          if(next<=processed||next>count)throw std::runtime_error("Mapping progress disagrees with the selected range");
          processed=next;
          Publish([&](Snapshot&s){s.completed=processed;});
          if(batch.meta.at("next_frame").is_null())break;
        }
      } catch(const TransportFailure&) {
        throw;
      } catch(const std::exception& error) {
        mapping_error=error.what();
      }
      if(generation!=generation_)return;
      const auto result=Rpc({{"op","workbench"},{"action","mapping_result"}});
      if(generation!=generation_)return;
      Publish([&](Snapshot&s){
        ApplyWorkspace(s,result);
        const auto& report=result.meta.at("workspace").at("report");
        s.completed=report.value("processed_frames",processed);
        s.total=report.value("last_frame",first_frame)-report.value("first_frame",first_frame)+1;
        s.busy=false;s.operation.clear();s.error=mapping_error;
        if(!mapping_error.empty())s.status="Mapping interrupted";
        else if(cancel_&&s.completed<s.total)
          s.status=s.completed?"Mapping stopped. Partial map ready.":"Mapping stopped before the first frame";
        else s.status="3D map ready";
      });
    });
  }
  void InstallModel(const std::string&model) {
    Enqueue([=]{
      Publish([&](Snapshot&s){s.busy=true;s.operation="install";s.status="Installing verified "+model+" weights...";s.error.clear();});
      Rpc({{"op","install_model"},{"model",model}});
      const auto catalog=Rpc({{"op","model_catalog"}});
      Publish([&](Snapshot&s){s.models=catalog.meta.at("models");s.busy=false;s.operation.clear();s.status=model+" weights installed";});
    });
  }
  void InstallSegmentation(const std::string&model){InstallModel(model);}
  void Run(const std::string&algorithm,int limit,const std::string&view,const std::string&model,bool overlays=true,int preview_width=960,const std::string&tracker_2d="off",int first_frame=0) {
    const auto generation=Get()->source_generation;if(generation!=generation_)return;
    cancel_=false;
    Enqueue([=]{
      if(generation!=generation_)return;
      const auto source=Get()->source;
      const int available=source.value("count",0);
      if(!source.value("vo_supported",true))throw std::runtime_error(source.value("vo_unavailable_reason",
        source.value("independent_images",false)?"Independent labeled images are not an odometry sequence":
        "VO requires a supported, calibrated pinhole camera; inspect calibration metadata"));
      if(first_frame<0||first_frame>=available||available-first_frame<2)
        throw std::runtime_error("Select a start with at least two camera frames remaining");
      const int count=std::min(limit,available-first_frame);
      if(count<2)throw std::runtime_error("At least two frames are required");
      Rpc({{"op","vo_start"},{"algorithm",algorithm},{"first_frame",first_frame}});
      auto runs=std::make_shared<std::vector<RunView>>(*Get()->runs);
      RunView initial;initial.name=algorithm;initial.first_frame=first_frame;
      runs->push_back(initial);const std::size_t slot=runs->size()-1;
      Publish([&](Snapshot&s){s.runs=runs;s.busy=true;s.operation="vo";s.error.clear();s.completed=0;s.total=count;s.status="Ordered VO replay; every frame processed";});
      std::vector<Vec3> positions;positions.reserve(count);
      double milliseconds=0;int accepted=0,lost=0;
      for(int offset=0;offset<count&&!cancel_;++offset) {
        const bool image=(offset%4==0||offset+1==count);
        auto r=Rpc({{"op","vo_step"},{"index",first_frame+offset},{"overlays",overlays},{"image",image},
                    {"view",view},{"model",model},{"segmentation_model",model},{"preview_width",preview_width},{"tracker_2d",tracker_2d}});
        const auto&p=r.meta.at("pose");positions.push_back(Position(p.at("position")));
        milliseconds+=p.value("processing_ms",0.);
        const auto status=p.value("status","");
        if(status=="initialized"||status=="tracked")++accepted;else ++lost;
        if(!image)CaptureEvents(r);
        if(image) {
          Display(r);runs=std::make_shared<std::vector<RunView>>(*Get()->runs);
          auto&run=runs->at(slot);run.positions=std::make_shared<std::vector<Vec3>>(positions);
          run.mean_ms=milliseconds/(offset+1);run.accepted=accepted;run.lost=lost;
          Publish([&](Snapshot&s){s.runs=runs;s.completed=offset+1;++s.scene_revision;});
        }
      }
      if(positions.empty()) {
        auto empty=std::make_shared<std::vector<RunView>>(*Get()->runs);empty->erase(empty->begin()+std::ptrdiff_t(slot));
        Publish([&](Snapshot&s){s.runs=empty;s.busy=false;s.operation.clear();s.status="Cancelled before the first frame";});
        return;
      }
      const auto stamp=std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
      const auto path=state_/"runs"/(algorithm+"-"+std::to_string(stamp));
      const auto result=Rpc({{"op","vo_finish"},{"path",path.u8string()}});
      runs=std::make_shared<std::vector<RunView>>(*Get()->runs);auto&run=runs->at(slot);
      run.positions=std::make_shared<std::vector<Vec3>>(positions);run.complete=!cancel_;run.path=result.meta.value("run_path","");
      run.accepted=accepted;run.lost=lost;run.mean_ms=milliseconds/std::max<std::size_t>(1,positions.size());
      Publish([&](Snapshot&s){s.runs=runs;s.busy=false;s.operation.clear();s.completed=int(positions.size());s.status=cancel_?"Partial run saved":"Run saved: "+run.path;++s.scene_revision;});
    });
  }
  void AlignDemo() {
    Enqueue([this]{
      auto r=Rpc({{"op","vo_align"}});
      auto positions=std::make_shared<std::vector<Vec3>>();
      for(const auto&row:r.meta.at("trajectory"))positions->push_back(Position(row.at("position")));
      auto runs=std::make_shared<std::vector<RunView>>(*Get()->runs);
      RunView aligned;aligned.name="Latest VO / explicit Sim3 to synthetic GT";aligned.units="meters";aligned.positions=positions;aligned.complete=true;aligned.kind="alignment";
      runs->push_back(aligned);
      Publish([&](Snapshot&s){s.runs=runs;s.alignment=r.meta.value("alignment",Json::object());s.status="Offline Sim3 comparison; native VO unchanged";++s.scene_revision;});
    });
  }
  void ImportTum(const std::string&path,const std::string&units) {
    Enqueue([=]{
      auto r=Rpc({{"op","import_tum"},{"path",path},{"units",units}});
      auto positions=std::make_shared<std::vector<Vec3>>();
      for(const auto&p:r.meta.at("trajectory"))positions->push_back(Position(p.at("position")));
      auto runs=std::make_shared<std::vector<RunView>>(*Get()->runs);RunView run;
      run.name=r.meta.value("name","Imported trajectory");run.units=units;run.positions=positions;run.complete=true;run.path=path;run.kind="import";runs->push_back(run);
      Publish([&](Snapshot&s){s.runs=runs;s.status="Trajectory imported with explicitly selected units";++s.scene_revision;});
    });
  }
};
} // namespace studio
