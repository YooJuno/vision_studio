#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <stdexcept>
#include <utility>
#include <nlohmann/json.hpp>

namespace studio {
inline constexpr int MaxDatasetDownloadMb=2000;
inline constexpr std::uint64_t MaxDatasetDownloadBytes=std::uint64_t(MaxDatasetDownloadMb)*1'000'000;
inline constexpr std::size_t MaxSavedRecordings=64;

struct StudioSettings {
  std::filesystem::path file,dataset_cache;
  std::uint64_t download_max_bytes{160'000'000};
  bool open_after_download{true};
  nlohmann::json recent=nlohmann::json::array();
  std::string last_dataset,warning;

  explicit StudioSettings(const std::filesystem::path&root):
    file(root/".cache"/"settings.json"),dataset_cache(root/".cache"/"examples") {
    try {
      if(!std::filesystem::exists(file))return;
      std::ifstream stream(file);nlohmann::json value;stream>>value;
      auto path=std::filesystem::u8path(value.value("dataset_cache",dataset_cache.u8string()));
      if(!path.is_absolute())throw std::runtime_error("Saved dataset folder is not absolute");
      dataset_cache=path.lexically_normal();
      download_max_bytes=std::clamp(value.value("download_max_bytes",download_max_bytes),std::uint64_t(1'000'000),MaxDatasetDownloadBytes);
      open_after_download=value.value("open_after_download",true);
      last_dataset=value.value("last_dataset","");
      if(value.contains("recent")&&value.at("recent").is_array()) {
        for(const auto&entry:value.at("recent")) {
          auto record=entry.is_string()?nlohmann::json{{"path",entry}}:entry;
          if(!record.is_object()||!record.contains("path")||!record.at("path").is_string()||
             record.at("path").get_ref<const std::string&>().empty())continue;
          for(const auto*flag:{"mapping_supported","odometry_supported"}) {
            if(record.contains(flag)&&!record.at(flag).is_boolean())record.erase(flag);
          }
          recent.push_back(std::move(record));
          if(recent.size()==MaxSavedRecordings)break;
        }
      }
    } catch(const std::exception&e){warning=std::string("Could not read saved settings: ")+e.what();}
  }
  void Save() {
    std::filesystem::create_directories(file.parent_path());
    auto temporary=file;
    temporary+=".tmp";
    {
      std::ofstream stream(temporary,std::ios::binary|std::ios::trunc);
      stream<<nlohmann::json{{"schema_version",1},{"dataset_cache",dataset_cache.u8string()},
        {"download_max_bytes",download_max_bytes},{"open_after_download",open_after_download},
        {"last_dataset",last_dataset},{"recent",recent}}.dump(2)<<'\n';
      stream.flush();if(!stream)throw std::runtime_error("Cannot write studio settings");
    }
    std::filesystem::rename(temporary,file);warning.clear();
  }
  void Remember(const nlohmann::json&source) {
    if(!source.is_object()||Flag(source,"synthetic")||!source.contains("input_path")||!source.at("input_path").is_string())return;
    const auto path=source.at("input_path").get<std::string>();if(path.empty())return;
    const auto format=source.value("dataset_format","unknown");
    const int count=source.value("count",0);
    const bool mapping=count>=2&&(Flag(source,"rgbd_mapping_supported")||Flag(source,"stereo_mapping_supported"));
    const bool odometry=count>=2&&format!="surround_avm"&&Flag(source,"vo_supported",true);
    auto updated=recent;
    RemoveRecording(updated,path);
    updated.insert(updated.begin(),nlohmann::json{{"path",path},{"format",format},{"frames",count},
      {"mapping_supported",mapping},{"odometry_supported",odometry}});
    if(updated.size()>MaxSavedRecordings)updated.erase(updated.begin()+MaxSavedRecordings,updated.end());
    SaveRecordings(std::move(updated),path);
  }
  bool Forget(const std::string&path) {
    if(path.empty())return false;
    auto updated=recent;
    if(!RemoveRecording(updated,path))return false;
    SaveRecordings(std::move(updated),last_dataset==path?std::string{}:last_dataset);
    return true;
  }

private:
  static bool Flag(const nlohmann::json&source,const char*key,bool fallback=false) {
    const auto entry=source.find(key);
    return entry==source.end()?fallback:entry->is_boolean()&&entry->get<bool>();
  }
  static bool RemoveRecording(nlohmann::json&entries,const std::string&path) {
    const auto end=std::remove_if(entries.begin(),entries.end(),[&](const auto&entry){
      return entry.is_object()&&entry.contains("path")&&entry.at("path")==path;
    });
    if(end==entries.end())return false;
    entries.erase(end,entries.end());
    return true;
  }
  void SaveRecordings(nlohmann::json updated,std::string latest) {
    recent.swap(updated);
    last_dataset.swap(latest);
    try { Save(); }
    catch(...) {
      recent.swap(updated);
      last_dataset.swap(latest);
      throw;
    }
  }
};
} // namespace studio
