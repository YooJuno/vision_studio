#pragma once
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <stdexcept>
#include <nlohmann/json.hpp>

namespace studio {
struct StudioSettings {
  std::filesystem::path file,dataset_cache;
  std::uint64_t download_max_bytes{160'000'000};
  bool open_after_download{true};
  nlohmann::json recent=nlohmann::json::array();
  std::string last_dataset,warning;

  explicit StudioSettings(const std::filesystem::path&root):
    file(root/".cache"/"settings.json"),dataset_cache(root/".cache"/"examples") {
    if(!std::filesystem::exists(file))return;
    try {
      std::ifstream stream(file);nlohmann::json value;stream>>value;
      auto path=std::filesystem::u8path(value.value("dataset_cache",dataset_cache.u8string()));
      if(!path.is_absolute())throw std::runtime_error("Saved dataset folder is not absolute");
      dataset_cache=path.lexically_normal();
      download_max_bytes=std::clamp(value.value("download_max_bytes",download_max_bytes),std::uint64_t(1'000'000),std::uint64_t(250'000'000));
      open_after_download=value.value("open_after_download",true);
      last_dataset=value.value("last_dataset","");
      if(value.contains("recent")&&value.at("recent").is_array()) {
        for(const auto&entry:value.at("recent"))if(entry.is_object()&&entry.contains("path")&&entry.at("path").is_string())recent.push_back(entry);
        while(recent.size()>12)recent.erase(recent.end()-1);
      }
    } catch(const std::exception&e){warning=std::string("Could not read saved settings: ")+e.what();}
  }
  void Save() {
    std::filesystem::create_directories(file.parent_path());
    const auto temporary=std::filesystem::path(file.u8string()+".tmp");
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
    if(source.value("synthetic",false)||!source.contains("input_path")||!source.at("input_path").is_string())return;
    const auto path=source.at("input_path").get<std::string>();if(path.empty())return;
    last_dataset=path;
    for(auto it=recent.begin();it!=recent.end();) {
      if(it->value("path","")==path)it=recent.erase(it);else ++it;
    }
    recent.insert(recent.begin(),nlohmann::json{{"path",path},{"format",source.value("dataset_format","unknown")},
      {"frames",source.value("count",0)}});
    while(recent.size()>12)recent.erase(recent.end()-1);
    Save();
  }
};
} // namespace studio
