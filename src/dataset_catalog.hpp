#pragma once
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>

namespace studio {
// A downloader creates directories before it finishes. Only completed manifests
// with their listed files are offered as ready-to-open samples.
inline bool LocalSampleReady(const std::filesystem::path&root,const nlohmann::json&entry) {
  try {
    const auto relative=std::filesystem::path(entry.value("sample_path",""));
    if(relative.empty()||relative.is_absolute())return false;
    for(const auto&part:relative)if(part=="..")return false;
    const auto folder=root/relative;
    std::ifstream file(folder/"SOURCE.json");if(!file)return false;
    nlohmann::json source;file>>source;
    if(entry.contains("sampler")&&!source.value("complete",false))return false;
    if(source.contains("complete")&&!source.value("complete",false))return false;
    if(!source.contains("files")||!source.at("files").is_array()||source.at("files").empty())return false;
    for(const auto&item:source.at("files")) {
      const auto path=std::filesystem::path(item.at("path").get<std::string>());
      if(path.empty()||path.is_absolute())return false;
      for(const auto&part:path)if(part=="..")return false;
      const auto actual=!entry.contains("sampler")&&*path.begin()==folder.filename()?folder.parent_path()/path:folder/path;
      if(!std::filesystem::is_regular_file(actual))return false;
    }
    return true;
  } catch(const std::exception&){return false;}
}
} // namespace studio
