#pragma once
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>

namespace studio {
// A downloader creates directories before it finishes. Only completed manifests
// with their listed files are offered as ready-to-open samples.
inline bool LocalSampleReadyAt(const std::filesystem::path&folder,const nlohmann::json&entry) {
  try {
    if(folder.empty()||!std::filesystem::is_directory(folder))return false;
    std::ifstream file(folder/"SOURCE.json");if(!file)return false;
    nlohmann::json source;file>>source;
    if(entry.contains("sampler")&&!source.value("complete",false))return false;
    if(source.contains("complete")&&!source.value("complete",false))return false;
    if(!source.contains("files")||!source.at("files").is_array()||source.at("files").empty())return false;
    for(const auto&item:source.at("files")) {
      const auto path=std::filesystem::u8path(item.at("path").get<std::string>());
      if(path.empty()||path.is_absolute())return false;
      for(const auto&part:path)if(part=="..")return false;
      const auto actual=!entry.contains("sampler")&&*path.begin()==folder.filename()?folder.parent_path()/path:folder/path;
      if(!std::filesystem::is_regular_file(actual))return false;
      if(item.contains("bytes")&&std::filesystem::file_size(actual)!=item.at("bytes").get<std::uintmax_t>())return false;
    }
    return true;
  } catch(const std::exception&){return false;}
}
inline bool LocalSampleReady(const std::filesystem::path&root,const nlohmann::json&entry) {
  const auto relative=std::filesystem::u8path(entry.value("sample_path",""));
  if(relative.empty()||relative.is_absolute())return false;
  for(const auto&part:relative)if(part=="..")return false;
  return LocalSampleReadyAt(root/relative,entry);
}
inline std::filesystem::path CachedDatasetPath(const std::filesystem::path&cache,const nlohmann::json&entry) {
  if(entry.value("sample_path","").empty())return {};
  const auto id=entry.value("id","");
  if(id.empty()||id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")!=std::string::npos)return {};
  return cache/std::filesystem::u8path(id);
}
} // namespace studio
