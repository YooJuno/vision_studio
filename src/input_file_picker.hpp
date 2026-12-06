#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace studio {

bool HasSurroundManifest(const std::filesystem::path& folder);

#ifndef _WIN32
class InputFilePicker {
 public:
  enum class Mode { File, Folder, Surround };

  void Open(Mode mode, const std::string& initial_path);
  std::optional<std::filesystem::path> Draw();

 private:
  struct Entry {
    std::filesystem::path path;
    std::string name;
    bool directory;
  };

  void ReadDirectory(const std::filesystem::path& directory);

  Mode mode_ = Mode::File;
  std::filesystem::path home_, directory_, selected_;
  std::vector<Entry> entries_;
  std::string error_;
  bool show_hidden_ = false;
  bool reset_scroll_ = false;
  bool has_surround_manifest_ = false;
};
#endif

}  // namespace studio
