#include "input_file_picker.hpp"

#ifndef _WIN32
#include <imgui.h>

#include <algorithm>
#include <cstdlib>
#include <utility>
#endif

namespace studio {
namespace fs = std::filesystem;

bool HasSurroundManifest(const fs::path& folder) {
  std::error_code error;
  return fs::is_regular_file(folder / "surround.json", error);
}

#ifndef _WIN32
namespace {
constexpr const char* popup_id = "Choose input##DatasetFilePicker";
}

void InputFilePicker::Open(Mode mode, const std::string& initial_path) {
  mode_ = mode;
  std::error_code error;
  if (const char* home = std::getenv("HOME")) home_ = fs::u8path(home);
  if (!fs::is_directory(home_, error)) home_ = fs::current_path(error);

  auto initial = fs::u8path(initial_path);
  if (fs::is_regular_file(initial, error)) initial = initial.parent_path();
  if (!fs::is_directory(initial, error)) initial = directory_;
  if (!fs::is_directory(initial, error)) initial = home_;
  auto absolute = fs::absolute(initial, error);
  if (!error) initial = std::move(absolute);
  ReadDirectory(initial);
  ImGui::OpenPopup(popup_id);
}

void InputFilePicker::ReadDirectory(const fs::path& directory) {
  directory_ = directory.lexically_normal();
  selected_.clear();
  entries_.clear();
  reset_scroll_ = true;
  has_surround_manifest_ = mode_ == Mode::Surround && HasSurroundManifest(directory_);
  std::error_code error;
  for (fs::directory_iterator item(directory_, error), end; !error && item != end; item.increment(error)) {
    const auto name = item->path().filename().u8string();
    if (!show_hidden_ && !name.empty() && name.front() == '.') continue;
    std::error_code status_error;
    const auto status = item->status(status_error);
    const bool is_directory = fs::is_directory(status);
    if (is_directory || (mode_ == Mode::File && fs::is_regular_file(status))) {
      entries_.push_back({item->path(), name, is_directory});
    }
  }
  error_ = error ? "Could not read this folder. Choose another folder." : "";
  std::sort(entries_.begin(), entries_.end(), [](const Entry& left, const Entry& right) {
    if (left.directory != right.directory) return left.directory;
    return left.name < right.name;
  });
}

std::optional<fs::path> InputFilePicker::Draw() {
  const auto* viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(viewport->GetCenter(), ImGuiCond_Appearing, {.5f, .5f});
  ImGui::SetNextWindowSize({std::min(620.f, viewport->WorkSize.x - 24.f), 0}, ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal(popup_id, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return {};

  const auto parent = directory_.parent_path();
  ImGui::BeginDisabled(parent.empty() || parent == directory_);
  if (ImGui::Button("Up")) ReadDirectory(parent);
  ImGui::EndDisabled();
  ImGui::SameLine();
  if (ImGui::Button("Home")) ReadDirectory(home_);
  ImGui::SameLine();
  if (ImGui::Checkbox("Show hidden", &show_hidden_)) ReadDirectory(directory_);
  ImGui::TextWrapped("%s", directory_.u8string().c_str());
  if (!error_.empty()) ImGui::TextWrapped("%s", error_.c_str());

  fs::path next_directory;
  std::optional<fs::path> result;
  const float list_height = std::clamp(viewport->WorkSize.y * .42f, 110.f, 330.f);
  if (ImGui::BeginChild("Entries", {0, list_height}, ImGuiChildFlags_Borders)) {
    if (reset_scroll_) ImGui::SetScrollY(0);
    reset_scroll_ = false;
    if (entries_.empty()) ImGui::TextDisabled("%s", mode_ == Mode::File ? "No files or folders" : "No subfolders");
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(entries_.size()));
    while (clipper.Step()) {
      for (int index = clipper.DisplayStart; index < clipper.DisplayEnd; ++index) {
        const auto& entry = entries_[index];
        ImGui::PushID(index);
        const bool activated = ImGui::Selectable("##Entry", entry.path == selected_,
                                                 ImGuiSelectableFlags_AllowDoubleClick,
                                                 {0, ImGui::GetTextLineHeight()});
        const auto position = ImGui::GetItemRectMin();
        auto* draw = ImGui::GetWindowDrawList();
        const auto label = entry.directory ? entry.name + "/" : entry.name;
        draw->AddText({position.x + 4.f, position.y + ImGui::GetStyle().ItemSpacing.y * .5f},
                      ImGui::GetColorU32(ImGuiCol_Text), label.c_str());
        if (ImGui::CalcTextSize(label.c_str()).x > ImGui::GetItemRectSize().x - 12.f) {
          ImGui::SetItemTooltip("%s", label.c_str());
        }
        ImGui::PopID();
        if (!activated) continue;
        if (entry.directory) next_directory = entry.path;
        else {
          selected_ = entry.path;
          if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) result = selected_;
        }
      }
    }
  }
  ImGui::EndChild();
  if (!next_directory.empty()) ReadDirectory(next_directory);

  const bool file = mode_ == Mode::File;
  if (mode_ == Mode::Surround && !has_surround_manifest_) {
    ImGui::TextDisabled("Choose a folder containing surround.json.");
  }
  const bool can_open = file ? !selected_.empty()
    : error_.empty() && (mode_ != Mode::Surround || has_surround_manifest_);
  ImGui::BeginDisabled(!can_open);
  if (ImGui::Button(file ? "Open file" : "Choose this folder")) result = file ? selected_ : directory_;
  ImGui::EndDisabled();
  ImGui::SameLine();
  if (ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape) || result) ImGui::CloseCurrentPopup();
  ImGui::EndPopup();
  return result;
}
#endif

}  // namespace studio
