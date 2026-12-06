#pragma once

#include <filesystem>
#include <optional>

struct GLFWwindow;

namespace studio {

std::optional<std::filesystem::path> PickCameraInput(GLFWwindow* owner, bool folder);

} // namespace studio
