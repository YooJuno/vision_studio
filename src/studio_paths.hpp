#pragma once

#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace studio {

inline std::filesystem::path EnvironmentPath(const char* name) {
#ifdef _WIN32
  const std::string key(name);
  const std::wstring wide_key(key.begin(), key.end());
  const auto* value = _wgetenv(wide_key.c_str());
  return value ? std::filesystem::path(value) : std::filesystem::path{};
#else
  const auto* value = std::getenv(name);
  return value ? std::filesystem::path(value) : std::filesystem::path{};
#endif
}

inline std::filesystem::path DefaultPython() {
  const auto override_path = EnvironmentPath("VISION_STUDIO_PYTHON");
  return override_path.empty() ? std::filesystem::u8path(STUDIO_PYTHON) : override_path;
}

inline std::filesystem::path ExecutablePath() {
#ifdef _WIN32
  std::vector<wchar_t> buffer(256);
  while (buffer.size() <= 32768) {
    const auto size = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (size == 0) break;
    if (size < buffer.size()) return std::filesystem::canonical(std::wstring(buffer.data(), size));
    buffer.resize(buffer.size() * 2);
  }
  throw std::runtime_error("Could not locate Vision Studio executable");
#elif defined(__APPLE__)
  std::uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  std::vector<char> buffer(size);
  if (_NSGetExecutablePath(buffer.data(), &size) != 0) {
    throw std::runtime_error("Could not locate Vision Studio executable");
  }
  return std::filesystem::canonical(buffer.data());
#else
  return std::filesystem::canonical("/proc/self/exe");
#endif
}

inline std::filesystem::path InstalledStateRoot() {
#ifdef _WIN32
  const auto local = EnvironmentPath("LOCALAPPDATA");
  if (!local.empty()) return local / "Vision Studio";
  const auto profile = EnvironmentPath("USERPROFILE");
  if (!profile.empty()) return profile / "AppData" / "Local" / "Vision Studio";
#elif defined(__APPLE__)
  const auto home = EnvironmentPath("HOME");
  if (!home.empty()) return home / "Library" / "Application Support" / "Vision Studio";
#else
  const auto data = EnvironmentPath("XDG_DATA_HOME");
  if (data.is_absolute()) return data / "vision-studio";
  const auto home = EnvironmentPath("HOME");
  if (!home.empty()) return home / ".local" / "share" / "vision-studio";
#endif
  throw std::runtime_error("Could not find the user data folder. Set VISION_STUDIO_STATE_DIR.");
}

struct StudioPaths {
  std::filesystem::path resources;
  std::filesystem::path state;
  std::filesystem::path python;
  std::filesystem::path kernels;
  bool packaged{};

  static StudioPaths Resolve() {
    const auto executable_dir = ExecutablePath().parent_path();
#ifdef __APPLE__
    const auto package_root = executable_dir.parent_path() / "Resources";
#else
    const auto package_root = executable_dir;
#endif
    StudioPaths paths;
    paths.packaged = std::filesystem::is_regular_file(package_root / "release.json");
    paths.resources = paths.packaged ? package_root : std::filesystem::u8path(STUDIO_SOURCE_DIR);
    if (!std::filesystem::is_regular_file(paths.resources / "python" / "studio_worker.py") ||
        !std::filesystem::is_regular_file(paths.resources / "config" / "datasets.json")) {
      throw std::runtime_error("Vision Studio files are missing. Extract the complete release package.");
    }

    paths.state = EnvironmentPath("VISION_STUDIO_STATE_DIR");
    if (paths.state.empty()) paths.state = paths.packaged ? InstalledStateRoot() : paths.resources;
    paths.state = std::filesystem::absolute(paths.state).lexically_normal();
    paths.python = EnvironmentPath("VISION_STUDIO_PYTHON");
    if (paths.python.empty() && paths.packaged) {
#ifdef _WIN32
      paths.python = package_root / "runtime" / "python.exe";
#else
      paths.python = package_root / "runtime" / "bin" / "python3";
#endif
      if (!std::filesystem::is_regular_file(paths.python)) {
        throw std::runtime_error("Bundled Python is missing. Extract the complete release package.");
      }
    }
    if (paths.python.empty()) paths.python = DefaultPython();
#ifdef _WIN32
    constexpr auto library = "vision_kernels.dll";
#elif defined(__APPLE__)
    constexpr auto library = "libvision_kernels.dylib";
#else
    constexpr auto library = "libvision_kernels.so";
#endif
    paths.kernels = (paths.packaged ? package_root / "native" : executable_dir) / library;
    if (!std::filesystem::is_regular_file(paths.kernels)) {
      throw std::runtime_error("Vision Studio native algorithms are missing. Extract the complete package or rebuild.");
    }
    return paths;
  }

  void ShareStateWithWorkers() const {
#ifdef _WIN32
    const bool failed = _wputenv_s(L"VISION_STUDIO_STATE_DIR", state.c_str()) != 0 ||
                        _wputenv_s(L"VISION_STUDIO_KERNEL_LIBRARY", kernels.c_str()) != 0;
#else
    const bool failed = setenv("VISION_STUDIO_STATE_DIR", state.c_str(), 1) != 0 ||
                        setenv("VISION_STUDIO_KERNEL_LIBRARY", kernels.c_str(), 1) != 0;
#endif
    if (failed) throw std::runtime_error("Could not configure the user data folder for Python workers");
  }
};

} // namespace studio
