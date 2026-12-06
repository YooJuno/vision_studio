#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace studio {

struct DatasetDownloadSnapshot {
  bool active{}, complete{}, cancelled{}, total_known{};
  std::string dataset_id, phase{"idle"}, message, error;
  std::uint64_t downloaded_bytes{}, total_bytes{}, max_bytes{}, files_done{}, files_total{}, revision{};
  std::filesystem::path result_path;
};

struct DatasetDownloadOptions {
  // Let the Python HTTP timeout unwind and release its cache lock first.
  std::chrono::milliseconds cancellation_grace{35000};
  std::chrono::milliseconds idle_timeout{90000};
  std::chrono::milliseconds total_timeout{1800000};
};

// Owns a dedicated downloader process and management thread. Start/Cancel/Get
// never wait for the network or child exit. Destruction stops and joins it.
class DatasetDownload {
public:
  explicit DatasetDownload(std::filesystem::path root, std::filesystem::path python = {},
                           DatasetDownloadOptions options = {}, std::filesystem::path state_root = {});
  ~DatasetDownload();
  DatasetDownload(const DatasetDownload&) = delete;
  DatasetDownload& operator=(const DatasetDownload&) = delete;

  bool Start(const std::string& dataset_id, const std::filesystem::path& cache, std::uint64_t max_bytes);
  void Cancel();
  DatasetDownloadSnapshot Get() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace studio
