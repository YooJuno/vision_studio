#include "dataset_download.hpp"
#include "studio_paths.hpp"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace studio {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::milliseconds;
constexpr std::size_t MaxEventBytes = 1024 * 1024;

// All native handles belong to the management thread. Timed reads let it
// observe cancellation and shutdown without another thread closing a pipe.
class Child {
public:
  Child() = default;
  Child(const Child&) = delete;
  Child& operator=(const Child&) = delete;
  ~Child() {
    Stop();
#ifdef _WIN32
    // Keep process handles alive through RemoveOwnedLock: cleanup must refer
    // to the same process objects whose membership/termination we observed.
    for (const auto& member : members_) CloseHandle(member.handle);
    if (process_) CloseHandle(process_);
    if (job_) CloseHandle(job_);
#endif
  }

  void Open(const fs::path& python, const std::vector<fs::path>& arguments, const fs::path& log) {
#ifdef _WIN32
    SECURITY_ATTRIBUTES attributes{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE child_output = nullptr;
    if (!CreatePipe(&read_, &child_output, &attributes, 0))
      throw std::runtime_error("Cannot create dataset progress pipe");
    SetHandleInformation(read_, HANDLE_FLAG_INHERIT, 0);
    HANDLE input = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                              &attributes, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE error = CreateFileW(log.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                              &attributes, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (input == INVALID_HANDLE_VALUE || error == INVALID_HANDLE_VALUE) {
      if (input != INVALID_HANDLE_VALUE) CloseHandle(input);
      if (error != INVALID_HANDLE_VALUE) CloseHandle(error);
      CloseHandle(child_output);
      throw std::runtime_error("Cannot open dataset worker input/log");
    }
    const auto quote = [](const std::wstring& value) {
      std::wstring result = L"\"";
      std::size_t slashes = 0;
      for (wchar_t c : value) {
        if (c == L'\\') { ++slashes; continue; }
        result.append(c == L'"' ? slashes * 2 + 1 : slashes, L'\\');
        slashes = 0;
        result += c;
      }
      result.append(slashes * 2, L'\\');
      return result + L'"';
    };
    std::wstring command = quote(python.wstring());
    for (const auto& argument : arguments) command += L" " + quote(argument.wstring());
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = input;
    startup.hStdOutput = child_output;
    startup.hStdError = error;
    job_ = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!job_ || !SetInformationJobObject(job_, JobObjectExtendedLimitInformation,
                                          &limits, sizeof(limits))) {
      const auto job_error = GetLastError();
      CloseHandle(input); CloseHandle(error); CloseHandle(child_output);
      throw std::runtime_error("Cannot create dataset process job (Windows error " +
                               std::to_string(job_error) + ")");
    }
    PROCESS_INFORMATION process{};
    const bool ok = CreateProcessW(python.c_str(), command.data(), nullptr, nullptr, TRUE,
                                  CREATE_NO_WINDOW | CREATE_SUSPENDED, nullptr, nullptr, &startup, &process) != 0;
    const auto code = ok ? ERROR_SUCCESS : GetLastError();
    CloseHandle(input);
    CloseHandle(error);
    CloseHandle(child_output);
    if (!ok) throw std::runtime_error("Cannot start dataset Python runtime (Windows error " +
                                     std::to_string(code) + ")");
    process_ = process.hProcess;
    pid_ = process.dwProcessId;
    // A Windows venv python.exe is a launcher, not the final interpreter.
    // Assign it before any code runs so its interpreter and nested-job
    // descendants cannot escape the process tree we own.
    if (!AssignProcessToJobObject(job_, process_)) {
      const auto job_error = GetLastError();
      CloseHandle(process.hThread);
      throw std::runtime_error("Cannot assign dataset worker to its job (Windows error " +
                               std::to_string(job_error) + ")");
    }
    const auto resumed = ResumeThread(process.hThread);
    CloseHandle(process.hThread);
    if (resumed == static_cast<DWORD>(-1))
      throw std::runtime_error("Cannot resume dataset worker");
#else
    int output[2];
#ifdef __linux__
    if (pipe2(output, O_CLOEXEC) != 0)
#else
    if (pipe(output) != 0)
#endif
      throw std::runtime_error("Cannot create dataset progress pipe");
#ifndef __linux__
    for (int fd : output) fcntl(fd, F_SETFD, FD_CLOEXEC);
#endif
    const int input = open("/dev/null", O_RDONLY | O_CLOEXEC);
    const int error = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (input < 0 || error < 0) {
      if (input >= 0) close(input);
      if (error >= 0) close(error);
      close(output[0]); close(output[1]);
      throw std::runtime_error("Cannot open dataset worker input/log");
    }
    posix_spawn_file_actions_t actions;
    int rc = posix_spawn_file_actions_init(&actions);
    if (!rc) {
      posix_spawn_file_actions_adddup2(&actions, input, STDIN_FILENO);
      posix_spawn_file_actions_adddup2(&actions, output[1], STDOUT_FILENO);
      posix_spawn_file_actions_adddup2(&actions, error, STDERR_FILENO);
      std::vector<std::string> args{python.string()};
      for (const auto& argument : arguments) args.push_back(argument.string());
      std::vector<char*> argv;
      for (auto& arg : args) argv.push_back(arg.data());
      argv.push_back(nullptr);
      rc = posix_spawnp(&pid_, python.c_str(), &actions, nullptr, argv.data(), environ);
      posix_spawn_file_actions_destroy(&actions);
    }
    close(input); close(error); close(output[1]);
    if (rc) {
      close(output[0]); pid_ = -1;
      throw std::runtime_error(std::string("Cannot start dataset Python runtime: ") + std::strerror(rc));
    }
    read_ = output[0];
    fcntl(read_, F_SETFL, fcntl(read_, F_GETFL) | O_NONBLOCK);
#endif
  }

  std::uint64_t Pid() const { return static_cast<std::uint64_t>(pid_ > 0 ? pid_ : 0); }
  bool Exited() {
    if (exited_) return true;
#ifdef _WIN32
    CaptureMembers();
    if (!process_ || WaitForSingleObject(process_, 0) != WAIT_OBJECT_0) return false;
    DWORD code = 1;
    GetExitCodeProcess(process_, &code);
    exit_code_ = static_cast<int>(code);
    // The launcher's exit alone does not prove its interpreter has stopped.
    JOBOBJECT_BASIC_ACCOUNTING_INFORMATION accounting{};
    if (!QueryInformationJobObject(job_, JobObjectBasicAccountingInformation,
                                    &accounting, sizeof(accounting), nullptr))
      throw std::runtime_error("Cannot query dataset process job");
    if (accounting.ActiveProcesses) return false;
#else
    if (pid_ <= 0) return false;
    int status = 0;
    const auto result = waitpid(pid_, &status, WNOHANG);
    if (result == 0 || (result < 0 && errno == EINTR)) return false;
    if (result < 0 && errno != ECHILD) throw std::runtime_error("Cannot wait for dataset worker");
    exit_code_ = result < 0 ? 1 : WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
#endif
    exited_ = true;
    return true;
  }
  int ExitCode() const { return exit_code_; }

  std::string Read(bool& eof) {
    std::array<char, 8192> buffer{};
#ifdef _WIN32
    DWORD available = 0;
    if (!PeekNamedPipe(read_, nullptr, 0, nullptr, &available, nullptr)) {
      if (GetLastError() == ERROR_BROKEN_PIPE) { eof = true; return {}; }
      throw std::runtime_error("Cannot read dataset progress pipe");
    }
    if (!available) { WaitForSingleObject(process_, 50); return {}; }
    DWORD received = 0;
    if (!ReadFile(read_, buffer.data(), std::min<DWORD>(available, static_cast<DWORD>(buffer.size())),
                  &received, nullptr)) throw std::runtime_error("Cannot read dataset progress");
    return {buffer.data(), received};
#else
    pollfd descriptor{read_, POLLIN | POLLHUP, 0};
    const int ready = poll(&descriptor, 1, 50);
    if (!ready || (ready < 0 && errno == EINTR)) return {};
    if (ready < 0) throw std::runtime_error("Cannot poll dataset progress pipe");
    const auto received = read(read_, buffer.data(), buffer.size());
    if (received == 0) { eof = true; return {}; }
    if (received < 0 && (errno == EAGAIN || errno == EINTR)) return {};
    if (received < 0) throw std::runtime_error("Cannot read dataset progress");
    return {buffer.data(), static_cast<std::size_t>(received)};
#endif
  }

  // Only called here on close, protocol failure or an expired deadline.
  void Stop() noexcept {
#ifdef _WIN32
    if (stopped_) return;
    stopped_ = true;
    // Capture real interpreter handles before terminating the launcher: its
    // own kill-on-close job may otherwise remove them from the PID list.
    try { CaptureMembers(); } catch (...) {}
    if (job_) TerminateJobObject(job_, 1);
    // Also handles launch failure before assignment, while still suspended.
    if (process_ && WaitForSingleObject(process_, 0) != WAIT_OBJECT_0) TerminateProcess(process_, 1);
    const auto deadline = Clock::now() + std::chrono::seconds(5);
    const auto wait = [&](HANDLE handle) {
      const auto remaining = std::chrono::duration_cast<Milliseconds>(deadline - Clock::now()).count();
      return WaitForSingleObject(handle, static_cast<DWORD>(std::max<std::int64_t>(0, remaining))) == WAIT_OBJECT_0;
    };
    exited_ = process_ && wait(process_);
    for (const auto& member : members_) wait(member.handle);
    if (read_) { CloseHandle(read_); read_ = nullptr; }
#else
    if (pid_ > 0 && !exited_) {
      kill(pid_, SIGKILL);
      int status = 0;
      while (waitpid(pid_, &status, 0) < 0 && errno == EINTR) {}
      exited_ = true;
    }
    if (read_ >= 0) { close(read_); read_ = -1; }
#endif
  }
  bool OwnsExitedPid(std::uint64_t owner) const {
#ifdef _WIN32
    HANDLE owned = owner == Pid() ? process_ : nullptr;
    for (const auto& member : members_)
      if (owner == member.pid) owned = member.handle;
    if (!owned || WaitForSingleObject(owned, 0) != WAIT_OBJECT_0) return false;
    // Conservatively reject a reused PID belonging to a different process
    // object; never infer ownership from an arbitrary dead PID in a lock.
    HANDLE current = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE,
                                 static_cast<DWORD>(owner));
    if (!current) return GetLastError() == ERROR_INVALID_PARAMETER;
    FILETIME created{}, exited{}, kernel{}, user{}, current_created{}, unused1{}, unused2{}, unused3{};
    const bool same = GetProcessTimes(owned, &created, &exited, &kernel, &user) &&
      GetProcessTimes(current, &current_created, &unused1, &unused2, &unused3) &&
      created.dwLowDateTime == current_created.dwLowDateTime && created.dwHighDateTime == current_created.dwHighDateTime &&
      WaitForSingleObject(current, 0) == WAIT_OBJECT_0;
    CloseHandle(current);
    return same;
#else
    return owner == Pid() && exited_;
#endif
  }

private:
#ifdef _WIN32
  struct Member { DWORD pid; HANDLE handle; };
  void CaptureMembers() {
    if (!job_) return;
    // The list includes all nested jobs (including CPython's venv job).
    // Verify membership again after OpenProcess to reject PID-reuse races.
    for (std::size_t capacity = 16; capacity <= 4096; capacity *= 2) {
      std::vector<ULONG_PTR> storage(capacity + 2);
      auto* list = reinterpret_cast<JOBOBJECT_BASIC_PROCESS_ID_LIST*>(storage.data());
      const auto bytes = static_cast<DWORD>(storage.size() * sizeof(ULONG_PTR));
      if (!QueryInformationJobObject(job_, JobObjectBasicProcessIdList, list, bytes, nullptr)) {
        if (GetLastError() == ERROR_MORE_DATA) continue;
        throw std::runtime_error("Cannot enumerate dataset worker processes");
      }
      if (list->NumberOfProcessIdsInList < list->NumberOfAssignedProcesses) continue;
      for (DWORD i = 0; i < list->NumberOfProcessIdsInList; ++i) {
        const auto pid = static_cast<DWORD>(list->ProcessIdList[i]);
        if (pid == pid_ || std::any_of(members_.begin(), members_.end(),
                                      [&](const auto& member) { return member.pid == pid; })) continue;
        HANDLE handle = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
        if (!handle) continue; // It may have exited between enumeration and open.
        BOOL owned = FALSE;
        if (!IsProcessInJob(handle, job_, &owned) || !owned) { CloseHandle(handle); continue; }
        try { members_.push_back({pid, handle}); }
        catch (...) { CloseHandle(handle); throw; }
      }
      return;
    }
    throw std::runtime_error("Dataset process job has too many processes");
  }
  HANDLE process_{nullptr}, read_{nullptr}, job_{nullptr};
  std::vector<Member> members_;
  DWORD pid_{};
  bool stopped_{};
#else
  pid_t pid_{-1};
  int read_{-1};
#endif
  bool exited_{};
  int exit_code_{1};
};

std::uint64_t Number(const Json& event, const char* key, std::uint64_t fallback) {
  const auto it = event.find(key);
  if (it == event.end()) return fallback;
  if (it->is_number_unsigned()) return it->get<std::uint64_t>();
  if (it->is_number_integer() && it->get<std::int64_t>() >= 0)
    return static_cast<std::uint64_t>(it->get<std::int64_t>());
  throw std::runtime_error(std::string("Invalid dataset progress number: ") + key);
}

void RemoveOwnedLock(const fs::path& cache, const Child& child) noexcept {
  try {
    const auto path = cache / "dataset-download.lock";
    if (fs::symlink_status(path).type() != fs::file_type::regular || fs::file_size(path) > 64) return;
    std::ifstream stream(path);
    std::uint64_t owner = 0;
    if (!(stream >> owner) || !child.OwnsExitedPid(owner)) return;
    std::string extra;
    if (stream >> extra) return;
    stream.close();
    std::error_code ignored;
    fs::remove(path, ignored);
  } catch (...) {}
}

} // namespace

struct DatasetDownload::Impl {
  struct Job { std::string id; fs::path cache; std::uint64_t budget; };
  fs::path root, python, state_root;
  DatasetDownloadOptions options;
  mutable std::mutex mutex;
  std::condition_variable condition;
  DatasetDownloadSnapshot state;
  std::optional<Job> pending;
  bool stopping{}, cancel_requested{};
  std::thread thread;

  Impl(fs::path app_root, fs::path interpreter, DatasetDownloadOptions settings, fs::path state_path)
      : root(std::move(app_root)),
        python(interpreter.empty() ? DefaultPython() : std::move(interpreter)),
        state_root(state_path.empty() ? root : std::move(state_path)), options(settings) {
    if (options.cancellation_grace.count() < 0 || options.idle_timeout.count() <= 0 || options.total_timeout.count() <= 0)
      throw std::invalid_argument("Dataset download deadlines must be positive");
    thread = std::thread([this] { Loop(); });
  }
  ~Impl() {
    { std::lock_guard<std::mutex> lock(mutex); stopping = true; pending.reset(); }
    condition.notify_one();
    if (thread.joinable()) thread.join();
  }
  template<class F> void Publish(F change) {
    std::lock_guard<std::mutex> lock(mutex);
    change(state); ++state.revision;
  }
  std::pair<bool, bool> Flags() const {
    std::lock_guard<std::mutex> lock(mutex);
    return {stopping, cancel_requested};
  }
  void Finish(const std::string& phase, const std::string& message, const std::string& error = {}, const fs::path& result = {}) {
    Publish([&](auto& s) {
      s.active = false; s.phase = phase; s.message = message; s.error = error;
      s.complete = phase == "complete"; s.cancelled = phase == "cancelled"; s.result_path = result;
    });
  }
  void Loop() {
    for (;;) {
      Job job;
      { std::unique_lock<std::mutex> lock(mutex);
        condition.wait(lock, [&] { return stopping || pending.has_value(); });
        if (stopping) return;
        job = std::move(*pending); pending.reset(); }
      Run(job);
    }
  }
  void Run(const Job& job) {
    Child child;
    fs::path cache, cancellation;
    std::string final_phase, final_message, final_error;
    fs::path final_result;
    const auto finish = [&](const std::string& phase, const std::string& message,
                            const std::string& error = {}, const fs::path& result = {}) {
      final_phase = phase; final_message = message; final_error = error; final_result = result;
    };
    try {
      if (Flags().second) { Finish("cancelled", "Cancelled before download started"); return; }
      fs::create_directories(job.cache);
      cache = fs::canonical(job.cache);
      fs::create_directories(state_root / ".cache");
      static std::atomic<std::uint64_t> serial{0};
      cancellation = cache / (".download-cancel-" + std::to_string(Clock::now().time_since_epoch().count()) +
                               "-" + std::to_string(++serial));
      child.Open(python, {"-B", "-u", root / "python" / "dataset_download.py", "--dataset", fs::u8path(job.id),
                         "--cache", cache, "--max-bytes", std::to_string(job.budget), "--cancel-file", cancellation},
                 state_root / ".cache" / "dataset-download.log");
      const auto began = Clock::now();
      auto last_activity = began;
      std::optional<Clock::time_point> cancel_at, terminal_at;
      bool eof = false;
      std::string buffer, terminal, terminal_message, terminal_error;
      fs::path result;
      const auto event = [&](const std::string& line) {
        if (line.empty() || line == "\r") return;
        if (line.size() > MaxEventBytes) throw std::runtime_error("Dataset progress event is too large");
        const auto value = Json::parse(line);
        if (!value.is_object()) throw std::runtime_error("Dataset progress must be a JSON object");
        if (value.contains("dataset_id") && value.at("dataset_id").get<std::string>() != job.id)
          throw std::runtime_error("Dataset progress belongs to a different dataset");
        const auto type = value.at("type").get<std::string>();
        if (!terminal.empty()) throw std::runtime_error("Dataset worker sent events after its terminal event");
        if (type != "progress" && type != "complete" && type != "error" && type != "cancelled")
          throw std::runtime_error("Unknown dataset progress event: " + type);
        Publish([&](auto& s) {
          s.downloaded_bytes = Number(value, "bytes_done", Number(value, "downloaded_bytes", s.downloaded_bytes));
          s.max_bytes = Number(value, "max_bytes", s.max_bytes);
          if (value.contains("total_bytes")) { s.total_bytes = Number(value, "total_bytes", 0); s.total_known = true; }
          s.files_done = Number(value, "files_done", s.files_done);
          s.files_total = Number(value, "files_total", s.files_total);
          s.message = value.value("message", s.message);
          if (!cancel_requested) s.phase = value.value("phase", type == "progress" ? "downloading" : type);
        });
        if (type == "progress") return;
        terminal = type; terminal_at = Clock::now();
        terminal_message = value.value("message", type == "complete" ? "Dataset downloaded and validated" : type);
        terminal_error = value.value("error", type == "error" ? "Dataset download failed" : "");
        if (type == "complete") {
          if (value.value("dataset_id", "") != job.id) throw std::runtime_error("Completion has no matching dataset ID");
          const auto path = fs::u8path(value.at("path").get<std::string>());
          result = fs::canonical(path.is_absolute() ? path : cache / path);
          // The Python catalog uses cache/ID as each dataset's complete root.
          // Comparing against the canonical cache plus a single validated ID
          // also rejects a dataset-ID symlink that escapes the cache.
          if (result != cache / fs::u8path(job.id) || !fs::is_directory(result))
            throw std::runtime_error("Dataset completion path does not match the requested cache/dataset");
        }
      };
      for (;;) {
        const auto [stop, cancel] = Flags();
        const auto now = Clock::now();
        if (stop) { child.Stop(); finish("cancelled", "Download stopped while closing"); break; }
        if (cancel && !cancel_at) {
          std::ofstream file(cancellation, std::ios::binary | std::ios::trunc);
          file << "cancel\n"; file.close();
          if (!file) throw std::runtime_error("Cannot write the dataset cancellation file");
          cancel_at = now;
          Publish([](auto& s) { s.phase = "cancelling"; s.message = "Waiting for the download worker to cancel safely..."; });
        }
        if (cancel_at && now - *cancel_at >= options.cancellation_grace) {
          child.Stop(); finish("cancelled", "Cancelled; unresponsive download worker was stopped"); break;
        }
        if (now - began >= options.total_timeout || (!cancel_at && now - last_activity >= options.idle_timeout))
          throw std::runtime_error("Dataset download worker timed out without completing");
        if (terminal_at && now - *terminal_at > std::chrono::seconds(5))
          throw std::runtime_error("Dataset worker did not exit after its terminal event");
        // Observe exit before reading as well: a timed empty read may race a
        // child writing its final event and exiting (notably on Windows).
        // Only an empty read made after observed exit proves a drained pipe.
        const bool exited_before_read = child.Exited();
        const auto data = child.Read(eof);
        if (!data.empty()) {
          last_activity = Clock::now(); buffer += data;
          std::size_t end;
          while ((end = buffer.find('\n')) != std::string::npos) {
            event(buffer.substr(0, end)); buffer.erase(0, end + 1);
          }
          if (buffer.size() > MaxEventBytes) throw std::runtime_error("Dataset progress event is too large");
        }
        const bool exited = exited_before_read || child.Exited();
        if (!exited) {
          if (eof) std::this_thread::sleep_for(Milliseconds(50));
          continue;
        }
        if (!exited_before_read && !eof) continue;
        // Do not wait for EOF if an unrelated process inherited a writer
        // handle, but drain every byte buffered before the observed exit.
        if (!eof && !data.empty()) continue;
        if (!buffer.empty()) event(buffer);
        if (cancel || terminal == "cancelled") finish("cancelled", terminal_message.empty() ? "Download cancelled" : terminal_message);
        else if (terminal == "complete" && child.ExitCode() == 0) finish("complete", terminal_message, {}, result);
        else if (terminal == "error") finish("error", terminal_message, terminal_error);
        else throw std::runtime_error("Dataset worker exited without successful completion (exit " + std::to_string(child.ExitCode()) + ")");
        break;
      }
    } catch (const std::exception& error) {
      child.Stop();
      finish("error", "Dataset download failed", error.what());
    }
    child.Stop();
    if (!cache.empty()) RemoveOwnedLock(cache, child);
    if (!cancellation.empty()) { std::error_code ignored; fs::remove(cancellation, ignored); }
    Finish(final_phase, final_message, final_error, final_result);
  }
};

DatasetDownload::DatasetDownload(fs::path root, fs::path python, DatasetDownloadOptions options, fs::path state_root)
    : impl_(std::make_unique<Impl>(std::move(root), std::move(python), options, std::move(state_root))) {}
DatasetDownload::~DatasetDownload() = default;
bool DatasetDownload::Start(const std::string& id, const fs::path& cache, std::uint64_t budget) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (impl_->state.active || impl_->stopping) return false;
  const auto revision = impl_->state.revision + 1;
  impl_->state = DatasetDownloadSnapshot{};
  auto& s = impl_->state;
  s.revision = revision; s.dataset_id = id; s.max_bytes = budget;
  if (id.empty() || id.size() > 128 || id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != std::string::npos || cache.empty() || !budget) {
    s.phase = "error"; s.error = "Choose a valid dataset ID, cache path and positive byte budget"; return false;
  }
  s.active = true; s.phase = "starting"; s.message = "Starting dataset download...";
  impl_->cancel_requested = false;
  impl_->pending = Impl::Job{id, cache, budget};
  impl_->condition.notify_one();
  return true;
}
void DatasetDownload::Cancel() {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (!impl_->state.active) return;
  impl_->cancel_requested = true;
  impl_->state.phase = "cancelling"; impl_->state.message = "Cancellation requested";
  ++impl_->state.revision;
}
DatasetDownloadSnapshot DatasetDownload::Get() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->state;
}

} // namespace studio
