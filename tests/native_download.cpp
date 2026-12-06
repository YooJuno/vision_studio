// Real child processes and JSONL pipes; all input is generated, no network.
#include "dataset_download.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>
#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace {
namespace fs = std::filesystem;
using studio::DatasetDownload;
using studio::DatasetDownloadSnapshot;
using Clock = std::chrono::steady_clock;

void Require(bool value, const std::string& message) {
  if (!value) throw std::runtime_error(message);
}

std::uint64_t NativePid() {
#ifdef _WIN32
  return GetCurrentProcessId();
#else
  return static_cast<std::uint64_t>(getpid());
#endif
}

std::string LockDiagnostic(const fs::path& cache) {
  std::string owner, worker;
  std::ifstream lock(cache / "dataset-download.lock"); std::getline(lock, owner);
  std::ifstream pids(cache / "worker-pids.txt"); std::getline(pids, worker);
  return "; lock_owner=" + owner + "; " + worker + "; native_pid=" + std::to_string(NativePid());
}

template<class Predicate>
DatasetDownloadSnapshot Await(DatasetDownload& download, Predicate predicate, const std::string& message) {
  const auto deadline = Clock::now() + std::chrono::seconds(10);
  while (Clock::now() < deadline) {
    const auto state = download.Get();
    if (predicate(state)) return state;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  const auto state = download.Get();
  throw std::runtime_error(message + "; phase=" + state.phase + "; error=" + state.error);
}

struct Workspace {
  fs::path root, cache;
  Workspace() {
    root = fs::temp_directory_path() / fs::u8path("vision 다운로드 test " +
             std::to_string(Clock::now().time_since_epoch().count()));
    Require(fs::create_directory(root), "Cannot create Unicode test workspace");
    cache = root / fs::u8path("캐시 with spaces");
    fs::create_directory(root / "python");
    fs::create_directory(cache);
    // os.getppid() is the venv launcher on Windows, which is owned by the
    // downloader job. Use the actual test process as the foreign live owner.
    std::ofstream(root / "native-parent.pid") << NativePid() << '\n';
    std::ofstream worker(root / "python" / "dataset_download.py", std::ios::binary);
    worker << R"PY(import argparse,json,os,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--dataset',required=True)
p.add_argument('--cache',required=True)
p.add_argument('--max-bytes',type=int,required=True)
p.add_argument('--cancel-file',required=True)
a=p.parse_args(); cache=Path(a.cache); lock=cache/'dataset-download.lock'
native_pid=int((Path(__file__).resolve().parents[1]/'native-parent.pid').read_text())
(cache/'worker-pids.txt').write_text(f'worker_pid={os.getpid()} parent_pid={os.getppid()}')
def emit(kind,**values):
    event={'type':kind,'dataset_id':a.dataset,'bytes_done':7,'max_bytes':a.max_bytes,**values}
    data=(json.dumps(event,ensure_ascii=False)+'\n').encode('utf-8')
    # Include a split multibyte UTF-8 sequence and multiple pipe writes.
    split=next((index+1 for index,value in enumerate(data) if value>=128),3)
    os.write(sys.stdout.fileno(),data[:split]);time.sleep(.002);os.write(sys.stdout.fileno(),data[split:])
def cancelled(): return Path(a.cancel_file).exists()
if a.dataset=='foreign_lock':
    lock.write_text(str(native_pid)+'\n')
    emit('error',error='Foreign live owner',message='Download already locked');sys.exit(2)
if lock.exists():
    emit('error',error='Cache is locked');sys.exit(2)
lock.write_text(str(os.getpid())+'\n')
try:
    if a.dataset=='malformed':
        print('not valid JSON',flush=True); time.sleep(10)
    elif a.dataset=='oversized':
        sys.stdout.write('x'*(1024*1024+1));sys.stdout.flush();time.sleep(10)
    elif a.dataset=='error':
        emit('error',error='SHA256 mismatch',message='Verification failed');sys.exit(3)
    elif a.dataset=='exit_early':
        emit('progress',phase='downloading',message='Partial data');sys.exit(7)
    elif a.dataset=='descendant_lock':
        script="import os,sys,time;from pathlib import Path;c=Path(sys.argv[1]);(c/'dataset-download.lock').write_text(str(os.getpid())+'\\n');(c/'descendant.pid').write_text(str(os.getpid()));time.sleep(30)"
        subprocess.Popen([sys.executable,'-c',script,str(cache)])
        while not (cache/'descendant.pid').exists(): time.sleep(.005)
        print('malformed after grandchild took the lock',flush=True);time.sleep(30)
    elif a.dataset=='negative':
        emit('progress',bytes_done=-1);time.sleep(10)
    elif a.dataset=='wrong_id':
        emit('progress',dataset_id='someone_else');time.sleep(10)
    elif a.dataset=='bad_path':
        result=cache/'somewhere_else';result.mkdir(exist_ok=True)
        emit('complete',path=str(result));sys.exit(0)
    elif a.dataset in {'wait','silent','idle'}:
        emit('progress',phase='downloading',message='Waiting',files_done=1,files_total=2)
        if a.dataset in {'silent','idle'}:
            while True: time.sleep(.01)
        while not cancelled(): time.sleep(.005)
        (cache/'cooperative-cancel').write_text('yes')
        emit('cancelled',phase='cancelled',message='Cancelled cooperatively')
    else:
        emit('progress',phase='downloading',message='다운로드 중',files_done=1,files_total=2)
        while not (cache/'allow-complete').exists():
            if cancelled():
                emit('cancelled',phase='cancelled',message='Cancelled cooperatively');sys.exit(0)
            time.sleep(.005)
        emit('progress',phase='validating',message='Checking SHA256',bytes_done=9,
             total_bytes=9,files_done=2,files_total=2)
        result=cache/a.dataset; result.mkdir(exist_ok=True)
        (result/'SOURCE.json').write_text('{"complete":true}')
        emit('complete',path=str(result),bytes_done=9,result={'verified':True})
finally:
    if lock.exists() and lock.read_text().strip()==str(os.getpid()): lock.unlink()
)PY";
    Require(bool(worker), "Cannot write fake downloader");
  }
  ~Workspace() { std::error_code ignored; fs::remove_all(root, ignored); }
  void Release() { std::ofstream(cache / "allow-complete") << "yes\n"; }
};

studio::DatasetDownloadOptions FastOptions() {
  studio::DatasetDownloadOptions options;
  options.cancellation_grace = std::chrono::milliseconds(500);
  options.idle_timeout = std::chrono::seconds(3);
  options.total_timeout = std::chrono::seconds(10);
  return options;
}

void ProgressCompletionAndDuplicateStart() {
  Workspace workspace;
  DatasetDownload download(workspace.root, fs::u8path(STUDIO_PYTHON), FastOptions());
  Require(download.Get().phase == "idle", "New service is not idle");
  const auto start = Clock::now();
  Require(download.Start("success", workspace.cache, 100), "Cannot start fake download");
  Require(Clock::now() - start < std::chrono::milliseconds(200), "Start blocked the caller");
  Require(!download.Start("other", workspace.cache, 200), "Concurrent Start replaced an active download");
  auto state = Await(download, [](const auto& s) { return s.files_done == 1; }, "No JSONL progress");
  Require(state.active && !state.complete && state.dataset_id == "success", "Wrong active download state");
  Require(state.downloaded_bytes == 7 && state.max_bytes == 100 && !state.total_known,
          "Budget was incorrectly presented as total transfer size");
  Require(state.files_total == 2 && state.phase == "downloading", "File progress/stage missing");
  Require(state.message == fs::u8path("다운로드 중").u8string(), "UTF-8 progress message changed");
  const auto revision = state.revision;
  const auto reads = Clock::now();
  for (int i = 0; i < 1000; ++i) Require(download.Get().active, "Download ended while gated");
  Require(Clock::now() - reads < std::chrono::milliseconds(500), "Get blocked on the child process");
  workspace.Release();
  state = Await(download, [](const auto& s) { return !s.active; }, "Download did not finish");
  Require(state.complete && !state.cancelled && state.error.empty(), "Successful result was not published: " + state.error);
  Require(state.result_path == fs::canonical(workspace.cache / "success"), "Unicode/space result path changed");
  Require(state.downloaded_bytes == 9 && state.total_known && state.total_bytes == 9 && state.revision > revision,
          "Completion progress/revision mismatch");
  Require(!fs::exists(workspace.cache / "dataset-download.lock"), "Completed worker left its lock");
  Require(download.Start("success", workspace.cache, 100), "Completed service cannot retry");
  state = Await(download, [](const auto& s) { return !s.active; }, "Retry did not complete");
  Require(state.complete, "Retry failed: " + state.error);
}

void FailureAndRecovery() {
  Workspace workspace;
  DatasetDownload download(workspace.root, fs::u8path(STUDIO_PYTHON), FastOptions());
  for (const auto* id : {"malformed", "oversized", "error", "exit_early", "negative", "wrong_id", "bad_path"
#ifdef _WIN32
                        , "descendant_lock"
#endif
                       }) {
    Require(download.Start(id, workspace.cache, 100), "Cannot start failure case");
    const auto state = Await(download, [](const auto& s) { return !s.active; }, std::string("No failure for ") + id);
    Require(state.phase == "error" && !state.error.empty() && !state.complete && state.result_path.empty(),
            std::string("Invalid worker event was accepted: ") + id);
    Require(!fs::exists(workspace.cache / "dataset-download.lock"),
            std::string("Failed child lock prevented retry; case=") + id + LockDiagnostic(workspace.cache));
#ifdef _WIN32
    if (std::string(id) == "descendant_lock") {
      DWORD pid = 0; std::ifstream(workspace.cache / "descendant.pid") >> pid;
      Require(pid != 0, "Grandchild fixture did not publish its PID");
      HANDLE process = OpenProcess(SYNCHRONIZE, FALSE, pid);
      const auto open_error = process ? ERROR_SUCCESS : GetLastError();
      const bool stopped = process ? WaitForSingleObject(process, 0) == WAIT_OBJECT_0 :
                                    open_error == ERROR_INVALID_PARAMETER;
      if (process) CloseHandle(process);
      Require(stopped, "Owned grandchild survived protocol-error cleanup; pid=" + std::to_string(pid));
    }
#endif
    if (std::string(id) == "error") Require(state.error == "SHA256 mismatch", "Python verification error lost");
  }
  workspace.Release();
  Require(download.Start("success", workspace.cache, 100), "Cannot recover after protocol errors");
  const auto state = Await(download, [](const auto& s) { return !s.active; }, "Recovery did not complete");
  Require(state.complete, "Recovery did not succeed: " + state.error);
}

void CooperativeAndForcedCancellation() {
  Workspace workspace;
  DatasetDownload download(workspace.root, fs::u8path(STUDIO_PYTHON), FastOptions());
  for (const auto* id : {"wait", "silent"}) {
    Require(download.Start(id, workspace.cache, 100), "Cannot start cancellation case");
    Await(download, [](const auto& s) { return s.files_done == 1; }, "No cancellable progress");
    const auto before = Clock::now();
    download.Cancel();
    Require(Clock::now() - before < std::chrono::milliseconds(200), "Cancel blocked the caller");
    const auto state = Await(download, [](const auto& s) { return !s.active; }, "Cancellation did not finish");
    Require(state.cancelled && !state.complete && state.error.empty(), "Cancellation became a successful download");
    Require(!fs::exists(workspace.cache / "dataset-download.lock"),
            std::string("Cancelled child left its own lock; case=") + id + LockDiagnostic(workspace.cache));
    if (std::string(id) == "wait")
      Require(fs::exists(workspace.cache / "cooperative-cancel"), "Worker was killed before cooperative cancellation");
  }
  workspace.Release();
  Require(download.Start("success", workspace.cache, 100), "Cannot retry after forced cancellation");
  Require(Await(download, [](const auto& s) { return !s.active; }, "Cancelled retry did not complete").complete,
          "Forced cancellation poisoned the next download");
  for (const auto& entry : fs::directory_iterator(workspace.cache))
    Require(entry.path().filename().u8string().find(".download-cancel-") != 0, "Cancellation marker leaked");
}

void ForeignLockTimeoutAndClose() {
  Workspace workspace;
  auto options = FastOptions();
  options.idle_timeout = std::chrono::milliseconds(150);
  DatasetDownload download(workspace.root, fs::u8path(STUDIO_PYTHON), options);
  Require(download.Start("foreign_lock", workspace.cache, 100), "Cannot test foreign lock");
  const auto failed = Await(download, [](const auto& s) { return !s.active; }, "Foreign lock not reported");
  Require(failed.phase == "error" && fs::exists(workspace.cache / "dataset-download.lock"),
          "Another process's lock was removed");
  std::uint64_t foreign_owner = 0; std::ifstream(workspace.cache / "dataset-download.lock") >> foreign_owner;
  Require(foreign_owner == NativePid(), "Foreign-lock fixture did not name the live native process");
  fs::remove(workspace.cache / "dataset-download.lock"); // Generated test fixture, owned by this test.
  Require(download.Start("idle", workspace.cache, 100), "Cannot start idle worker");
  const auto timeout = Await(download, [](const auto& s) { return !s.active; }, "Idle worker did not time out");
  Require(timeout.phase == "error" && timeout.error.find("timed out") != std::string::npos,
          "Silent worker timeout was not reported");
  Require(!fs::exists(workspace.cache / "dataset-download.lock"),
          "Timed-out child left its lock" + LockDiagnostic(workspace.cache));
  const auto before = Clock::now();
  {
    DatasetDownload closing(workspace.root, fs::u8path(STUDIO_PYTHON), FastOptions());
    Require(closing.Start("silent", workspace.cache, 100), "Cannot start closing case");
    Await(closing, [](const auto& s) { return s.files_done == 1; }, "No closing case progress");
  }
  Require(Clock::now() - before < std::chrono::seconds(2), "Closing waited for the cancellation grace deadline");
  Require(!fs::exists(workspace.cache / "dataset-download.lock"),
          "Close left its killed child's lock" + LockDiagnostic(workspace.cache));
}
} // namespace

int main() {
  try {
    ProgressCompletionAndDuplicateStart();
    FailureAndRecovery();
    CooperativeAndForcedCancellation();
    ForeignLockTimeoutAndClose();
    std::cout << "Native dataset download tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
