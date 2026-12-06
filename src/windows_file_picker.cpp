#include "windows_file_picker.hpp"

#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>
#include <shobjidl.h>

#include <iterator>
#include <memory>
#include <stdexcept>

namespace studio {
namespace {

void RequireDialogResult(HRESULT result) {
  if (FAILED(result)) throw std::runtime_error("Windows could not open the picker. Enter the path directly.");
}

class DialogApartment {
public:
  DialogApartment() { RequireDialogResult(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED)); }
  ~DialogApartment() { CoUninitialize(); }
};

struct ReleaseInterface {
  void operator()(IUnknown* object) const { object->Release(); }
};

} // namespace

std::optional<std::filesystem::path> PickCameraInput(GLFWwindow* owner, bool folder) {
  const DialogApartment apartment;
  IFileOpenDialog* raw_dialog = nullptr;
  RequireDialogResult(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER,
                                      IID_PPV_ARGS(&raw_dialog)));
  const std::unique_ptr<IFileOpenDialog, ReleaseInterface> dialog(raw_dialog);
  FILEOPENDIALOGOPTIONS options{};
  RequireDialogResult(dialog->GetOptions(&options));
  options |= FOS_FORCEFILESYSTEM | FOS_NOCHANGEDIR;
  if (folder) {
    options |= FOS_PICKFOLDERS;
  } else {
    const COMDLG_FILTERSPEC types[] = {
      {L"Images and videos", L"*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff;*.mp4;*.avi;*.mov;*.mkv;*.m4v;*.wmv;*.webm;*.mpg;*.mpeg"},
      {L"All files", L"*.*"},
    };
    RequireDialogResult(dialog->SetFileTypes(static_cast<UINT>(std::size(types)), types));
  }
  RequireDialogResult(dialog->SetOptions(options));
  RequireDialogResult(dialog->SetTitle(folder ? L"Select a dataset folder" : L"Open a camera file"));

  const auto result = dialog->Show(glfwGetWin32Window(owner));
  if (result == HRESULT_FROM_WIN32(ERROR_CANCELLED)) return std::nullopt;
  RequireDialogResult(result);

  IShellItem* raw_item = nullptr;
  RequireDialogResult(dialog->GetResult(&raw_item));
  const std::unique_ptr<IShellItem, ReleaseInterface> item(raw_item);
  PWSTR raw_path = nullptr;
  RequireDialogResult(item->GetDisplayName(SIGDN_FILESYSPATH, &raw_path));
  const std::unique_ptr<wchar_t, decltype(&CoTaskMemFree)> path(raw_path, CoTaskMemFree);
  return std::filesystem::path(path.get());
}

} // namespace studio
