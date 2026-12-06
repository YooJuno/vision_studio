# Vision Studio

Extract the whole archive before starting Vision Studio.

| Package | Start the app |
| --- | --- |
| macOS 15+ Apple Silicon or Intel | Open `Vision Studio.app` with Finder. Choose the archive that matches your Mac. |
| Ubuntu 24.04 x64 | Run `./vision_studio` from the extracted folder in a graphical session with OpenGL 3.2 support. On a minimal desktop, install `libgl1 libx11-6` through apt if those libraries are absent. |
| Windows x64 | Open `vision_studio.exe` from the extracted folder. Use a graphics driver that supports OpenGL 3.2. Windows N may need the Media Feature Pack for the OpenCV runtime. |

The first packages use an ad hoc macOS signature and are distributed without Apple notarization or a Windows Authenticode signature. Check the archive against `SHA256SUMS.txt` from its GitHub release. See [Apple's app opening instructions](https://support.apple.com/en-us/102445) if Gatekeeper blocks the app.

The C++ application uses a bundled Python 3.12 runtime for existing Python workers. You can download sample data and optional model weights inside the app. For PyTorch models, install the dependencies from `requirements-models.txt` into an external Python 3.12 environment that already has the core dependencies, then set `VISION_STUDIO_PYTHON` to that environment's interpreter when launching.

Settings, cached datasets and exports are stored in your user data folder. This is `~/Library/Application Support/Vision Studio` on macOS, `$XDG_DATA_HOME/vision-studio` (default `~/.local/share/vision-studio`) on Ubuntu and `%LOCALAPPDATA%\Vision Studio` on Windows.

Run `vision_studio --runtime-check` from a terminal to test the packaged worker and native planner without opening a window. The project and release workflow are at [YooJuno/vision_studio](https://github.com/YooJuno/vision_studio).
