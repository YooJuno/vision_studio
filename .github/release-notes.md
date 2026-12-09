Vision Studio is a native desktop app for camera perception, visual odometry, mapping and navigation experiments.

### What's new in v0.1.4

- Open **What can I run?** for the current recording's tool requirements, model setup, and links to compatible datasets.
- Choose a tool in **Dataset → Find datasets for** to find matching examples and open the tool with the selected recording. macOS can now choose files and folders through the system picker.
- Independent images and sparse previews keep 2D detections without creating track IDs. **3D Map** exposes relocalization and occupancy grid controls separately, with the actual pose status and grid preview.

| System | Download |
| --- | --- |
| macOS 15+ · Apple Silicon | `macos-arm64.zip` |
| macOS 15+ · Intel | `macos-x64.zip` |
| Ubuntu 24.04 · x64 | `ubuntu24.04-x64.tar.gz` |
| Windows · x64 | `windows-x64.zip` |

Extract the complete archive. Open `Vision Studio.app` on macOS, `vision_studio.exe` on Windows or `./vision_studio` in your Ubuntu graphical session. The core runtime is included. For the platform requirements and first launch, see the [release guide](https://github.com/YooJuno/vision_studio/blob/main/docs/releases.md).

On a minimal Ubuntu installation, run `sudo apt install libgl1 libopengl0 libx11-6` before launching.

Compare your archive with `SHA256SUMS.txt`. The current builds use an ad hoc macOS signature and ship without Apple notarization or Windows Authenticode signing.
