Vision Studio is a native desktop app for camera perception, visual odometry, mapping and navigation experiments.

### What's new in v0.1.3

- 3D maps, camera trajectories, and annotated scenes keep tracking drags that start inside the view, even when the pointer moves outside it.
- Panning follows the screen after orbiting. In Top View, either mouse button can pan. In Perspective, use left drag to orbit or right drag or Shift + left drag to pan. Use the wheel to zoom.

| System | Download |
| --- | --- |
| macOS 15+ · Apple Silicon | `macos-arm64.zip` |
| macOS 15+ · Intel | `macos-x64.zip` |
| Ubuntu 24.04 · x64 | `ubuntu24.04-x64.tar.gz` |
| Windows · x64 | `windows-x64.zip` |

Extract the complete archive. Open `Vision Studio.app` on macOS, `vision_studio.exe` on Windows or `./vision_studio` in your Ubuntu graphical session. The core runtime is included. For the platform requirements and first launch, see the [release guide](https://github.com/YooJuno/vision_studio/blob/main/docs/releases.md).

On a minimal Ubuntu installation, run `sudo apt install libgl1 libopengl0 libx11-6` before launching.

Compare your archive with `SHA256SUMS.txt`. The current builds use an ad hoc macOS signature and ship without Apple notarization or Windows Authenticode signing.
