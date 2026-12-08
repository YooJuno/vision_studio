Vision Studio is a native desktop app for camera perception, visual odometry, mapping and navigation experiments.

### What's new in v0.1.2

- Open a dataset from the bottom of the workspace. Perception shows which tools can run, applies the selected tool to the current frame, and displays the result beside the controls.
- Build and inspect a surround view in one workspace, with calibration and projection details for all four cameras.
- Build 3D maps from the current RGB-D or calibrated stereo recording and review the map, camera trajectory, and saved runs. The example library includes the 87-second TUM RGB-D office recording and the 64-second KITTI stereo drive.
- Open EuRoC and TUM image files from Windows paths containing Korean and other Unicode characters.

| System | Download |
| --- | --- |
| macOS 15+ · Apple Silicon | `macos-arm64.zip` |
| macOS 15+ · Intel | `macos-x64.zip` |
| Ubuntu 24.04 · x64 | `ubuntu24.04-x64.tar.gz` |
| Windows · x64 | `windows-x64.zip` |

Extract the complete archive. Open `Vision Studio.app` on macOS, `vision_studio.exe` on Windows or `./vision_studio` in your Ubuntu graphical session. The core runtime is included. For the platform requirements and first launch, see the [release guide](https://github.com/YooJuno/vision_studio/blob/main/docs/releases.md).

On a minimal Ubuntu installation, run `sudo apt install libgl1 libopengl0 libx11-6` before launching.

Compare your archive with `SHA256SUMS.txt`. The current builds use an ad hoc macOS signature and ship without Apple notarization or Windows Authenticode signing.
