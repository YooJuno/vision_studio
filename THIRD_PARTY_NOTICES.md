# Third-party notices

Original Vision Studio code is licensed under the [MIT License](LICENSE), copyright 2026 Yoo Junho. Files copied or adapted from other projects retain their origin and applicable notices.

## Native dependencies

| Component | Use | License / upstream |
| --- | --- | --- |
| Dear ImGui | Desktop controls and OpenGL/GLFW backend | MIT; [upstream license](https://github.com/ocornut/imgui/blob/master/LICENSE.txt) |
| GLFW | Native window and input | zlib/libpng; [upstream license](https://github.com/glfw/glfw/blob/master/LICENSE.md) |
| GLEW | OpenGL entry points | BSD-style, MIT and Khronos notices for the corresponding source; [upstream license](https://github.com/nigels-com/glew/blob/master/LICENSE.txt) |
| nlohmann/json | JSON messages and manifests | MIT; [upstream license](https://github.com/nlohmann/json/blob/develop/LICENSE.MIT) |

Dear ImGui is fetched at commit f5befd2d29e66809cd1110a152e375a7f1981f06 with an archive SHA-256 recorded in CMakeLists.txt. The Windows dependency manifest records a fixed vcpkg baseline. System packages on other platforms may use different dependency versions; build and performance reports should record the actual versions.

The model subprocess transport in src/model_process.hpp and src/model_process.cpp is adapted from [YooJuno/lidar_studio](https://github.com/YooJuno/lidar_studio), copyright 2026 Yoo Junho, under MIT.

## Python runtime dependencies

| Component | Use | License / upstream |
| --- | --- | --- |
| NumPy | Arrays and geometry | BSD-3-Clause; [upstream license](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| OpenCV | Camera decoding, feature tracking and pose baselines | Apache-2.0 for current OpenCV 4.x; [upstream license](https://github.com/opencv/opencv/blob/4.x/LICENSE) |
| opencv-python distribution | Python package and its included components | [package license](https://github.com/opencv/opencv-python/blob/4.x/LICENSE.txt) and [third-party notices](https://github.com/opencv/opencv-python/blob/4.x/LICENSE-3RD-PARTY.txt) |

These packages are installed in a separate Python environment. Their binaries may include additional components and notices. A redistributed runtime must retain the notices belonging to the exact packages shipped.

## Optional segmentation adapters

PPHumanSeg uses the OpenCV Zoo float ONNX artifact from commit 48b10fa505aeb51fbd127fc60a5c660040e823b7. Its [model directory](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/human_segmentation_pphumanseg) explicitly licenses all files under Apache-2.0. The artifact is 6,163,938 bytes with SHA-256 552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24. It predicts person/background masks.

DeepLabV3 MobileNetV3 uses the [official torchvision model](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.segmentation.deeplabv3_mobilenet_v3_large.html). Torchvision source is [BSD-3-Clause](https://github.com/pytorch/vision/blob/main/LICENSE); the original training-data and checkpoint terms remain separate. The selected COCO-with-VOC-labels checkpoint predicts 21 classes, including background. It is 44,356,159 bytes with SHA-256 fc3c493d68e89cc31ef488c803d5d7dd2f3190fb570598faa49fef69be8e5e70. The backbone and segmentation model are instantiated from the installed torchvision implementation, and weights are loaded into that known architecture.

Optional PyTorch, torchvision and Pillow installations retain their own upstream notices. Downloaded model files remain outside the source repository.

## Optional external engines

The algorithm manifest names these connection targets. Their implementation code, weights and datasets are not bundled by naming them.

| Engine | Upstream license |
| --- | --- |
| [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) | GPL-3.0; upstream also describes a separate commercial arrangement |
| [OpenVINS](https://github.com/rpng/open_vins) | GPL-3.0 |
| [VINS-Fusion](https://github.com/HKUST-Aerial-Robotics/VINS-Fusion) | GPL-3.0 |
| [DSO](https://github.com/JakobEngel/dso) | GPL-3.0 |

Their licenses and any separately obtained model or dataset terms continue to apply when those components are installed or distributed. Process separation is an architectural boundary, not a replacement for the original component terms.

## Images and datasets

The built-in example is generated synthetic geometry and camera imagery. Its object boxes and camera poses are ground truth from the generator, not results from a learned detector or external SLAM engine.

User recordings and public datasets remain separate from the source repository and retain their own terms. Screenshots added to the documentation must identify the data source and whether boxes are ground truth or predictions. No third-party dataset is relicensed by the Studio MIT license.
