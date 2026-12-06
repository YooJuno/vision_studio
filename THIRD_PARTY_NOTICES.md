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

Desktop releases include [Astral Python Build Standalone](https://github.com/astral-sh/python-build-standalone/releases/tag/20261201), CPython 3.12.16, and the binary wheels pinned in [requirements-release.txt](requirements-release.txt). Python and wheel notices remain in the bundled runtime, including OpenCV headless third-party notices. Native dependency notices are copied into each archive. Windows includes the app-local Microsoft Visual C++ runtime files selected by CMake's [InstallRequiredSystemLibraries](https://cmake.org/cmake/help/latest/module/InstallRequiredSystemLibraries.html).

## Optional segmentation adapters

PPHumanSeg uses the OpenCV Zoo float ONNX artifact from commit 48b10fa505aeb51fbd127fc60a5c660040e823b7. Its [model directory](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/human_segmentation_pphumanseg) explicitly licenses all files under Apache-2.0. The artifact is 6,163,938 bytes with SHA-256 552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24. It predicts person/background masks.

DeepLabV3 MobileNetV3 uses the [official torchvision model](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.segmentation.deeplabv3_mobilenet_v3_large.html). Torchvision source is [BSD-3-Clause](https://github.com/pytorch/vision/blob/main/LICENSE); the original training-data and checkpoint terms remain separate. The selected COCO-with-VOC-labels checkpoint predicts 21 classes, including background. It is 44,356,159 bytes with SHA-256 fc3c493d68e89cc31ef488c803d5d7dd2f3190fb570598faa49fef69be8e5e70. The backbone and segmentation model are instantiated from the installed torchvision implementation, and weights are loaded into that known architecture.

Optional PyTorch, torchvision and Pillow installations retain their own upstream notices. Downloaded model files remain outside the source repository.

## Additional optional perception models

YOLOX-s and NanoDet use the official OpenCV Zoo float ONNX artifacts at revision 48b10fa505aeb51fbd127fc60a5c660040e823b7. Their model directories license the files under Apache-2.0. Decoding follows the documented preprocessing, letterbox inversion, objectness/class scores or distribution distances, and classwise NMS. The registry records exact artifact bytes and SHA256 values.

SegFormer B0 Cityscapes19 uses the official NVIDIA Hugging Face checkpoint, config and processor at revision d3b7801ed329668d5bff04cd33365fa37f538c3b. Its [NVIDIA SegFormer license](https://github.com/NVlabs/SegFormer/blob/master/LICENSE) limits use to non-commercial research and evaluation. It is not relicensed under the Studio MIT license. Transformers source and runtime dependencies retain their separate upstream notices.

TwinLiteNet uses the [official upstream repository](https://github.com/chequanghuy/TwinLiteNet/tree/524141821c373c886443cf4254e3e87787c2c55e) under MIT. The checkpoint, architecture source and upstream LICENSE are downloaded only to the ignored model cache after size and SHA256 verification. The architecture's original copyright notice and LICENSE are retained there. BDD100K training-data conditions remain separate.

See [model contracts and sources](docs/models.md), [model registry](python/studio_models.py) and [lane adapter](python/studio_lane.py) for exact artifacts and runtime behavior. No downloaded checkpoint or upstream architecture file is bundled into the Git source tree.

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

The executable four-camera AVM example is from [Zhao Liang's surround-view-system-introduction](https://github.com/neozhaoliang/surround-view-system-introduction/tree/d7abb757203f608901b461eda4c6a5364e71d0d1), copyright 2020 Zhao Liang, MIT. The camera calibration/layout convention in python/studio_surround.py and the generated input manifest follows that reference. The [original license](third_party/notices/surround-view-system-introduction-LICENSE.txt) is retained in this repository and downloaded with the four images and calibration files. Artifact sizes and SHA256 values are pinned in config/datasets.json. No upstream Python is imported or executed; original example images remain in the ignored dataset cache. See [the AVM guide](docs/surround-view.md) for projection, pixel units and unavailable capture timestamps.

The built-in example is generated synthetic geometry and camera imagery. Its object boxes and camera poses are ground truth from the generator, not results from a learned detector or external SLAM engine.

User recordings and public datasets remain separate from the source repository and retain their own terms. Screenshots added to the documentation must identify the data source and whether boxes are ground truth or predictions. No third-party dataset is relicensed by the Studio MIT license.

The curated [native GIF demos](docs/demos/README.md) are an explicit documentation-media exception to keeping dataset-derived images local. `surround.gif` contains transformed Zhao Liang MIT example images with the original notice above; `adas.gif` is generated Studio content under MIT. `odometry.gif` and `detection.gif` contain modified KITTI camera02 frames and are distributed under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), as stated on the [KITTI official page](https://www.cvlibs.net/datasets/kitti/). Attribution: Andreas Geiger, Philip Lenz, Christoph Stiller, Raquel Urtasun, *Vision meets Robotics: The KITTI Dataset*, IJRR 2013. Studio selected frames, performed VO or NanoDet inference, added UI and converted/scaled the captures into GIFs. The per-GIF JSON manifests record exact source frames and modifications. These media terms are separate from the source-code MIT license.

The optional registered RGB-D starter uses the official [Open3D Redwood sample archive](https://github.com/isl-org/open3d_downloads/releases/download/20220301-data/SampleRedwoodRGBDImages.zip), verified by size, SHA256 and ZIP CRC in the downloader. Its data redistribution terms were not confirmed; raw samples and dataset-visible RGB-D captures remain in ignored local cache. Open3D source-code licensing does not establish the sample's data terms. The sample provides no original sensor capture clock or gravity alignment, and the provided logs are not promoted to ground-truth pose. Studio's mapping code does not import Open3D or use its supplied point cloud as reconstructed output.

GIF creation uses an external ffmpeg installation and optional Pillow; neither executable nor runtime is bundled by this repository. Their respective distribution notices apply if redistributed.
