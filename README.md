# Vision Studio

**주행 영상을 열고, 3D 공간에서 인식 결과와 이동 궤적을 확인하는 개발 스튜디오.**

카메라 중심의 자율주행 인지·위치 추정 실험을 위한 초기 데스크톱 프로젝트다. Windows, macOS, Ubuntu를 대상으로 C++17·OpenGL·Dear ImGui 화면과 별도 Python 처리 프로세스를 사용한다. 그래픽 자원과 그리기는 렌더러 계층에 두고, 데이터와 알고리즘 결과는 그래픽 API와 독립적으로 관리한다.

[데스크톱 다운로드](https://github.com/YooJuno/vision_studio/releases) · [설치와 자동 릴리즈 안내](docs/releases.md)

2D 추적의 IoU 연관·칼만 계산과 격자 지도 ray 갱신·A*는 C++ 계산 모듈에서 실행한다. 기존 모델과 데이터셋 worker는 배포판의 기본 Python 런타임을 사용한다.

![합성 카메라 영상과 정답 3D 박스를 같은 프레임에서 확인하는 Vision Studio 실행 화면](docs/images/vision-studio.png)

위 화면은 macOS에서 실행한 개발 빌드다. 영상·박스는 생성한 합성 정답이며, 학습 기반 3D 검출이나 SLAM 지도 복원 결과가 아니다.

## 데이터셋에서 시작

1. **기능부터 고르기**는 하단 **Dataset → Find datasets for**에서 시작합니다. **Examples**에서 호환 예제를 골라 열면 선택한 도구로 이동합니다. **Tools and requirements**에서 예제에 포함된 입력과 추가 준비를 확인할 수 있습니다.
2. **녹화부터 열기**는 **My recordings**의 최근 녹화 또는 **Import**를 사용합니다. macOS와 Windows에서는 파일이나 폴더를 바로 고를 수 있습니다. 모든 플랫폼에서 경로 입력과 드래그 앤 드롭을 지원합니다.
3. **지금 할 수 있는 기능 확인**은 하단 **What can I run?**을 누릅니다. 현재 녹화에 맞는 도구를 열거나 필요한 데이터셋을 찾을 수 있습니다.

[기능별 데이터셋 호환성 표](docs/datasets.md#어떤-예제를-열면-되는지)에서 KITTI Raw·스테레오·Object, CamVid, TUM RGB·RGB-D, 4카메라 AVM 예제를 비교할 수 있습니다.

## 실행 화면과 설명

[화면별 설명과 재현 방법](docs/screenshots.md)에 AVM·3D 지도·스테레오·경로 계획 화면을 모았다. 각 화면의 입력 데이터, 모델·알고리즘, 색과 박스의 의미, 실행 명령, 실제 예측·정답·합성 결과의 구분을 확인할 수 있다. [현재 기술 구성](docs/technology.md)과 [시각 지도 기반 위치 추정·Nav2 연결](docs/visual-navigation.md)도 함께 제공한다.

| 화면 | 확인할 내용 |
| --- | --- |
| [YOLOX 차량·보행자·신호등](docs/screenshots.md#yolox) | CamVid 실제 영상의 2D 모델 예측과 confidence |
| [TwinLiteNet 도로·차선](docs/screenshots.md#twinlitenet) | KITTI frame 64의 주행 가능 영역, 두 binary head의 의미 |
| [KITTI 3D 차량 박스](docs/screenshots.md#kitti-3d) | 제공된 정답 박스의 영상 투영과 카메라 좌표계 3D 표시 |
| [세 모델 비교](docs/screenshots.md#comparison) | 같은 CamVid 이미지의 SegFormer·YOLOX·NanoDet 결과 |
| [120프레임 이동 궤적](docs/screenshots.md#odometry) | ORB 단안 VO의 실제 출력과 arbitrary scale |
| [앞차 출발 ADAS 실험](docs/screenshots.md#adas) | 합성 정답 박스·자차 상태로 실행한 이벤트 규칙 |
| [모델 관리](docs/screenshots.md#models) | 여섯 모델의 설치·검증·클래스·CPU 런타임 |
| [4카메라 AVM](docs/screenshots.md#surround) | 실제 어안 이미지·원본 보정·바닥 투영·블렌딩 |

![합성 정답 박스로 앞차 출발 규칙을 확인하는 실제 앱 화면](docs/images/adas-synthetic.png)

이 ADAS 화면은 생성한 장면·정답 객체 상태를 사용하는 규칙 실험이다. 실제 주행 영상에서 학습 모델이 앞차 출발을 인식한 결과와 구분한다. 원본 데이터·가중치는 로컬 캐시에 보관하고, 아래 선별한 GIF는 각 데이터의 조건과 출처를 명시해 포함한다. CamVid·Redwood 원본이 보이는 사진은 로컬 `.cache`에 둔다.

## 실제 앱 GIF

실제 OpenGL 프레임버퍼에서 캡처했다. GIF 재생 속도는 처리 성능 수치가 아니다. [네 가지 GIF의 설명·출처·재현 절차](docs/demos/README.md)와 JSON 기록을 함께 제공한다.

| AVM 모드 비교 — 시각 없는 실제 네 장 | KITTI 주행 영상의 실제 NanoDet 2D 예측 |
| --- | --- |
| ![실제 어안 AVM의 hard·feather·노출 보정·coverage 비교](docs/demos/surround.gif) | ![KITTI 연속 영상에서 실제 NanoDet 픽셀 박스 예측](docs/demos/detection.gif) |

[합성 앞차 출발 GIF](docs/demos/adas.gif) · [KITTI 단안 VO GIF](docs/demos/odometry.gif). KITTI 파생 GIF에는 **CC BY-NC-SA 3.0**, AVM 원본에는 Zhao Liang의 MIT 조건이 적용된다. [미디어별 조건](docs/demos/README.md#licenses)을 확인한다.

## 첫 버전의 범위

| 작업 | 제공 범위 |
| --- | --- |
| 입력 | 동영상, 이미지 시퀀스, KITTI, EuRoC MAV, TUM RGB-D, CamVid, 보정된 stereo·registered RGB-D manifest |
| 카메라·3D 확인 | 같은 프레임의 영상과 카메라 좌표계 3D 박스, 시점 회전과 탑뷰 |
| 정답 라벨 | 합성 예제와 KITTI 3D 정답 박스 표시. 정답과 모델 예측을 구분 |
| Visual odometry | ORB 또는 KLT 대응점 + essential matrix를 사용하는 두 가지 실행 가능한 기준선 |
| 영상 분할 | PPHumanSeg·DeepLabV3·SegFormer Cityscapes19·TwinLiteNet 도로/차선 CPU 추론 |
| 2D 객체 검출 | YOLOX-s·NanoDet COCO80 실제 예측, 클래스·confidence·원본 픽셀 박스 |
| 객체 추적 | 제공된 3D 박스의 CV-greedy, 실제 2D 예측의 IoU/Kalman+IoU 연관. 생성한 ID와 coasting·픽셀 속도 |
| 광류·품질 | Farneback/DIS dense optical flow, 밝기·clipping·blur·프레임 변화 heuristic |
| 스테레오 깊이 | KITTI 실제 좌우16쌍, 원본 외부 보정·추가 rectification·시각 skew 검사, StereoSGBM optical-Z 미터 깊이 |
| RGB-D 지도 | ORB+depth+PnP metric VO, 제한된 컬러 점군·landmark, PLY·TUM·NPZ 저장과 지도 기반 PnP 위치 추정 |
| 2D 내비게이션 도구 | gravity·floor가 선언된 metric occupancy, unknown/free/occupied, 장애물 팽창 A* 미리보기, Nav2 PGM/YAML export |
| 3D 인식 결과 검토 | SceneSnapshot의 full quaternion 박스·vector map·semantic voxel 중심 표시, 출처 보존, 교사 예측의 보정된 카메라 투영·미검토 후보 export |
| 궤적 | TUM 형식 불러오기·내보내기, 알고리즘별 궤적과 실행 기록 |
| 실험 기록 | 입력, 보정·시간 정보, 프레임별 상태와 처리 시간, 거리 단위가 포함된 실행 manifest |
| 데이터셋·성능 | 앱 내 다운로드·진행률·취소·재개·저장 위치·최근 입력, 단계별 시간·전송량 |
| 서라운드뷰 / AVM | 실제 4카메라 예제, 어안 보정·바닥 투영, hard/feather/노출 보정 합성, 전용 탭 |

기본 합성 장면의 박스와 카메라 위치는 **생성한 정답 데이터**다. 학습 모델의 검출 결과나 SLAM이 복원한 지도처럼 표시하지 않는다. 실제 이미지의 3D 박스는 입력에 해당 정답 라벨이 있을 때만 나타난다.

ORB/KLT 단안 VO는 상대 이동의 **arbitrary scale** 기준선이다. 별도의 RGB-D 기준선은 측정 깊이로 미터 단위 이동·점군을 만들고, ORB landmark에 대한 PnP 위치 추정을 제공한다. 두 경로 모두 loop closure·global bundle optimization을 갖춘 완성된 SLAM은 아니다. ROS2·Nav2 runtime과 실제 로봇 제어는 아직 연결하지 않았다.

## 녹화에서 3D 지도 만들기

**Mapping**에서 **3D Map**, **Camera Trajectory**, **Results**를 선택합니다. 카메라 뷰어에서 매핑 가능한 입력을 보고 있다면 하단 **Map recording**으로 같은 녹화의 **3D Map**을 엽니다. 매핑에 사용할 녹화가 없으면 **Try indoor mapping**으로 Redwood, **Try driving mapping**으로 KITTI 스테레오 예제를 열어 바로 지도를 만들 수 있습니다. 다른 입력은 **Choose mapping dataset**에서 고릅니다.

정합 RGB-D나 보정 스테레오 녹화에서 **Build 3D map**을 누릅니다. 기본으로 전체 프레임을 사용하고, 한 번에 최대 10,000프레임을 처리합니다. **Frame range**에서 **First / Last**를 지정하거나 **Use all**로 전체 범위를 다시 선택할 수 있습니다. 처리 결과의 점군과 궤적은 **Save map and trajectory**로 저장합니다.

RGB-D 예제는 Redwood 5쌍, Fountain 키프레임 33쌍, 약 87초 동안 촬영한 실내 녹화 **TUM Freiburg 3 Long Office**의 정합 RGB-D 2,488쌍을 제공합니다. TUM 예제를 처음 열 때는 약 1.5 GB를 받습니다. 보정 스테레오 예제는 KITTI 0005의 16쌍·120쌍과 0009의 80쌍, 약 64.33초 길이의 0027 흑백 스테레오 620쌍을 제공합니다. Redwood의 처음 네 프레임으로 지도를 만들었다면 **Relocalization**에서 제외한 4번 프레임을 질의할 수 있습니다.

```sh
./build/vision_studio --download-dataset redwood_rgbd --download-max-mb 5
./build/vision_studio --map-recording .cache/examples/redwood_rgbd --map-start 0 --map-frames 4 --localize-frame 4
./build/vision_studio --nav-demo
./build/vision_studio --download-dataset kitti_stereo_0005_16 --download-max-mb 60
./build/vision_studio --input .cache/examples/kitti_stereo_0005_16 --view stereo
```

Redwood 예제의 촬영 시각과 중력 방향은 확인되지 않았다. 명시적 합성 순서만 사용하고 이 샘플의 Nav2 grid는 생성하지 않는다. `--nav-demo`는 별도로 생성한 metric ray·바닥 fixture에서 격자와 경로를 보여 준다. [화면과 입력 안내](docs/workbench.md)에서 결과 가져오기, 스테레오·RGB-D 조건, 미검토 교사 후보 형식을 확인한다.

## 카메라 데이터에서 Perception 실행

**Camera Viewer → Perception**에서 하단 **Dataset**으로 입력을 엽니다. 왼쪽 **Camera tools**에 현재 입력에서 실행 가능한 기능과 추가로 필요한 입력 또는 모델이 표시됩니다. 기능을 선택하면 현재 프레임에 적용하고, 오른쪽 영상과 결과 요약을 갱신합니다. 모델 가중치가 필요하면 **Install and run**을 누릅니다. 연속 영상은 하단 **Play**, **Prev**, **Next**로 확인합니다.

스테레오 깊이는 보정된 좌우 영상이 필요합니다. **Stereo depth → Choose stereo dataset**에서 호환되는 예제를 고르면 깊이 영상이 열립니다.

## 서라운드뷰 / AVM

**Camera Viewer → Surround View → Try surround example**에서 실제 앞·뒤·좌·우 어안 이미지와 원본 보정값을 열고 합성합니다. 처음 실행하면 약 5.46 MB를 다운로드합니다. 하단 **Dataset**에서 다른 서라운드 입력을 엽니다. 상단에서 합성 방식을 바꾸거나 **Rebuild surround view**를 누르면 현재 그룹의 영상이 갱신됩니다. **Calibration**에서 카메라별 투영 영역과 내부 보정값을 확인합니다.

```sh
./build/vision_studio --download-dataset surround_avm_example \
  --download-max-mb 10 --view surround --model avm_feather_gain
```

이 예제는 촬영 시각이 없는 네 장의 묶음이다. 바닥 평면과 픽셀 canvas에 대한 합성이며 metric 3D 복원이나 실시간 캡처 검증은 아니다. 시각이 있는 이미지 시퀀스는 명시적 네 카메라 그룹과 ns skew 조건으로 가져온다. [서라운드뷰 알고리즘·데이터·입력 형식·실행 화면](docs/surround-view.md)을 참고한다.

## SLAM·오돔 확장

[알고리즘 목록](config/algorithms.json)은 내장 VO, 외부 엔진, 궤적 가져오기를 구분한다.

- **내장:** ORB VO, KLT VO
- **별도 metric 기준선:** RGB-D ORB+PnP, 저장 landmark map에 대한 global PnP 질의
- **외부 엔진 연결 대상:** ORB-SLAM3, OpenVINS, VINS-Fusion, DSO
- **결과 가져오기:** 바퀴 오돔 등을 TUM 궤적으로 가져오기

외부 엔진은 별도로 설치·설정해야 한다. 목록에 이름이 있다는 이유로 설치되었거나 실행 검증된 엔진으로 표시하지 않는다. 스테레오, IMU, 카메라 모델, 실제 거리 스케일은 엔진과 설정에 따라 달라진다.

ADAS 합성 예제는 일반 주행, 앞차 출발, 후방 접근 장면을 제공한다. 기본 이벤트 규칙은 유효한 미터 단위 객체 상태·자차 상태·외부 보정을 요구한다. 앞차 출발은 정지 상태와 동일 객체의 지속 관측을, 후방 접근은 양의 접근 속도와 TTC·지속 조건을 확인한다. 후방 접근 경고는 실제 충돌 확인을 뜻하지 않는다. 합성 시나리오의 규칙 동작과 실제 주행 영상의 인식·경보 성능은 따로 검증한다.

## 분할과 추적

- **PPHumanSeg:** 사람과 배경을 나누는 2클래스 분할. 도로·차선·차량 의미 클래스를 제공하지 않는다.
- **DeepLabV3 MobileNetV3:** 배경과 VOC 20종의 총 21클래스 분할. 이 체크포인트에는 도로·차선 클래스가 없다.
- **SegFormer B0:** 도로·보도·차량·사람 등을 나누는 Cityscapes19 분할.
- **TwinLiteNet:** 주행 가능 영역과 차선 분할.
- **YOLOX-s·NanoDet:** COCO80의 2D 객체 검출. 픽셀 박스와 confidence를 출력한다.
- **정답 마스크:** 합성 장면이나 입력에서 제공한 마스크다. 모델 예측으로 표시하지 않는다.
- **기본 3D 추적:** 제공된 정답 박스에서 자체 ID를 연관하며 자차 이동을 보상하지 않은 카메라 상대 속도다. 2D 검출 결과와 자동으로 합쳐 거리·3D 객체를 만들지 않는다.
- **2D 추적:** 검출 화면에서 IoU 또는 Kalman+IoU를 선택한다. 연속 프레임에서 ID를 유지하고 seek·모델/방법 변경·독립 스틸 입력에서는 초기화한다. 자체 기준선이며 공식 ByteTrack 구현이 아니다.

앱의 **Models** 탭에서 여섯 모델의 가중치를 설치·확인하고 현재 입력에서 실행할 수 있다. 공식 원본 URL·revision·크기·SHA256을 확인해 별도 캐시에 설치한다. [모델별 클래스·런타임·원본 조건](docs/models.md)을 참고한다.

~~~sh
.venv/bin/python python/setup_segmentation.py --model pphumanseg
.venv/bin/python python/setup_segmentation.py --model deeplabv3_mobilenet
.venv/bin/python python/setup_models.py --model segformer_b0_cityscapes
.venv/bin/python python/setup_models.py --model twinlitenet
.venv/bin/python python/setup_models.py --model yolox_s
.venv/bin/python python/setup_models.py --model nanodet
~~~

PyTorch 계열은 추가 [선택 의존성](requirements-models.txt)이 필요하다. 현재 실행 검증 대상은 CPU다. SegFormer 체크포인트의 비상업 연구·평가 조건 등은 모델별로 표시한다.

## 논문과 알고리즘 예제

[연구 카탈로그](docs/research-perception.md)는 2026-12-06에 공식 논문·작성자 코드·모델 카드를 확인한 예제를 모은다. 2D/3D 검출, BEV·occupancy, 차선·주행 가능 영역, 깊이, semantic·instance·panoptic·video 분할과 추적을 포함한다. 최신 연구와 재현 가능한 기준선을 함께 두며, 카탈로그에 등재된 것과 이 앱에서 설치·실행·평가한 상태를 구분한다.

[주변 환경의 실시간 3D 장면 복원](docs/scene-reconstruction.md)은 StreamPETR·Sparse4D의 3D 검출/추적, MapTR의 지도, FlashOcc·GaussianWorld의 occupancy를 연결할 때 필요한 센서 보정·시간·좌표·렌더러 경계를 정리한다. 해당 엔진들은 현재 미연결이다.

## 빌드와 실행

CMake 3.20 이상, C++17 컴파일러, OpenGL 3.2 코어 프로파일을 지원하는 드라이버, Python 환경이 필요하다. 처음 구성할 때 고정된 Dear ImGui 소스를 다운로드한다.

### Ubuntu

~~~sh
sudo apt update
sudo apt install cmake g++ libglfw3-dev libglew-dev nlohmann-json3-dev python3-venv
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build --parallel
./build/vision_studio --demo
~~~

### macOS

~~~sh
brew install cmake glfw glew nlohmann-json
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build --parallel
./build/vision_studio --demo
~~~

Windows는 Visual Studio의 C++ 빌드 도구와 고정된 vcpkg baseline을 사용한다. [Windows 빌드와 공통 실행 방법](docs/building.md)을 참고한다.

현재 산출물은 소스 체크아웃과 Python 환경을 사용하는 개발용 빌드다. 독립 실행 설치 패키지와는 구분한다.

## 데이터와 보정

자기 영상이나 이미지 폴더를 열 수 있다. KITTI 카메라 데이터에서는 이미지 폴더, 카메라 보정 파일, 대응하는 3D 라벨을 함께 사용한다. 데이터셋마다 이미지·라벨·보정 파일 구성이 다르므로 [입력과 좌표계](docs/data-contract.md)를 먼저 확인한다.

화면 하단 **Dataset → Examples**에서 4카메라 AVM, KITTI, CamVid, TUM 등의 예제를 찾아 **Open example** 또는 **Download and open**으로 엽니다. 저장 위치와 작업별 한도(기본 160 MB)를 설정할 수 있으며 다운로드 진행률이 표시됩니다. 중단한 다운로드를 다시 시작하면 검증된 파일을 재사용합니다. 원본은 기본 `.cache/examples` 또는 선택한 저장 폴더에 두며 저장소에 넣지 않는다.

~~~sh
python3 python/fetch_examples.py --list
python3 python/fetch_examples.py --dataset kitti_raw_0005_120
python3 python/fetch_examples.py --dataset camvid_samples
python3 python/fetch_examples.py --dataset tum_fr1_xyz
~~~

[샘플의 구성과 제한](docs/datasets.md)을 확인한다. CamVid 샘플은 독립 이미지이고, TUM 샘플은 연속성이 보장되지 않는 RGB 일부이며 depth 픽셀은 포함하지 않는다. EuRoC 로더는 제공하지만 이번 공식 서버 확인에서는 실제 샘플을 확보하지 못했다. IMU·depth·GT의 입력 상태와 내장 단안 VO가 실제 사용하는 센서를 구분해 표시한다.

보정 파일을 찾지 못한 입력에는 근사 내부 파라미터라는 상태를 표시한다. 측정과 비교에는 해당 해상도에서 보정한 핀홀 카메라 파라미터를 제공한다. 현재 VO 입력은 왜곡을 제거한 핀홀 영상이다.

EuRoC·TUM 어댑터는 인덱스의 원본 나노초 시간과 보정 출처를 보존한다. 지원하는 radtan·equidistant 모델은 왜곡 보정한 영상과 그에 맞는 K를 함께 제공한다. 지원하지 않는 모델이나 보정이 없는 명시적 데이터셋 입력은 VO를 비활성화한다. 미리보기의 640·960·1280px 선택은 화면 전송 크기만 바꾸고 알고리즘 입력 해상도는 유지한다.

실제 데이터셋과 모델 가중치는 저장소에 포함하지 않는다. [KITTI](https://www.cvlibs.net/datasets/kitti/)와 [nuScenes](https://www.nuscenes.org/) 등은 각각의 원본 데이터 이용 조건을 따른다.

## 검증

~~~sh
ctest --test-dir build --output-on-failure
~~~

[Native CI](.github/workflows/native.yml)는 Ubuntu·macOS·Windows에서 빌드와 Python 테스트를 실행한다. Linux에서는 Xvfb 환경의 앱 시작·화면 캡처도 확인한다. CI 정의가 있다는 사실과 각 운영체제에서 검증이 통과했다는 사실은 구분한다.

[성능 측정 기준](docs/performance.md)은 뷰어 FPS, 처리 시간, 전체 지연을 따로 기록한다. 그래픽 API 이름만으로 다른 구현보다 빠르다고 주장하지 않는다.

같은 프레임을 다시 표시할 때는 원본 영상 한 장과 최대 두 개의 분할 마스크를 재사용한다. 순차 ORB VO는 이전 프레임 특징점을 재사용한다. [측정 결과와 재현 명령](docs/performance.md)에 새 프레임 처리와 같은 프레임 재검토의 비교를 구분해 기록한다.

## 구조와 다음 단계

- [LiDAR Studio와의 통합 경계](docs/integration.md)
- [데이터·좌표계·궤적 계약](docs/data-contract.md)
- [공식 데이터셋과 작은 샘플](docs/datasets.md)
- [실행 가능한 모델과 설치](docs/models.md)
- [서라운드뷰 / AVM](docs/surround-view.md)
- [화면별 설명과 재현 방법](docs/screenshots.md)
- [실시간 3D 장면 복원 연구 경로](docs/scene-reconstruction.md)
- [빌드와 실행](docs/building.md)
- [성능 측정](docs/performance.md)

실시간 네 카메라 캡처·자동 내외부 보정, 학습 기반 3D 검출과 차선·주행 가능 영역의 3D 표현, 외부 SLAM 엔진별 실행 검증, ADAS 시나리오 평가를 단계적으로 연결한다. 차량 제어와 완성된 자율주행 시스템은 이 첫 버전의 제공 범위에 포함하지 않는다.

원본 Studio 코드는 [MIT](LICENSE)다. 외부 구성 요소와 엔진·데이터·가중치의 이용 조건은 [third-party notices](THIRD_PARTY_NOTICES.md)에 구분해 기록한다.
