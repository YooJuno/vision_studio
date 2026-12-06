# 실시간 주변 환경 시각화: 구현 경계와 연구 경로

공개 연구를 연결해 **주변 차량·보행자·차선·도로 경계·점유 공간을 계속 갱신하는 3D 화면**을 만드는 것은 충분히 시도할 수 있습니다. 화면을 부드럽게 그리는 일과, 그 화면에 들어갈 정확한 3D 상태를 영상에서 추정하는 일은 각각 개발·검증해야 합니다. 이 문서는 2026-12-06에 공식 논문과 작성자 코드를 확인한 개발 계획입니다. Tesla의 비공개 내부 시스템을 재현하거나 같은 성능에 도달했다는 의미는 아닙니다.

## 현재 앱에서 확인할 수 있는 것

| 계층 | 현재 상태 | 결과의 의미 |
|---|---|---|
| AVM 합성 | 실제 4카메라 예제, 원본 보정·바닥 투영, hard/feather/노출 gain 합성, 전용 탭 | 픽셀 canvas의 바닥 영상. 시각 없는 예제 한 묶음이며 metric 3D·실시간 캡처 검증은 아님. [실행·입력 계약](surround-view.md) |
| 카메라·3D 뷰 | OpenGL 네이티브 뷰, 합성/KITTI GT 3D 박스, 궤적 표시 | 3D 박스의 출처는 제공된 정답 라벨 |
| 이동 추정 | ORB/KLT 단안 VO와 실제 KITTI 연속 120프레임 실행 | 임의 scale, loop closure 없음. metric ego pose 제공기로 간주하지 않음 |
| 기존 객체 추적 | 제공된 3D 박스에 대한 CV-greedy 연관 | 입력 GT 박스 기반이며 ego-motion 보정 없이 카메라 상대 속도를 계산 |
| 영상 도구·깊이 | 2D Kalman/IoU 추적, DIS/Farneback, 품질 heuristic, 실제 KITTI stereo16쌍의 SGBM | optical flow·2D 속도는 픽셀 단위, 보정·시간을 검사한 stereo optical-Z는 미터 |
| metric mapping·localization | 실제 registered RGB-D의 ORB+PnP VO·colored cloud·landmark 지도 질의 | loop closure 없는 기준선. [3D/2D 지도와 위치 추정](visual-navigation.md) |
| 3D 결과 검토 | SceneSnapshot box·vector·occupied voxel 중심 가져오기/내보내기, teacher→camera 투영 | [Scene / maps](workbench.md). 외부 prediction의 선언과 출처를 보존하며 모델 실행을 대신하지 않음 |
| 2D 딥러닝 | Models 탭과 YOLOX/NanoDet 픽셀 박스, PPHumanSeg·DeepLab·SegFormer 분할, TwinLiteNet 주행 영역·차선 예측 연결·실행 확인 | 실제 모델 출력이지만 결과는 영상 좌표. TwinLite의 차선 마스크는 차선별 ID·곡선·미터 거리가 아님 |
| 학습 기반 3D 인식·vector map·occupancy | 아래 연구 후보 | **`status: reference`, `installed: false`**. 이 문서 작성으로 설치·어댑터 실행·로컬 벤치마크를 완료하지 않음 |

2D 박스나 분할 마스크만으로는 물체의 거리·크기·가려진 면이 정해지지 않습니다. 2D 결과에 임의 깊이를 붙여 metric 3D 검출처럼 표시하지 않습니다. 3D 위치를 얻는 경로는 보정된 multi-view/stereo, 검증한 깊이 추정, 학습된 3D 검출기 등으로 명시합니다. 도로 평면을 가정한 IPM을 추가한다면 그 결과도 평면 가정에 의한 투영으로 구분합니다.

AVM 영상 합성, BEV feature, vector map, 3D occupancy도 서로 다른 출력입니다. AVM은 보정·워핑·블렌딩한 영상이고, vector map은 차선·경계 등의 기하이며, occupancy는 공간 셀의 상태입니다. 차량 아이콘이나 템플릿 mesh를 3D 위치에 그리는 것과 실제 표면을 복원하는 것도 별도 기능입니다.

## 우선 연결할 공개 연구

아래 항목은 모두 이 앱에서 **reference / installed:false**입니다. 논문 모델의 결과를 만들려면 각 공식 환경·데이터·checkpoint를 준비하고 어댑터를 구현해야 합니다.

| 연구 | 담당 기능 | 앱에서 받아야 할 결과·제약 | 1차 자료 |
|---|---|---|---|
| **StreamPETR**, ICCV 2023 | object query를 시간에 따라 전달하는 multi-view 3D 검출 | metric 3D 박스·점수·속도와 temporal memory. 검출기와 tracking 후처리 경계를 유지 | [논문](https://openaccess.thecvf.com/content/ICCV2023/html/Wang_Exploring_Object-Centric_Temporal_Modeling_for_Efficient_Multi-View_3D_Object_Detection_ICCV_2023_paper.html), [공식 코드](https://github.com/exiawsh/StreamPETR) |
| **Sparse4D v3**, 2023 | sparse spatial/temporal fusion 기반 3D 검출·추적 | 이전 instance 상태와 ego-motion을 보존하고 ID·박스·시간을 전달 | [논문](https://arxiv.org/abs/2311.11722), [공식 코드](https://github.com/HorizonRobotics/Sparse4D) |
| **MapTRv2**, 2023 preprint / IJCV 2024 | online vectorized HD map | 차선/도로 경계·횡단보도 등의 점열. 출력 config에 없는 연결 관계나 centerline을 만들어 붙이지 않음 | [논문](https://arxiv.org/abs/2308.05736), [공식 코드와 maptrv2 branch 안내](https://github.com/hustvl/MapTR) |
| **FlashOcc**, 2023 | multi-camera feature에서 semantic occupancy 예측 | 지정된 범위·해상도의 3D grid와 semantic class. 빈 공간·가려짐·관측 불가를 해석할 visibility 정보 필요 | [논문](https://arxiv.org/abs/2311.12058), [공식 코드](https://github.com/Yzichen/FlashOCC) |
| **GaussianWorld**, CVPR 2025 | 3D Gaussian 공간에서 상태를 전달하는 streaming occupancy | Gaussian 상태/semantic occupancy와 시각·ego pose. photorealistic 영상 합성용 Gaussian splatting과 동일한 목표로 취급하지 않음 | [논문](https://arxiv.org/abs/2412.10373), [공식 코드](https://github.com/zuosc19/GaussianWorld) |
| **SparseDriveV2**, ECCV 2026 표기 | 큰 경로 후보 집합을 path·velocity로 나누고 scoring하는 planning | perception 이후의 planning 연구 참고. NAVSIM/Bench2Drive 경로·데이터 준비가 필요하며 scene renderer나 occupancy 모델의 대체물이 아님 | [논문](https://arxiv.org/abs/2603.29163), [공식 코드·2026-06-26 accepted 공지](https://github.com/swc-17/SparseDriveV2) |

최근 연구를 선택할 때는 연도와 함께 **실행 가능한 코드, checkpoint, 입력 sensor 계약**을 확인합니다. SparseDriveV2의 최신점은 planning 확장에 참고하고, 첫 3D 화면에는 StreamPETR 또는 Sparse4D v3 중 하나만 연결하는 편이 검증 범위를 줄입니다. 이 선택은 위 자료를 바탕으로 한 프로젝트 개발 제안입니다.

## 데이터에서 렌더러까지의 경계

```mermaid
flowchart LR
    A[카메라 묶음 / 원본 시각] --> B[보정값 / 시간 정렬 / ego pose]
    B --> C[계획: temporal 3D 검출·추적]
    B --> D[계획: online vector map]
    B --> E[계획: occupancy]
    C --> F[검증된 SceneSnapshot]
    D --> F
    E --> F
    G[제공된 GT / 비교 레이어] --> F
    F --> H[표시 시각 보간 / 데이터 나이]
    H --> I[OpenGL 렌더러]
```

MapTR나 occupancy 모델이 반드시 검출기의 박스를 입력으로 사용하는 것은 아닙니다. 각 head의 입력은 공식 config를 따르고, **출력만 공통 장면 표현으로 합칩니다**. 모델 실행·상태 관리와 OpenGL draw 호출을 분리합니다. 기존 [좌표·시간 계약](data-contract.md)과 [통합 경계](integration.md)를 확장할 제안은 다음과 같습니다.

| 공통 데이터 | 필수 항목 |
|---|---|
| `CameraFrameGroup` | scene/source ID, 각 camera ID·capture timestamp_ns·영상 크기·카메라 모델·K/D·`T_ego_camera`. 원본 시각과 보정 이력 |
| `EgoState` | `T_world_ego`, timestamp_ns, pose 제공자, 단위, 유효성·불확실성. 데이터셋 GT인지 VO/VIO 결과인지 명시 |
| `Object3D` | 관측 시각, track ID, ego/world frame ID, 중심·크기 m, 방향 xyzw, 속도의 기준 좌표계·m/s, class·confidence·provenance |
| `VectorMap` | 기준 ego/world pose, geometry 시각, class별 점열, m 단위, confidence. planar/height 가정과 topology 제공 여부 |
| `Occupancy` | grid origin·축·범위·voxel size m, class/probability, visibility/unknown 정책. Gaussian 표현이면 위치·크기/방향·semantic 해석도 전달 |
| `SceneSnapshot` | 동일 기준 시각으로 표현한 immutable 결과, 각 레이어의 원본 시각·source·model/config hash·유효기간 |

현재 프로젝트의 +X forward, +Y left, +Z up와 `T_parent_child` 규약으로 변환하고, 업스트림 quaternion 순서·축·박스 중심 정의를 어댑터에서 처리합니다. 단안 VO의 arbitrary scale을 metric 박스·지도에 그대로 결합하지 않습니다. metric ego pose가 준비되기 전에는 데이터셋 GT pose로 기하·시각 계약부터 검사하고, 그 출처를 화면에 표시합니다.

### 시간 상태와 움직임

이전 박스·map·occupancy를 현재 ego frame으로 옮길 때는 **ego-motion 보정**이 필요합니다. 예를 들어 정적 지점은 `inverse(T_world_ego_now) * T_world_ego_previous`로 현재 ego 좌표에 맞춥니다. 움직이는 물체에는 객체 속도와 tracker의 상태·오차 모델이 추가로 필요합니다. 현재 CV-greedy의 카메라 상대 속도를 곧바로 world 속도로 바꾸지 않습니다.

원본 capture 시간, 모델 결과 시간, 표시 시간을 각각 유지합니다. 렌더러는 준비된 두 상태 사이의 위치와 quaternion을 보간할 수 있고, ego pose도 같은 표시 시각으로 맞춥니다. 가림·ID 소실·오래된 결과는 age와 confidence로 표시하거나 만료합니다. 제한된 extrapolation을 사용한다면 horizon과 가정을 기록하며, 보간으로 새 관측이나 미래 occupancy를 생성했다고 표시하지 않습니다.

seek, scene 변경, 시간 역행에는 temporal memory·tracker·융합 map을 reset합니다. 추론에 쓰는 ordered replay와 최신 미리보기 큐를 분리하고, 누락된 프레임은 숨기지 않습니다. six-camera 묶음도 camera별 실제 시각과 pose를 보존해야 하며 임의의 단일 시각을 복제하지 않습니다.

## 직접 실행할 때 필요한 GPU·데이터

공식 환경은 오래된 OpenMMLab 조합과 custom CUDA op가 섞여 있습니다. 아래는 **공식 문서의 재현 환경 예시**이며 이 워크스페이스에서 설치·검증한 환경은 아닙니다. 각 엔진을 별도 환경/프로세스로 실행하고 공통 결과를 앱에 전달하는 경로를 우선합니다. Linux + NVIDIA CUDA에서 upstream 재현을 먼저 확인하는 것은 이 의존성 구성을 바탕으로 한 개발 제안입니다. macOS·Windows에서 해당 연구 코드를 같은 조건으로 실행하는 경로는 아직 검증하지 않았습니다.

| 엔진 | 공식 환경의 주요 조건 | 실행 전 확인할 것 |
|---|---|---|
| StreamPETR | Python3.8 계열, PyTorch1.9.0, mmcv-full1.6.0, mmdet3d1.0.0rc6. FlashAttention 선택형 | setup의 CUDA11.2 표기와 cu111 wheel 예시를 포함해 driver/toolkit/extension ABI 조합 확인. [공식 setup](https://github.com/exiawsh/StreamPETR/blob/main/docs/setup.md) |
| Sparse4D v3 | Python3.8, PyTorch1.13.0+cu116, mmcv-full1.7.1, mmdet2.28.2. `deformable_aggregation` CUDA op 빌드 | 자체 변환한 nuScenes metadata와 config/checkpoint. [requirements](https://github.com/HorizonRobotics/Sparse4D/blob/main/requirement.txt), [quick start](https://github.com/HorizonRobotics/Sparse4D/blob/main/docs/quick_start.md) |
| MapTRv2 | Python3.8, PyTorch1.9.1+cu111, mmcv-full1.4.0. vendored mmdetection3d와 GKT op 빌드 | `maptrv2` branch의 annotation 생성 방식·checkpoint/config 짝 확인. [공식 설치 문서](https://github.com/hustvl/MapTR/blob/maptrv2/docs/install.md) |
| FlashOcc | Python3.8.5, PyTorch1.10.0+cu111, mmcv-full1.5.3, mmdet2.25.1. TensorRT/MMDeploy는 별도 배포 경로 | 선택한 occupancy annotation·BEV pooling/custom op·정밀도. [공식 설치 문서](https://github.com/Yzichen/FlashOCC/blob/master/doc/install.md) |
| GaussianWorld | Python3.8.16, PyTorch2.0.0/cu118, mmcv2.0.1, mmdet3d1.1.1. spconv와 Gaussian encoder/local aggregation CUDA op | nuScenes full·SurroundOcc annotation·temporal metadata·backbone와 본체 weight. [공식 설치](https://github.com/zuosc19/GaussianWorld/blob/main/docs/installation.md), [데이터/추론 안내](https://github.com/zuosc19/GaussianWorld) |
| SparseDriveV2 | Python3.9, PyTorch2.0.1, torchvision0.15.2, NAVSIM/nuPlan 의존성 | NAVSIM 버전·map·sensor/cache, planning checkpoint. Bench2Drive는 별도 branch/시뮬레이터. [환경](https://github.com/swc-17/SparseDriveV2/blob/main/environment.yml), [requirements](https://github.com/swc-17/SparseDriveV2/blob/main/requirements.txt) |

첫 multi-view 확인용 **nuScenes mini도 약 4GB 규모**의 별도 준비가 필요합니다. 공식 다운로드는 계정 생성과 Terms of Use 동의를 요구합니다. 현재 앱의 최대 250MB 작업 예산을 넘는 데이터이며, 이 연구 문서를 위해 다운로드하지 않았습니다. mini의 GT·six-camera·`calibrated_sensor`·`ego_pose`·`sample_data.timestamp`를 보존하는 importer도 다음 구현 대상입니다. [공식 다운로드](https://www.nuscenes.org/nuscenes#download), [공식 계정·구조 안내](https://github.com/nutonomy/nuscenes-devkit/blob/master/README.md), [공식 schema](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuscenes.md)

mini는 입력·projection·시간·어댑터 smoke 검증을 위한 출발점입니다. GaussianWorld 등 공식 평가 경로가 요구하는 full split·별도 occupancy 정답이 자동으로 충족되는 것은 아닙니다. SparseDriveV2의 NAVSIM 데이터 경로도 별도로 준비합니다. 코드·checkpoint·backbone·데이터의 출처와 이용 조건을 각각 기록합니다.

## 최소 개발 순서와 완료 기준

| 순서 | 구현 단위 | 리뷰에서 확인할 증거 |
|---|---|---|
| 1. 2D 모델 | 실제 영상에서 2D 박스, SegFormer semantic, TwinLite 도로/차선 결과를 전환 | 원본 크기로 복원한 mask/box, GT와 prediction 표시, 모델별 class scope, p50/p95 처리 지연. 3D metric 거리 출력 없음 |
| 2. GT 3D multi-view | nuScenes mini importer와 GT 장면 replay | 여섯 camera의 원본 시각/외부 파라미터, SDK와 동일한 GT 투영, ego 회전·이동 시 같은 world 객체가 맞는 위치에 표시, seek reset |
| 3. 3D prediction | StreamPETR 또는 Sparse4D v3 한 개와 tracker 연결 | GT와 구분된 predicted 박스, ID/시각/좌표/metric 단위 보존, ego-motion 보정, 처리 누락·오래된 결과 표시. 검증 split에서 공식 검출/추적 평가 |
| 4. vector map | MapTRv2 결과를 polyline/polygon 레이어로 연결 | 원본 클래스·점열·범위·confidence, ego frame 변환, 시간에 따른 jitter/연관 실패 기록. road graph/topology 제공 여부 구분 |
| 5. occupancy | FlashOcc grid부터 연결하고 GaussianWorld streaming을 후속 비교 | voxel origin/크기/축·semantic·visibility 일치, instance 기반 렌더링, bounded memory, 동일 annotation/mask 조건의 평가 |

각 단계에서 **먼저 저장된 prediction replay로 기하를 확인한 뒤 live 추론을 연결**합니다. renderer에는 박스·선·voxel 등의 작은 구조 메시지를 전달하고 모델 tensor나 전체 feature volume 복사를 피합니다. live 경로에서는 decode·전처리·GPU 대기·추론·후처리·IPC·GPU upload·draw를 나누어 측정하고 결과의 capture-to-display age도 기록합니다.

공개 수치의 한 예로 StreamPETR 공식 README는 R50-428q에 31.7FPS를 보고합니다. 조건은 RTX3090·FP32·batch1(6개 view)이며 저자 벤치마크 범위는 data processing·network·post-processing입니다. 이 수치에 이 앱의 IPC·OpenGL·화면 표시 지연은 포함되지 않습니다. [공식 모델 표](https://github.com/exiawsh/StreamPETR), [벤치마크 범위](https://github.com/exiawsh/StreamPETR/blob/main/docs/training_inference.md)

렌더 주기와 인식 갱신 주기는 별도로 관리합니다. 낮은 갱신률의 상태를 보간해 부드럽게 보여도 인식 정보가 더 자주 생성되는 것은 아닙니다. 모델 비교에는 GPU/VRAM·입력 camera 수/크기·정밀도·batch·warmup·전처리/전송 포함 범위를 함께 남깁니다. 현재 앱의 측정 조건은 [성능 문서](performance.md), 데이터 준비 상태는 [데이터셋 문서](datasets.md)에서 확인합니다.
