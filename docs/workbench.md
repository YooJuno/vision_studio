# Scene / maps와 영상 도구

빌드한 앱의 **Perception**에서 광류·품질·스테레오·2D 추적을 선택하고, **Scene / maps**에서 외부 3D 결과와 RGB-D 지도·격자·경로를 검토합니다. 원본 입력·정답·예측과 거리 단위를 화면 및 결과 metadata에 보존합니다.

## RGB-D로 지도 만들기와 저장 지도에서 위치 찾기

Datasets에서 `redwood_rgbd`를 내려받습니다. 실제 RGB와 registered depth 다섯 쌍, 원본 PrimeSense K를 사용하는 작은 예제입니다. **Scene / maps**의 경로에 데이터 폴더를 입력하고 `Build RGB-D map`을 누릅니다. `Map frames=4`는 frame0–3만 융합하므로 `Query frame=4`로 제외했던 RGB를 지도에 질의할 수 있습니다.

```sh
python3 python/fetch_examples.py --dataset redwood_rgbd --max-bytes 5000000
./build/vision_studio --map-rgbd .cache/examples/redwood_rgbd \
  --map-frames 4 --localize-frame 4
```

왼쪽은 도구, 가운데는 실제 깊이와 추정 pose로 만든 colored cloud 및 이동 경로, 오른쪽은 입력 RGB와 검사 결과입니다. 네 프레임 map에서 실제 held-out frame4는207 PnP inliers·재투영 RMSE 약1.407px를 보였습니다. 이는 내부 매칭 일치도이며 GT 위치 정확도 평가가 아닙니다. 다섯 프레임 전체 실행도5/5 pose를 받아3,503개 bounded cloud point를 만들었습니다. 실행 조건·상한에 따라 point 수가 달라집니다.

`Export PLY / TUM / landmark map`은 지정한 export 폴더에 새 하위 폴더를 만듭니다. `cloud.ply`는 점군, `trajectory.tum`은 정확한 ns 시각의 pose, `landmarks.npz`와 `mapping.json`은 RGB 매칭용 landmark bundle입니다. `Saved map folder`에 이 폴더를 넣으면 디스크에서 다시 읽어 위치를 추정합니다. PLY·PGM은 visual descriptor DB를 대신하지 않습니다.

이 기준선은 ORB+depth+PnP VO·지도 누적·global PnP 질의입니다. loop closure, global optimization, 자동 추적 복구, RTAB-Map DB 호환 구현은 포함하지 않습니다. depth/카메라 정합과 scale을 먼저 확인해야 합니다. [RGB-D manifest와 좌표·시각·위치 추정 규약](visual-navigation.md)을 참고합니다.

Redwood에는 원본 capture clock과 gravity alignment가 없습니다. 순서용 synthetic clock을 쓰고 속도 측정·중력 정렬 지도라고 표시하지 않습니다. 이 입력에서는 2D grid를 unavailable로 표시합니다.

## 2D occupancy와 경로 미리보기

`Generated grid example` 또는 다음 명령은 중력·바닥이 알려진 생성 fixture에서 실제 ray 기반 free/occupied/unknown 셀과 A*를 계산합니다.

```sh
./build/vision_studio --nav-demo
```

![생성한 metric 관측 fixture의 격자 지도와 장애물을 돌아가는 A* 경로](images/navigation-grid.png)

밝은색은 free, 검정은 occupied, 회색은 unknown입니다. 초록 시작점에서 파랑 목표까지 빨간 경로가 장애물과 robot radius로 팽창한 영역을 피합니다. unknown도 기본적으로 차단합니다. `Start/Goal [m]`, `Robot radius [m]`를 바꿔 다시 계획할 수 있습니다.

`Export Nav2 PGM / YAML`은 trinary map을 저장합니다. `Open ROS map YAML`은 그 map을 다시 불러옵니다. 현재 import는 zero-yaw origin과 trinary mode를 지원하며 raw/scale mode는 거부합니다. 저장 시 아래부터 +Y로 증가하는 grid와 이미지 행 방향을 변환합니다. 실제 RGB-D에서 grid를 만들려면 metric scale과 명시적 중력 정렬·floor 높이가 필요합니다. 실제 Nav2·controller·robot command는 실행하지 않습니다.

## 3D 객체·벡터 지도·semantic occupancy 결과

`Generated scene example`은 저장된 합성 metric fixture를 엽니다. [config/demo_scene.json](../config/demo_scene.json)에 생성한 GT 박스·lane polyline·occupied cell과 출처가 있습니다. 외부 multi-camera 모델이 실행된 결과로 표시하지 않습니다.

![합성 SceneSnapshot의 3D 박스·벡터 선·voxel 중심을 검토하는 실제 앱](images/scene-workbench.png)

외부 detector·MapTR·occupancy 결과를 [SceneSnapshot v1](technology.md#scenesnapshot-v1)으로 변환한 뒤 `Open SceneSnapshot`으로 가져옵니다. full quaternion의8개 corner로 박스12개 edge를 그리며, 벡터 선과 occupied voxel 중심을 표시합니다. 렌더링 상한은 점·선 각각12,000개이며 전체/표시 개수를 기록합니다. free/unknown과 occupied를 혼합하지 않습니다. `Export scene JSON`은 출처와 원본 geometry를 보존합니다.

연구 카탈로그의 StreamPETR·Sparse4D·MapTR·FlashOcc·GaussianWorld는 미설치 reference입니다. 이 화면이 해당 모델의 학습·추론을 실행하지는 않습니다. [연구 경로와 GPU·데이터 조건](scene-reconstruction.md)을 참고합니다.

## LiDAR 교사 예측의 카메라 투영

실제 외부 teacher prediction을 SceneSnapshot으로 연 다음 `Calibrated camera JSON`에 K, 이미지 크기, proper rigid `T_camera_source`, calibration ID, 원본 ns와 시계 domain을 제공합니다. transform은 scene의 FLU 좌표를 camera optical(+right,+down,+forward)로 옮깁니다. 입력이 rectified이며 이 K와 일치하는지도 확인해야 합니다.

```json
{
  "K": [[700, 0, 620], [0, 700, 180], [0, 0, 1]],
  "image_size": [1242, 375],
  "T_camera_source": [[0,-1,0,0],[0,0,-1,0],[1,0,0,0],[0,0,0,1]],
  "calibrated": false,
  "calibration_id": "replace-with-recording-calibration",
  "timestamp_ns": 0,
  "timestamp_domain": "replace-with-source-clock",
  "max_time_delta_ns": 0
}
```

위 숫자는 형식 예시이며 실제 보정값이 아닙니다. `calibrated:false`이므로 그대로는 거부합니다. 실제 기록의 값으로 교체하고 보정을 확인한 뒤 사용합니다. `Project teacher boxes`는 near-plane·이미지 clipping과 confidence/provenance를 보존하고, `Export unreviewed candidates`는 PseudoLabelReview JSON을 저장합니다. 입력 GT를 teacher prediction으로 바꾸거나 후보를 human GT로 자동 승격하지 않습니다. 수동 annotation 편집기·LiDAR 모델 실행·학습 파이프라인은 별도 단계입니다.

## 광류·영상 품질·스테레오·2D 추적

- **Dense optical flow:** Farneback 또는 DIS를 선택합니다. 이전→현재 영상의 px/frame이며 자차 m/s가 아닙니다. 첫 프레임은 비교 대상이 없어 RGB와 unavailable 상태를 보여 줍니다.
- **Image quality metrics:** 밝기 분포·dark/bright fraction·Laplacian variance·직전 영상 변화량의 heuristic입니다. 고장 확정 판정은 아닙니다.
- **Stereo depth:** `kitti_stereo_0005_16`을 받아 `Stereo depth (SGBM)`를 선택합니다. 좌우 원본 ns와 skew를 검사하고 full relative translation으로 추가 rectify합니다. 출력은 왼쪽 rectified camera의 optical-Z meter이며 black은 invalid입니다. 단안-left VO는 여전히 arbitrary scale입니다.
- **2D tracking:** NanoDet/YOLOX의 실제 pixel detection에 IoU 또는 Kalman+IoU를 선택합니다. ID·observed/coasting·px/s를 표시합니다. 같은 프레임 재표시는 상태를 진행시키지 않고 seek/독립 스틸/방법 변경에는 reset합니다. ordered replay는 미리보기 전송을 건너뛴 프레임에서도 선택한 추적을 계산합니다.

```sh
./build/vision_studio --input .cache/examples/kitti_raw_0005_120 \
  --view motion --model flow_dis --frame 30
./build/vision_studio --input .cache/examples/kitti_raw_0005_120 --view quality --frame 30
./build/vision_studio --input .cache/examples/kitti_raw_0005_120 \
  --view detection --model nanodet --tracker2d kalman_iou
./build/vision_studio --input .cache/examples/kitti_stereo_0005_16 --view stereo --frame 3
```

실제 stereo16쌍은 최대 시각 차이0.643ms, baseline 약0.532719m였고 SGBM valid fraction은 약71–81%였습니다. 이는 입출력 실행 검사이며 depth GT 정확도나 충돌 판단 성능 평가가 아닙니다.
