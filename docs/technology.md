# 기술 구성과 결과 검토 API

이 문서는 **실제로 실행한 기능**과 **외부 연구 엔진**을 구분합니다. CV·stereo·RGB-D·Scene I/O는 지속 worker와 네이티브 화면에 연결해 실행했습니다. [Scene / maps 사용 안내](workbench.md)와 [실제 화면·GIF](screenshots.md)를 함께 확인합니다.

## 현재 기술과 기능 경계

| 영역 | 기술·실제 동작 | 범위 |
|---|---|---|
| 네이티브 화면 | C++17, GLFW/GLEW, Dear ImGui, OpenGL3.2 | 카메라 texture, 3D 박스·선·점·궤적. 렌더러는 코어 데이터와 분리 |
| 영상 backend | Python, NumPy, OpenCV, 별도 지속 worker | 원본 영상 처리와 JSON/RGBA 전달. 미리보기 크기와 알고리즘 입력 크기를 구분 |
| C++ 계산 모듈 | 2D IoU·gated assignment·Kalman, 2D 점유 격자 Bresenham ray, A* 탐색 | 앱에서 C++17 라이브러리를 사용. Python은 배열·입력 형식과 모델 worker를 연결 |
| 데이터 | KITTI 영상·보정·GT, EuRoC/TUM 포맷, 원본 정수 ns, 앱 내 bounded sample download | 다운로드/포맷 지원과 실제 센서 payload·시각·보정의 가용성은 별도 metadata |
| VO | ORB 또는 KLT+essential matrix | 단안 arbitrary scale, loop closure 없음. GT 3D 박스와 metric 결과처럼 자동 결합하지 않음 |
| 2D 모델 | 선택형 YOLOX/NanoDet 검출, DeepLab/SegFormer 분할, TwinLiteNet 도로·차선 | 실제 모델 예측. 검출은 픽셀 박스, 분할은 원본 해상도의 class ID. [모델별 범위](models.md) |
| AVM | `surround.json`, 개별 보정·homography, 영상 warping/blending | [서라운드뷰 입력](surround-view.md)의 동기화 상태를 보존. 합성 canvas의 단위는 픽셀 |
| CV 도구 | IoU/Kalman+optimal assignment 2D tracker, Farneback/DIS, 영상 품질 heuristic, StereoSGBM | 카메라 화면에 연결·검증. 자체 추적 기준선, 광류는 px/frame, metric stereo는 fx·baseline·rectification 필요 |
| RGB-D/map 도구 | metric ORB+PnP VO, bounded colored cloud, landmark-map PnP localization, 선언된 gravity frame의 2D grid·A*·PLY/PGM/YAML | Scene / maps에 연결·실제 RGB-D 실행 검증. [좌표·지도·Nav2 경계](visual-navigation.md). full SLAM/loop closure로 표시하지 않음 |
| Scene I/O | `studio_scene_io.py` | Scene / maps의 결과 가져오기·표시·내보내기와 교사 예측 투영·미검토 후보 export. 학습 엔진 실행은 별도 |
| 외부 연구 엔진 | StreamPETR, Sparse4D, MapTRv2, FlashOcc/GaussianWorld, 외부 SLAM·LiDAR 검출기 | `reference / installed:false`. 등록·파일 가져오기만으로 설치·실행·정확도 검증을 완료한 상태가 되지 않음 |

3D 인식·backbone/scene representation·지도·occupancy를 연결할 순서는 [실시간 주변 환경 연구 경로](scene-reconstruction.md)에 정리합니다. 현재 GT 박스나 가져온 prediction의 렌더링은 실제 3D detector를 실행했다는 증거와 구분합니다.

## SceneSnapshot v1

[studio_scene_io.py](../python/studio_scene_io.py)는 선언된 결과를 검사하고 읽고 씁니다. 외부 엔진의 native 파일을 이 형식으로 변환할 때 원래 축·크기 정의·단위·출처를 확인해야 합니다.

| root 필드 | 계약 |
|---|---|
| `schema_version`, `type` | `1`, `SceneSnapshot` |
| `scene_id`, `timestamp_ns`, `timestamp_domain` | 식별자, signed int64 원본 ns, 시계 이름. float/bool 시각 거부. 정수 정밀도가 센서 동기화의 증거는 아님 |
| `frame_id`, `units` | `ego_flu`, `camera_flu`, `lidar_flu`, `world` 중 하나와 `meters`만 허용 |
| `source`, `provenance` | `prediction`, `ground_truth`, `pseudo_label_candidate`. producer 필수; model ID/hash·dataset ID 선택. GT는 `annotation_origin:human/synthetic/dataset` 필수 |
| `boxes` | ID·class·중심 xyz·크기 xyz·unit quaternion xyzw·confidence. 항목별 출처가 root 출처와 충돌하면 거부 |
| `vector_map` | ID·class·3D 점열·closed·confidence. 2D 점열의 z나 topology를 자동 추정하지 않음 |
| `occupancy` | origin·voxel_size·shape와 sparse cells. index·class_id·probability·state 보존 |
| `classes` | occupancy class ID·이름·RGB 팔레트 |
| `T_world_frame` | 선택형 proper rigid4×4. child frame 좌표를 world로 변환. world 입력이면 identity만 허용 |

각 장면은 하나의 출처를 가집니다. GT와 prediction 비교는 별도 레이어/장면으로 유지합니다. `provenance`는 가져온 데이터의 선언을 보존하며, 그 모델이 실제로 실행되었거나 정확하다는 사실을 라이브러리가 인증하는 것은 아닙니다.

거리 단위는 미터이고 FLU는 +X forward, +Y left, +Z up입니다. rotation scale·reflection·NaN/Inf·비정상 quaternion·중복 ID·알 수 없는 필드는 거부합니다. 입력 상한은 JSON16MiB, box2048, polyline1024, 전체 map vertex50000, semantic class4096, sparse occupancy100000 cells입니다. grid axis는 각각4096 이하입니다.

Occupancy의 `state`는 occupied/free/unknown입니다. unknown은 `class_id:-1`, probability는 null로 기록할 수 있습니다. free와 unknown을 합치지 않으며, 관측하지 않은 영역을 빈 공간으로 바꾸지 않습니다. 알려진 클래스 표가 있으면 셀의 class ID도 표 안에 있어야 합니다.

```python
from python.studio_scene_io import (
    SceneSnapshot, load_scene, save_scene, validate_scene,
    synthetic_scene, render_primitives,
)

scene = synthetic_scene(timestamp_ns=0)  # source=GT, annotation_origin=synthetic
save_scene(".cache/scene-review/demo.json", scene, overwrite=True)
typed = SceneSnapshot.from_dict(load_scene(".cache/scene-review/demo.json"))
primitives = render_primitives(typed)
```

`validate_scene`와 `load_scene`는 JSON에 바로 넣을 수 있는 canonical dict를 반환합니다. frozen dataclass는 `SceneSnapshot.from_dict/to_dict`로 사용할 수 있습니다. `save_scene`는 검증한 다음 임시 파일을 원자적으로 교체하며, 기존 파일 덮어쓰기는 명시적 `overwrite=True`를 요구합니다. JSON 중복 key·과도한 크기·nonfinite 상수도 거부합니다.

## OpenGL에 전달하는 값

`render_primitives(scene, max_points=20000, max_lines=20000)`의 결과는 meter/원본 timestamp/frame/source/provenance와 다음 배열입니다.

| 배열 | 주요 필드 |
|---|---|
| `boxes` | `center`, `size`, `orientation_xyzw`, `corners[8]`, `yaw_rad`, ID·class·confidence·provenance·color_rgb |
| `lines` | vector-map `start`, `end`, `object_id`, class·confidence·source·color_rgb |
| `points` | voxel 중심 `position`, `size`, `orientation_xyzw`, class_id·probability·state·source·color_rgb |

Box의 roll/pitch까지 보존하려면 `corners`의12개 edge를 그립니다. yaw-only 박스로 축약하지 않습니다. 기본 point 목록에는 occupied만 표시하고 free/unknown은 옵션으로 노출합니다. `counts.hidden_by_state`와 전체/표시 개수, `render_truncated`가 필터·표시 상한을 드러냅니다. 표시를 줄여도 원본 SceneSnapshot은 변경하지 않습니다.

좌표계를 변경하려면 `T_target_source`와 `target_frame`을 함께 제공합니다. 파일에 world pose가 있다는 이유만으로 world/map 레이어에 자동 합치지 않습니다. PLY/cloud 저장은 매핑 모듈이 담당하고, SceneSnapshot은 객체·vector map·semantic occupancy 검토에 사용합니다.

## LiDAR 교사 예측에서 검토 후보 만들기

이 경로는 **외부에서 가져온 LiDAR detector prediction**을 사용합니다. 이 앱에 새로운 LiDAR detector를 설치하거나 실행했다고 표시하지 않습니다.

```text
외부 teacher prediction (metric3D, model/confidence/provenance)
  → SceneSnapshot 검증
  → 실제 K + T_camera_lidar + 이미지 크기/시각
  → near-plane·이미지 범위 clipping
  → PseudoLabelReview JSON + 2D overlay/3D camera geometry
  → 사람의 검토 대상
```

`project_teacher_boxes_to_camera(scene,K,T_camera_lidar,image_size,...)`는 다음 조건을 요구합니다.

- 입력 source는 prediction이고 모든 box에 model ID와 실제 보고된 confidence가 있어야 합니다. GT 입력은 teacher prediction으로 재사용하지 않습니다.
- `units:meters`, 검증한 `calibrated=True`, 비어 있지 않은 calibration ID와 proper rigid transform이 필요합니다. 근사 K나 비metric scale은 허용하지 않습니다.
- K는 왜곡 제거/rectified 영상에 대응합니다. 비영(非零) distortion이 주어지면 거부합니다. `T_camera_lidar`는 LiDAR FLU→camera optical(+right,+down,+forward)입니다. 다른 frame은 `T_camera_source`를 사용합니다.
- 카메라와 teacher의 ns·domain을 제공하면 선언한 동일 시계와 최대 오차를 검사합니다. 정보가 없으면 `time_alignment_verified:false`입니다. 이는 센서 시계 보정이나 deskew를 대신 수행하지 않습니다.

출력은 `source:pseudo_label_candidate`, `review_state:unreviewed`, `human_ground_truth:false`입니다. 원래 teacher box·model/hash·confidence를 보존하고, 카메라 optical의 중심/방향/8corners, 잘린 `bbox_xyxy`, 이미지 안의 투영 edge를 추가합니다. 화면 밖·near plane 뒤·선택 threshold 미달은 이유와 함께 rejected 목록에 남깁니다.

`bbox_in_image_fraction`은 **투영 AABB의 이미지 내 면적 비율**입니다. 실제 가림 비율·다른 물체의 occlusion·라벨 완전성을 측정한 값은 아닙니다. label class도 원본 teacher의 선언을 유지합니다.

```python
from python.studio_scene_io import (
    load_scene, project_teacher_boxes_to_camera, save_review,
)

# teacher_scene.json은 외부 metric prediction이며 K/T/크기는 실제 보정에서 제공한다.
teacher = load_scene("teacher_scene.json")
# review = project_teacher_boxes_to_camera(
#     teacher, K, T_camera_lidar, [width, height],
#     calibrated=True, calibration_id="recorded-camera-lidar-calibration",
#     image_timestamp_ns=camera_ns, image_timestamp_domain=clock_name,
# )
# save_review(".cache/scene-review/candidates.json", review)
```

`validate_review/save_review`는 저장된 교사 geometry를 다시 투영하여 box·confidence·provenance·카메라3D·시각 metadata의 일치를 확인합니다. 이 unreviewed 형식에서 teacher 후보를 human GT로 이름만 바꾸거나 bbox를 조용히 수정해서 저장하지 못하게 합니다. 향후 수동 수정 라벨은 원래 후보와 변경 이력을 별도로 유지하는 annotation workflow로 확장해야 합니다.

## 검증과 실행 상태

`tests/test_scene_io.py`는 정확한 epoch ns 왕복, 단위·출처 거부, rigid transform, full quaternion, sparse grid/중복·자원 상한, 원자적 저장, 알려진 3D→2D 투영, near-plane/viewport clipping, 시간 domain, teacher provenance와 GT 재명명 거부를 검증합니다. 네트워크·모델 가중치는 사용하지 않습니다.

```sh
python3 -m unittest discover -s tests -p test_scene_io.py -v
```

Python API·worker 통합 검사는 `tests/test_workbench.py`에서 저장 후 위치 추정, PGM 왕복, 상태 전환, 프레임 재전송 없는 추적, 광류 원본 보존을 검증합니다. Linux CI는 생성한 Scene / maps와 grid·경로를 실제 OpenGL 프레임버퍼로 캡처합니다. GIF·화면은 synthetic GT, 실제 모델 prediction, 가져온 결과, mapping baseline을 구분합니다. [화면 기록 문서](screenshots.md)와 [GIF 생성 절차](demos/README.md)를 참고합니다.
