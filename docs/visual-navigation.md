# Visual localization, metric map과 Nav2 연결

영상으로 이동을 추정하고 저장 지도에서 다시 위치를 찾으며 지도·경로를 검토하는 개발 경로입니다. RGB-D/map 모듈은 worker와 **Scene / maps** 화면에 연결해 실행했습니다. [앱 실행 안내](workbench.md)를 참고합니다. 단안 VO·RGB-D PnP baseline·지도 저장·A* 미리보기와, loop closure/global optimization을 포함한 SLAM·실제 로봇 내비게이션은 각각 검증 범위가 다릅니다.

## 어떤 지도를 저장하는가

| 결과 | 저장한 정보 | 할 수 있는 일·추가 조건 |
|---|---|---|
| VO trajectory | 시간별 camera pose | 이동 궤적 확인. 단안 arbitrary scale 결과는 meter로 사용하지 않음 |
| colored cloud / PLY | metric xyz·색상 | 표면/공간 확인. 이미지 descriptor·feature association까지 담는 형식은 아님 |
| visual landmark bundle | map frame의3D landmark와 ORB descriptor·보정/좌표 metadata | 새 RGB feature를 매칭해 PnP map localization. PLY나 PGM만으로 이 자료를 대체할 수 없음 |
| 2D occupancy / PGM+YAML | 중력에 맞춘 XY 셀의 unknown/free/occupied, resolution·origin | map server 입력 형태와 offline 경로 검토. 카메라의 임의 초기 평면을 로봇 바닥으로 간주하지 않음 |
| vector/semantic scene | 차선·객체·semantic occupancy | 인식 결과 검토. [SceneSnapshot](technology.md)의 provenance·단위 규약 사용 |

RGB-D/stereo의 측정 depth scale·보정 baseline이 있으면 metric 기하를 구성할 수 있습니다. 단안 ORB/KLT의 arbitrary scale을 붙인 cloud/trajectory는 metric map·Nav2 TF로 사용하지 않습니다. GT에 대한 오프라인 Sim(3) 정렬도 실제 센서 scale을 새로 측정한 것은 아닙니다.

## 현재 RGB-D/map baseline API

새 모듈은 측정된 RGB-D 기하를 사용하며 GT pose로 지도를 대신 생성하지 않습니다. `studio_rgbd`의 API는 다음과 같습니다.

```python
from python.studio_rgbd import (
    RgbdSource, RgbdMappingSession, run_rgbd_mapping, localize_frame,
)

# source = RgbdSource(recording_path)
# bgr, depth_m, rgb_ns, depth_ns = source.read(index)
# session = RgbdMappingSession(recording_path, options=options)
# step = session.step(index)
# view = session.view(include_grid=False)
# result = session.export(output_dir, include_grid=False)
```

`RgbdSource.info`는 원본 calibration·depth 의미·시각 provenance를 제공합니다. `RgbdMappingSession`은 ORB 매칭·RANSAC PnP 기반 metric VO, bounded colored cloud/landmark와 궤적을 유지합니다. 실패 pose에서 새로운 map fusion을 수행했다고 표시하지 않습니다. pose/cloud는 `source.world.frame_id`를 사용하고, 기본은 초기 카메라 기준 `camera0_flu`입니다. pose는 `T_world_camera_flu`, quaternion은 xyzw입니다.

초기 카메라 FLU가 중력 정렬된 map이라는 가정은 하지 않습니다. 필요한 경우 원본 manifest의 proper rigid `world.T_world_camera0_flu`로 외부 정렬을 선언합니다. 원본 timestamp가 없는 예제는 순서용 synthetic clock이라는 상태를 보존하며 recorded sensor clock으로 표시하지 않습니다.

저장 bundle에는 `cloud.ply`, `trajectory.tum`, `landmarks.npz`, `mapping.json`과 완료 metadata를 둡니다. `localize_frame(BGR,rectified_calibration,session.view() 또는 saved_bundle_dir)`는 저장된 map의 landmark와 현재 RGB를 매칭해 `T_world_camera_flu`를 추정하고, pose_valid·status·inliers·reprojection error를 반환합니다. 이 함수는 map을 갱신하거나 loop closure를 수행하지 않습니다. 유효하지 않은 localization은 identity pose로 성공 처리하지 않습니다.

모듈 테스트는 알려진 metric plane/PnP, RANSAC outlier, 실패 fusion, 정확한 ns, scale/gravity 거부, ray shadow, grid 저장 방향, A* inflation·corner-cut 방지, held-out RGB localization과 저장 후 재로딩을 포함합니다. 짧은 실제 예제의 처리 성공이나 reprojection error는 GT 궤적 정확도 평가와 구분합니다.

실제 Redwood RGB-D 예제에서는 frame0–3으로 지도를 만들고 제외해 둔 frame4의 RGB로 저장 지도 localization을 시험했습니다. 이 실행은 PnP inlier207개, reprojection RMSE 약1.407px를 기록했습니다. 원본 센서 촬영 clock이 확인된 예제는 아니므로 순서용 clock이라는 metadata를 유지합니다. 짧은 예제의 내부 기하 일치 검증이며 GT 위치 오차나 다른 장소의 재방문 성공률을 측정한 결과는 아닙니다.

## Visual localization과 AMCL의 역할

저장된 visual map에서 landmark를 찾는 localization은 RGB feature와3D landmark의 대응을 사용합니다. AMCL은2D map과 scan을 이용하는 localization 경로입니다. 카메라 기반 global localization이 신뢰할 수 있는 map pose를 제공한다면 AMCL을 항상 함께 실행해야 하는 것은 아닙니다. 같은 TF를 두 노드가 경쟁해서 발행하지 않도록 담당자를 하나로 정합니다. [Nav2 공식 AMCL 문서](https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/others/configuring_amcl/)

RTAB-Map은 외부 SLAM/localization 엔진의 예입니다. 공식 ROS2 launch는 `localization:=true`에서 incremental memory를 끄고 저장된 노드로 working memory를 초기화하는 설정을 사용하며, 저장 DB 경로와 camera/odom/TF 연결을 제공합니다. [공식 launch 원본](https://github.com/introlab/rtabmap_ros/blob/ros2/rtabmap_launch/launch/rtabmap.launch.py)

```sh
# 외부 ROS2 reference: 설치된 RTAB-Map과 실제 DB·토픽·보정·TF 설정이 별도로 필요
ros2 launch rtabmap_launch rtabmap.launch.py \
  localization:=true database_path:=/absolute/path/to/recorded.db
```

이 앱의 landmark-PnP baseline은 RTAB-Map DB 호환 구현이나 full RTAB-Map SLAM을 실행했다는 뜻이 아닙니다. 외부 엔진은 연구 카탈로그의 `reference / installed:false` 상태와 별도로 설치·실행·검증해야 합니다. [SLAM 연구 후보](research-slam.md)

## Nav2 TF를 나누는 방법

Nav2는 일반적으로 `map → odom → base_link → sensor` 변환을 요구합니다. map은 전역 일관성을 위한 기준이고, odom은 로컬에서 연속적인 기준입니다. 보통 localization/SLAM이 `map→odom`, local odometry/융합기가 `odom→base_link`, 센서 장착 보정이 `base_link→camera`를 담당합니다. [현재 Nav2 공식 transform 안내](https://docs.nav2.org/rolling/configuration_and_development/first_time_robot_setup_guide/transformation/setup_transforms/)

프로젝트의 `T_parent_child`는 child 점을 parent로 옮깁니다. 다음 계산은 **같은 시각·같은 base·metric pose**를 확보한 경우의 연결 규약입니다.

```text
T_map_base  = T_map_camera * inverse(T_base_camera)
T_odom_base = T_odom_camera * inverse(T_base_camera)
T_map_odom  = T_map_base * inverse(T_odom_base)
```

저장 지도에 대한 global localization 보정은 `map→odom`에 반영하고, 로컬 제어에서 쓰는 `odom→base_link`는 연속성을 유지합니다. localization의 jump를 local odometry 자체의 불연속으로 복제하지 않습니다. camera FLU·camera optical·ROS camera_link는 같은 frame이 아니므로 실제 정적 외부 파라미터와 축 변환을 사용합니다. 임의 카메라 pose를 이름만 바꿔 base_link pose로 발행하지 않습니다.

TF 연결에는 원본 timestamp/domain과 pose 유효성·공분산·장착 보정이 필요합니다. offline view의 frame index나 synthetic clock을 실시간 ROS 시각으로 간주하지 않으며, 로봇·bag·시뮬레이터가 사용하는 clock 정책도 일치시켜야 합니다.

## 2D grid와 PGM/YAML export

매핑 모듈의 `build_occupancy(scans,gravity_aligned=True,floor_z_m=...,...)`는 `(camera_origin,world_points)`에서 ray의 free 공간과 endpoint의 occupied 상태를 구분합니다. 입력은 meter 단위의 중력 정렬 frame이어야 합니다. manifest에 `gravity_aligned:true`, alignment_source와 floor_z_m 선언이 없으면 session의 grid/Nav2 export를 거부합니다.

`grid`의 값은 unknown=-1, free=0, occupied=100이며 +Y로 증가하는 바닥 행, X-fast 순서를 사용합니다. 영상 파일의 행 방향은 다르므로 PGM 저장 시 Y flip을 적용하고 YAML의 resolution·origin과 일치시킵니다. unknown을 free로 바꾸어 경로가 통과하도록 만들지 않습니다. height band·resolution·crop·중력/바닥 정렬의 근거는 export metadata에 남깁니다.

`astar_path(grid,startXY,goalXY,inflation_radius_m=...,allow_unknown=False)`는2D grid의 offline 경로 미리보기입니다. inflated obstacle과 diagonal corner-cut을 처리하지만 실제 로봇의 동역학·local costmap·controller를 실행하는 것은 아닙니다. 지도 파일 export와 route preview는 Nav2 프로세스 통합·로봇 주행 검증의 완료 표시가 아닙니다.

실제 Nav2 연결 단계에서는 같은 map/resolution/origin과 TF/odometry, 센서 observation, robot footprint, local planner/controller를 묶어 별도로 시험해야 합니다. 현재 문서 범위에는 ROS2 node/TF publisher나 실제 차량·로봇 제어 실행이 포함되지 않습니다.

## 화면/GIF가 증명하는 범위

GIF에는 입력 dataset·sensor/clock·실행 알고리즘·GT/prediction/imported 구분을 표시합니다. 예를 들어 cloud 누적은 metric RGB-D baseline의 실행, 저장 지도에 대한 PnP pose는 visual localization 예시, grid 위 A* 선은 offline 계획 미리보기로 설명합니다. 보기 좋게 움직이는 GIF 자체가 위치 정확도·loop closure·Nav2 자율주행을 검증하지는 않습니다.

실제 네이티브 화면은 [스크린샷 기록](screenshots.md), GIF 생성은 [미디어 기록](demos/README.md)에 있습니다. 데이터 출처·시각·scale 조건은 [데이터셋](datasets.md)과 [좌표 계약](data-contract.md)에 함께 남깁니다.
