# 데이터·좌표계·궤적 계약

## 좌표

[공통 C++ 형식](../include/studio/types.hpp)은 위치, pose, trajectory, 3D box를 정의한다. OpenGL 타입은 공통 데이터 계약에 포함하지 않는다.

| 항목 | 규약 |
| --- | --- |
| 본체·카메라 FLU | +X 전방, +Y 좌측, +Z 위 |
| 카메라 optical | +X 우측, +Y 아래, +Z 전방 |
| optical → FLU | (x, y, z) → (z, -x, -y) |
| 변환 이름 | T_parent_child는 child 좌표를 parent 좌표로 변환 |
| quaternion | x, y, z, w 순서 |
| 시간 | 내부 계약의 정수 나노초, 원본 시간·가정한 시간의 출처 보존 |
| 각도 | 공통 3D 박스 yaw는 라디안 |
| 거리 | meters와 arbitrary를 명시적으로 구분 |

렌더링을 위한 시점 회전은 센서 보정값이나 저장된 알고리즘 pose를 바꾸지 않는다. 화면의 보기 좋은 방향과 실제 센서의 외부 파라미터는 별개다.

## 카메라 보정

이미지 폴더에서 calibration.json을 찾거나 별도 파일을 제공할 수 있다.

~~~json
{
  "model": "pinhole",
  "width": 1280,
  "height": 720,
  "K": [[800.0, 0.0, 640.0], [0.0, 800.0, 360.0], [0.0, 0.0, 1.0]],
  "D": [0.0, 0.0, 0.0, 0.0]
}
~~~

현재 VO는 왜곡 제거된 핀홀 입력을 요구한다. 보정 행렬은 원본 해상도와 일치해야 한다. 위 숫자는 파일 형식 설명을 위한 예시이며 실제 카메라에 적용할 보정값이 아니다.

EuRoC·TUM 전용 어댑터는 지원하는 radtan·equidistant 왜곡 모델의 remap을 한 번 준비하고, 보정한 영상과 그 영상에 맞는 K를 함께 제공한다. 원본 모델·K·D·해상도·외부 보정과 처리 후 모델·K·해상도를 메타데이터에 나누어 기록한다. 스테레오 두 카메라의 개별 왜곡 보정은 epipolar stereo rectification을 수행했다는 뜻이 아니다. 일반 이미지 폴더의 위 JSON 입력은 기존처럼 왜곡 제거된 핀홀을 요구한다.

KITTI 보정 파일에서는 지원되는 P0, P2, P_rect_02 항목의 내부 행렬을 읽는다. 이미지와 대응하는 카메라 보정을 사용해야 한다. 파일에서 읽은 보정값과 근사 초점거리로 생성한 값은 메타데이터에 구분해 기록한다.

## 시간

이미지 시퀀스의 times.txt 또는 숫자 초 단위 timestamps.txt는 프레임 수가 일치하고 단조 증가할 때 사용한다. 동영상 FPS나 기본 프레임률로 만든 시간은 가정한 시간이라는 상태를 표시한다. 서로 다른 센서의 시계는 값의 단위만 같다는 이유로 동기화된 것으로 간주하지 않는다.

실제 다중 센서 연결 시에는 원본 시간, 수신 시간, 시계 식별자, 보정된 시간의 출처와 오프셋을 함께 관리하는 방향으로 확장한다.

EuRoC의 `data.csv`는 원본 정수 나노초, TUM의 `rgb.txt`는 소수 초를 Decimal로 읽은 정확한 나노초를 보존한다. worker·실행 기록의 `timestamp_ns`에는 원본 시각을, 화면의 `relative_time_s`에는 첫 프레임부터 경과한 초를 사용한다. TUM 내보내기는 정수 초와 아홉 자리 소수로 작성해 epoch 값을 float으로 왕복할 때의 정밀도 손실을 피한다. CamVid처럼 시간 정보가 없는 독립 이미지의 인덱스는 센서 시각이나 시간 궤적으로 취급하지 않는다.

EuRoC의 IMU·원본 GT와 TUM의 depth·원본 GT는 존재하는 레코드만 `streams`에 표시한다. TUM depth는 raw RGB 기준 등록된 uint16·5000단위/m·0 무효값이며 최대 20ms로 RGB와 시간 대응한다. RGB에 왜곡 보정을 적용했다면 depth가 그 보정 영상에도 정합한다고 표시하지 않는다. GT의 원본 좌표계·quaternion 순서를 보존하며 정답을 자동으로 자차 좌표나 알고리즘의 결과로 바꾸지 않는다.

## 3D 박스

박스는 중심, 크기, yaw, 클래스, track ID, 좌표계와 출처를 포함한다. 프레임의 시간 정보가 박스에도 적용된다.

KITTI의 위치는 카메라 optical 좌표의 바닥 중심이므로, 높이 h를 적용한 FLU 중심은 (z, -x, -y + h/2)다. 클래스와 출처를 보존하고, DontCare 등 유효한 객체 크기가 없는 행은 그리기 대상에서 제외한다.

ground_truth는 사람이 제공하거나 합성 장면 생성기가 알고 있는 정답이고, prediction은 실행한 모델의 예측이다. 정답 박스 표시 기능만으로 학습 기반 검출이 구현되었다고 표시하지 않는다.

## 궤적과 거리 스케일

TUM 파일은 다음 여덟 열을 사용한다.

~~~text
timestamp_seconds tx ty tz qx qy qz qw
~~~

TUM 파일 자체에는 좌표계와 거리 단위가 완전히 명시되지 않는다. 가져오기 설정이나 함께 저장된 manifest에서 단위와 좌표계를 제공해야 한다.

단안 ORB/KLT VO의 native 결과는 arbitrary 단위다. 실제 크기의 3D 박스, 미터 단위 바퀴 오돔, metric SLAM 결과와 자동으로 겹치지 않는다. 정답 궤적을 이용한 Sim(3) 정렬은 오프라인 비교이며 native 결과를 실제 측정된 미터 단위 결과로 바꾸지 않는다.

SE(3) 비교는 회전·이동을, Sim(3) 비교는 회전·이동·스케일을 정렬한다. 비교 보고서는 선택한 정렬 방식과 시간 대응 규칙을 함께 기록해야 한다.

## 실행 기록

VO 실행은 trajectory.tum과 run.json을 저장한다. manifest에는 알고리즘 이름, 입력 출처, 보정값, 시간 출처, 좌표계, quaternion 순서, 단위, 프레임별 상태와 처리 시간이 포함된다.

추적 실패 때 유지된 pose와 새 관측으로 추정된 pose는 상태를 통해 구분한다. 평가에서는 실패 프레임과 누락 프레임을 보고하고, 성공한 pose만 있는 것처럼 숨기지 않는다.

## 미리보기와 처리 시간

worker의 `frame`·`vo_step` 요청은 `preview_width`(320–1920, 기본960)를 선택할 수 있다. 미리보기는 원본보다 확대하지 않는다. 이 값은 RGBA 전송 크기만 바꾸며 알고리즘 입력 해상도를 낮추지 않는다. `image:false`에서는 decode·VO(요청 시)·GT3D 추적/이벤트를 수행하고 픽셀 전송을 생략한다. 2D tracking을 선택한 detection 요청은 미리보기 전송이 없는 프레임에서도 detection/연관을 계산한다. 그 밖의 분할·광류·품질·스테레오 미리보기는 image:false에서 계산하지 않는다.

응답의 `performance.stages_ms`는 decode, vo, tracking_adas, segmentation, overlay_resize, rgba_pack을 따로 기록한다. `worker_total_ms`에는 worker의 프레임 처리와 RGBA 바이트 생성이 포함되며 JSON 직렬화·IPC·렌더링은 포함되지 않는다. C++가 추가하는 `rpc_total_ms`는 요청 전송부터 응답 픽셀 수신까지의 시간으로 worker 처리와 IPC를 함께 포함한다. 두 값을 합산하지 않는다.

`decode`는 소스에서 한 프레임을 준비하는 구간으로, 이미지 디코딩 외에 해당 어댑터의 왜곡 보정·라벨 읽기 또는 합성 프레임 생성도 포함한다.

같은 프레임의 보기 옵션을 바꿀 때 원본과 최대 두 개의 분할 마스크를 재사용한다. 현재/직전 raw frame, 단일 도구 결과, 현재 detection/temporal 결과를 제한해 보관하며 녹화 길이에 따라 늘리지 않는다. 직전 raw 재사용은 연속 동영상의 불필요한 뒤로 seek를 줄인다. `frame_cache_hit`, `segmentation_cache_hit`, `temporal_cache_hit`와 `cache_bytes`로 재사용을 확인한다. 같은 프레임 재표시는 추적 hits·age나 이벤트 지속 시간을 진행시키지 않는다. 새 프레임·입력·보정·가중치는 해당 캐시를 무효화한다.

분할 마스크를 재사용한 응답은 `segmentation.cache_hit:true`, `processing_ms:0`을 기록하고, 마스크를 처음 계산한 시간은 `original_processing_ms`에 보존한다. 화면 재검토 속도와 새 프레임의 모델 추론 속도를 구분한다.

## 2D 딥러닝 예측

worker의 `model_catalog`는 실행 어댑터가 있는 모델의 task·class scope·가중치 검증 상태·선택 의존성·원본 조건을 반환한다. `install_model`은 지정한 모델의 고정 artifact만 설치한다. `frame`과 `vo_step`의 `view`는 rgb, segmentation, detection, motion, quality, stereo이며 AVM 입력은 별도 surround를 사용한다. `model`로 실행 모델/도구를 지정하며 기존 `segmentation_model`도 호환한다.

검출 결과 `detections_2d`는 `bbox_xyxy` 원본 픽셀, `image_size:[width,height]`, class ID·이름, confidence, `source:prediction`을 보존한다. 이 결과는 3D 박스나 metric 거리로 변환하지 않는다. `detection` metadata의 실제 available/cache_hit 상태와 `frame.view`를 함께 확인한다. 설치·실행 실패 때는 RGB fallback으로 표시한다. 새로운 프레임에서만 재추론하고 동일 프레임의 보기 변경은 detector cache를 재사용한다.

Cityscapes trainId, CamVid ID, VOC21, TwinLiteNet의 두 binary head는 서로 다른 label 공간이다. 원본 이름·팔레트·class scope를 보존하며, 비교 평가는 명시적 class mapping을 먼저 요구한다. 모델별 입력과 원본 조건은 [모델 문서](models.md)에 기록한다.

## 서라운드뷰 / AVM 그룹

`surround.json`의 네 카메라·원본 보정·명시적 이미지 묶음은 [AVM 입력 계약](surround-view.md)을 따른다. 시각 있는 그룹은 카메라별 int64 ns와 선언한 공유 시계·최대 skew를 검사한다. 시각 없는 실제 예제는 한 묶음이며 원본 `timestamps_ns`와 `skew_ns`는 null, `synchronization_verified`는 false다. 프레임의 호환용 `timestamp_ns:0`은 이 예제의 촬영 시각을 뜻하지 않는다.

`frame` 요청의 `view:"surround"`와 `model:"avm_feather"` 등은 딥러닝 모델 선택과 분리된 AVM 처리 모드다. 응답의 `surround`에는 알고리즘, 카메라별 원본 시각·skew, gain, coverage 픽셀 수, map/frame/render cache 상태가 있다. source의 `units`는 pixels, `camera_frame`은 avm_canvas, `box_units`와 K는 null이다. 개별 카메라의 K·D·보정 K·homography·ROI는 `camera_calibration.cameras`에 보존한다. 합성 화면의 픽셀을 metric 3D 상태로 전달하지 않는다. AVM에는 현재 VO·2D 인식·3D 객체/ADAS 경로를 적용하지 않는다.

## 스테레오·RGB-D·SceneSnapshot

`stereo.json`은 개별 K/D/P·공유 시계·좌우 exact ns·최대 skew와 원본 relative R/T를 요구한다. 추가 stereoRectify 후 shared K·Q·metric baseline을 전달하며 단순 개별 undistortion을 수평 정합으로 간주하지 않는다. SGBM 출력은 왼쪽 rectified camera optical-Z meter이고 원본2D 픽셀 좌표계와 보정된 픽셀 좌표계를 구분한다.

`rgbd.json`은 보정된 pinhole K, RGB에 등록된 optical-Z depth, units/m·invalid 값, RGB/depth exact ns·시계·허용 skew를 요구한다. 원본 clock이 없으면 synthetic ordering을 명시한다. RGB-D mapping의 pose/cloud는 metric named frame이며 gravity·floor는 별도로 선언한다. [전체 mapping·grid·landmark·Nav2 규약](visual-navigation.md)을 참고한다.

[SceneSnapshot v1](technology.md#scenesnapshot-v1)은 meter·FLU·full xyzw quaternion·timestamp domain·provenance를 검사한다. prediction/GT/pseudo-label은 같은 출처로 재명명하지 않는다. `workbench` 요청은 카메라 source와 별도로 validated scene·bounded mapping session·grid를 보유하고 `workspace` JSON과 선택 RGBA를 반환한다. 네이티브 화면은 camera/map에 독립 texture slot을 사용한다.
