# 서라운드뷰 / AVM

**현재 실행 가능:** 앞·뒤·좌·우 네 카메라의 보정값과 바닥 투영 행렬로 조감 영상을 합성한다. **Surround view** 탭에서 네 입력과 결과를 함께 보고 알고리즘을 전환한다. 공개된 실제 어안 이미지 네 장과 원본 보정값을 약 5.46MB의 다운로드로 준비할 수 있다.

이 기능은 평면 바닥을 가정한 영상 합성이다. 객체·지도·점유 공간의 3D 추정, 입체 표면 복원, 실시간 네 카메라 캡처, 자동 내·외부 보정은 아직 구현하지 않았다. 실제 예제는 촬영 시각이 없는 한 묶음이며 동기화된 주행 영상으로 표시하지 않는다.

## 앱에서 실행

1. **Camera Viewer → Surround View**에서 **Try surround example**을 누릅니다. 처음 받는 예제는 다운로드가 끝나면 열어 자동으로 합성합니다.
2. 다른 입력은 하단 **Dataset**에서 선택합니다. 호환되는 입력이 열리면 카메라 수와 그룹 수가 표시됩니다.
3. 합성 방식을 바꾸거나 **Rebuild surround view**를 눌러 같은 화면에서 현재 그룹의 조감 영상을 확인합니다. 그룹이 여럿이면 하단 탐색 막대로 이동합니다.
4. **Calibration**을 열어 카메라별 투영 영역, 내부 파라미터, 왜곡과 바닥 투영 행렬을 확인합니다. **Details**에서는 처리 정보와 영상 크기를 확인하거나 데이터셋을 다시 읽을 수 있습니다.

보정된 외부 녹화는 데이터셋 창의 **Import → Open file**에서 `surround.json`을 선택하거나 **Import → Open folder**에서 파일이 든 폴더를 엽니다.

```sh
# 앱의 다운로드·검증·자동 열기
./build/vision_studio --download-dataset surround_avm_example \
  --download-max-mb 10 --view surround --model avm_feather_gain

# 명령줄로 받은 뒤 로컬 샘플 열기
python3 python/fetch_examples.py --dataset surround_avm_example --max-bytes 10000000
./build/vision_studio --input .cache/examples/surround_avm_example \
  --view surround --model avm_feather_gain --preview-width 1920
```

Python·실행 파일은 [빌드 환경](building.md)에 맞춘다. 앱에서 사용자 저장 위치를 지정했다면 실제 샘플 폴더를 `--input`에 사용한다. 새로 복제한 저장소에는 원본 이미지가 들어 있지 않다.

## 실제 예제와 출처

원본은 [Zhao Liang의 surround-view-system-introduction](https://github.com/neozhaoliang/surround-view-system-introduction/tree/d7abb757203f608901b461eda4c6a5364e71d0d1)이다. revision·크기·SHA256을 [카탈로그](../config/datasets.json)에 고정했다.

| 내용 | 경로·의미 |
| --- | --- |
| 실제 카메라 이미지 | `images/front.png`, `back.png`, `left.png`, `right.png`. 각각 960×640 |
| 원본 보정 | `yaml/<camera>.yaml`: K, 어안 D, 해상도, 보정 영상의 scale/shift, 바닥 homography |
| 원본 notice | `LICENSE`, MIT / copyright 2020 Zhao Liang |
| 앱용 입력 | `surround.json`: 보정 경로, 투영 영역·회전, 네 이미지의 명시적 묶음 |
| 검증 기록 | `SOURCE.json`: 완료 여부, revision, 파일별 hash·크기·원본 URL, 없는 시각·센서 정보 |

원본 9개 파일은 5,462,668바이트다. 실제 최초 작업에서는 파일별 1바이트 Range 확인 요청을 포함해 **5,462,677바이트**를 수신했다. 완료 캐시를 재검사한 작업은 0바이트였다. 기존 작업 예산·취소·완료 파일 재사용 경로를 사용한다.

원본에는 capture timestamp, metric ego pose, 객체 3D 정답이나 depth가 없다. 1200×1600 합성 canvas와 차량 영역 `[500,550,700,1050]`은 원본 배치를 따른 **픽셀 좌표**다. 차량 길이나 거리로 환산하지 않는다. EGO 사각형은 관측하지 못한 차량 영역을 표시하는 도형이다.

실제 앱 캡처는 로컬 `.cache/surround-native.png`에 있다. 네 입력과 오른쪽 조감 영상은 위 원본의 실제 처리 결과다. 사진 설명·보관 위치는 [화면 가이드](screenshots.md#surround)에 연결했다.

## 처리 알고리즘

```mermaid
flowchart LR
    A[네 카메라 묶음] --> B[보정 / 해상도 / 시각 검사]
    B --> C[역 homography와 왜곡을 합성한 remap]
    C --> D[카메라 방향 회전 / canvas 배치]
    D --> E[기하 유효 마스크 / 겹침 영역]
    E --> F[Hard seams 또는 feather blend]
    F --> G[OpenGL 앱에 입력 4개와 AVM 표시]
```

원본 K·D, scale·shift를 적용한 보정 K, homography·회전으로 출력 픽셀이 참조할 원본 좌표를 미리 계산한다. 그룹마다 카메라별 **한 번의 `cv2.remap`**으로 왜곡 보정과 투영을 함께 처리한다. 보정 해상도가 다르면 조용히 resize하지 않고 거부한다. OpenCV 어안 모델과 radtan pinhole 모델을 지원한다. WoodScape의 polynomial 모델을 같은 모델로 자동 취급하지 않는다.

| 선택 항목 / CLI ID | 실제 동작 |
| --- | --- |
| Hard seams / `avm_hard` | 유효 영역 경계에서 가장 먼 카메라 하나를 선택하는 기준선 |
| Feather / `avm_feather` | 마스크 경계까지 거리로 가중치를 만들고 겹친 영역에서 정규화해 합성 |
| Feather + exposure / `avm_feather_gain` | 유효한 겹침 픽셀의 log-luminance 비율로 scalar gain을 추정하고 feather 합성. front를 기준으로 0.7–1.4에 제한 |
| Coverage / `avm_coverage` | 어두운 영역은 관측 없음, 녹색은 한 카메라, 파란색은 두 카메라. 깊이·주행 가능 영역 예측이 아님 |
| Rectified inputs / `avm_undistorted` | 네 입력의 왜곡 제거 결과와 feather AVM을 보여 주는 진단 보기 |

유효 마스크는 기하에서 만든다. 검은 픽셀을 결측으로 제거하지 않으며 영상 범위 밖·차량 영역은 합성에서 제외한다. remap·정규화 가중치·hard-seam 마스크를 보정마다 준비하고, 이미지·warp·화면 캐시는 현재 그룹과 보기 한 개로 제한한다. `Reload images / calibration`은 보정과 캐시를 새로 준비한다.

밝기 보정은 scalar gain이며 완전한 색 보정이나 temporal exposure가 아니다. 바닥에서 솟거나 움직이는 물체는 늘어나거나 이중으로 보일 수 있고, 예제 보정의 오차와 경계도 남는다.

## 내 데이터와 시각이 있는 시퀀스

폴더의 `surround.json`으로 그룹을 명시한다. 파일명 정렬로 네 카메라 동기화를 추정하지 않는다. 다운로드한 예제 manifest와 [합성 fixture 생성기](../tests/surround_fixture.py)를 형식 예제로 참고한다.

| 필드 | 계약 |
| --- | --- |
| `schema_version`, `kind` | `1`, `surround_avm` |
| `canvas` | `width`, `height`, `units:"pixels"`, `vehicle_rect:[x0,y0,x1,y1]`. 최대 2,500,000픽셀 |
| `cameras` | 정확히 `front/back/left/right`. 각각 `model`, `calibration`, `roi:[x,y,w,h]`, `rotation_deg` |
| `calibration` | OpenCV YAML·JSON 경로 또는 JSON 객체. `camera_matrix`, `dist_coeffs`, `resolution`, `project_matrix`; 선택 `scale_xy`, `shift_xy` |
| `frames` | 그룹마다 `images:{front,back,left,right}` 상대 파일 경로 네 개 |
| `frames[].timestamps_ns` | 기록 시각이 있으면 원본 int64 ns 네 개 모두 보존. float·부분 누락·시간 역행을 거부 |
| `clock_domain` | 기록 입력이 공유한다고 선언한 시계의 이름. 다른 시계를 자동 변환하지 않음 |
| `max_skew_ns` | 그룹 내 최대·최소 시각 차이 허용치. 기본 5,000,000ns. 초과 그룹은 거부 |

시각 없는 입력은 예제 그룹 하나만 허용한다. 시퀀스는 모든 카메라의 시각·공유 시계·skew 조건을 요구하고 timeline으로 재생한다. 이는 **제공된 timestamp의 그룹 조건 검사**이며 하드웨어 동기화나 실제 촬영 시각의 정확성을 증명한 것은 아니다. `synchronization_verified:true`는 이 조건 충족을 뜻한다. 실제 예제는 false와 null 원본 시각을 유지한다.

AVM canvas는 단일 pinhole 카메라 영상이 아니다. AVM 출력에는 현재 단안 VO·2D 검출·분할 보기를 적용하지 않고, 3D 객체·ADAS 규칙에도 자동 연결하지 않는다. 각 카메라 인식을 통합하려면 [좌표·시간 계약](data-contract.md)과 [3D 연구 경로](scene-reconstruction.md)를 확장해야 한다.

## 캡처·검증

```sh
./build/vision_studio --input .cache/examples/surround_avm_example \
  --view surround --model avm_feather_gain --preview-width 1920 \
  --screenshot .cache/surround-native.ppm --quit-after 16

python3 python/studio_surround.py --input .cache/examples/surround_avm_example \
  --mode avm_feather --output .cache/surround-result.png

ctest --test-dir build --output-on-failure
```

GUI 없는 명령도 네 입력과 AVM을 배치한 진단 PNG와 같은 이름의 JSON을 저장한다. 최초 맵 준비, decode/remap, blend/layout, 전송·그리기 시간을 구분한다. 같은 정지 화면의 cache hit 시간을 새 그룹 처리율이나 실시간 네 카메라 FPS로 표시하지 않는다.

테스트는 어안 재투영, 회전, 검은 유효 픽셀, 정규화·노출 보정, ns·skew, 잘못된 보정/해상도/경로 거부, seek·캐시·VO 경계를 검사한다. Linux CI는 생성한 작은 입력으로 앱 AVM 탭과 framebuffer도 확인한다. 실제 샘플의 macOS 검증과 CI의 합성 입력 검증은 별개다.

## 보정 연구와 후속 범위

[카탈로그](../config/research_surround.json)는 실행 가능한 세 합성 방식과 [Click-Calib 논문](https://arxiv.org/abs/2501.01557)·[공식 코드](https://github.com/LihaoWang1991/click_calib)를 구분한다. Click-Calib는 초기 외부 보정과 겹침 대응점을 이용하는 2025 연구 참고이며 설치·실행하지 않았다. 코드 Apache-2.0과 예제 WoodScape 데이터의 조건은 별개다.

후속 범위는 실제 동기화 주행 데이터, 네 카메라 캡처·시계 정렬, 내·외부 보정 도구, 움직임·높이를 고려한 seam, temporal exposure, 입체 bowl 표현이다. nuScenes·WoodScape·Argoverse 2는 여전히 참조 상태이며 이번 예제로 다운로드된 것으로 바꾸지 않는다.
