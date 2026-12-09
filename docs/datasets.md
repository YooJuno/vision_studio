# 기능별 데이터셋 호환성

화면 하단 **What can I run?**을 열면 현재 녹화에서 가능한 기능, 추가 준비, 필요한 입력을 볼 수 있습니다. 기능부터 고르려면 **Dataset → Find datasets for**에서 선택합니다. **Examples**에서 호환 예제를 열면 선택한 도구로 이동합니다. **Tools and requirements**는 예제를 다운로드하기 전에 확인할 수 있습니다. 직접 가져온 녹화는 실제 파일과 보정값을 읽은 뒤 판정합니다.

- **Ready**는 도구를 실행할 입력과 준비가 갖춰진 상태입니다. 라벨이 없는 프레임이나 매칭이 실패한 프레임에서는 결과가 비어 있을 수 있습니다.
- **Setup needed**는 가중치 설치, 지도 생성, 격자 지도 가져오기처럼 다음 단계가 필요한 상태입니다.
- **Unavailable**은 입력에 필요한 영상·연속성·보정·라벨이 빠진 상태입니다. **Check on open**은 아직 확인하지 않은 녹화, **On disk**는 파일이 준비된 예제에 표시합니다.

![합성 주행 예제를 연 상태에서 도구별 입력과 준비 상태를 보여 주는 Vision Studio 실행 화면](images/dataset-compatibility.png)

## 어떤 예제를 열면 되는지

| 확인할 기능 | 먼저 열 예제 | 필요한 입력과 출력 |
|---|---|---|
| 2D 검출·모델 분할·영상 품질 | CamVid 또는 KITTI Raw 120 | RGB 한 장으로 가능. 검출·분할은 모델별 가중치가 필요 |
| 2D 추적 | KITTI Raw 120 | 연속 RGB와 2D 검출 모델. 프레임을 순서대로 재생해 객체 ID 확인 |
| 광류 | KITTI Raw 120 | 같은 카메라의 순서가 있는 두 프레임. 떨어져 촬영된 샘플에서는 결과가 불안정할 수 있음 |
| 정답 분할 마스크 | CamVid | 제공된 픽셀 라벨 표시. 모델 분할은 별도로 선택 |
| 정답 3D 박스 | KITTI Object 또는 **Try synthetic 3D boxes** | 이미지에 대응하는 3D 라벨과 보정으로 영상 투영·3D 표시. KITTI Object는 공식 데이터를 직접 가져올 수 있음 |
| 스테레오 깊이 | KITTI 스테레오 16쌍 | 동기화된 좌우 영상과 `stereo.json`. 왼쪽 카메라 기준 미터 단위 깊이 |
| 단안 카메라 궤적 | KITTI Raw 120 | 연속 RGB와 카메라 내부 파라미터. ORB·KLT 거리 단위는 임의 스케일 |
| 미터 단위 점군과 궤적 | 실내 Redwood RGB-D 또는 주행 KITTI 스테레오 16쌍 | 순서가 있는 정합 RGB-D 또는 보정 스테레오. 더 긴 실내 예제는 TUM Freiburg 3 Long Office |
| 재위치추정 | Redwood RGB-D | 먼저 3D 지도를 만들고 지도 랜드마크에 질의 프레임을 매칭 |
| 2D 점유격자와 A* | **Generated grid example** | 중력 정렬과 바닥 높이가 있는 미터 단위 지도 또는 ROS 맵 YAML. Redwood와 제공된 KITTI 스테레오 예제에서는 자동 2D 격자를 만들 수 없음 |
| 서라운드뷰 | 4카메라 AVM | 앞·뒤·좌·우 보정 영상과 `surround.json`. 바닥 평면에 합성한 영상 |
| 앞차 출발·뒤차 접근 ADAS 규칙 | **What can I run? → ADAS events → Open ADAS demo** | 합성 3D 박스와 자차 상태를 사용한 재생 실험 |
| 외부 3D 박스·벡터 지도·3D 점유 결과 | **Generated scene example** | SceneSnapshot JSON 가져오기와 3D 검토. 외부 모델의 출력은 SceneSnapshot으로 변환해 사용 |
| LiDAR 교사 박스 투영 | 외부 LiDAR 검출 결과 | 교사 예측 SceneSnapshot과 시각이 맞는 카메라 보정 JSON. 검토용 2D 후보를 내보냄 |

**TUM Freiburg 1 XYZ** 예제는 보정과 촬영 시각이 있는 드문드문한 RGB 샘플입니다. RGB 미리보기·검출·영상 품질·샘플 간 광류를 확인할 수 있습니다. **TUM Freiburg 3 Long Office**는 깊이 영상이 포함돼 미터 단위 지도를 만들 수 있습니다. **CamVid**의 세 이미지는 서로 독립적이라 2D 추적과 단안 궤적에서 제외합니다.

## 실제 샘플과 데이터셋 카탈로그

기본 주행 샘플은 **KITTI Raw camera02 연속 120프레임**입니다. 약12.292초의 실제 도로 영상으로 VO 실험을 실행할 수 있습니다. CamVid, TUM RGB, 4카메라 AVM과 매핑용 스테레오·RGB-D 예제를 앱에서 받을 수 있습니다. 원본 이미지·정답·다운로드 조각은 기본 `.cache/examples/` 또는 선택한 저장 폴더에 둡니다. 저장소에는 재현 도구·출처 및 [별도 조건을 명시한 선별 GIF](demos/README.md)를 포함합니다. 새 복제의 원본 데이터 캐시는 비어 있습니다.

| 데이터 | 로컬 샘플 경로 | 실제 포함 내용 | 사용할 때의 조건 |
|---|---|---|---|
| KITTI stereo16쌍 | `.cache/examples/kitti_stereo_0005_16` | 1242×375 camera02/03 각16장, 양쪽 원본 시각, 원본 보정과 full relative translation | 추가 stereo rectification 후 optical-Z metric depth. 최대 관측 skew0.643ms, 허용5ms. pose/GT·LiDAR·IMU 없음 |
| KITTI 0005 / 스테레오 120쌍 | `.cache/examples/kitti_stereo_0005_120` | camera02/03 연속 120쌍, 약 12.29초, 양쪽 원본 시각 및 보정 | 첫 다운로드 약 210 MB. 기존 0005 왼쪽 이미지와 스테레오 파일은 원본 CRC를 확인해 재사용 |
| KITTI 0009 / 스테레오 80쌍 | `.cache/examples/kitti_stereo_0009_80` | 별도 주행의 camera02/03 연속 80쌍, 약 8.17초, 양쪽 원본 시각 및 보정 | 첫 다운로드 약 135 MB |
| KITTI Raw 2011-09-30 drive 0027 / 흑백 스테레오 620쌍 | `.cache/examples/kitti_stereo_0027_620` | camera00/01 연속 620쌍, 원본 프레임 0–619, 촬영 구간 64.3274초, 양쪽 원본 시각과 보정 | 첫 다운로드 예상량 약 327 MB, 이 다운로드의 앱 한도 340 MB |
| Redwood RGB-D5쌍 | `.cache/examples/redwood_rgbd` | 공식 Open3D 예제 RGB·registered uint16 depth, 원본 K,1000 units/m, 별도 reference logs | 촬영 clock·gravity 미확인. synthetic 순서 metadata, 속도 측정·자동 Nav2 grid 생성 제외. raw는 ignored cache |
| Open3D Fountain RGB-D 33쌍 | `.cache/examples/fountain_rgbd` | 분수 주변을 약 143.5초 동안 촬영한 VGA 색상·깊이 키프레임 33쌍 | 약 21 MB. 키프레임 간 간격이 일정하지 않으며 원본 참조 자세는 복원에 사용하지 않음 |
| TUM Freiburg 3 Long Office | `.cache/examples/tum_fr3_long_office` | 실내 RGB-D 원본, 640×480 컬러·정합 깊이 영상, 원본 촬영 시각으로 짝지은 2,488쌍, 87.14초 | 공식 TGZ 1,483,556,251바이트, 약 1.5 GB. 앱에서 일회 다운로드 한도 적용 가능 |
| 4카메라 AVM | `.cache/examples/surround_avm_example` | 실제 960×640 어안 이미지 4장, 원본 K·D·투영값, MIT notice | 약 5.46MB. 시각 없는 한 묶음, 바닥 평면 합성·픽셀 단위, metric 3D·실시간 주행 검증 제외 |
| KITTI Raw 0005 / 연속 120 | `.cache/examples/kitti_raw_0005_120` | 1242×375 원본 camera02 PNG 120장, 원본 전체 시각, 정수 ns sidecar, 일별 보정값 | 약 12.291919872초, 연속 프레임. 단안 VO는 arbitrary scale이며 이 부분집합에 정답 궤적은 없음 |
| CamVid | `.cache/examples/camvid_samples` | 960×720 도로 이미지 3장, 원본 색상 GT, 32개 클래스 ID 마스크·색상표 | 서로 다른 시퀀스의 독립 스틸. 시간·카메라 보정값 없음, VO 비활성화 |
| TUM Freiburg1 xyz | `.cache/examples/tum_fr1_xyz` | 640×480 RGB 12장, 원본 시각, 별도 공식 궤적, FR1 RGB K·왜곡계수 | RGB만 확보. 파일 사이 촬영 간격이 크고 일정하지 않으며 연속 프레임 샘플이 아님 |
| KITTI Object | `.cache/examples/kitti_object_single` | 기존 `000013` 영상, 차량 3D GT, 이미지별 원본 P2 등 | 독립 Object 샘플, VO·시간 기반 추적 제외 |
| KITTI Raw 0005 | `.cache/examples/kitti_raw_0005` | 기존 연속 camera02 8프레임, 원본 일별 보정값·시각 | 약 0.723초의 짧은 디버깅 구간. 이 부분집합에는 LiDAR·IMU·객체 GT 없음 |

각 폴더의 `SOURCE.json`에는 정확한 공식 URL, 이미지 크기, 원본 파일 SHA256, 변환 방식, 누락된 센서와 시간 의미를 기록합니다. 앱은 완료된 manifest와 그 목록의 파일이 있을 때 예제를 열 수 있다고 표시합니다. 외부에서 받은 샘플은 데이터셋 창의 **Import**로 가져옵니다. [기본 카탈로그](../config/datasets.json), [추가 카탈로그](../config/additional_datasets.json)

![실제 네이티브 앱의 데이터셋 선택 화면](images/dataset-library.png)

[화면 가이드](screenshots.md)에는 KITTI 정답 3D 박스와 실제 120프레임 VO 궤적, CamVid 모델 비교의 설명·캡처 위치·재현 명령이 있다. 정답 라벨과 모델 예측, 단안 궤적의 단위를 사진별로 구분한다.

## 앱에서 받기와 재현

화면 하단 **Dataset**을 누릅니다. 열린 녹화가 없으면 **Open dataset**으로 표시됩니다. **My recordings**에서 최근에 열었던 녹화를 검색해 다시 열거나 **Examples**에서 KITTI, CamVid, TUM, 4카메라 AVM 등을 찾아 **Open example** 또는 **Download and open**을 누릅니다. 외부 참조 항목의 공식 출처는 **Reference datasets**를 켜서 확인할 수 있습니다.

작업별 다운로드 한도와 진행 중인 수신량·완료 파일 수를 확인할 수 있습니다. 취소하면 완료된 원본 파일을 보존하며 다음 다운로드에서 CRC 또는 고정 SHA256을 확인해 재사용합니다. 저장 위치·전송 한도·완료 후 자동 열기와 최근 로컬 데이터셋은 `.cache/settings.json`에 저장합니다.

외부 데이터는 **Import → Open file**, **Import → Open folder**, 또는 영상 드래그 앤 드롭으로 엽니다. 마지막에 연 실제 녹화가 디스크에 남아 있으면 다음 앱 실행에서 다시 엽니다. `--demo`로 합성 장면을 열 수 있습니다.

앱 자체의 다운로드·검증·열기를 같은 경로로 재현하려면 다음 명령을 사용합니다.

```sh
./build/vision_studio --download-dataset kitti_raw_0005_120 \
  --dataset-cache /absolute/path/to/datasets --download-max-mb 160
```

프로젝트 루트에서 기본 Python 의존성을 설치한 뒤 실행합니다. Windows에서는 설치 환경에 따라 `python3` 대신 `python`을 사용합니다.

```sh
python3 -m pip install -r requirements.txt
python3 python/fetch_examples.py --list
python3 python/fetch_examples.py --dataset surround_avm_example --max-bytes 10000000
python3 python/fetch_examples.py --dataset kitti_raw_0005_120 --max-bytes 160000000
python3 python/fetch_examples.py --dataset camvid_samples
python3 python/fetch_examples.py --dataset tum_fr1_xyz
python3 python/fetch_examples.py --dataset kitti_stereo_0005_16 --max-bytes 60000000
python3 python/fetch_examples.py --dataset kitti_stereo_0005_120 --max-bytes 220000000
python3 python/fetch_examples.py --dataset kitti_stereo_0009_80 --max-bytes 160000000
python3 python/fetch_examples.py --dataset kitti_stereo_0027_620 --max-bytes 340000000
python3 python/fetch_examples.py --dataset redwood_rgbd --max-bytes 5000000
python3 python/fetch_examples.py --dataset fountain_rgbd --max-bytes 22000000
python3 python/fetch_examples.py --dataset tum_fr3_long_office --max-bytes 1500000000
```

다운로드할 수 있는 예제의 전체 목록은 `--list`에서 확인합니다. KITTI Object1장·Raw8프레임은 별도 기존 캐시이며, EuRoC 및 다른 후보는 참조 항목입니다. 공식 공개 HTTPS 주소에서 선택한 파일만 받으며 개인정보나 토큰을 사용하지 않습니다.

## 스테레오·RGB-D 입력

KITTI 0005·0009 컬러 스테레오 예제는 양쪽 원본 시각과 보정을 사용합니다. 0005는 기존 camera02 파일을 검증해 재사용할 수 있습니다. 원본 P2/P3에서 작은 y/z 성분도 포함한 상대 translation을 계산한 뒤 `cv2.stereoRectify`로 수평 정합합니다. 16쌍 예제의 실제 확보 작업은 기존 파일 18개를 재사용해 14,087,093바이트를 받았습니다. metric baseline은 약 0.532719 m이며 16쌍 모두 SGBM을 실행했습니다. 검출·depth GT 정확도 평가는 수행하지 않았습니다.

매핑용 KITTI 0027 예제는 2011-09-30 drive 0027의 동기화된 흑백 camera00/01의 원본 프레임 0–619를 씁니다. 원본 촬영 시각 기준으로 64.3274초이며 원본 보정값으로 미터 단위 스테레오 깊이를 계산합니다. **Dataset → Find datasets for → Metric 3D map**에서 **Examples**로 전환한 뒤 KITTI 0027을 검색합니다. **Open example** 또는 **Download and open**으로 연 뒤 **Build 3D map**을 누릅니다.

Redwood는 [공식 Open3D release archive](https://github.com/isl-org/open3d_downloads/releases/download/20220301-data/SampleRedwoodRGBDImages.zip)의3,772,513바이트를 SHA256 `4f161ba04d81cbe628fc69dac20552749f1b255b0090fe51c766e5d02355937b` 및 ZIP CRC로 검사합니다. 제공된 camera JSON의 column-major intrinsic을 변환하고 등록된 optical-Z depth1000 units/m를 사용합니다. 파일명 순서 외의 capture clock이 없어100ms 간격은 명시적 synthetic ordering입니다. `odometry.log`·`trajectory.log`는 reference로만 보존하고 PLY 예제를 Studio의 복원 결과로 사용하지 않습니다. 원본 데이터 재배포 조건은 확인되지 않아 로컬 캐시에 보관합니다.

Fountain은 [Open3D의 공식 키프레임 예제](https://www.open3d.org/docs/latest/python_api/open3d.data.SampleFountainRGBDImages.html)입니다. Open3D 예제와 같은 명목 PrimeSense 내부 파라미터와 원본의 근사 RGB·깊이 정합을 사용합니다. 파일명에서 읽은 원본 시각의 최대 RGB·깊이 차이는 16.340 ms입니다. 키프레임 사이 이동이 큰 구간에서는 ORB 특징점을 더 많이 추출하고 기존 추정 검증 기준을 적용합니다.

**TUM Freiburg 3 Long Office**는 사무실 환경을 촬영한 실내 RGB-D 녹화입니다. 앱에서 짝지은 2,488쌍은 원본 시각 기준 87.14초를 덮습니다. 공식 TGZ의 원본 촬영 시각으로 컬러·깊이를 시간 차이 최대 20 ms인 쌍으로 묶습니다. 원본 영상은 컬러와 깊이의 정합 및 왜곡 보정이 적용된 상태입니다. 공개된 Freiburg 3 RGB 내부 파라미터와 미터당 5,000 깊이 단위를 사용합니다. [TUM RGB-D 공식 데이터셋](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/), [TUM 파일 형식과 카메라 보정](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)

**Dataset → Find datasets for → Metric 3D map**의 **Examples**에서 이 예제를 검색합니다. **Open example** 또는 **Download and open**으로 열고 **Build 3D map**을 실행하면 기본으로 전체 녹화를 사용합니다. 지도 복원에는 RGB-D를 사용하고 IMU 데이터는 융합하지 않습니다.

폴더의 `stereo.json` 또는 `rgbd.json`을 자동 인식합니다. 기존 TUM RGB-only 부분집합에 depth가 생겼다고 표시하지 않습니다. [앱 실행과 결과 저장](workbench.md), [RGB-D 좌표·시각·floor 조건](visual-navigation.md), [stereo 어댑터](../python/studio_extra_sources.py) 및 [RGB-D 어댑터](../python/studio_rgbd.py)를 참고합니다.

앱의 다운로드 한도는 **작업당 기본 160 MB, 최대 2,000 MB**입니다. 예제에 더 큰 한도가 필요하면 앱에서 그 다운로드에 한해 적용할 수 있습니다. KITTI 120쌍 예제의 일회 한도는 220 MB, 620쌍 예제는 340 MB입니다. `all`은 선택한 샘플들이 한 작업 예산을 공유합니다. 이전 작업의 수신량은 새 작업 예산을 소비하지 않습니다. `.cache/examples/extended-download-ledger.json`은 별도로 전체 수신 이력을 보존합니다. 실제 수신량과 남은 예산은 해당 작업 기준입니다.

같은 캐시의 동시 다운로드는 PID 잠금으로 막습니다. 완료된 샘플은 SHA256을 확인하고 네트워크 없이 재사용합니다. 모든 원본 파일과 `SOURCE.json`은 같은 디렉터리의 `.part`에 쓴 뒤 원자적으로 교체합니다. 완료 여부는 모든 검증을 마친 뒤에만 true가 됩니다. 취소는 HTTP 요청 전·256KiB 수신 단위·파일 처리 사이에 확인합니다. 네트워크 호출이 멈추면 앱 작업 프로세스가 종료될 수 있으며, 그 요청에서 아직 완성하지 못한 파일은 다음에 다시 받습니다.

모든 데이터 요청은 **HTTP 206과 요청에 일치하는 Content-Range를 본문을 읽기 전에 확인**합니다. Range를 무시한 응답은 읽지 않고 중단합니다. TLS 인증서를 검증하고, ZIP은 선택 멤버만 크기·CRC를 확인해 추출합니다. CamVid 원본 7개 파일과 TUM 압축 접두부·궤적은 실제 확인한 SHA256을 카탈로그에 고정했습니다. 이 값은 업스트림이 별도로 공표한 체크섬이라는 뜻은 아닙니다.

CamVid/TUM을 처음 추가한 작업은 서버 확인용 요청을 포함해 **11,299,160바이트**를 수신했습니다. 실제 TUM TGZ 전체는 448,204,271바이트이므로 8,388,608바이트 접두부에서 완전한 PNG만 선택했습니다. 압축 파일 끝의 CRC는 확보할 수 없으며, 원본 전체 다운로드로 표시하지 않습니다.

## KITTI 연속 주행과 정확한 시간

[KITTI 공식 Raw 안내](https://www.cvlibs.net/datasets/kitti/raw_data.php)의 synced+rectified camera02를 사용합니다. 전체 약 646MB ZIP을 받는 대신 중앙 디렉터리와 `0000000000.png`부터 `0000000119.png`까지 120개 멤버만 HTTP Range로 추출합니다. 각 파일은 원본 ZIP의 크기·CRC와 SHA256을 검증합니다. 기존 8프레임 캐시가 있으면 같은 원본 CRC를 확인해 복사하며, 중단한 120프레임 폴더에서도 검증된 파일을 재사용합니다.

이 환경의 실제 확보 작업은 기존 8프레임과 보정·시각 파일 12개를 재사용하여 **99,985,074바이트**를 수신했습니다. 완료 후 KITTI/CamVid/TUM 세 샘플을 모두 다시 확인했으며, 추가 수신량은 0바이트였습니다.

`source/image_02_timestamps.txt`는 원본 154행 전체를 보존합니다. `SOURCE.json`의 선택 index·원본 문자열·정수 ns·상대 ns 배열이 120개 영상과 1:1로 대응합니다. `timestamps_ns.txt`는 원본 날짜·시각을 정수 연산으로 변환한 Unix-origin ns이며, 타임존은 미지정입니다. UTC 시각으로 가정하지 않습니다. `times.txt`는 첫 프레임 기준의 정확한 상대초를 소수점 9자리로 기록합니다. 첫 시각은 `2011-09-26 13:04:32.345808896`, 마지막은 `2011-09-26 13:04:44.637728768`입니다.

`calibration.json`은 원본 `P_rect_02`의 K를 사용하고, 영상은 이미 rectified 상태이므로 D=0입니다. 원본 camera/Velodyne/IMU 보정 텍스트도 유지하지만, 이 부분집합에는 IMU·LiDAR·ego pose·객체/분할 정답이 없습니다. 이 데이터의 단안 VO 결과는 실제 알고리즘 출력이며 metric 궤적 정확도 평가와 구분합니다. 데이터 조건과 인용은 [KITTI 공식 저작권·인용 안내](https://www.cvlibs.net/datasets/kitti/index.php)를 따릅니다.

로컬 실행에서 ORB와 KLT가 각각 120/120프레임을 처리했습니다(초기화 1, tracked 119). 두 run의 원본 ns와 내보낸 TUM 파일의 소수 시각도 원본 120개 정수와 정확히 일치했습니다. 이는 입력·처리·시각 보존 검증이며, 임의 scale과 loop closure 부재는 그대로입니다.

개발용 호출 API는 다음과 같습니다. `progress`는 JSON으로 표현 가능한 dict를 받고, `cancel()`이 true면 `DownloadCancelled`를 발생시킵니다.

```python
from fetch_examples import fetch_dataset

result = fetch_dataset(
    "kitti_raw_0005_120",
    progress=lambda event: print(event),
    cancel=lambda: False,
    max_bytes=160_000_000,
)
```

진행 dict에는 `dataset_id`, `phase`, `message`, `bytes_done`, `max_bytes`, `bytes_remaining`, `files_done`, `files_total`, `current_file`이 포함됩니다. `max_bytes`는 작업 예산이므로 예상 전체 파일 크기와 다릅니다. 반환값의 `downloaded_bytes`는 이번 작업, `total_body_bytes`는 감사 이력의 누적 수신량입니다.

## CamVid: 픽셀 정답과 모델 예측 비교

원본은 [Cambridge 공식 CamVid 페이지](https://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/)의 세 샘플 프레임과 대응 GT입니다. 클래스는 [공식 RGB 색상표](https://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid/data/label_colors.txt)의 **원래 행 순서를 0부터 부여**했습니다. 원본 색상 라벨의 모든 픽셀이 표에 있는지 확인하며, 모르는 색은 오류로 처리합니다. 해상도 변경이나 보간은 하지 않습니다.

```text
camvid_samples/
  images/<stem>.png          # 공식 원본 도로 영상
  labels_color/<stem>.png    # 공식 원본 RGB 클래스 정답
  masks/<stem>.png           # 변환한 단일 채널 클래스 ID
  classes.json              # id, name, color_rgb
  source/label_colors.txt    # 원본 색상표
  SOURCE.json
```

대표 ID는 `Car=5`, `Pedestrian=16`, `Road=17`, `Sidewalk=19`, `Sky=21`, `Void=30`입니다. 전체 32개 클래스는 `classes.json`과 카탈로그의 `classes` 배열에 있습니다. 파일명 속 숫자를 촬영 시각으로 추정하지 않습니다. `SOURCE.json`의 `independent_samples:true`, `timestamps_available:false`가 시간 기반 알고리즘의 실행 조건을 결정합니다.

네이티브 앱에서 이 폴더를 열고 segmentation의 annotation 모드를 선택하면 **데이터셋 GT**를 확인할 수 있습니다. 선택형 DeepLab 모델은 VOC 21개 클래스이며 도로 클래스가 없습니다. CamVid GT와의 화면 비교는 가능하지만, mIoU 등을 계산하려면 서로 다른 분류 체계·Void 처리·평가 대상을 먼저 맞춰야 합니다. 이 샘플 로딩이 도로 분할 모델 학습이나 품질 평가를 수행했다는 뜻은 아닙니다.

CamVid 샘플 페이지에서는 명시적 데이터 라이선스를 확인하지 못했으므로 그대로 기록했습니다. 인용은 Brostow, Fauqueur, Cipolla의 *Semantic Object Classes in Video: A High-Definition Ground Truth Database* 및 원본 페이지의 ECCV 2008 논문을 따릅니다.

## TUM: 원본 시각·보정값을 가진 RGB 부분집합

[공식 다운로드 페이지](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)와 [공식 파일 형식 문서](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)를 기준으로 준비했습니다. 아카이브 앞부분의 RGB 멤버는 촬영 순서로 나열되어 있지 않습니다. 추출 후 원본 PNG 파일명의 십진 시각으로 정렬했으며, `rgb.txt`는 **추출한 부분집합의 파생 인덱스**입니다. 원본 전체 `rgb.txt`를 내려받았다고 표시하지 않습니다. 시각은 Unix epoch 초이며 `Decimal`로 나노초 정수로 변환합니다.

활성 `calibration.json`에는 공표된 FR1 RGB 값 `fx=517.3`, `fy=516.5`, `cx=318.6`, `cy=255.3`과 원본 왜곡계수를 보존합니다. RGB 입력은 명시적으로 왜곡을 보정한 뒤 pinhole VO에 사용합니다. 공식 문서가 정합된 depth용으로 권하는 nominal ROS K·D=0은 `source/ros_default_calibration.json`에 별도로 보관합니다.

별도 공식 `groundtruth.txt`는 `timestamp tx ty tz qx qy qz qw`를 그대로 보존합니다. 위치는 미터이고, 색상 카메라 광학 중심의 world 기준 pose입니다. 앱의 ego 좌표나 VO 결과와 자동으로 같다고 가정하지 않습니다.

이 샘플에는 깊이 영상이 없습니다. `SOURCE.json`에 `depth_reference_exists:true`, `depth_payload_available:false`를 기록하며, 없는 파일을 가리키는 `depth.txt`는 만들지 않습니다. 이 불규칙 RGB 샘플은 포맷·영상 확인용이며 VO·SLAM 정확도 자료로 사용하지 않습니다. 데이터 라이선스는 [공식 안내의 CC BY 4.0](https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license), 인용은 Sturm 외 IROS 2012입니다.

## 다음 데이터셋과 연결 조건

아래 항목은 다운로드·어댑터 실행·벤치마크를 완료한 상태가 아닙니다.

| 공식 데이터셋 | 연결해서 확인할 내용 | 원본 포맷·접근 조건 |
|---|---|---|
| [EuRoC MAV](https://projects.asl.ethz.ch/datasets/euroc-mav/) | 스테레오·IMU·visual-inertial 실험 | ASL `mav0/cam0,cam1,imu0` CSV·sensor.yaml, ns 시각·카메라–IMU 외부 파라미터 필요. 이번 공식 ETH 경로는 HTTP500/416, 이전 서버는 timeout. 사용 가능한 샘플 미확보 |
| [nuScenes 공식 devkit](https://github.com/nutonomy/nuscenes-devkit/blob/master/README.md) | surround camera·BEV·3D 추적 | 공식 계정·Terms of Use 동의 후 데이터 확보. JSON sensor/ego pose와 비동기 시각 관계를 가져올 어댑터 필요 |
| [Argoverse 2 Sensor](https://argoverse.github.io/user-guide/datasets/sensor.html) | ring·stereo 카메라와 차량 좌표 3D 인식 | 원본 Feather 보정값·pose·ns 시각 필요. 한 log가 소량 예제 상한보다 커 이번에는 참조만 기록 |
| [BDD100K 공식 도구](https://github.com/bdd100k/bdd100k) | 도로 영역·차선·semantic/instance·영상 추적 | task별 split·분류 체계·ignore ID 연결 필요. 도구의 BSD 라이선스와 데이터 배포 조건은 구분해 확인 |
| [WoodScape](https://github.com/valeoai/WoodScape) | 앞·뒤·좌·우 fisheye와 도로 분할 | 원본 fisheye 보정 모델·카메라 ID·외부 파라미터 필요. 공식 저장소는 데이터 proprietary, 코드 MIT로 명시 |

EuRoC의 [ETH 배포 레코드](https://www.research-collection.ethz.ch/items/bcaf173e-5dac-484b-bc37-faf97a594f1f)는 별도로 *In Copyright — Non-Commercial Use Permitted* 권리 표시를 제공합니다. 레코드에 없는 데이터 이용 조건을 코드 라이선스에서 추정하지 않습니다.

다운로더 검증은 다음 명령으로 실행합니다. 테스트는 가짜 Range 서버·작은 생성 아카이브만 사용하며 실제 데이터나 네트워크가 필요 없습니다.

```sh
python3 -m unittest discover -s tests -p test_dataset_download.py -v
```

Range 무시·불일치, ETag 변경, 전송 중단 누적량, 재실행 예산, 동시 실행 잠금, 압축 멤버 CRC, 경로 이탈, 색상표 일치, 잘린 TGZ의 완전한 멤버 선택, 나노초 시각을 검증합니다. 학습 모델 선택은 [인식·분할 연구 카탈로그](research-perception.md)에서 별도로 확인합니다.
