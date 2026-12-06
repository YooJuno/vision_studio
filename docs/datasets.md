# 실제 샘플과 데이터셋 카탈로그

이 개발 환경에는 KITTI 외에 **CamVid 도로 분할 정답 3쌍**과 **TUM 실내 RGB 12장**을 추가했습니다. 원본 이미지·정답·다운로드 조각은 `.cache/examples/`에만 저장합니다. 저장소에는 재현 도구와 출처 메타데이터만 포함합니다. 아래 `sample_available` 상태는 이 환경에서 확보·검증한 샘플을 뜻하며, 새로 복제한 저장소의 캐시는 비어 있습니다.

| 데이터 | 로컬 샘플 경로 | 실제 포함 내용 | 사용할 때의 조건 |
|---|---|---|---|
| CamVid | `.cache/examples/camvid_samples` | 960×720 도로 이미지 3장, 원본 색상 GT, 32개 클래스 ID 마스크·색상표 | 서로 다른 시퀀스의 독립 스틸. 시간·카메라 보정값 없음, VO 비활성화 |
| TUM Freiburg1 xyz | `.cache/examples/tum_fr1_xyz` | 640×480 RGB 12장, 원본 시각, 별도 공식 궤적, FR1 RGB K·왜곡계수 | RGB만 확보. 파일 사이 촬영 간격이 크고 일정하지 않으며 연속 프레임 샘플이 아님 |
| KITTI Object | `.cache/examples/kitti_object_single` | 기존 `000013` 영상, 차량 3D GT, 이미지별 원본 P2 등 | 독립 Object 샘플, VO·시간 기반 추적 제외 |
| KITTI Raw 0005 | `.cache/examples/kitti_raw_0005` | 기존 연속 camera02 8프레임, 원본 일별 보정값·시각 | 약 0.723초의 짧은 디버깅 구간. 이 부분집합에는 LiDAR·IMU·객체 GT 없음 |

각 폴더의 `SOURCE.json`에는 정확한 공식 URL, 이미지 크기, 원본 파일 SHA256, 변환 방식, 누락된 센서와 시간 의미를 기록합니다. UI의 Dataset library는 [카탈로그](../config/datasets.json)를 읽고 완료된 manifest와 그 목록의 파일이 있을 때만 열기를 허용합니다. 다운로드 폴더만 생성된 상태는 사용 가능으로 표시하지 않습니다. 외부에서 샘플을 받은 뒤에는 `Refresh local samples`를 누릅니다.

![실제 네이티브 앱의 데이터셋 선택 화면](images/dataset-library.png)

## 재현

프로젝트 루트에서 기본 Python 의존성을 설치한 뒤 실행합니다. Windows에서는 설치 환경에 따라 `python3` 대신 `python`을 사용합니다.

```sh
python3 -m pip install -r requirements.txt
python3 python/fetch_examples.py --list
python3 python/fetch_examples.py --dataset camvid_samples
python3 python/fetch_examples.py --dataset tum_fr1_xyz
# 위 두 샘플을 함께 확보
python3 python/fetch_examples.py --dataset all --max-bytes 20000000
```

실행 가능한 다운로더는 CamVid와 TUM입니다. KITTI는 이전 단계에서 확보한 캐시이며, EuRoC 및 다른 확장 후보는 참조 항목입니다. 이 도구가 로그인하거나 원본 전체 데이터셋을 자동 설치하지는 않습니다.

전송 상한은 기본 **100,000,000바이트**이며 더 작은 값을 지정할 수 있습니다. `.cache/examples/extended-download-ledger.json`이 실제 수신 바이트를 누적하므로 재실행해도 상한이 초기화되지 않습니다. 같은 캐시의 동시 다운로드는 잠금으로 막습니다. 완료된 샘플은 SHA256을 확인하고 네트워크 없이 재사용합니다. 종료 신호로 중단되어 `dataset-download.lock`만 남았다면 실행 중인 다운로더가 없는지 확인한 뒤 해당 잠금 파일을 정리합니다.

모든 데이터 요청은 **HTTP 206과 요청에 일치하는 Content-Range를 본문을 읽기 전에 확인**합니다. Range를 무시한 응답은 읽지 않고 중단합니다. TLS 인증서를 검증하고, ZIP은 선택 멤버만 크기·CRC를 확인해 추출합니다. CamVid 원본 7개 파일과 TUM 압축 접두부·궤적은 실제 확인한 SHA256을 카탈로그에 고정했습니다. 이 값은 업스트림이 별도로 공표한 체크섬이라는 뜻은 아닙니다.

이번 추가 작업은 서버 확인용 요청을 포함해 **11,299,160바이트**를 수신했습니다. 실제 TUM TGZ 전체는 448,204,271바이트이므로 8,388,608바이트 접두부에서 완전한 PNG만 선택했습니다. 압축 파일 끝의 CRC는 확보할 수 없으며, 원본 전체 다운로드로 표시하지 않습니다.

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
