# 실행 화면: 출처, 결과의 의미, 재현 방법

기존 일곱 화면과 새 4카메라 AVM 화면의 설명이다. 네이티브 앱 화면은 macOS / Apple M1 Pro / OpenGL에서 캡처했고, 딥러닝 결과는 CPU로 실제 추론했다. 세 모델 비교 이미지는 같은 입력에서 얻은 결과를 나란히 배치한 파생 이미지다.

## 사진 위치와 공개 범위

합성 장면과 원본 데이터가 보이지 않는 앱 UI는 `docs/images`에 포함한다. KITTI·CamVid·AVM 예제 원본이 보이는 캡처와 모델 비교 이미지는 ignored `.cache`에 보관한다. 따라서 GitHub에는 아래 여덟 화면의 **설명과 재현 명령**이 있고, 실제 데이터가 보이는 사진 파일은 로컬에 있다. GitHub에서 없는 이미지를 깨진 링크로 표시하지 않도록 로컬 파일 경로는 코드로 적었다.

| 화면 | 입력·결과 출처 | 로컬 PNG 경로 또는 저장소 이미지 |
| --- | --- | --- |
| [8. 실제 4카메라 AVM](#surround) | 공개 실제 어안 이미지 + 원본 보정·바닥 합성 | `.cache/surround-native.png` |
| [1. YOLOX 객체 인식](#yolox) | CamVid 영상 + 실제 2D 모델 예측 | `.cache/yolox-native.png` |
| [2. TwinLiteNet 도로·차선](#twinlitenet) | KITTI Raw 영상 + 실제 분할 예측 | `.cache/twinlitenet-native.png` |
| [3. KITTI 3D 차량](#kitti-3d) | KITTI Object 영상 + 제공된 3D 정답 | `.cache/kitti-object-native.png` |
| [4. 세 모델 비교](#comparison) | 같은 CamVid 영상 + 세 모델의 실제 예측 | `.cache/previews/model-comparison-camvid.png` |
| [5. 카메라 이동 궤적](#odometry) | KITTI 연속 120프레임 + ORB 단안 VO | `.cache/kitti-120-vo-native.png` |
| [6. 앞차 출발 ADAS](#adas) | 합성 영상·정답 박스 + 이벤트 규칙 | [저장소 이미지](images/adas-synthetic.png) |
| [7. 모델 관리](#models) | 실제 설치 상태를 보여 주는 앱 UI | [저장소 이미지](images/model-library.png) |

원본 데이터·가중치의 출처와 이용 조건은 [데이터셋](datasets.md), [모델](models.md), [third-party notices](../THIRD_PARTY_NOTICES.md)에 있다. `.cache` 파일은 새로 복제한 저장소에 자동으로 생기지 않는다.

## 재현 준비와 캡처 형식

[운영체제별 빌드](building.md) 후 저장소 루트에서 실행한다. 아래 명령은 macOS·Ubuntu의 `./build/vision_studio`를 사용한다. Windows에서는 `build/Release/vision_studio.exe`와 해당 Python 실행 파일로 바꾼다. 모델 설치는 앱이 사용하는 Python 환경에서 수행한다.

```sh
python3 python/fetch_examples.py --dataset camvid_samples
python3 python/fetch_examples.py --dataset kitti_raw_0005_120
python3 -m pip install -r requirements-models.txt
python3 python/setup_models.py --model yolox_s
python3 python/setup_models.py --model nanodet
python3 python/setup_models.py --model segformer_b0_cityscapes
python3 python/setup_models.py --model twinlitenet
```

앱의 **Datasets**와 **Models** 탭으로 같은 데이터를 받고 모델을 설치할 수도 있다. 위 명령의 기본 캐시와 앱에서 선택한 사용자 저장 폴더가 다르면 각 `--input`을 실제 경로로 바꾼다. 합성 장면·모델 관리 화면은 실제 데이터 다운로드 없이도 열 수 있다.

`--screenshot`은 **실제 프레임버퍼를 PPM으로 저장**한다. `--quit-after 12`는 요청한 프레임·VO 작업이 준비된 뒤 안정된 화면 12회를 기다리는 조건이며 12초나 입력 영상 12프레임을 뜻하지 않는다. 표시 해상도·폰트와 창 크기에 따라 사진의 배치는 달라질 수 있다.

PNG가 필요하면 Pillow가 설치된 환경에서 파일 형식만 변환한다. 아래 파일명은 원하는 캡처 이름으로 바꾼다.

```sh
python3 -c 'from PIL import Image; Image.open(".cache/yolox-native.ppm").save(".cache/yolox-native.png")'
```

<a id="yolox"></a>

## 1. 차량·보행자·신호등 인식

**사진:** `.cache/yolox-native.png`. CamVid의 독립 스틸 `Seq05VD_f00330.png`를 YOLOX-s COCO80 모델에 넣은 실제 추론이다. 기본 샘플 폴더에서는 `--frame 2`에 해당한다.

노란 박스는 예측한 2D 객체의 영상 좌표이고, 글자는 클래스와 confidence다. 이 캡처에서는 차량·사람·신호등을 검출했다. 오른쪽 3D 뷰에는 기준 격자만 있다. 이 입력과 모델 출력에는 객체의 미터 거리나 3D 박스가 없기 때문이다.

```sh
./build/vision_studio --input .cache/examples/camvid_samples \
  --frame 2 --view detection --model yolox_s \
  --screenshot .cache/yolox-native.ppm --quit-after 12
```

CamVid 세 장은 연속 영상이 아니므로 이 화면은 객체의 이동·추적 성능 평가가 아니다. [2D 결과 계약](data-contract.md)에서 원본 픽셀 좌표와 화면용 미리보기 해상도를 구분한다.

<a id="twinlitenet"></a>

## 2. 주행 가능 영역과 차선 분할

**사진:** `.cache/twinlitenet-native.png`. KITTI Raw camera02 연속 샘플의 frame 64, 상대 시각 약 6.609초에서 TwinLiteNet을 실행했다.

이 캡처에서는 **녹색 주행 가능 영역**이 주로 보인다. 모델의 두 binary head는 주행 가능 영역과 차선 픽셀을 각각 예측하며, 겹친 픽셀에는 차선을 우선 표시한다. 출력은 영상의 마스크이고, 차선별 ID·3D 곡선·미터 폭은 포함하지 않는다. 이 장면의 모든 도로·차선을 완전하게 분할했다는 의미도 아니다.

```sh
./build/vision_studio --input .cache/examples/kitti_raw_0005_120 \
  --frame 64 --view segmentation --model twinlitenet \
  --screenshot .cache/twinlitenet-native.ppm --quit-after 12
```

이 KITTI 부분집합에는 객체·분할 정답과 자차 속도가 없다. 사진에서 ADAS가 `suppressed`인 것은 필요한 metric 자차·객체 상태를 받지 못한 상태이며, 도로 마스크로 충돌 위험을 판단한 결과가 아니다.

<a id="kitti-3d"></a>

## 3. KITTI 차량 3D 박스

**사진:** `.cache/kitti-object-native.png`. 기존 로컬 KITTI Object `000013`의 영상, 이미지별 원본 P2, 제공된 차량 3D 라벨을 사용했다.

왼쪽 영상의 청록색 박스는 **정답 3D 박스의 영상 투영**이고, 오른쪽은 같은 정답 박스를 카메라 FLU 좌표계로 그린 것이다. 객체 표의 전방 거리 약 20.13m도 제공된 라벨을 변환한 값이다. 학습 모델이 이 영상에서 깊이를 추정하거나 차량을 3D 검출한 결과가 아니다.

```sh
./build/vision_studio --input .cache/examples/kitti_object_single \
  --view rgb --screenshot .cache/kitti-object-native.ppm --quit-after 12
```

이 명령은 기존 로컬 fixture가 있을 때 사용한다. 현재 앱 다운로더는 이 legacy Object 한 장을 새로 받지 않는다. 새 환경에서는 [데이터셋 입력 계약](data-contract.md)에 맞는 공식 KITTI Object 영상·보정·라벨을 준비해야 한다. 독립 이미지라 VO와 시간 기반 추적은 제외한다.

<a id="comparison"></a>

## 4. 같은 영상에서 세 모델 비교

**사진:** `.cache/previews/model-comparison-camvid.png`. 1번과 같은 CamVid 이미지를 사용한다. 왼쪽은 **SegFormer B0 Cityscapes19 의미 분할**, 가운데는 **YOLOX-s**, 오른쪽은 **NanoDet**의 2D 객체 검출이다.

SegFormer의 색은 도로·보도·차량·사람·하늘 등 픽셀별 클래스다. 두 검출기의 박스와 글자는 각각 독립적으로 예측한 객체와 confidence다. 같은 이미지에서도 검출·오검출이 다를 수 있다. 이 비교 이미지는 세 실제 결과를 나란히 배치한 것이며, 앱에 세 모델을 동시에 표시하는 전용 패널이 있다는 뜻은 아니다.

앱에서 아래 명령으로 각각 같은 프레임의 결과를 확인할 수 있다. 이 명령들은 세 결과를 재현하며 비교용 PNG를 자동 합성하지 않는다.

```sh
./build/vision_studio --input .cache/examples/camvid_samples \
  --frame 2 --view segmentation --model segformer_b0_cityscapes
./build/vision_studio --input .cache/examples/camvid_samples \
  --frame 2 --view detection --model yolox_s
./build/vision_studio --input .cache/examples/camvid_samples \
  --frame 2 --view detection --model nanodet
```

SegFormer의 Cityscapes19, CamVid 정답의 32클래스, 검출기의 COCO80은 다른 분류 체계다. 단순히 화면이 비슷하다는 이유로 정확도나 mIoU를 계산하지 않는다. 각 모델의 클래스·전처리는 [모델 문서](models.md)에 정리했다.

<a id="odometry"></a>

## 5. 실제 주행 영상의 카메라 이동 궤적

**사진:** `.cache/kitti-120-vo-native.png`. KITTI Raw의 원본 연속 120프레임, 약 12.292초를 ORB 특징점·대응점·essential matrix 기반 단안 VO로 순서대로 처리한 앱 화면이다.

왼쪽의 특징점 표시는 영상에서 사용한 관측이고, 오른쪽 청록색 선은 알고리즘이 추정한 카메라 이동 궤적이다. 캡처는 마지막 frame 119를 보여 준다. 로컬 실행은 초기화 1프레임과 추적 119프레임을 처리했고, 원본 ns 시각을 실행 기록과 TUM 내보내기에 보존했다.

```sh
./build/vision_studio --input .cache/examples/kitti_raw_0005_120 \
  --auto-vo orb_vo --frames 120 --view odometry \
  --screenshot .cache/kitti-120-vo-native.ppm --quit-after 12
```

궤적은 **arbitrary scale**이다. 이 부분집합에는 정답 ego 궤적이 없어 미터 단위 정확도를 검증한 그림이 아니다. 루프 클로저·재위치 인식·지도 최적화는 내장 VO에 포함되지 않는다. `runs`의 새 실행 디렉터리에서 상태와 TUM 궤적을 확인하며, [데이터·시각 보존](datasets.md)과 [성능·정확도 측정](performance.md)을 참고한다.

<a id="adas"></a>

## 6. 앞차 출발 ADAS 실험

![합성 정답 입력으로 앞차 출발 이벤트를 확인한 실제 앱 화면](images/adas-synthetic.png)

**사진:** `docs/images/adas-synthetic.png`. 내장 `lead_departure` 장면에서 생성한 영상·정답 박스·자차 상태를 사용한다. 가운데는 카메라 방향의 합성 화면이고, 오른쪽은 같은 차량 박스와 합성 landmark를 3D로 그린 화면이다.

`lead_departure`는 자차가 정지한 동안 같은 앞차가 멀어졌다는 이벤트 규칙의 출력이다. 정지 상태·동일 객체 관측·지속 조건을 검사한다. 캡처의 3.90초 시점까지 순차 처리가 필요하므로 프레임 하나만 seek하는 대신 아래처럼 실행한다.

```sh
./build/vision_studio --demo --scenario lead_departure \
  --auto-vo orb_vo --frames 40 --view rgb \
  --screenshot .cache/adas-native.ppm --quit-after 12
```

이 화면은 정답 객체 상태에 대한 규칙 검증이다. 실제 영상에서 검출·추적·거리 추정을 거쳐 경보까지 검증한 ADAS 성능 결과로 해석하지 않는다. 후방 접근도 별도 `rear_approach` 합성 장면이며, 전방 영상에서 뒷차를 검출했다는 의미가 아니다.

<a id="models"></a>

## 7. 모델 설치·선택 화면

![여섯 모델과 선택한 SegFormer의 설치 상태를 표시하는 Models 탭](images/model-library.png)

**사진:** `docs/images/model-library.png`. Models 탭에서 PPHumanSeg, DeepLabV3 MobileNetV3, SegFormer B0, YOLOX-s, NanoDet, TwinLiteNet을 선택할 수 있다. 오른쪽은 선택한 모델의 출력 작업·클래스·가중치 크기·검증 상태·런타임·전처리·원본 조건이다.

```sh
./build/vision_studio --demo --view models --model segformer_b0_cityscapes \
  --screenshot .cache/model-library.ppm --quit-after 12
```

사진의 `Weights verified`는 캡처한 개발 환경에 해당 모델이 설치되고 파일 검증이 끝난 상태다. 새로 복제한 환경에도 가중치가 포함되어 있다는 뜻은 아니다. `Use model in perception`으로 현재 입력에 적용하며, 설치·실행할 수 없을 때는 실제 런타임 상태와 오류를 표시한다. [여섯 모델의 설치와 출력 계약](models.md)을 참고한다.

<a id="surround"></a>

## 8. 실제 4카메라 서라운드뷰 / AVM

**사진:** `.cache/surround-native.png`. 앞·뒤·좌·우 네 영상은 Zhao Liang의 공개 AVM 예제에서 내려받은 실제 960×640 어안 이미지다. 오른쪽은 원본 K·D·보정 영상 scale/shift·homography로 바닥에 투영하고 feather와 노출 gain을 적용한 결과다. 네 영상을 타일로만 나열한 것이 아니라 하나의 조감 영상을 실제 계산한다.

앱의 Surround view 탭에서 hard seams·feather·노출 보정·coverage·왜곡 제거 보기를 바꾼다. 중앙 EGO 도형은 관측하지 못한 차량 영역이다. 픽셀 단위 바닥 합성으로, metric 3D 객체나 학습 기반 공간 복원을 나타내지 않는다. 이 예제에는 촬영 시각이 없어 동기화된 주행 영상이나 실시간 캡처 성능으로 표시하지 않는다.

```sh
./build/vision_studio --download-dataset surround_avm_example \
  --download-max-mb 10 --view surround --model avm_feather_gain \
  --preview-width 1920 --screenshot .cache/surround-native.ppm --quit-after 16
```

원본 라이선스는 MIT / copyright 2020 Zhao Liang이며 원본 notice와 pinned revision을 보존한다. 실제 입력 사진과 캡처는 ignored 캐시에 있고, [전용 문서](surround-view.md)에는 원본 파일 목록·입력 형식·검증·한계가 있다.

## 데이터셋 관리 화면과 다음 3D 단계

[데이터셋 문서](datasets.md)에는 다운로드·진행률·취소·재사용·저장 위치·최근 입력과 함께 [Datasets 탭 사진](images/dataset-library.png)이 있다. README 첫 화면의 [합성 카메라·3D 뷰](images/vision-studio.png)도 생성한 정답 장면이다.

현재 사진의 3D 박스·ADAS 실험, 실제 2D 모델 출력, 단안 VO는 위와 같이 각각 출처와 단위가 다르다. 학습 기반 3D 검출·차선 지도·occupancy를 연결할 순서는 [주변 환경 3D 연구 경로](scene-reconstruction.md)에 정리되어 있다. 그 연구 항목은 아직 이 앱에서 실행한 화면이 아니다.
