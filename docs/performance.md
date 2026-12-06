# 성능 측정 기준

성능은 같은 데이터와 같은 조건에서 비교한다. 높은 뷰어 FPS가 낮은 인식 지연이나 높은 SLAM 정확도를 뜻하지는 않는다.

## 따로 측정할 값

| 구간 | 측정 내용 |
| --- | --- |
| 입력 | 디코딩 시간, 원본 타임스탬프와 프레임 공급률 |
| 영상 처리 | 왜곡 보정·변환 시간, CPU·GPU 전송과 대기 |
| 알고리즘 | 특징 추출·대응·pose 추정 또는 모델 추론 시간 |
| 렌더링 | 장면 업로드와 그리기, 뷰어 프레임 시간 |
| 전체 | 입력 프레임의 수신·획득에서 화면 표시까지의 지연 |
| 메모리 | 최대 상주 메모리, GPU 메모리, 큐 크기와 캐시 용량 |

파이프라인의 일부 값만 측정했다면 그 구간 이름을 붙인다. 모델 준비·첫 로딩·대기·입출력이 빠진 처리 시간을 전체 지연처럼 표시하지 않는다.

## 비교 조건

- 데이터와 구간, 카메라 수·해상도·프레임률을 고정한다.
- 동일한 전처리·출력 품질·정확도 조건을 사용한다.
- CPU·GPU·메모리, OS, 드라이버, 전원 모드와 프로그램 커밋을 기록한다.
- 캐시가 없는 첫 실행과 준비가 끝난 정상 실행을 구분한다.
- VSync·프레임 제한·창 크기·화면 배율·렌더링 해상도를 기록한다.
- 한 번의 평균값 대신 반복 실행의 p50·p95 지연과 변동을 함께 본다.
- 같은 기기에서 비교한 결과를 다른 OS·GPU의 검증으로 확대하지 않는다.

OpenGL, Metal, Vulkan, Direct3D 중 어느 이름을 썼는지보다 실제 자원 업로드, GPU 대기, 버퍼 복사, 배치 수와 알고리즘 연산이 어디에서 시간을 쓰는지를 먼저 확인한다.

## VO·SLAM 정확도와 처리율

순차 실행에서는 처리한 프레임 수와 입력 프레임 수, 실패·누락 상태를 함께 기록한다. 실시간 속도 배수는 전체 구간을 순서대로 처리한 시간과 해당 기록의 실제 길이로 계산한다.

궤적 비교에는 사용한 좌표계, 시간 매칭, native 단위, SE(3) 또는 Sim(3) 정렬을 명시한다. ATE·RPE 등은 유효한 정답과 시간 대응이 있을 때 계산하고, 실패 프레임을 성공한 추정처럼 포함시키지 않는다.

## ADAS 실험

이벤트 규칙의 실행 시간과 인식 모델을 포함한 전체 경보 지연을 구분한다. 합성 시나리오에서 규칙이 동작하는지 확인한 결과를 실제 영상에서의 검출 성능으로 확대하지 않는다.

실제 평가에는 경보가 발생한 시각, 정답 사건 시각, 오경보·미검출, 객체 추적 상태, 거리 단위와 자차 상태의 유효성을 기록한다. 입력이 부족한 경우 경보를 만들어내는 대신 평가 불가 상태를 남긴다.

## CI의 의미

CI의 세 OS 빌드는 이식성과 회귀 확인을 위한 검사다. Linux Xvfb·Mesa의 캡처는 앱 시작과 그리기 경로 확인에 사용하며, 실제 GPU 벤치마크로 보고하지 않는다.

## 재현 가능한 CLI

저장소 루트에서 실행한다. 데이터셋과 선택 모델은 이미 로컬에 있는 것만 사용한다. 모델이 없으면 다운로드하지 않고 `skipped`로 기록한다.

```sh
# 합성 입력 30프레임: 동일 프레임 재검토, 순차 RGB, ORB/KLT VO
python3 python/benchmark.py --input demo --frames 30 \
  --output .cache/benchmarks/demo.json

# 실제 연속 KITTI 8프레임: RGB와 두 선택 모델의 동일 프레임/새 프레임 비용
python3 python/benchmark.py --input .cache/examples/kitti_raw_0005 \
  --frames 8 --modes repeat sequence --views rgb pphumanseg deeplabv3_mobilenet \
  --label optimized --output .cache/benchmarks/kitti.json

# 순차 VO를 새 estimator로 5번 반복. 프레임을 건너뛰거나 끝에서 다시 감지 않는다.
python3 python/benchmark.py --input demo --frames 30 --modes vo --passes 5 \
  --output .cache/benchmarks/vo.json

# VO.step만 비교: 같은 영상을 먼저 디코딩하고 Git 원본 core를 읽기 전용으로 로드
python3 python/benchmark.py --input demo --frames 30 --modes vo --passes 5 \
  --algorithms orb_vo --predecode-vo --core-ref 883b258 \
  --output .cache/benchmarks/orb-before.json
python3 python/benchmark.py --input demo --frames 30 --modes vo --passes 5 \
  --algorithms orb_vo --predecode-vo --baseline .cache/benchmarks/orb-before.json \
  --output .cache/benchmarks/orb-after.json

# 별도 프로세스의 JSON/RGBA 파이프 전송까지 포함
python3 python/benchmark.py --input .cache/examples/kitti_raw_0005 \
  --modes repeat --transport pipe --output .cache/benchmarks/pipe.json

# 변경 전 같은 명령으로 저장한 baseline과 비교
python3 python/benchmark.py --input demo --frames 30 \
  --baseline .cache/benchmarks/baseline.json --output .cache/benchmarks/after.json
```

`--modes repeat`는 첫 요청 1회와 동일 프레임 warm 요청 8회를 구분한다. `--samples`, `--warmup`, `--passes`로 반복 수를 정한다. `sequence`와 `vo`는 0번부터 순서대로 소스 길이까지만 처리한다. 8프레임 소스에 `--frames 30`을 줘도 8프레임을 반복 재생하지 않는다. KITTI Object처럼 독립 이미지인 소스의 VO는 건너뛴다.

`--preview-width 640`처럼 전송 해상도를 바꿀 수 있다. 기본값은 960이며 VO에는 원본 영상을 전달한다. `--no-overlays`는 박스/특징점 표시를 끈다. 순차 VO는 기본적으로 RGBA 출력을 만들지 않으며 `--vo-image`로 포함할 수 있다. 프리뷰 크기, overlay, image 출력 여부가 다른 결과는 같은 조건의 비교로 인정하지 않는다.

JSON에는 선택한 입력 프레임·sidecar의 SHA-256, 원본 ns 시각, 소스 파일 해시와 Git revision, 기기/패키지/스레드 정보, 첫 요청과 warm p50/p95, 각 단계 시간, payload 바이트·해시, 캐시 hit/용량, 요청 실패·무효 pose 수가 들어간다. RGBA 대신 RGB로 fallback한 segmentation은 실패로 센다. `invalid_pose_count`는 요청 실패와 별도로 표시한다. 성능 출력에는 원본 이미지·마스크가 저장되지 않는다.

`engine`은 `Engine.handle` 호출부터 RGBA 바이트를 받을 때까지 측정한다. `pipe`는 요청 JSON 전송부터 응답 JSON/RGBA를 모두 읽을 때까지 측정한다. 두 방식 모두 프로세스 시작과 OpenGL upload/draw/화면 표시는 제외한다. worker 단계는 `decode`, `vo`, `tracking_adas`, `segmentation`, `overlay_resize`, `rgba_pack`이며 `segmentation`에는 모델 준비·추론 또는 캐시 조회와 색상 합성이 포함된다. 캐시 hit의 `processing_ms=0`은 재추론을 하지 않았다는 뜻이다.

`--predecode-vo`는 또 다른 경계로 `VisualOdometry.step`만 측정하며 source 생성·디코딩, tracking/ADAS, 이미지 출력이 빠진다. `--core-ref`는 이 모드에서 신뢰하는 저장소 revision의 core를 임시 로드한다. 현재 checkout을 바꾸지 않으며, 실제 로드한 core 해시를 결과에 기록한다.

첫 요청은 새 Engine/모델 인스턴스의 준비 비용을 포함한다. OS 파일 캐시를 비우거나 Python 모듈 import 상태를 매번 초기화하는 cold-start 실험은 아니다. 전후 비교는 입력 fingerprint, workload 설정과 실행 환경이 같을 때만 계산하며, 측정 중 소스가 바뀌었거나 출력 픽셀/pose가 다르면 speedup을 표시하지 않는다. 출력이 같다는 확인만으로 일반적인 인식 정확도를 검증한 것은 아니다.

## 2026-12-06 로컬 측정

Apple M1 Pro / macOS 27.2.1 arm64, Python 3.12.5, OpenCV 4.11.0(8 threads), NumPy 2.0.2, PyTorch 2.6.0 / torchvision 0.21.0 CPU에서 측정했다. DeepLab은 내부에서 PyTorch 4 threads를 사용한다. 상세 샘플·소스 해시는 [작은 결과 JSON](benchmarks/macos-m1-pro-2026-12-06.json)에 저장했다. 원본 영상·모델 가중치는 포함하지 않았다. 전원 모드와 다른 시스템 프로세스를 고정한 정식 하드웨어 벤치마크는 아니다.

### 같은 프레임을 다시 확인하는 비용

KITTI raw 0005의 frame 0(1242×375), GT overlay 켜짐, 출력 960×290 RGBA 1,113,600바이트를 같은 Engine에서 다시 요청했다. 표는 첫 요청 이후 warm 8회의 `Engine.handle` p50 / p95(ms)다.

| 뷰 | 변경 전 | decode/temporal/mask 캐시 + palette 최적화 후 |
| --- | ---: | ---: |
| RGB | 9.81 / 10.17 | 1.91 / 1.98 |
| PPHumanSeg | 29.66 / 32.29 | 2.29 / 2.44 |
| DeepLab VOC21 | 539.80 / 548.82 | 2.48 / 2.65 |

이 값은 **같은 프레임의 재검토** 비용이다. 새 프레임에서 DeepLab 추론이 2.48ms에 끝난다는 의미가 아니다. 최적화 후 첫 요청은 RGB 10.19ms, PPHumanSeg 45.47ms, DeepLab 2,122.89ms였다. 같은 프레임에서 tracker epoch가 매번 증가하던 동작도 한 epoch로 유지됐다. 기록된 캐시는 원본 RGB 1,397,250바이트, mask 포함 1,863,000바이트이며 Python 객체·모델 메모리를 포함한 프로세스 RSS는 아니다.

warm 단계의 p50은 RGB resize/overlay 약 1.70ms, RGBA packing 0.16ms였다. mask를 재사용하는 segmentation은 색상 합성을 포함해 약 0.53–0.56ms였다. 초기 프로파일에서 KITTI RGB 8요청의 78ms 중 `imread`가 64ms, resize가 13ms를 차지했다. 현재 캐시는 동일 프레임의 이 디코딩과 재추론을 피한다.

### 새 프레임을 순서대로 처리하는 비용

동일 KITTI 0–7번을 한 번씩 처리했다. 첫 프레임을 제외한 7개 프레임의 `Engine.handle` p50 / p95(ms)이며 decode·temporal·mask cache hit는 모두 0이다. 짧은 구간이므로 긴 주행 처리율이나 정확도 평가로 사용하지 않는다.

| 뷰 | 전체 호출 | decode p50 | segmentation p50 |
| --- | ---: | ---: | ---: |
| RGB | 9.80 / 10.57 | 8.04 | 해당 없음 |
| PPHumanSeg | 24.85 / 26.07 | 7.98 | 14.79 |
| DeepLab VOC21 | 502.00 / 518.39 | 8.29 | 491.94 |

새 영상에서는 DeepLab CPU 추론이 계속 주요 병목이다. 전송 해상도 축소는 프리뷰 resize/packing/IPC 양을 줄이며, 현재 모델의 추론 해상도나 원본 VO 입력을 바꾸지 않는다.

### 순차 ORB 특징 재사용

별도 실험으로 같은 합성 영상 30장을 미리 생성한 뒤, 원본 `883b258`의 `VisualOdometry.step`과 이전 프레임 ORB 특징을 재사용하는 구현을 각각 5회 실행했다. RNG seed 0과 OpenCV 8 threads를 고정했다. 영상 생성·디코딩·IPC·렌더링은 제외했다.

| 측정 | 변경 전 | 변경 후 |
| --- | ---: | ---: |
| 30프레임 전체 시간의 median | 883.96ms | 625.42ms |
| 첫 프레임 제외 step p50 / p95 | 30.48 / 31.37ms | 21.26 / 22.66ms |
| 회당 유효 pose | 30/30 | 30/30 |

전체 계산 시간이 약 29.2% 감소했다. 5회 모두 초기화 1회·tracked 29회였고 위치·xyzw orientation의 최대 절대 차이는 0, 상태와 inlier 수도 같았다. 이 합성 구간의 출력 동등성 결과이며 실제 주행의 ATE/RPE, 루프 폐쇄, 장시간 안정성 평가를 대신하지 않는다.
