# 실행 가능한 딥러닝 모델

앱의 **Models** 탭은 실제 어댑터가 있는 여섯 모델의 가중치·실행 의존성·분류 체계·원본 조건을 보여 준다. `Install model weights`로 검증된 가중치를 받고 `Use model in perception`으로 현재 입력의 추론 화면을 연다. 가중치와 다운로드한 원본 모델 코드는 ignored `.cache/models`에만 보관한다. 저장소를 새로 복제하면 별도로 설치해야 한다.

![네이티브 앱의 모델 설치·선택 화면](images/model-library.png)

[화면 가이드](screenshots.md)에서 YOLOX 객체 인식, TwinLiteNet 도로·차선, SegFormer·YOLOX·NanoDet 비교 사진의 입력·출력 의미와 재현 명령을 확인할 수 있다. 실제 데이터가 보이는 캡처는 로컬 `.cache`에 보관한다.

| 모델 ID | 출력 | 가중치·부속 파일 | 실행 환경 |
|---|---|---:|---|
| `pphumanseg` | 사람/배경 2클래스 마스크 | 약 6.16MB | OpenCV DNN CPU |
| `deeplabv3_mobilenet` | VOC21 마스크. 도로·차선 클래스 없음 | 약 44.36MB | PyTorch·torchvision CPU |
| `segformer_b0_cityscapes` | 도로·보도·차량·사람 등을 포함한 Cityscapes19 | 약 14.96MB | PyTorch·Transformers CPU |
| `twinlitenet` | 주행 가능 영역과 차선의 binary 두 헤드 | 약 1.85MB | PyTorch CPU |
| `yolox_s` | COCO80 클래스·confidence·2D 박스 | 약 35.86MB | OpenCV DNN CPU |
| `nanodet` | COCO80 클래스·confidence·2D 박스 | 약 3.80MB | OpenCV DNN CPU |

모든 모델은 이 개발 환경에서 공식 가중치를 받아 실제 KITTI 또는 CamVid 영상으로 실행했다. macOS CPU 실행 결과와 Windows·Ubuntu 소스/프로토콜 CI를 구분한다. 기본 CI는 모델이나 실제 데이터셋을 자동 다운로드하지 않는다.

## 설치와 실행

YOLOX·NanoDet·PPHumanSeg는 기본 의존성으로 실행한다. PyTorch 계열 모델은 앱에서 사용하는 Python 환경에 선택 의존성을 설치한다.

```sh
python3 -m pip install -r requirements.txt
python3 -m pip install -r requirements-models.txt
python3 python/setup_models.py --model segformer_b0_cityscapes
python3 python/setup_models.py --model twinlitenet
python3 python/setup_models.py --model yolox_s
python3 python/setup_models.py --model nanodet

./build/vision_studio --input .cache/examples/kitti_raw_0005_120 \
  --view segmentation --model twinlitenet
./build/vision_studio --input .cache/examples/camvid_samples \
  --frame 2 --view detection --model yolox_s
```

별도 Python을 사용하면 CMake의 `Python3_EXECUTABLE` 또는 `VISION_STUDIO_PYTHON`과 설치 환경을 맞춘다. 없는 가중치를 추론 중에 자동으로 받지 않는다. 실행할 수 없으면 RGB fallback과 오류를 표시하고 예측이 생성된 것처럼 표시하지 않는다.

Windows·Linux에서 CPU 전용 PyTorch 배포판을 선택하려면 먼저 공식 CPU wheel을 설치한 뒤 나머지 선택 의존성을 설치할 수 있다: `python3 -m pip install "torch>=2.6,<3" "torchvision>=0.21,<1" --index-url https://download.pytorch.org/whl/cpu`. macOS는 기본 PyPI 배포판의 CPU 실행을 사용한다.

## 출력의 의미

2D 검출 박스는 **원본 이미지 픽셀**의 `bbox_xyxy`, 클래스, confidence다. 전송용 미리보기는 이 예측을 그린 뒤 축소하므로 원본 좌표와 미리보기 해상도를 구분한다. metric 거리·3D 크기·깊이를 만들어 내지 않으며, 현재 3D GT 박스 추적과도 자동 결합하지 않는다.

SegFormer는 Cityscapes **trainId 0–18**을 사용한다. CamVid의 32개 ID나 VOC21과 직접 비교해 mIoU를 계산하지 않는다. 원본 팔레트와 클래스 이름을 보존한다. TwinLiteNet은 두 binary 예측을 원본 해상도로 최근접 복원하고 배경=0, 주행 가능 영역=1, 차선=2로 합성한다. 겹치는 픽셀에서는 차선이 우선하며, 원래 두 binary 헤드의 의미를 표시한다.

같은 프레임을 다시 볼 때 마스크와 2D 검출을 재사용한다. `processing_ms:0`과 `cache_hit:true`는 재추론하지 않았다는 뜻이며, 새 프레임 추론 속도로 해석하지 않는다. VO 순차 실행의 인식 모델은 화면에 보내는 미리보기 프레임에서 실행한다. 모든 프레임의 검출·분할 결과를 저장하거나 평가하는 작업은 아직 제공하지 않는다.

## 원본·보정·이용 조건

- [OpenCV Zoo YOLOX](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/object_detection_yolox): 640×640 RGB·114 padding·objectness×class confidence·클래스별 NMS. 공식 모델 폴더 Apache-2.0.
- [OpenCV Zoo NanoDet](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/object_detection_nanodet): 416×416·중앙 letterbox·공표 mean/std·distribution distance 복원. 공식 모델 폴더 Apache-2.0.
- [NVIDIA SegFormer B0 checkpoint](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-768-768/tree/d3b7801ed329668d5bff04cd33365fa37f538c3b): 고정된 로컬 config·processor·가중치만 사용한다. 해당 processor는 512×512 입력을 지정한다. `local_files_only=True`, `trust_remote_code=False`, `weights_only=True`로 로딩하며 [NVIDIA SegFormer 라이선스](https://github.com/NVlabs/SegFormer/blob/master/LICENSE)의 비상업 연구·평가 조건을 표시한다.
- [TwinLiteNet 공식 원본](https://github.com/chequanghuy/TwinLiteNet/tree/524141821c373c886443cf4254e3e87787c2c55e): RGB 640×360·/255, 두 binary head. checkpoint·architecture·LICENSE의 정확한 크기와 SHA256을 확인한 뒤 로컬의 검증된 코드만 로딩한다. 원본 저장소 MIT와 BDD100K 데이터 조건을 구분한다.

전체 artifact URL·revision·크기·SHA256은 [registry](../python/studio_models.py)와 [차선 어댑터](../python/studio_lane.py)에 고정되어 있다. 모델 다운로드는 파일 크기를 넘기면 중단하고 완전한 SHA256 검증 후에만 설치 파일을 원자적으로 교체한다. 기존 모델은 [기존 어댑터](../python/studio_segmentation.py)의 pin을 유지한다.

이 출력들을 실제 주변 환경의 3D 장면으로 연결하는 다음 경계는 [장면 복원 연구와 구현 순서](scene-reconstruction.md)에 정리한다.
