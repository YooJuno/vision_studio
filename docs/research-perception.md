# 인지·분할·추적 연구 카탈로그

확인일: **2026-12-06**. 공식 논문, 작성자 코드 저장소, 원본 모델 카드를 기준으로 실험 후보를 정리했다. 기초 비교군과 최근 공개 연구를 함께 포함한다. 기계가 읽는 원본은 [research_perception.json](../config/research_perception.json)이다.

카탈로그의 reference는 논문·코드 참고 항목이고, adapter_example은 작은 실행 어댑터의 예제다. 이 상태는 설치된 가중치, 현재 장치에서의 실행 가능성, 벤치마크 통과 여부를 뜻하지 않는다. 실제 준비 상태와 실행 provider는 런타임에서 따로 확인한다.

## 최근 공개 자료에서 확인한 항목

- [OV-DEIM](https://arxiv.org/abs/2603.07022)은 2026년 open-vocabulary 검출 연구이며 [작성자 코드](https://github.com/wleilei/OV-DEIM)와 모델 조건을 함께 확인했다.
- [D-FINE-seg](https://arxiv.org/abs/2602.23043)은 2026년 instance segmentation 논문과 [현재 코드](https://github.com/ArgoHA/D-FINE-seg)의 semantic segmentation 확장을 구분한다. 후자의 Cityscapes 가중치는 코드와 이용 조건이 다르다.
- [S2Net](https://doi.org/10.1016/j.patcog.2026.113719)은 2026년 실시간 semantic 분할 논문과 [공식 구현](https://github.com/gyyang23/S2Net)이 공개되어 있다. 확인한 README에서는 pretrained checkpoint 링크를 찾지 못해 코드·논문 참고 항목으로 둔다.
- [GaussianFormer3D](https://github.com/lunarlab-gatech/GaussianFormer3D)는 ICRA 2026 항목이다. [최초 preprint](https://arxiv.org/abs/2505.10685)는 2025년이며, LiDAR·카메라 융합 입력을 요구한다.
- [SAM 3](https://arxiv.org/abs/2511.16719)은 2025년 논문의 2026년 개정과 [SAM 3.1 Object Multiplex](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md) 출시를 확인했다. 텍스트·시각 prompt를 이용한 마스크·ID 출력과 자율적인 도로 의미 분류를 구분한다.

년도는 논문·출판 정보와 함께 적었다. 저장소가 최근 수정되었다는 사실을 새 논문 발표로 해석하지 않았고, 논문의 속도 수치를 이 앱의 실제 측정값으로 복사하지 않았다.

## 예제 목록

| 예제 | 분야 | 논문·발표 | 코드 | 상태 |
| --- | --- | --- | --- | --- |
| OV-DEIM | 2D 검출 | [논문](https://arxiv.org/abs/2603.07022) · arXiv 2026 | [공식 코드](https://github.com/wleilei/OV-DEIM) | 연구 참고 |
| DEIMv2 | 2D 검출 | [논문](https://arxiv.org/abs/2509.20787) · arXiv 2025; upstream updated 2026 | [공식 코드](https://github.com/Intellindust-AI-Lab/DEIMv2) | 연구 참고 |
| RT-DETRv2 | 2D 검출 | [논문](https://arxiv.org/abs/2407.17140) · arXiv 2024 | [공식 코드](https://github.com/lyuwenyu/RT-DETR) | 연구 참고 |
| MonoDGP | 단안 3D 검출 | [논문](https://openaccess.thecvf.com/content/CVPR2025/html/Pu_MonoDGP_Monocular_3D_Object_Detection_with_Decoupled-Query_and_Geometry-Error_Priors_CVPR_2025_paper.html) · CVPR 2025; preprint 2024 | [공식 코드](https://github.com/PuFanqi23/MonoDGP) | 연구 참고 |
| FCOS3D | 단안 3D 검출 | [논문](https://arxiv.org/abs/2104.10956) · ICCV 2021 workshop | [공식 코드](https://github.com/open-mmlab/mmdetection3d/tree/main/configs/fcos3d) | 연구 참고 |
| StreamPETR | 다중 카메라 3D 검출 | [논문](https://arxiv.org/abs/2303.11926) · ICCV 2023 | [공식 코드](https://github.com/exiawsh/StreamPETR) | 연구 참고 |
| Sparse4D v3 | 3D 검출·추적 | [논문](https://arxiv.org/abs/2311.11722) · arXiv 2023; public v3 code/checkpoints | [공식 코드](https://github.com/HorizonRobotics/Sparse4D) | 연구 참고 |
| BEVFormer | 카메라 BEV | [논문](https://arxiv.org/abs/2203.17270) · ECCV 2022 | [공식 코드](https://github.com/fundamentalvision/BEVFormer) | 연구 참고 |
| GaussianFormer-2 | 카메라 semantic occupancy | [논문](https://arxiv.org/abs/2412.04384) · CVPR 2025; preprint 2024 | [공식 코드](https://github.com/huang-yh/GaussianFormer) | 연구 참고 |
| GaussianFormer3D | LiDAR·카메라 occupancy | [논문](https://arxiv.org/abs/2505.10685) · ICRA 2026; preprint 2025 | [공식 코드](https://github.com/lunarlab-gatech/GaussianFormer3D) | 연구 참고 |
| CLRerNet | 차선 | [논문](https://openaccess.thecvf.com/content/WACV2024/html/Honda_CLRerNet_Improving_Confidence_of_Lane_Detection_With_LaneIoU_WACV_2024_paper.html) · WACV 2024 | [공식 코드](https://github.com/hirotomusiker/CLRerNet) | 연구 참고 |
| MapTRv2 | 벡터 지도 | [논문](https://arxiv.org/abs/2308.05736) · IJCV 2024; preprint 2023 | [공식 코드](https://github.com/hustvl/MapTR/tree/maptrv2) | 연구 참고 |
| YOLOPv2 | 주행 가능 영역·차선 | [논문](https://arxiv.org/abs/2208.11434) · arXiv 2022 | [공식 코드](https://github.com/CAIC-AD/YOLOPv2) | 연구 참고 |
| Depth Anything 3 | 깊이·다중 시점 | [논문](https://arxiv.org/abs/2511.10647) · 2025 technical report; refreshed -1.1 checkpoints documented in 2026 | [공식 코드](https://github.com/ByteDance-Seed/Depth-Anything-3) | 연구 참고 |
| UniDepthV2 | 단안 metric 깊이 | [논문](https://arxiv.org/abs/2502.20110) · 2025; related TPAMI DOI linked by arXiv | [공식 코드](https://github.com/lpiccinelli-eth/UniDepth) | 연구 참고 |
| ByteTrack | 2D 다중 객체 추적 | [논문](https://arxiv.org/abs/2110.06864) · ECCV 2022; preprint 2021 | [공식 코드](https://github.com/ifzhang/ByteTrack) | 연구 참고 |
| BoT-SORT | 2D 다중 객체 추적 | [논문](https://arxiv.org/abs/2206.14651) · arXiv 2022 | [공식 코드](https://github.com/NirAharon/BoT-SORT) | 연구 참고 |
| OC-SORT | 2D 다중 객체 추적 | [논문](https://arxiv.org/abs/2203.14360) · CVPR 2023; preprint 2022 | [공식 코드](https://github.com/noahcao/OC_SORT) | 연구 참고 |
| PIDNet | semantic 분할 | [논문](https://arxiv.org/abs/2206.02066) · CVPR 2023; preprint 2022 | [공식 코드](https://github.com/XuJiacong/PIDNet) | 연구 참고 |
| SegFormer | semantic 분할 | [논문](https://arxiv.org/abs/2105.15203) · NeurIPS 2021 | [공식 코드](https://github.com/NVlabs/SegFormer) | 연구 참고 |
| Mask2Former | semantic·instance·panoptic | [논문](https://arxiv.org/abs/2112.01527) · CVPR 2022; preprint 2021 | [공식 코드](https://github.com/facebookresearch/Mask2Former) | 연구 참고 |
| PP-LiteSeg | semantic 분할 | [논문](https://arxiv.org/abs/2204.02681) · arXiv 2022 | [공식 코드](https://github.com/PaddlePaddle/PaddleSeg/tree/release/2.10/configs/pp_liteseg) | 연구 참고 |
| OneFormer | semantic·instance·panoptic | [논문](https://arxiv.org/abs/2211.06220) · CVPR 2023; preprint 2022 | [공식 코드](https://github.com/SHI-Labs/OneFormer) | 연구 참고 |
| SAM 2 / 2.1 | prompt 기반 비디오 분할·추적 | [논문](https://arxiv.org/abs/2408.00714) · 2024 paper; SAM 2.1 checkpoint release September 2024 | [공식 코드](https://github.com/facebookresearch/sam2) | 연구 참고 |
| SAM 3 / 3.1 | concept 기반 분할·추적 | [논문](https://arxiv.org/abs/2511.16719) · 2025 paper, revised March 2026; SAM 3.1 release 2026-03-27 | [공식 코드](https://github.com/facebookresearch/sam3) | 연구 참고 |
| D-FINE-seg | semantic·instance 분할 | [논문](https://arxiv.org/abs/2602.23043) · arXiv February 2026; repository semantic extensions checked December 2026 | [공식 코드](https://github.com/ArgoHA/D-FINE-seg) | 연구 참고 |
| S2Net | semantic 분할 | [논문](https://doi.org/10.1016/j.patcog.2026.113719) · Pattern Recognition 2026 | [공식 코드](https://github.com/gyyang23/S2Net) | 연구 참고 |
| DiffusionDrive | 카메라 주행 계획 | [논문](https://openaccess.thecvf.com/content/CVPR2025/html/Liao_DiffusionDrive_Truncated_Diffusion_Model_for_End-to-End_Autonomous_Driving_CVPR_2025_paper.html) · CVPR 2025; preprint 2024 | [공식 코드](https://github.com/hustvl/DiffusionDrive) | 연구 참고 |
| Mask DINO | semantic·instance·panoptic | [논문](https://arxiv.org/abs/2206.02777) · CVPR 2023; preprint 2022 | [공식 코드](https://github.com/IDEA-Research/MaskDINO) | 연구 참고 |
| PPHumanSeg / OpenCV Zoo | 사람 foreground 분할 | 별도 방법 논문 미지정 · OpenCV Zoo ONNX model release 2023 | [공식 코드](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/human_segmentation_pphumanseg) | 어댑터 예제 |
| DeepLabV3 MobileNetV3 / torchvision | semantic 분할 | [논문](https://arxiv.org/abs/1706.05587) · DeepLabV3 2017 with MobileNetV3 2019 backbone; torchvision checkpoint | [공식 코드](https://github.com/pytorch/vision/blob/v0.21.0/torchvision/models/segmentation/deeplabv3.py) | 어댑터 예제 |

## 분할 결과의 의미

| 종류 | 결과에 포함되는 것 | Studio에서 구분할 정보 |
| --- | --- | --- |
| Semantic | 각 픽셀의 의미 클래스 | 학습 데이터의 클래스 사전, ignore label, 좌표·해상도 |
| Instance | 개별 물체의 마스크 | 객체별 ID·클래스·신뢰도, 검출기 출처 |
| Panoptic | 의미 영역과 개별 객체의 통합 | stuff와 thing의 규약, segment ID와 의미 클래스 |
| Promptable | 점·박스·마스크·텍스트에 대응하는 마스크 | 사용자 또는 모델이 준 prompt, 자동 클래스 인식 여부 |
| Video masks | 시간에 이어지는 객체 마스크 | 초기 prompt·객체 ID, 누락·재등장·메모리 상태 |
| Occupancy | 3D 공간의 점유·의미 | voxel/Gaussian 표현, 좌표계·단위·불확실성 |

SAM 2의 prompt 마스크를 도로·보행자·차량 클래스의 자동 분류 결과로 표시하지 않는다. SAM 3은 concept prompt에 따른 인스턴스와 ID를 제공하므로, 어떤 prompt를 사용했는지 결과에 보존한다. Semantic 모델도 체크포인트의 클래스 사전 밖의 의미를 자동으로 추가하지 않는다.

## 먼저 연결할 비교군

1. **작은 CPU 분할 어댑터:** PPHumanSeg와 DeepLabV3 MobileNetV3로 설치·입력 변환·출처·마스크 표시 경로를 검증한다. 전자는 사람/배경, 후자는 배경+VOC20이며 도로·차선 모델이 아니다.
2. **도로 의미 분할:** PIDNet·PP-LiteSeg 같은 가벼운 비교군과 D-FINE-seg·S2Net 같은 최근 후보를 같은 해상도·클래스·평가 구간에서 비교한다. 모델 준비와 export 상태를 각각 확인한다.
3. **검출과 추적:** 같은 검출 박스를 ByteTrack·OC-SORT·BoT-SORT에 넣어 ID 전환과 누락을 비교한다. 검출기까지 바꾼 결과는 순수 추적기 비교와 분리한다.
4. **3D와 공간 표현:** MonoDGP·StreamPETR·Sparse4D에서 시작해 BEV·occupancy로 확장한다. 카메라 보정, 자차 pose, 시간 순서와 필요한 센서가 모델 계약에 포함된다.
5. **주행 계획 연구:** DiffusionDrive는 prescribed NAVSIM/nuScenes 설정에서 계획 궤적을 평가하는 후속 후보로 둔다. Studio의 인지 화면과 실제 차량 제어 성능은 따로 검증한다.

내장 CV-greedy 추적은 이 논문 구현들과 별도다. 제공된 3D 정답 박스에서 자체 ID를 연관하는 초기 기능이며, 학습 기반 검출이나 자차 이동 보상을 수행한 결과로 표시하지 않는다.

## 코드·가중치·데이터 조건

각 JSON 항목은 코드 license, 가중치 availability·license, data_notes를 따로 가진다. 대표적으로 다음 차이가 확인되었다.

- [DEIMv2 현재 license](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/main/LICENSE.md)는 코드·모델에 대한 비상업 조건을 명시한다. 과거 포크의 Apache 표기에서 현재 조건을 추정하지 않는다.
- [Mask2Former 코드](https://github.com/facebookresearch/Mask2Former/blob/main/LICENSE)는 MIT지만 [공식 model zoo](https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md)의 모델은 CC BY-NC 4.0으로 명시되어 있다.
- [Depth Anything 3 모델 표](https://github.com/ByteDance-Seed/Depth-Anything-3#-model-zoo)는 BASE/SMALL·metric/mono 일부와 LARGE/GIANT/NESTED의 조건을 구분한다.
- [SAM 3](https://github.com/facebookresearch/sam3/blob/main/LICENSE)은 custom SAM License와 gated checkpoint 접근 절차가 있다. [SAM 2](https://github.com/facebookresearch/sam2#license)의 Apache-2.0 조건을 SAM 3에 적용하지 않는다.
- GaussianFormer-2와 GaussianFormer3D는 확인한 자료에서 명확한 코드·가중치 이용 조건을 확정하지 못해 해당 상태를 그대로 기록했다.

공개된 링크나 코드의 license만으로 다른 체크포인트·데이터의 이용 조건까지 동일하다고 표시하지 않는다.

## 작은 선택형 어댑터의 원본

**PPHumanSeg float ONNX**는 [OpenCV Zoo 고정 커밋](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/human_segmentation_pphumanseg)의 파일을 사용한다. 크기는 6,163,938 bytes, SHA-256은 552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24다. 해당 디렉터리는 모든 파일을 Apache-2.0으로 명시한다. 공식 예제의 RGB·192×192·정규화 규칙을 사용한다.

**DeepLabV3 MobileNetV3**는 [torchvision 공식 모델](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.segmentation.deeplabv3_mobilenet_v3_large.html)의 COCO_WITH_VOC_LABELS_V1을 사용한다. 크기는 44,356,159 bytes, SHA-256은 fc3c493d68e89cc31ef488c803d5d7dd2f3190fb570598faa49fef69be8e5e70이다. 해당 weight는 COCO 부분집합의 VOC20+배경을 출력한다. 알려진 torchvision 아키텍처에 weights_only로 로드하고, 현재 어댑터의 검증 provider는 CPU다.

이 연구 카탈로그 작성 과정에서는 대형 체크포인트나 외부 연구 코드를 내려받아 실행하지 않았다. 작은 선택형 어댑터의 실제 추론 검증은 별도 backend 테스트에서 수행되며, 그 결과와 runtime 상태가 설치·실행 여부의 근거다.

## 평가 연결

입력·보정·클래스 사전·모델 revision·가중치 hash·전처리·provider를 실행 기록에 남긴다. 분할은 실제 정답이 있는 경우 class IoU와 confusion을, 추적은 정답 ID가 있는 경우 ID 전환·단절을 비교한다. ADAS 이벤트 평가는 유효한 metric 객체 상태와 자차 상태가 있을 때 별도로 수행한다.

[성능 측정](performance.md)과 [좌표·데이터 계약](data-contract.md)을 공통으로 적용한다. SLAM/VO/VIO 엔진은 [통합 경계](integration.md)의 순차 실행·pose 계약을 따른다.
