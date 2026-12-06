# 실제 네이티브 앱 GIF

macOS / Apple M1 Pro / OpenGL 빌드의 실제 프레임버퍼를 선택한 입력 시각마다 PPM으로 저장하고 GIF로 인코딩했습니다. 임의 UI 합성이나 다른 프로그램의 시연 영상이 아닙니다. 연속 데스크톱 화면 녹화와는 달리 선택한 source frame의 snapshot을 연결한 기록입니다. VO·ADAS는 각 snapshot까지 모든 이전 프레임을 순서대로 다시 계산합니다. GIF 재생 FPS·길이는 처리 FPS나 capture-to-display latency를 측정하지 않습니다.

| GIF | 실제 표시 내용 | 프레임·길이 |
| --- | --- | --- |
| [surround.gif](surround.gif) | 실제 네 어안 스틸의 hard seam→feather→노출 gain→coverage→rectified layout 비교 | 5장·5초. 원본 시각·동기화 미확인, 동영상 입력 아님 |
| [adas.gif](adas.gif) | 생성한 앞차 출발 장면의 GT 박스·이벤트 규칙·동일 객체 연관 | 20장·약7.79초. 실제 도로 ADAS 성능 평가 아님 |
| [odometry.gif](odometry.gif) | KITTI Raw 0005 camera02 연속 영상과 ORB+essential matrix 이동 궤적 | 20장·약12.83초. 원본 frame1–119, arbitrary scale·loop closure 없음 |
| [detection.gif](detection.gif) | 같은 KITTI 연속 영상의 실제 NanoDet COCO80 2D 추론 | 20장·약12.94초. frame0–119, 픽셀 박스·confidence이며 metric 3D가 아님 |

![실제 4카메라 AVM 모드 비교](surround.gif)

![합성 앞차 출발 규칙의 실제 앱 실행](adas.gif)

![KITTI 실제 영상의 단안 ORB 이동 궤적](odometry.gif)

![KITTI 실제 영상의 NanoDet 예측](detection.gif)

각 같은 이름의 JSON에는 source index·원본 exact ns(있는 경우), native command, snapshot SHA256, 최종 GIF SHA256·크기·frame 수·duration·출처가 있습니다. GIF는1/100초 시간 양자화와 마지막 프레임 유지 시간 때문에 원본 구간과 재생 길이가 조금 다릅니다. AVM의 모드 비교는1fps로 표시한 스틸 비교입니다.

## 재현

별도 시스템 도구 `ffmpeg`와 [미디어 의존성](../../requirements-media.txt)의 Pillow가 필요합니다. 도구·데이터·모델은 자동으로 설치하지 않으며 기존 verified cache를 사용합니다. OS별 [빌드](../building.md)와 [입력 준비](../datasets.md)를 먼저 수행합니다.

```sh
python3 -m pip install -r requirements-media.txt
python3 python/capture_demos.py --case all --samples 20 --width 1100
# 다시 만들 때만 명시적으로 덮어쓰기
python3 python/capture_demos.py --case odometry --samples 20 --width 1100 --overwrite
```

Windows에서는 `--binary build/Release/vision_studio.exe`를 지정합니다. 임시 PPM은 ignored `.cache/demo-capture`에 저장하고 성공한 GIF·manifest 생성 후 해당 작업의 임시 프레임만 지웁니다. `--keep-frames`로 원본 캡처를 보존할 수 있습니다. 가중치가 없으면 검출 GIF를 RGB fallback으로 속여 기록하지 않고 실패합니다.

<a id="licenses"></a>

## 출처와 미디어별 조건

- **surround.gif:** Zhao Liang의 [surround-view-system-introduction 고정 revision](https://github.com/neozhaoliang/surround-view-system-introduction/tree/d7abb757203f608901b461eda4c6a5364e71d0d1)의 원본 이미지·보정값으로 Studio가 투영·블렌딩·UI 캡처했습니다. 원본 copyright2020 Zhao Liang, MIT. [원본 license 전문](../../third_party/notices/surround-view-system-introduction-LICENSE.txt)을 보존합니다. Studio의 UI·합성 코드는 copyright2026 Yoo Junho, [MIT](../../LICENSE)입니다.
- **adas.gif:** Studio가 생성한 합성 영상·GT geometry와 UI, copyright2026 Yoo Junho, [MIT](../../LICENSE)입니다.
- **odometry.gif·detection.gif:** [KITTI Dataset](https://www.cvlibs.net/datasets/kitti/)의2011_09_26_drive_0005 camera02에서 파생한 GIF로, **[Creative Commons Attribution-NonCommercial-ShareAlike3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)** 조건이 적용됩니다. 출처: Andreas Geiger, Philip Lenz, Christoph Stiller, Raquel Urtasun, *Vision meets Robotics: The KITTI Dataset*, IJRR2013. Studio는20개 시점 선택, VO 또는 NanoDet 추론, UI 표시, 크기 변경·palette/GIF 인코딩을 수행했습니다. 원 저자의 보증·동의를 암시하지 않습니다. Studio 소스 코드의 MIT와 이 파생 미디어의 조건은 별도입니다.

원본 데이터 archive·가중치는 Git에 포함하지 않습니다. CamVid·Redwood 원본이 보이는 캡처는 이 배포 미디어에 포함하지 않았습니다. [전체 third-party notices](../../THIRD_PARTY_NOTICES.md)와 dataset별 조건을 확인합니다.
