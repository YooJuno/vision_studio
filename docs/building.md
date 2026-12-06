# 빌드와 실행

이 문서는 소스에서 실행하는 개발용 빌드를 설명한다. 렌더러는 OpenGL이고, Python의 OpenCV·NumPy는 영상 읽기와 VO 기준선을 처리한다. CMake를 구성할 때 지정한 Python 실행 파일을 사용한다.

## Ubuntu

Ubuntu 24.04는 CI 대상이다.

~~~sh
sudo apt update
sudo apt install cmake g++ libglfw3-dev libglew-dev nlohmann-json3-dev python3-venv
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/vision_studio --demo
~~~

GUI가 없는 환경의 시작 확인에는 Xvfb를 사용할 수 있다.

~~~sh
sudo apt install xvfb libgl1-mesa-dri
mkdir -p .cache
xvfb-run -a ./build/vision_studio --demo --screenshot .cache/startup.ppm --quit-after 100
~~~

소프트웨어 Mesa/Xvfb 결과는 실제 GPU의 성능 측정값으로 사용하지 않는다.

카메라와 지도 미리보기의 texture 격리 검사는 디스플레이가 있는 환경에서 `./build/renderer_slots_test`, headless Linux에서는 `xvfb-run -a ./build/renderer_slots_test`로 실행한다. 자동 CTest와 별도로 실제 OpenGL context를 사용한다.

## macOS

Homebrew와 C++ 빌드 도구가 설치된 환경을 사용한다.

~~~sh
brew install cmake glfw glew nlohmann-json
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/vision_studio --demo
~~~

macOS의 OpenGL 지원 범위에 맞춰 OpenGL 3.2 코어 프로파일과 GLSL 150을 사용한다. 향후 다른 GPU API를 평가할 때도 입력·좌표계·알고리즘 결과는 유지하고 렌더러 계층을 교체하는 구조를 따른다.

## Windows

Visual Studio의 C++ 데스크톱 빌드 도구, CMake, Git, Python이 필요하다. PowerShell에서 저장소 루트를 작업 디렉터리로 사용한다.

vcpkg는 프로젝트 밖의 형제 디렉터리에 둔다. 이 문서와 manifest의 baseline은 같은 커밋을 사용한다.

~~~powershell
git clone https://github.com/microsoft/vcpkg.git ..\vcpkg
git -C ..\vcpkg checkout 0e54c56a29db185d784a3afeb864b8ca822c1866
& ..\vcpkg\bootstrap-vcpkg.bat -disableMetrics
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
$studioPython = (Resolve-Path .\.venv\Scripts\python.exe).Path
$studioVcpkg = (Resolve-Path ..\vcpkg).Path
cmake -S . -B build -A x64 "-DCMAKE_TOOLCHAIN_FILE=$studioVcpkg/scripts/buildsystems/vcpkg.cmake" "-DPython3_EXECUTABLE=$studioPython"
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
& .\build\Release\vision_studio.exe --demo
~~~

이미 vcpkg를 설치했다면 해당 경로를 사용할 수 있다. 프로젝트 manifest에 GLFW, GLEW, nlohmann-json과 baseline이 정의되어 있다. CMake의 vcpkg toolchain이 필요한 패키지를 설치한다.

## 카메라 입력

새 영상 도구·지도 기능은 [Scene / maps 안내](workbench.md)에 정리했다. `--view motion|quality|stereo`, `--tracker2d kalman_iou`, `--map-rgbd PATH --map-frames 4 --localize-frame 4`, `--nav-demo`로 같은 화면을 재현한다. GIF를 만들 때만 별도 `ffmpeg`와 [requirements-media.txt](../requirements-media.txt)가 필요하다.

**Open file...** 또는 **Open folder...**로 입력을 선택한다. macOS와 Linux에서는 앱 안의 선택 창에서 폴더로 이동한 뒤 **Choose this folder**를 누른다. 앱으로 파일이나 폴더를 끌어오거나, 경로를 붙여 넣고 Enter 또는 **Open path**를 눌러도 된다. 다음 구성이 지원 대상이다.

- OpenCV가 디코딩할 수 있는 동영상
- PNG, JPEG, BMP, TIFF 이미지 한 장 또는 순서대로 정렬된 폴더
- KITTI의 image_2 또는 image_02/data 형태
- 카메라 보정값과 동일한 해상도의 왜곡 제거 핀홀 영상

프레임별 실제 타임스탬프가 없는 동영상은 일정 프레임률이라는 가정으로 시간을 구성한다. 실제 시간 정보와 가정한 시간 정보는 메타데이터에서 구분한다.

## 진단용 캡처

~~~sh
./build/vision_studio --demo --screenshot .cache/startup.ppm --quit-after 100
~~~

PPM은 실제 프레임버퍼 캡처다. 합성 예제를 캡처했다면 합성 장면과 정답 박스라는 출처를 유지한다. 사진처럼 보이는 목업이나 모델 미실행 상태를 실제 검출 결과로 바꾸어 설명하지 않는다.

모델별·데이터셋별 캡처 명령과 PNG 변환은 [화면별 재현 가이드](screenshots.md)에 있다. `--quit-after`는 요청한 입력·처리 작업이 준비된 화면의 반복 횟수이며 초 단위 시간이 아니다.

## 명령줄 VO 실행

4카메라 AVM은 `--download-dataset surround_avm_example --view surround`로 열 수 있다. 보정·입력 manifest·합성 방식·캡처 명령은 [서라운드뷰 문서](surround-view.md)에 있다.

~~~sh
.venv/bin/python python/run_vo.py --input demo --scenario drive --algorithm orb_vo --output runs/orb-demo --evaluate-demo --preview .cache/orb-preview.png
.venv/bin/python python/run_vo.py --input /path/to/camera-sequence --algorithm klt_vo --output runs/klt-sequence
~~~

출력 경로는 새 디렉터리를 지정한다. 실행 결과는 native arbitrary 단위의 TUM 궤적과 run.json에 남긴다. 합성 정답을 이용한 평가는 별도의 오프라인 정렬 결과이며 원본 VO의 스케일을 바꾸지 않는다.

합성 시나리오 이름은 drive, lead_departure, rear_approach다. 후방 접근 예제의 객체는 전방 카메라 시야 밖에 있을 수 있다. 3D 공간에 제공된 정답 트랙을 보여주는 것이며, 전방 영상에서 후방 차량을 검출했다는 뜻이 아니다.

## 선택형 분할 모델

PPHumanSeg는 기본 OpenCV DNN CPU 경로를 사용한다.

~~~sh
.venv/bin/python python/setup_segmentation.py --model pphumanseg
~~~

DeepLabV3 MobileNetV3는 호환되는 PyTorch·torchvision 환경을 별도로 설치한 뒤 사용한다. 운영체제별 설치 명령은 [PyTorch 공식 안내](https://pytorch.org/get-started/locally/)를 따른다.

~~~sh
.venv/bin/python python/setup_segmentation.py --model deeplabv3_mobilenet
~~~

가중치는 저장소에 커밋하지 않는다. 설치기는 공식 원본과 고정된 해시를 확인하며, 실제 실행 provider를 결과에 기록한다. 도로·차선 인식이 필요한 경우 해당 클래스를 가진 별도 학습 모델이 필요하다.
