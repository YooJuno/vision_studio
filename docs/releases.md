# 데스크톱 릴리즈

[GitHub Releases](https://github.com/YooJuno/vision_studio/releases)에서 OS와 CPU에 맞는 파일 하나를 받은 뒤 전체를 풉니다. macOS 패키지에는 ad hoc 서명을 적용했습니다. Apple 공증과 Windows Authenticode 서명은 별도 설정입니다. 받은 파일은 같은 릴리즈의 `SHA256SUMS.txt`와 비교할 수 있습니다.

| 대상 | 패키지 | 실행 |
| --- | --- | --- |
| macOS15 이상, Apple Silicon | `*-macos-arm64.zip` | Finder에서 `Vision Studio.app` 열기 |
| macOS15 이상, Intel | `*-macos-x64.zip` | Finder에서 `Vision Studio.app` 열기 |
| Ubuntu24.04, x64 | `*-ubuntu24.04-x64.tar.gz` | 푼 폴더에서 `./vision_studio` 실행 |
| Windows x64 | `*-windows-x64.zip` | 푼 폴더의 `vision_studio.exe` 실행 |

OpenGL 3.2를 지원하는 그래픽 드라이버와 데스크톱 세션이 필요합니다. 최소 설치 Ubuntu에서는 `sudo apt install libgl1 libopengl0 libx11-6`으로 시스템 라이브러리를 설치합니다. Windows N의 경우 [Microsoft Media Feature Pack](https://support.microsoft.com/windows/media-feature-pack-for-windows-n-8622b390-4ce6-43c9-9b42-549e5328e407)이 필요할 수 있습니다. macOS에서 Gatekeeper가 첫 실행을 막는 경우 [Apple의 앱 열기 안내](https://support.apple.com/en-us/102445)를 참고합니다.

실행 파일, OpenGL 라이브러리, C++ 계산 모듈과 기본 Python 3.12 런타임이 들어 있습니다. 샘플 데이터와 모델 가중치는 앱의 Datasets/Models에서 선택해 설치합니다. PyTorch 의존 모델은 기본 의존성과 `requirements-models.txt`를 설치한 별도 Python 3.12 환경을 준비하고 `VISION_STUDIO_PYTHON`에 해당 인터프리터 경로를 지정하는 방식으로 사용할 수 있습니다.

앱은 설정·캐시·로그·지도를 사용자별 데이터 폴더에 씁니다. 압축을 푼 앱을 옮겨도 사용자 데이터는 같은 위치에 있습니다.

| OS | 사용자 데이터 |
| --- | --- |
| macOS | `~/Library/Application Support/Vision Studio` |
| Ubuntu | `$XDG_DATA_HOME/vision-studio`, 기본값 `~/.local/share/vision-studio` |
| Windows | `%LOCALAPPDATA%\Vision Studio` |

문제 확인이 필요하면 앱의 실행 파일에 `--runtime-check`를 넘깁니다. 별도 창을 띄우지 않고 Python worker, C++ 격자 갱신·경로 탐색, 데이터 카탈로그와 SceneSnapshot을 검사합니다.

## 자동 배포

[Desktop Release 워크플로](../.github/workflows/release.yml)를 수동 실행하면 테스트를 통과한 네 패키지가 Actions artifacts로 보관됩니다. `main`에 포함된 커밋의 `vX.Y.Z` 태그를 푸시하면 같은 검사를 거쳐 GitHub Release까지 게시합니다. CMake 프로젝트 버전과 태그 번호를 일치시킵니다. 릴리즈 노트는 GitHub 변경 내역과 설치 안내를 함께 사용합니다.

버전이 `0.1.1`인 경우 다음 명령을 사용합니다.

~~~sh
git tag -a v0.1.1 -m "Vision Studio 0.1.1"
git push origin refs/tags/v0.1.1
~~~

각 빌드는 고정 해시의 Python·기본 wheels로 CTest를 실행합니다. 완성 파일을 공백이 포함된 새 경로에 풀어 C++ 실행 파일과 두 Python 진입점을 검사합니다. Ubuntu에서는 Xvfb로 실제 OpenGL 프레임을 캡처하고, 별도 컨테이너에서 설치 안내에 적은 시스템 라이브러리만 추가해 런타임을 검사합니다. 네 패키지가 모두 통과해야 게시 작업이 열립니다. 게시 작업은 draft에 파일을 올리고 GitHub가 계산한 SHA-256을 다시 확인한 뒤 공개 상태로 전환합니다. 여기서 공개 상태는 저장소에 접근할 수 있는 사람에게 표시되는 상태를 뜻합니다.
