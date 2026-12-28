# Streamlit Cloud 의존성 설치 경로 수정

2026-12-28 · [English](DEPENDENCY_FIX_2026-12-28.en.md)

## 확인한 사실

오류 보고 시점의 원격 `main`은 루트 `requirements.txt`에 `threadpoolctl==3.6.0`을 포함했지만, 진입점 옆 `deploy/requirements.txt`에는 `-r ../requirements.txt`가 있었다. Community Cloud는 [진입점 폴더의 의존성 파일을 먼저 선택](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)하므로 선택 파일과 실제 의존성 목록이 다른 구조였다.

일반 pip의 requirements parser에서는 기존 상대 include가 저장소 루트와 `deploy` 양쪽 작업 디렉터리에서 모두 정상 해석되며 `threadpoolctl==3.6.0`을 포함하는 14개 직접 의존성을 반환했다. 따라서 상대 경로 자체가 모든 환경에서 잘못됐다고 단정하지 않는다. 실제 Cloud의 과거 설치 로그·실행 interpreter는 직접 수집하지 못했으므로, 파일 선택·재설치 누락·오래된 환경·잘못된 배포 설정 중 어느 경로였는지는 확정하지 않는다.

## 수정

- `deploy/requirements.txt` forwarding 파일을 제거하고 루트 `requirements.txt` 하나로 통일했다. 기존 14개 의존성의 버전과 범위는 모두 유지한다.
- README, 배포 문서와 CI 설치 명령을 `python -m pip install -r requirements.txt`로 통일했다.
- `deploy/environment_check.py`는 stdlib만 사용하는 시작 전 검사다. 선택되는 의존성 파일, `sys.executable`, Python 버전, 실제 설치된 threadpoolctl 버전과 import 위치를 확인한다. 검사 위치는 `__file__` 기준으로 정하므로 CWD의 상대 경로에 의존하지 않는다.
- `deploy/streamlit_app.py`가 분석 라이브러리를 불러오기 전에 검사를 실행한다. 누락·버전 불일치·우선순위를 가리는 의존성 파일은 명확한 오류로 보고한다. 실행 중 pip 설치, ImportError 무시, CPU 제한 비활성화는 하지 않는다.
- `python scripts/check_deployment.py`로 같은 Python의 설치 상태를 독립 확인할 수 있다. 시작 로그의 `FSCD deployment environment:`에서 `status: READY`, `selected_manifest: requirements.txt`, `installed_threadpoolctl: 3.6.0`을 확인한다.

CPU 최적화, 탐지 임계값, OCR 해상도, 관측·CTX·정합·Cooperative Fusion 계산과 UI·출력 형식은 변경하지 않았다. 새 시작 로그에 PDF 내용·원본 관측·비밀 환경변수는 포함하지 않는다.

## 검증 방식

새 가상환경에서 `numpy`와 `threadpoolctl`이 모두 없음을 확인한 뒤 루트 manifest를 설치한다. 기존 환경에 이미 설치된 패키지가 누락을 가리지 않도록 Linux CI도 독립적인 빈 venv에서 설치한다. stdlib 검사 자체는 외부 패키지가 전혀 없는 interpreter에서도 동작해야 한다.

회귀 검사에는 root 단일 manifest 선택, entrypoint manifest shadow 거부, missing/wrong-version 진단, 빈 interpreter의 재현, 저장소와 무관한 작업 디렉터리에서의 실제 Streamlit AppTest 시작을 포함한다. 기존 CPU/탐지·선택·ROI·PNG·CSV 검증도 유지한다. 과거 연구 산출물이나 입력 PDF를 설치·검증 자료로 GitHub에 추가하지 않는다.

검증 완료: numpy·threadpoolctl이 없는 Windows Python 3.12 venv에 기존 uv로 96개 패키지를 설치했으며 호환성 검사와 테스트 140개가 통과했다. Ubuntu 24.04 / Python 3.12의 별도 빈 venv에서도 루트 manifest의 pip 설치, pip check, root/deploy 양쪽 경로 검사, 테스트 140개, 실제 CPU OCR·공유 모델·프런트엔드·PNG·CSV·성능 진단과 HTTP health가 통과했다. [Linux 검증 실행](https://github.com/suk1998/floorplan-structural-change-detection/actions/runs/52254136129). 전체 `floorplan_change`, `backend`, `fscd_app.py`, 관측·연구 모듈은 기준 `4b09ce3`과 변경이 없다. 기존 보존 대상 연구 파일 66개도 SHA-256이 일치했다.

## Cloud에서 확인

Repository `suk1998/floorplan-structural-change-detection`, Branch `main`, Main file path `deploy/streamlit_app.py`, Python `3.12`를 유지한다. 새 의존성 빌드가 완료된 뒤 시작 로그를 확인한다. 기존 환경이 남으면 Manage app → Reboot를 실행한다. [공식 배포 안내](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)에 따르면 의존성 변경 반영에는 설치 시간이 필요하며, 브라우저 새로고침만으로 설치 상태를 검증할 수는 없다. Cloud 관리자 로그의 최종 확인은 별도이다.
