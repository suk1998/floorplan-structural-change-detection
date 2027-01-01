# 배포와 운영

[English](DEPLOYMENT.en.md)

Repository: `suk1998/floorplan-structural-change-detection` · Branch: `main` · Main file path: **`deploy/streamlit_app.py`** · Python: **3.12**.

Cloud 설치 진입 파일은 루트 `requirements.txt` 하나이며, 기본 기하·UI 의존성과 `requirements-ppocr-research-cpu.txt`의 선택적 CPU PP-OCR 런타임을 분리해 명시합니다. 루트 manifest가 OCR 파일을 포함하므로 공식 Cloud 설치는 OCR 기능을 계속 제공합니다. 진입점 폴더의 forwarding 의존성 파일은 유지하지 않습니다. `threadpoolctl==3.6.0`을 포함한 기존 버전 고정과 `packages.txt`의 Linux 라이브러리는 그대로 필요합니다. GPU·CUDA·Tesseract·외부 OCR 서비스는 필수 조건이 아닙니다.

설치는 저장소 루트에서 `python -m pip install -r requirements.txt`로 수행하고, `python scripts/check_deployment.py`로 해당 Python의 설치 상태를 확인합니다. 앱 시작 시에도 같은 검사를 먼저 실행하며 실제 interpreter, 선택된 manifest, 설치 버전과 모듈 경로를 Cloud 로그에 남깁니다. 실행 중 자동 pip 설치나 CPU 제한을 건너뛰는 fallback은 사용하지 않습니다.

`threadpoolctl` 오류가 지속되면 Cloud 설치 로그의 선택 파일이 루트 `requirements.txt`인지, Repository·Branch·Main file path가 위 설정과 같은지 확인합니다. 새 커밋의 의존성 재설치가 끝난 뒤에도 기존 환경이 남아 있으면 Manage app에서 Reboot합니다. 브라우저 새로고침만으로 Python 의존성이 다시 설치되지는 않습니다. [의존성 수정 기록](DEPENDENCY_FIX_2026-12-28.md).

Streamlit Cloud 등록은 사용자가 수행합니다. 저장소·branch·진입점을 지정한 뒤 Advanced settings의 Python을 3.12로 선택합니다. 별도 API secret은 필요하지 않습니다. 공개 저장소라도 업로드 PDF가 GitHub에 추가되지는 않습니다.

첫 OCR 실행 시 공식 모델을 내려받아 무결성을 검증합니다. OCR 패키지·모델 또는 추론이 사용 불가능하면 문자 해석만 제한하고 기존 기하 결과와 후보는 유지합니다. cold start와 CPU OCR 시간이 걸릴 수 있으며 무료 Cloud 자원에서 대형 도면 처리량은 보장하지 않습니다. PDF는 서버 메모리와 임시 파일로 처리하고 원본 임시 파일은 분석 후 제거합니다. 로컬 OCR 관측 캐시와 runtime 모델 복사본은 서버 실행 파일이며 Git에 포함하지 않습니다. Cloud는 원격 서버이므로 민감 도면은 조직 정책에 맞는 로컬·비공개 환경에서 처리하세요.

업로드 상한은 파일당 100 MB이고 렌더링은 기존 4천만 픽셀 제한을 따릅니다. 두 PDF·다수 페이지·결과 이미지는 메모리를 사용하므로 작은 ROI와 필요한 페이지만 사용하세요. 정합 실패는 변경 없음과 구분합니다.

검증은 `.github/workflows/linux-cpu.yml`에서 재현합니다. 합성 PDF만 사용하고 원본 도면·정답·관측 캐시를 CI artifact에 올리지 않습니다. 실제 Cloud 계정 등록·서비스 URL·브라우저 시각 검토는 이 검증에 포함하지 않습니다.

공식 안내: [의존성](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), [배포 설정](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

CPU 작업 스레드의 기본 상한은 2개이며 작은 Linux quota는 더 낮게 적용합니다. 이미 로드된 BLAS도 제한합니다. 배포 후 상세 검토의 성능 진단 JSON에서 실제 pool·CPU throttling·RSS를 확인하세요. [실측과 제약](PERFORMANCE_2026-12-28.md).
