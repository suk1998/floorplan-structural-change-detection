# 배포와 운영

[English](DEPLOYMENT.en.md)

Repository: `suk1998/floorplan-structural-change-detection` · Branch: `main` · Main file path: **`deploy/streamlit_app.py`** · Python: **3.12**.

Cloud는 진입점 폴더의 `deploy/requirements.txt`를 통해 루트 requirements를 설치합니다. `packages.txt`의 Linux 라이브러리도 필요합니다. GPU·CUDA·Tesseract·외부 OCR 서비스는 기본 경로의 필수 조건이 아닙니다.

Streamlit Cloud 등록은 사용자가 수행합니다. 저장소·branch·진입점을 지정한 뒤 Advanced settings의 Python을 3.12로 선택합니다. 별도 API secret은 필요하지 않습니다. 공개 저장소라도 업로드 PDF가 GitHub에 추가되지는 않습니다.

처음 비교할 때 공식 모델을 내려받아 무결성을 검증합니다. cold start와 CPU OCR 시간이 걸릴 수 있으며 무료 Cloud 자원에서 대형 도면 처리량은 보장하지 않습니다. PDF는 서버 메모리와 임시 파일로 처리하고 원본 임시 파일은 분석 후 제거합니다. 로컬 OCR 관측 캐시와 runtime 모델 복사본은 서버 실행 파일이며 Git에 포함하지 않습니다. Cloud는 원격 서버이므로 민감 도면은 조직 정책에 맞는 로컬·비공개 환경에서 처리하세요.

업로드 상한은 파일당 100 MB이고 렌더링은 기존 4천만 픽셀 제한을 따릅니다. 두 PDF·다수 페이지·결과 이미지는 메모리를 사용하므로 작은 ROI와 필요한 페이지만 사용하세요. 정합 실패는 변경 없음과 구분합니다.

검증은 `.github/workflows/linux-cpu.yml`에서 재현합니다. 합성 PDF만 사용하고 원본 도면·정답·관측 캐시를 CI artifact에 올리지 않습니다. 실제 Cloud 계정 등록·서비스 URL·브라우저 시각 검토는 이 검증에 포함하지 않습니다.

공식 안내: [의존성](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), [배포 설정](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

CPU ?? ???? ?? ??? 2??? ?? Linux quota? ? ?? ?????. ?? ??? BLAS? ?????. ?? ? ?? ??? ?? ?? JSON?? ?? pool?CPU throttling?RSS? ?????. [??? ??](PERFORMANCE_2026-12-28.md).
