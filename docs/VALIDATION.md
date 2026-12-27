# 배포 검증 기록

[English](VALIDATION.en.md)

2026-12-26. [Ubuntu CPU 검증 실행](https://github.com/suk1998/floorplan-structural-change-detection/actions/runs/51960556978)에서 의존성 설치·pip check·테스트 115개·실제 OCR/Fusion·PNG/CSV·HTTP health가 통과했다. Ubuntu 24.04 / Python 3.12.16 / GPU 비사용 환경이다.

별도의 깨끗한 Windows Python 3.12.9 환경에도 같은 requirements를 설치하여 pip check, 테스트 115개, 실제 CPU OCR과 같은 출력 검증, 로컬 HTTP health를 통과했다.

새 합성 벡터 PDF 두 개와 비기본 ROI를 사용했다. 업로드 위젯 경계에는 공식 UploadedFile 객체를 주입하고 PDF 파싱·정합·차분·OCR·Fusion·렌더링은 실제 실행했다. 완료된 실험 탐지 결과 로더 호출은 금지했다. 원본 도면·정답·실험 캐시를 사용하지 않았고 OCR은 `LOCAL_CPU_INFERENCE`였다. 기하 영역 2개와 대표 이벤트 2개를 생성하고 번호 선택, ROI 수정 시 결과 무효화, Target PNG, 6열 CSV, 상세 JSON을 확인했다.

초기 검증에서 로컬 설치 상태와 다른 OpenCV를 고정하여 PaddleX 의존성 충돌이 발견됐다. `numpy 1.26.4`, `opencv-contrib-python 4.10.0.84`, `scipy 1.15.3`으로 해결했다. 원본 픽셀이 제거된 공개 템플릿에서 glyph 재검증이 중단되던 경로는 미확정 보존으로 처리했다. 점수·임계값·기하 판정 규칙은 변경하지 않았다.

JavaScript VM 테스트는 ROI 좌표·이동·크기 변경·지우기, 양쪽 동일 번호·선택·공통 확대·이동 연동을 검사한다. 브라우저 DOM·OS 파일 선택창의 시각 검증과 실제 Streamlit Cloud 서비스 등록은 이 검증에 포함하지 않는다.

공개 파일은 원본 PDF·이미지·정답 엑셀·실험 결과·OCR 캐시·모델·개인정보를 제외했다. 기존 공개 심볼 라이브러리 두 개는 원본 좌표·Crop·관측 ID가 없는 정규화 실행 템플릿이다. 로컬 연구 원본은 공개 배포 트리와 분리하여 보존했다. 기존 공간 자산을 배포하지 않으므로 공간 귀속 설명은 제한되며, 합성 검증을 실도면 탐지 정확도로 보고하지 않는다. 사용자 최종 검토는 계속 별도다.

2026-12-27: [Runtime observation update / 동적 관측 연결](RUNTIME_OBSERVATIONS_2026-12-27.md).
