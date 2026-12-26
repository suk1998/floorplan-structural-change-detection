# FSCD — 도면 변경 비교

[English](README.en.md) · [구조와 한계](docs/ARCHITECTURE.md) · [배포 안내](docs/DEPLOYMENT.md) · [검증 기록](docs/VALIDATION.md)

승인도(Reference)와 실시도(Target) PDF의 기하·문자 차이를 비교하고 원본 도면 위에 같은 변경 번호와 한글 설명을 표시하는 Streamlit 앱입니다.

## 사용

PDF 업로드 → 양쪽 페이지 선택 → Reference 이해하기 → Target ROI 지정·확인 → 차이점 찾기 → 변경 선택·양쪽 확대 → Target PNG·6열 CSV 내보내기.

CSV 열은 번호, 공간, 변경 대상, 변경 유형, 변경 내용, 검증 상태입니다. 연구 통계와 상세 관측 근거는 접힌 상세 검토와 JSON에 보존합니다. 구조 변경 후보, 표기 변경 확인, 해석 미확정을 구분합니다. 공간 해석 실패로 기하 변경을 삭제하지 않습니다.

## 로컬 실행

Python **3.12**를 사용합니다.

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r deploy/requirements.txt
python -m streamlit run deploy/streamlit_app.py
```

첫 비교 시 고정 리비전·SHA-256의 공식 PP-OCRv6 CPU 모델(약 140 MB)을 다운로드합니다. 모델 다운로드에는 인터넷이 필요합니다. 입력 PDF는 외부 OCR API로 보내지 않습니다. 모델 준비에 실패해도 기하 비교는 유지하고 문자 해석의 한계를 표시합니다.

## Streamlit Community Cloud 설정

| 항목 | 값 |
|---|---|
| Repository | `suk1998/floorplan-structural-change-detection` |
| Branch | `main` |
| Main file path | `deploy/streamlit_app.py` |
| Python version | `3.12` |

Cloud 등록은 사용자가 직접 진행합니다. 공개 범위는 변경하지 않습니다. Python 버전은 Advanced settings에서 선택하세요.

## 공개본의 범위

원본 도면, 정답 이미지·엑셀, 연구 중간 결과, CTX/Unified Map 실험 파일, OCR 캐시, 모델 가중치와 개인정보를 포함하지 않습니다. 필요한 재사용 코드와 좌표·원본 Crop·관측 ID를 제거한 기존 공개 심볼 템플릿만 포함합니다.

특정 도면의 저장된 공간 관측이 없으면 CTX·공간명 귀속 설명은 제한됩니다. 새 PDF에 대해 기하·OCR·원본 벡터 비교는 실행하지만 완전한 공간 이해를 보장하지 않습니다. 공개 템플릿만으로 원본 glyph 재검증을 할 수 없으면 기존 판독을 미확정으로 보존합니다. 새 검출기·온톨로지·동선 알고리즘을 추가하지 않았습니다.

## 검증

```sh
python -m unittest discover -s tests -p 'test_*.py'
python scripts/cloud_smoke.py
```

GitHub Actions는 Ubuntu 24.04 / Python 3.12 / CPU에서 의존성 설치, pip check, 테스트, 새 합성 PDF의 실제 OCR·Fusion·PNG·CSV, Streamlit HTTP 상태를 검증합니다. 합성 입력 검증은 실제 건물 도면의 탐지 정확도 평가를 뜻하지 않습니다. 브라우저 화면과 사용자의 최종 검토는 별도이며 프로젝트 완료로 처리하지 않습니다.

Streamlit UI Address:
https://floorplan-structural-change-detection.streamlit.app/
테스트를 위해서는 승인설계도와 실 설계도 쌍이 필요합니다. 

<img width="787" height="875" alt="stream01" src="https://github.com/user-attachments/assets/531c6a21-ff7e-4182-b130-a427b029c5ac" />
<img width="755" height="911" alt="stream02" src="https://github.com/user-attachments/assets/d9c42790-91a2-4537-aa7e-83ab818e5644" />
<img width="762" height="968" alt="stream03" src="https://github.com/user-attachments/assets/a384713f-22cf-46c3-a3f4-fb822a0b6200" />
<img width="766" height="932" alt="stream04" src="https://github.com/user-attachments/assets/be5a460d-c955-4422-aaa2-cb14beea9afe" />



