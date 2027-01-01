# FSCD — Floorplan Structural Change Detection
###건축 설계도면의 구조적 변경 탐지를 위한 컴퓨터 비전 기반 분석 시스템

[English](README.en.md) · [구조와 한계](docs/ARCHITECTURE.md) · [배포 안내](docs/DEPLOYMENT.md) · [검증 기록](docs/VALIDATION.md)

FSCD는 승인도(Reference)와 실시도(Target) 사이에서 발생한 건축 설계 변경을 자동으로 탐지하고, 변경 위치와 내용을 시각적·언어적으로 제공하는 시스템입니다.

단순한 픽셀 차이 비교를 넘어 PDF의 벡터 형상, 래스터 이미지, 문자, 건축 심볼 및 공간 경계로부터 추출한 관측 정보를 통합하여 객체 간 대응과 구조적 관계를 분석합니다.

## 주요 기능

- 도면 정합 및 기하학적 변경 탐지: 벽체, 개방부, 창호 등의 형상 차이 분석
- 문자 및 심볼 인식: Native PDF Text, OCR, 건축 심볼 라이브러리를 활용한 치수 및 표기 변경 탐지
- 공간 문맥 분석: 공간 경계와 객체 간 관계를 활용한 변경 위치 해석
- Cooperative Fusion: 서로 다른 관측 결과의 상호 보완, 객체 대응 및 변경 이벤트 통합
- 설명 가능한 변경 탐지: 관측 근거에 기반한 한글 변경 설명과 미확정 상태 관리
- 시각화 및 결과 출력: Reference–Target 연동 비교, 변경 영역 확대, PNG 및 CSV 내보내기

## 개발 방향

인간이 사전에 정의한 객체와 관계에만 의존하기보다, 도면에서 직접 관측한 정보를 바탕으로 객체와 관계를 구성하고 그 변화를 이해하는 것을 핵심 개발 방향으로 삼았습니다.

현재 공개 버전은 CPU 환경에서 실행 가능하며, 새로운 도면의 공간 해석과 구조적 변경 분류에 대한 일반화 검증은 추가적으로 필요합니다.

## 사용

PDF 업로드 → 양쪽 페이지 선택 → Reference 이해하기 → Target ROI 지정·확인 → 차이점 찾기 → 변경 선택·양쪽 확대 → Target PNG·6열 CSV 내보내기.

CSV 열은 번호, 공간, 변경 대상, 변경 유형, 변경 내용, 검증 상태입니다. 연구 통계와 상세 관측 근거는 접힌 상세 검토와 JSON에 보존합니다. 구조 변경 후보, 표기 변경 확인, 해석 미확정을 구분합니다. 공간 해석 실패로 기하 변경을 삭제하지 않습니다.

## 로컬 실행

Python **3.12**를 사용합니다.

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python scripts/check_deployment.py
python -m streamlit run deploy/streamlit_app.py
```

루트 `requirements.txt`는 기본 기하·UI 의존성과 `requirements-ppocr-research-cpu.txt`에 분리된 선택적 CPU PP-OCR 런타임을 함께 설치합니다. 기본 파이프라인은 OCR 없이도 기하 비교를 실행합니다. 첫 OCR 실행 시 고정 리비전·SHA-256의 공식 PP-OCRv6 모델(약 140 MB)을 다운로드합니다. 모델 다운로드에는 인터넷이 필요하지만 입력 PDF는 외부 OCR API로 보내지 않습니다. OCR 설치·모델 준비 또는 실행에 실패해도 기하 결과와 후보는 유지하고 문자 해석의 한계를 표시합니다.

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

업로드 PDF에서 기존 공간명·원형 심볼 인식, Unified Symbol Map, 경계·개방부·CTX·객체 관계를 실행 시점에 생성합니다. 저장된 연구 관측 파일을 필수 입력으로 사용하지 않습니다. 기존 관측기가 처리하지 못하는 스캔·프레임·모호한 경계에서는 미확정이 남으며 완전한 공간 이해를 보장하지 않습니다. [동적 관측 연결 기록](docs/RUNTIME_OBSERVATIONS_2026-12-27.md)을 참조하세요. 공개 템플릿만으로 원본 glyph 재검증을 할 수 없으면 기존 판독을 미확정으로 보존합니다. 새 검출기·온톨로지·동선 알고리즘을 추가하지 않았습니다.

## 검증

```sh
python -m unittest discover -s tests -p 'test_*.py'
python scripts/cloud_smoke.py
```

GitHub Actions는 Ubuntu 24.04 / Python 3.12 / CPU에서 의존성 설치, pip check, 테스트, 새 합성 PDF의 실제 OCR·Fusion·PNG·CSV, Streamlit HTTP 상태를 검증합니다. 합성 입력 검증은 실제 건물 도면의 탐지 정확도 평가를 뜻하지 않습니다. 브라우저 화면과 사용자의 최종 검토는 별도이며 프로젝트 완료로 처리하지 않습니다.

## Streamlit UI Address
https://floorplan-structural-change-detection.streamlit.app/

테스트를 위해서는 승인설계도와 실 설계도 쌍이 필요합니다. 

<img width="787" height="875" alt="stream01" src="https://github.com/user-attachments/assets/531c6a21-ff7e-4182-b130-a427b029c5ac" />
<img width="755" height="911" alt="stream02" src="https://github.com/user-attachments/assets/d9c42790-91a2-4537-aa7e-83ab818e5644" />
<img width="762" height="968" alt="stream03" src="https://github.com/user-attachments/assets/a384713f-22cf-46c3-a3f4-fb822a0b6200" />
<img width="766" height="932" alt="stream04" src="https://github.com/user-attachments/assets/be5a460d-c955-4422-aaa2-cb14beea9afe" />




단계별 CPU 계측과 실행 효율의 실제 결과·한계는 [2026-12-28 성능 보고서](docs/PERFORMANCE_2026-12-28.md)를 참조하세요.
