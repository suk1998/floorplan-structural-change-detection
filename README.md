# 건축물 ROI 변경 비교

**최신 전체 기술 기록:** [FSCD 전체 기술 구현 및 연구 보고서](docs/FSCD_COMPLETE_TECHNICAL_REPORT_2026-12-03.md).
입력·좌표·정합부터 심볼 라이브러리, 통합 맵, 국소 기하 탐색 및 정규화까지의 구현·결과·한계와 재현 방법을 정리했습니다.

**공개 배포 안내:** 실행용 [공간명](ontology/public/space_symbol_library.json)·[원형](ontology/public/circular_symbol_library.json) 정규화 템플릿을 포함합니다.
원본 PDF·Crop·좌표가 포함된 심볼 JSON/개별 실험 결과·과거 상세 문서·모델은 로컬에 보존하고 Git에서 제외합니다.
아래의 과거 실험 링크 중 일부는 비동봉 로컬 자료입니다. 공개본만으로 가능한 실행과 재현 제한은 위 종합 보고서의 16~18절을 참조하세요.
변경 관련 회귀 65개는 통과했으며, 공개본 전체 회귀에는 기존 의존성 감사 실패 1건과 비배포 자료 관련 SKIP 12건이 있습니다. [검증 기록](publication_validation.json)을 참조하세요.

Target에서 **대상 건축물의 외곽을 ROI로 선택한 뒤**, 공통 부분을 기준으로 정렬하고 ROI 안의 추가·삭제만 원본 Target에 표시합니다. ROI 밖의 표제란·외부 치수선·다른 도면은 검출하지 않습니다. ROI 안에 포함된 문자·기호는 비교합니다.

전체 진행 경위와 공간명 심볼 실험·온톨로지 연결 검토는 [개발 및 연구 기록](docs/FSCD_PROJECT_PROGRESS_AND_SPACE_SYMBOLS_2026-12-02.md)을 참조하세요.

### 연구용 복합 기하 관계 분석

[Composite Geometric Pattern Analysis v1](floorplan_change/composite_geometry.py)은 기존 Canonicalization 1.1을 변경하지 않고 36개 Anchor·108개 범위의 정규화 기하 사이 관계를 관측합니다.
61,293개 Node와 111,044개 국소 관계를 보존하고, 원호–선분/사각형 경계와 평행 rail·frame의 상대 특징을 기록합니다.
기존에는 누락됐던 사각형 표현의 문짝 지지는 확인했지만, 작은 원호의 조합 폭증은 해결하지 못했습니다.
61,576개 대안을 9,087개 family 아래서 공유 참조하는 것은 무손실 표현이며 객체 후보를 정확하게 축소했다는 뜻이 아닙니다.
직접 관련 회귀 50개와 기존 파일 3,156개의 해시 불변성을 확인했습니다. 객체 정답률·Grounding·변경 탐지·고객 UI는 이번 연구 범위가 아닙니다.
수치와 한계는 [전체 보고서 15.7절](docs/FSCD_COMPLETE_TECHNICAL_REPORT_2026-12-03.md#157-복합-기하-관계-분석-v1)에 정리했습니다. 원본 좌표가 포함된 상세 보고서와 결과 이미지는 계속 공개 제외합니다.

후속 [Scale-aware Discrimination v1.1](floorplan_change/scale_aware_geometry.py)은 같은 가설을 유지하면서 상대 접촉과 네 가지 결합 끝점 대응을 비교합니다.
사전 고정한 7개 τ의 sensitivity study에서 표시용 조건의 radial 관계 유지 수는 57,691개 중 48개였고, 고유 지지 23개를 육안 검토했습니다.
이는 객체 정확도나 확정된 운영 임계값이 아닙니다. 더 엄격한 조건에서는 유효 지지도 탈락하고, 같은 원호의 복수 경계 대안도 남습니다.
관련 회귀 60개와 64,802개 기존 파일의 불변성을 확인했습니다. [전체 보고서 15.8절](docs/FSCD_COMPLETE_TECHNICAL_REPORT_2026-12-03.md#158-크기-기반-복합-기하-판별-v11)을 참조하세요.

## 실행

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

UI는 CPU Raster와 로컬 PP-OCRv6, PDF의 PyMuPDF 텍스트 추출, 기존 Evidence 결합·검증 및 온톨로지 해석을 연결합니다.
PP-OCR 실행에는
`python -m pip install -r requirements-ppocr-research-cpu.txt`를 사용합니다.
PP-OCRv6 경로는 PaddleOCR 3.x의 `predict()` API와 로컬 모델 가중치를 요구합니다.
PaddleOCR 2.x는 기본 PP-OCRv4로 대체하지 않고 호환성 오류 상태로 안내합니다.
로컬 기본 진입점은 모델이 없으면 자동 다운로드하지 않습니다. Cloud 전용 진입점의 명시적 모델 설치는 아래와 같습니다.
검증되지 않은 정합에서는 기존 Raster 결과만 표시합니다. Geometry·Native Vector 협력은 연구용입니다.
생성형 OCR은 사용하지 않습니다.
별도 `run_roi_ocr()`는 선택적으로 `pytesseract`와 로컬 Tesseract를 사용하며
PP-OCR과는 다른 경로입니다.

### Streamlit Community Cloud 배포 준비

**현재 상태:** 로그인과 PyMuPDF 라이선스 결정을 보류하여 준비 코드만 공개합니다. Cloud 앱 생성·실제 서버 배포는 하지 않았습니다.

- 저장소: `suk1998/floorplan-structural-change-detection`, 브랜치: `main`.
- Main file path: `deploy/streamlit_app.py`, Advanced settings의 Python: **3.12**.
- Cloud는 진입점 옆 [전용 의존성](deploy/requirements.txt)을 사용합니다. 기본 Raster 의존성과 분리하고 PaddleOCR/Paddle/PaddleX/Streamlit 버전을 고정합니다.
- PaddleX가 요구하는 `opencv-contrib-python`만 설치하여 `opencv-python`과의 중복 설치를 피합니다. Linux 공유 라이브러리는 [packages.txt](packages.txt)에 있습니다.
- 최초 실행 시 [모델 준비 코드](floorplan_change/cloud_deployment.py)가 공식 Hugging Face의 고정 revision에서 기존 v6 모델 파일 6개(합계 약 133 MiB)를 다운로드합니다. 크기와 SHA-256을 모두 검증한 뒤 모델별 디렉터리를 원자적으로 설치합니다. 기존 로컬 모델과 공식 파일의 해시 일치를 확인했습니다.
- 정상 모델은 프로세스에서 한 번 검증하여 재사용합니다. 불완전·손상 모델이나 네트워크 오류는 화면과 로그에 표시하고 중단합니다. 기존 모델은 덮어쓰지 않습니다. 모델 준비 상태 캐시는 가중치 경로·비교 잠금만 공유하며 OCR reader 자체는 기존처럼 비교마다 생성합니다.
- Cloud에서는 비교를 프로세스당 한 건씩 실행하고 업로드 렌더의 전역 `st.cache_data`를 사용하지 않습니다. 파일·결과는 세션 상태와 처리 메모리에 남을 수 있습니다. 영구 저장소로 업로드를 쓰지는 않지만 플랫폼의 보존·보안 정책까지 보장하지 않습니다.
- 파일당 업로드 상한은 **20 MB**입니다. 비공개 프로젝트 샘플 옵션은 숨깁니다. 알고리즘·렌더 배율·인식 임계값·연구 UI는 변경하지 않습니다.
- 업로드는 **미국의 Streamlit 서버**에서 처리됩니다. 기밀·개인정보가 포함된 도면은 업로드하지 마세요. OCR은 서버의 CPU에서 실행하며 외부 OCR API로 도면을 전송하지 않습니다. 기존 v6 인식 모델은 영어·중국어 중심으로 한글 판독을 보장하지 않습니다.
- 모델 저장 용량은 추론 RAM 사용량이 아닙니다. 실제 Cloud 빌드·자원 적합성·합성 입력 OCR 실행은 배포 후 별도 검증해야 하며, UI 표시만으로 OCR 성공을 주장하지 않습니다.
- Secrets가 필요하면 Cloud 설정에 입력하며 `**/.streamlit/secrets.toml`은 Git에서 제외합니다. 현재 공개 모델 다운로드에는 토큰이 필요하지 않습니다.

모델 출처와 라이선스 표기:
[검출 모델](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det/tree/8e0f56fb2ef86b461d99cfc7ac5c137738985f61),
[인식 모델](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec/tree/e5a92bcbc5cc1b494628e458d267778f0704fd7c).
두 공식 모델 카드의 라이선스는 Apache-2.0입니다. 가중치를 이 저장소에 재배포하지 않습니다.
이는 전체 앱의 라이선스 검토를 대신하지 않습니다. 특히 기존 PyMuPDF는 [AGPL/상용 이중 라이선스](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright)이며 [제작사의 서버 앱 안내](https://artifex.com/licensing)에 따른 소스 제공 등 적용 조건을 확인해야 합니다. 저장소 공개 자체는 라이선스 부여가 아니며 이 변경은 프로젝트 라이선스를 임의로 지정하지 않습니다.

로컬에서 Cloud 구성을 점검하려면 별도 Python 3.12 환경에 `deploy\requirements.txt`를 설치하고 저장소 루트에서 `python -m streamlit run deploy\streamlit_app.py`를 실행합니다. 기본 로컬 실행은 계속 `app.py`를 사용합니다.

배포 준비 검증(기존 공개 검증 기록과 별도):

- `python -m unittest tests.test_cloud_deployment tests.test_ui tests.test_stage10_customer -q`: 모델 설치·실패 보존·Cloud 초기 화면과 실제 업로드 렌더·기존 UI 및 고객 파이프라인 관련 **28개 테스트 통과**.
- Windows/Python 3.12에서 비공개 도면 없이 공식 모델 6개 파일을 새 임시 폴더에 실제 다운로드·검증하고, 기존 설정의 CPU OCR로 합성 이미지 `WD 2` 판독을 확인했습니다. 임시 모델은 정리했습니다.
- Linux/Python 3.12 wheel 대상으로 의존성 dry-run 해결을 확인했습니다. 단, 실행 호스트가 Windows라 환경 마커 검증까지 Linux에서 완료한 것은 아닙니다.
- 실제 Linux 설치·Cloud 빌드·Cloud 메모리·다중 사용자 부하·원격 OCR은 미검증입니다. 기존 전체 테스트의 알려진 실패 1건을 이번에 해결했다고 주장하지 않습니다.

왼쪽 메뉴에서 Ref와 Target에 PNG/JPEG/BMP/TIFF 또는 PDF를 선택합니다. 두 도면을 나란히 확인하고 Target의 ROI를 선택한 후 **Compare**를 누릅니다. 같은 화면에 비교 결과와 변경 목록이 나타납니다. ROI를 다시 바꾸려면 **비교 영역 다시 선택**을 누릅니다. ROI를 선택하지 않으면 비교할 수 없습니다. PDF는 각 페이지를 선택할 수 있습니다. 샘플도 고정 ROI를 자동 적용하지 않습니다.

PDF 입력에서는 Ref와 Target 페이지를 각각 선택합니다. 한 번의 Compare는 선택한 페이지 한 쌍만 처리하며, 다른 페이지 쌍을 비교하려면 페이지를 바꾸고 해당 Target 페이지의 ROI를 다시 지정합니다. ROI와 결과는 페이지 쌍별로 유지됩니다.

샘플 원본 PDF는 `source_drawings/`에 보관합니다. UI의 샘플 입력과 PDF 페이지 변환 스크립트가 이 폴더를 사용합니다.

1. Target에서 건축물을 포함하는 사각형을 드래그합니다. 영역 안을 드래그하면 이동하고 모서리를 드래그하면 크기가 바뀝니다.
2. 밝게 남은 부분이 비교 대상입니다. 외벽과 변경될 수 있는 가장자리를 포함하고 바깥 주석을 제외하세요.
3. **선택 지우기**와 확대 기능을 사용할 수 있습니다. ROI 편집을 시작하면 이전 비교 결과가 무효화됩니다.

ROI는 Target 파일·페이지별로 관리합니다. 다른 페이지에는 이전 영역을 복사하지 않으며, 선택 범위 내의 이전 페이지로 돌아가면 그 페이지의 ROI와 유효한 결과를 다시 볼 수 있습니다. Reference 또는 Target 파일을 바꾸면 ROI와 결과를 초기화합니다. Reference 페이지만 바꾸면 ROI를 유지하고 결과를 무효화합니다. 영역 선택은 사용자가 지정하는 방식이며 건축물 의미를 자동 추정하지 않습니다.

고객 UI는 양쪽 PDF를 2배로 렌더링하고 기본 비교 설정과 자동 정렬을 사용합니다. 정렬에 필요한 공통 근거가 부족하면 비교를 중단합니다. 비교 파라미터를 변경해야 하는 경우 CLI를 사용할 수 있습니다.

Stage 03의 입력 프레임은 원본 바이트의 SHA-256, 역할, 페이지 및 렌더링 정보를 기록합니다. PDF는 선택 페이지를 메모리에서 렌더링하며, CLI/UI 페이지 번호는 1부터 시작하고 프레임의 `page_index`는 0부터 시작합니다. 이미지 입력의 `page_index`와 `render_scale`은 `null`입니다. PDF `rotation`은 선택 페이지의 회전 값이며 이미지의 `rotation=0`은 애플리케이션이 별도 회전을 적용하지 않았다는 뜻입니다. 원본 배열은 읽기 전용 BGR입니다.

자동 평면 ROI는 아직 구현·검증되지 않았습니다. 자동 영역을 신뢰할 수 없는 현재 상태에서는 비교를 중단하고 수동 ROI를 요구하며, 전체 페이지를 평면 영역으로 자동 간주하지 않습니다. 이 동작은 Stage 02의 ROI 미지정 시 자동 평면 범위 목표를 아직 충족하지 않습니다.

- 통합 결과는 Reference 파랑, Target 빨강으로 표시하며, 도면과 목록에는 번호와 설명을 표시합니다. 검증 상태와 위치 상태는 CSV에 보존합니다.
- 현재 목록에 표시된 최대 50개 후보를 양쪽 도면에 번호로 표시합니다. 번호 또는 목록을 선택하면 후보와 주변 도면을 양쪽에 보여주고 해당 위치에 같은 번호와 테두리를 표시합니다. 테두리는 후보 영역이며 투영된 위치는 실제 객체를 관측했다는 뜻이 아닙니다. 의미 해석이 충분하지 않은 경우 확인되지 않은 객체나 변경 내용을 만들어내지 않습니다.
- Raster만 실행된 경우에도 실제 픽셀 차이를 검토 후보로 표시합니다. Reference의 투영 위치는 정합으로 계산한 추정 위치이며, 정합이 미검증이면 틀릴 수 있습니다.
- 전체 확정·검토 후보는 원본 Target 해상도 PNG와 UTF-8 CSV로 저장합니다. 후보가 밀집하면 전체 PNG의 번호가 겹칠 수 있습니다. 제외 후보는 목록에 표시하지 않지만 근거는 유지합니다.
- 입력 또는 페이지를 바꾸면 이전 결과가 무효화됩니다.
- Ref와 겹치지 않는 Target 영역은 비교 불가 영역으로 남습니다. 삭제나 변경 없음으로 판정하지 않습니다.
- 정렬할 공통 근거가 부족하면 비교를 중단합니다.

CLI는 기존 **Raster 비교 엔진**을 실행합니다. UI의 OCR·융합·의미 해석은 CLI에 추가하지 않았습니다.

```powershell
python main.py --ref "ref.png" --target "target.png" --skip-registration --roi "0.2,0.2,0.8,0.8" --output comparison_output
python main.py --ref "source_drawings/자이사업승인도서.pdf" --target "source_drawings/자이실시도서.pdf" --ref-page 4 --target-page 4 --zoom 2 --roi-polygon building_roi.json --output comparison_output/page4
python main.py --ref ref.pdf --target target.pdf --zoom 2 --ref-zoom 1.5 --target-zoom 2.5 --roi-polygon building_roi.json
```

CLI에서는 `--roi` 또는 `--roi-polygon` 중 하나가 필수입니다. 위 사각형 숫자는 문법 예시이며 실제 대상 건축물에 맞춰 선택해야 합니다. `building_roi.json`은 정규화된 다각형 점 목록 또는 `{"roi": [x1, y1, x2, y2]}` 형식으로 별도 작성합니다. `--zoom`의 기본값은 2이며 `--ref-zoom` 또는 `--target-zoom`을 지정하지 않은 쪽에는 `--zoom`이 적용됩니다. PDF 배율 범위는 CLI에서 0.5~4입니다. CLI는 한 번에 한 페이지 쌍을 비교하고 변경 개수와 각 영역의 ID, 유형, 좌표, 추가·삭제 픽셀 수를 출력합니다.

## 비교 흐름

1. Target의 건축물 ROI 안에서 ORB 특징점을 찾고 Ref에서 대응을 검색합니다. RANSAC으로 Ref → Target 전역 이동·회전·배율을 추정하며 한곳에 몰린 대응이나 낮은 정렬 품질은 거부합니다.
2. 필요한 경우 변화가 큰 부분을 제외한 공통 영역으로 작은 전역 정렬 보정을 시도합니다. 로컬 변형으로 실제 변화를 지우지 않습니다. ECC 변환 방향은 [OpenCV 문서](https://docs.opencv.org/4.0.0/dc/d6b/group__video__track.html)에 따라 역변환하여 합성합니다.
3. 건축물 ROI와 Ref의 유효 영역이 겹치는 곳에서만 양쪽 도면의 어두운 잉크 마스크를 비교합니다. 밝기 차이는 변경으로 보지 않으며, 2픽셀 위치 허용과 최소 2.2픽셀 선 두께 기준을 적용합니다. ROI 밖의 픽셀은 주변 일치 검사에도 사용하지 않습니다.
4. 굵은 선에서 실제로 끊기거나 추가된 픽셀만 가까운 차이끼리 연결하고, 변경 픽셀 수가 작은 영역을 제거합니다. 묶기 과정으로 생긴 빈 공간은 변경 픽셀로 채우지 않습니다.
5. UI의 검증된 정합 경로는 기존 OCR·Evidence·검증·의미 해석을 실행하고 해당 Event 번호로 Target PNG와 CSV를 만듭니다. CLI는 기존 Raster 표시 및 CSV/JSON을 유지합니다.

벽 추출·선 연결·개구부 추정·구조 그래프·1:N 대응·의미 기반 이동 판정은 기본 비교에 사용하지 않습니다. 선 끝이 늘어나면 늘어난 흔적이 '추가'로 나오며, 중심점이 바뀌었다는 이유로 '이동'을 붙이지 않습니다. 움직인 객체는 원래 자리의 삭제와 새 자리의 추가로 나타납니다.

공간·출입 연결 그래프는 연구용입니다. [spatial_graph.py](floorplan_change/spatial_graph.py)는 공간·개구부·관계와 영역 마스크, 도면상 방향 및 전후 비교를 모델링합니다. [drawing_spatial_graph.py](floorplan_change/drawing_spatial_graph.py)는 PDF 벡터, Native Text, 저장된 PP-OCR 관측에서 도면별 공간·벽·개구부·원형 기호 노드와 관계 **가설**을 생성합니다. 벡터 사각형을 문자와 독립적으로 검출하여 관측으로 보존하며, 선택적으로 내부를 재판독할 수 있습니다. OCR 또는 PDF 공간명과 라벨 상자는 방 경계가 아니며, 서로 다른 라벨이 하나의 구성요소를 공유하면 각각의 방 폴리곤을 추정하지 않습니다. 연결은 관측된 문 형태와 서로 다른 공간 양쪽의 표본이 있을 때만 제안하며, 인접은 통행을 뜻하지 않습니다. 원형 안의 OCR 문자 조합은 코드 후보이고, 원형 둘레와 개구부 후보 양쪽에 선분 끝이 닿는 경우도 검토용 선분 후보일 뿐 실제 지시선이나 해당 문의 증명이 아닙니다. 모든 결과는 `PROPOSED`이고 전체 연결 범위는 `UNKNOWN`입니다. 자동 비교나 고객 UI에 연결하지 않았고, 관계가 검출되지 않았다는 것은 관계가 없다는 뜻이 아닙니다.

도면별 실험 그래프 생성 예시(기존 출력은 덮어쓰지 않음):

```powershell
python -m floorplan_change.drawing_spatial_graph "source_drawings\자이사업승인도서.pdf" "comparison_validation\stage07_evidence_fusion\ppocrv6_live_observations.json" "reference_graph.json" --role REFERENCE --page 4 --zoom 2
```

대상 도면은 `--role TARGET`과 해당 PDF를 사용합니다. 저장된 관측은 동일한 파일·역할·페이지·렌더 배율의 프레임과 일치해야 합니다. 그래프는 페이지 전체의 PDF 벡터/Native Text와 제공된 OCR 관측을 사용하므로 OCR의 적용 범위가 부분적일 수 있습니다. 좌표 방향은 실제 방위가 아닌 이미지 기준(+x 오른쪽, +y 아래쪽)입니다.

`--recognize-labels`를 추가하면 **상자 내부만** 로컬 `korean_PP-OCRv5_mobile_rec`으로 재판독합니다. 이 기능은 기본적으로 꺼져 있으며 기존 전역 PP-OCRv6를 대체하지 않습니다. PaddleOCR와 해당 모델이 로컬에 미리 설치되어 있어야 하고, 모델 폴더가 없으면 오류로 중단합니다. 재판독은 입력 상자 전체의 판독 결과이므로 문자 검출 좌표를 만들어내지 않습니다. 설치된 PP-OCRv6 인식 모델의 문자 사전에는 한글이 없어 확대만으로 한글 판독을 보장할 수 없습니다.

84A 4쪽, 2배 렌더, 기존 PP-OCRv6 관측 재생과 선택적 로컬 상자 재판독 실험에서 실시도는 사각형 39개 중 공간명 정확 일치 후보 12개를 얻었습니다. `하향식피난구`는 `하향석교난구`로 읽혀 미확정으로 보존됩니다. 승인도에서는 Native Text와 재판독을 합쳐 공간명 후보 14개가 생겼습니다. 두 도면 각각 원형 후보 44개, 코드 후보가 있는 원형 2개를 관측했고, 선분 양 끝 기반 기호-개구부 연결 후보는 승인도 1개, 실시도 3개였습니다. 해당 선분 후보들의 시각 확인에서는 원형 및 개구부 후보에 겹친 짧은 선도 포함됐고, 연결 후보의 원형 중 OCR 코드가 확인된 것은 없었습니다. 이 수치는 추출 건수이지 정답 검증이나 정확도 평가가 아닙니다. 사각형 크기와 원형·선분 검출은 휴리스틱이며 다른 배율, 래스터 전용 도면, 선분으로 분리된 사각형과 기울어진 도면의 일반화는 검증하지 않았습니다.

### 공간명 상자 이미지 매칭 실험

[boxed_label_matching.py](floorplan_change/boxed_label_matching.py)는 이름을 직접 확인한 승인도 상자 이미지와 실시도의 모든 상자 내부를 비교합니다. OCR로 실시도 글자를 판독하지 않고, 테두리를 제외한 이미지를 정규화하여 작은 위치 차이를 보정한 유사도와 2위 이름과의 점수 차이를 기록합니다. 입력 그래프의 공간명 후보는 매칭에 사용하지 않습니다. 템플릿은 [84A 기준 상자 목록](comparison_validation/boxed_label_symbol_matching/84a_reference_templates.json)처럼 실제 프레임 ID와 상자 관측 ID, 수동 확인 이름을 명시해야 합니다. 다른 도면에는 별도 기준 목록이 필요합니다.

위 그래프 생성 명령으로 승인도 `reference_graph.json`과 실시도 `target_graph.json`을 만든 뒤 다음을 실행합니다. 그래프는 같은 PDF·역할·페이지·배율로 생성해야 합니다. 기존 출력은 덮어쓰지 않습니다.

```powershell
python -m floorplan_change.boxed_label_matching "source_drawings\자이사업승인도서.pdf" "reference_graph.json" "source_drawings\자이실시도서.pdf" "target_graph.json" "comparison_validation\boxed_label_symbol_matching\84a_reference_templates.json" "label_matches.json" --page 4 --zoom 2
```

[시각 검토 목록](comparison_validation/boxed_label_symbol_matching/84a_target_visual_review.json)을 기준으로 84A 4쪽 실시도에서 검출된 사각형 39개를 확인한 실험에서 공간명 13개 중 11개가 검토 후보, 2개(`침실2`, `침실3`)는 후보 점수 차이가 작아 미확정이었습니다. 나머지 비공간명 사각형 26개는 검토 후보로 제시되지 않았습니다. `하향식피난구`는 이미지 매칭 후보로 제시됐지만 같은 상자의 로컬 OCR은 오독했습니다. 점수 기준 0.90과 후보 간 차이 0.05는 **이 한 쌍을 살펴 설정한 실험용 휴리스틱**으로 독립 검증되지 않았으며, 두 도면의 해당 표기는 매우 비슷해 다른 글꼴·배율·도면에 일반화할 수 없습니다. 검출하지 못한 상자는 이 평가에 포함되지 않습니다. 모든 후보는 검토용이고 공간 노드, 자동 비교 또는 UI에 자동 반영되지 않습니다. 상자 자체는 방 경계도 아닙니다.

### 공통 공간명 심볼 라이브러리

[space_symbol_library.json](ontology/space_symbol_library.json)은 산업 표준이 아닌 **프로젝트 공통 참조 표본**입니다. 공간 유형(`침실` 등)과 식별 번호(`1`, `2`, `3`)의 이진 이미지 특징을 별도로 저장하고 표본마다 검토한 이름·도면 해시·상자 관측 ID·좌표를 기록합니다. 초기 표본은 [84A 승인도 수동 검토 목록](comparison_validation/boxed_label_symbol_matching/84a_library_seed.json)에서 구축했으므로 승인도는 학습 원본이지 독립 검증 데이터가 아닙니다.

[space_symbol_library.py](floorplan_change/space_symbol_library.py)는 저장된 라이브러리와 해당 도면 하나의 이미지·상자 관측만 사용합니다. OCR 결과와 다른 도면의 인식 결과를 사용하지 않습니다. 상자 내부 잉크의 열 간격으로 번호 분할 후보를 탐색하고, 유형과 번호를 각각 비교한 뒤 조합합니다. 입력과 표본의 상자 내부를 64×32로 정규화하고 종횡비 점수 보정은 적용하지 않습니다. 결과에는 분리 위치, 구성요소별 점수와 표본 ID, 전체 조합 순위가 남습니다. 점수는 확률이 아닙니다.

Top-1 Similarity **0.556 이상**을 공간명 검토 후보로 제시합니다. 이 값은 현재 표본에서 도출한 잠정 실험값이며 독립적으로 보정된 기준이 아닙니다. Matching Margin은 기록하지만 판별 조건으로 사용하지 않습니다. 기준 미달 및 후보 미생성 상자도 원본 관측, 좌표와 결과에 보존합니다. `spatial_symbol_map`에는 검토 후보의 도면별 고유 ID, 원본 Native 상자·중심 좌표와 PDF 페이지 좌표가 포함됩니다. 이는 공간 경계나 확정된 공간 객체의 위치가 아닌 **라벨 상자의 위치**입니다.

```powershell
python -m floorplan_change.space_symbol_library match "source_drawings\자이사업승인도서.pdf" "reference_graph.json" "reference_library_matches.json" --role REFERENCE --page 4 --zoom 2
python -m floorplan_change.space_symbol_library match "source_drawings\자이실시도서.pdf" "target_graph.json" "target_library_matches.json" --role TARGET --page 4 --zoom 2
```

양쪽 명령은 같은 라이브러리를 사용하며 서로의 그래프를 전달하지 않습니다. PDF·역할·페이지·배율은 입력 그래프와 일치해야 합니다. 검토된 새 표본을 이용해 별도 라이브러리를 생성하려면 `build PDF GRAPH OUTPUT --role REFERENCE --page 4 --zoom 2 --annotations ANNOTATIONS`를 사용합니다. `--base-library`를 지정하면 기존 표본에 새 표본을 추가한 결과를 별도 파일로 생성하며, 같은 관측을 중복 추가할 수 없습니다. 번호가 있는 표본은 어노테이션에 `identifier_start_x_native`를 직접 지정해야 합니다. 기존 파일은 덮어쓰지 않습니다.

표본의 상자 여백을 보존하기 위해 라이브러리 v2는 기존 `mask`와 별도로 `frame_mask`를 저장합니다. v1 라이브러리는 여백을 복원할 수 없으므로 원본 도면과 검토 목록으로 다시 구축해야 하며, 임의로 채워 사용하지 않습니다. 기존 유형·번호 표본과 ID는 그대로 유지합니다.

[84A–84C 여섯 도면 결과](comparison_validation/boxed_label_symbol_matching/spatial_symbol_map/summary.csv)는 현재 표본에 대한 검토 결과이며, 84A 승인도는 라이브러리 원본입니다. 미검출 상자는 평가하지 않았고 다른 프로젝트·서체에 대한 일반화와 임계값은 검증되지 않았습니다. 기준을 통과한 결과도 `REVIEW_CANDIDATE`일 뿐이며 기존 OCR, 공간 그래프, 자동 비교와 UI에는 자동 반영되지 않습니다.

### 공간명 온톨로지 후보 연결

새 매칭 출력에는 [기존 스키마](ontology/schemas/fpue_understanding_v0_5.ttl)와 [공간명 어휘](ontology/vocabulary.py)를 재사용한 `ontology_candidate`가 각 심볼에 추가됩니다. `space_type_iri`, `space_term_iri`, `qualifier`를 기록하며 기존 `identifier`는 문자열로 유지합니다. 가족욕실·부부욕실은 같은 Bathroom 개념에 연결하되 `Family`·`Primary`를 보존합니다. 발코니2처럼 기존 SpaceTerm에 없는 조합은 유형·번호를 유지하고 `space_term_iri`만 `null`입니다. 새 OWL 개념이나 공간은 만들지 않으며 `grounded_space_id`는 `null`입니다.

맵의 `ontology_provenance`는 매핑 규칙 버전, 스키마 IRI·버전·SHA-256, 어휘 파일 해시와 어휘 digest를 기록합니다. 전체 출력의 기존 라이브러리 해시와 관측 ID를 함께 출처로 사용합니다. 스키마를 읽을 수 없거나 유형이 어휘에 없거나 구성요소가 불일치하면 명시적으로 오류를 발생시킵니다. 다른 네임스페이스의 동명 IRI로 대체하지 않습니다. 기존 관측·점수·미해결 목록과 검토 상태는 변경하지 않습니다.

기존 매칭 JSON을 재인식 없이 연결하려면 다음을 사용합니다. 출력 파일이 이미 있으면 덮어쓰지 않습니다.

```powershell
python -m floorplan_change.space_symbol_ontology "target_library_matches.json" "target_library_matches_linked.json"
```

여섯 저장 맵에도 연결 정보를 추가했으며, 모든 기존 필드가 변경 전과 동일함을 확인했습니다. 데이터 구조와 검증 기록은 [연구 기록의 후속 구현 절](docs/FSCD_PROJECT_PROGRESS_AND_SPACE_SYMBOLS_2026-12-02.md#9-후속-구현--2026-12-03)을 참조하세요.

### 원형 코드 심볼 라이브러리 v1

84A 승인도의 기존 원형 관측 44개와 그중 코드가 보이는 18개의 원본·상단 번호·하단 영문 Crop을 [기초 관측 기록](docs/FSCD_CIRCULAR_CODE_SYMBOL_OBSERVATIONS_2026-12-03.md)에 정리했습니다. 이 18개로 [Circular Symbol Library v1](ontology/circular_symbol_library.json)의 유형 표본 18개(7종)와 번호 표본 18개(1~5)를 별도로 구축했습니다. 동일 코드의 복수 표본과 원래 프레임·중심·좌표를 유지합니다.

[독립 매칭 모듈](floorplan_change/circular_symbol_library.py)은 한 도면의 원형 관측만 입력받아 수평 중심선에서 상·하단을 나누고 각각 64×32로 정규화합니다. 이진화 임계값이나 마스크 없이 반전 회색조를 사용하고 기존 공간명 라이브러리의 정규화 상관 계산 함수를 재사용합니다. 유형·번호의 전체 순위를 별도로 보존하고 35개 코드 조합을 기록하며, 기존 Opening Catalog에 없는 21개 조합도 버리지 않습니다.

44개 모두 순위가 생성됐고 라이브러리 원본 18개의 유형·번호·코드는 모두 정답이 1위였습니다. **이는 원본 재대입이며 독립 인식 정확도가 아닙니다.** 나머지 26개도 원호 잉크 때문에 후보가 생겼고 모두 코드 최상위가 동점이었습니다. 임계값과 코드 존재 판별은 없으며, 동점의 문자순 첫 항목을 인식 확정으로 사용하지 않습니다. [구현·점수 분포·한계 보고서](docs/FSCD_CIRCULAR_SYMBOL_LIBRARY_V1_2026-12-03.md)에 재현 명령과 전체 결과를 연결했습니다. 기존 공간명 자산·온톨로지 연결·UI는 변경하지 않았고, 지시선 추적이나 실제 문/창호 연결은 하지 않았습니다.

이후 동일 라이브러리와 알고리즘을 다른 다섯 도면에 각각 적용했습니다. 코드 90개에서 유형 84개·번호 69개가 개별 1위 정답이었으나, 완성 코드의 동점 없는 정답은 61개였습니다. [다섯 도면 평가 보고서](docs/FSCD_CIRCULAR_SYMBOL_LIBRARY_V1_FIVE_DRAWINGS_2026-12-03.md)에 전체 위치·순위·분포와 실패 Crop을 보존했습니다.

후속 [원형 프레임·중앙선 제외 실험](docs/FSCD_CIRCULAR_FRAME_EXCLUSION_EXPERIMENT_2026-12-03.md)은 사전 고정한 PDF 렌더 마스크와 별도 Masked NCC를 사용했습니다. 유형 정답 84→88개, 번호 69→85개, 단독 코드 정답 61→81개로 개선됐지만 신규 구성요소 오류 3건도 발생했습니다. 비코드 130개 중 115개는 상관 계산 불가로 보존했고 0점이나 확정 비코드로 바꾸지 않았습니다. **실험 결과만 기록했으며 기본 라이브러리·매칭 파이프라인은 유지합니다.**

[두 방식의 저장 결과 교차 분석](docs/FSCD_CIRCULAR_METHOD_AGREEMENT_ANALYSIS_2026-12-03.md)에서는 유형 일치 84개 중 83개, 번호 일치 68개 중 67개가 정답이었습니다. 정확한 구성요소의 min 결합 동점은 전체 프레임 5개·프레임 제외 2개였고, 양쪽 독립 조합 모두 오답인 관측은 4개였습니다. 코드 존재와 문자 식별의 역할 분리 가능성을 검토했지만 새 자동 판별·결합 규칙은 적용하지 않았습니다.

후속 [Circular Symbol Map v1](docs/FSCD_CIRCULAR_SYMBOL_MAP_V1_2026-12-03.md)은 여섯 도면의 기존 원형 264개를 모두 보존합니다. 전체 프레임 Code Similarity **0.7141 이상**을 잠정 존재 검토 후보로 사용하고, 프레임 제외의 유형·번호 독립 조합을 주 후보, 전체 프레임 독립 조합을 보조 후보로 기록합니다. min 점수·동점은 보존하되 코드 이름을 고르지 않습니다. 현재 관측 내 존재 오탐·미탐은 0개이며, 원본 제외 다섯 도면의 주 코드 정답은 83/90입니다. 임계값은 현재 표본에서 도출한 실험값이고 원본 84A 승인도 18/18은 재대입 결과입니다. 기준 미달·후보 미생성·일치 상태·원본 Native/PDF 좌표를 보존하며 Ontology나 실제 문·창호 연결은 추가하지 않았습니다.

[원형 코드의 후속 Ontology 후보 연결](docs/FSCD_CIRCULAR_SYMBOL_ONTOLOGY_CANDIDATES_2026-12-03.md)은 기존 Opening Catalog와 Python 어휘를 재사용해 별도 맵 사본에 `ontology_candidate`와 출처를 추가합니다. 검토 후보 108개 중 106개가 실제 CatalogEntry에 연결되고 미등록 SD/3 두 개는 IRI가 null입니다. 유형·번호와 전체 264개 관측의 기존 필드는 불변이며, 기준 미달·미생성 관측도 보존합니다. Catalog 연결은 인식 정답 검증이 아니고 `grounded_opening_id`는 null입니다. 기존 공간명 맵·Ontology·인식 파이프라인은 변경하지 않았습니다.

[Unified Symbol Map v1](docs/FSCD_UNIFIED_SYMBOL_MAP_V1_2026-12-03.md)은 Ontology 후보가 연결된 두 맵의 프레임·Native/PDF 좌표와 변환을 검증해 도면별 통합 맵 6개를 생성합니다. 원본 구조 전체와 ID·인식·Ontology 참조를 유지한 채 중심·프레임 크기·기존 근사 반지름에 접근하는 공통 인덱스를 추가했습니다. 관측 530개는 공간명 검토 후보 83개, 원형 코드 검토 후보 108개, 나머지 339개로 보존됩니다. 각 도면의 검증 그림에는 공간명을 파란색, 원형 코드를 초록색으로 표시합니다. Catalog 연결을 정답으로 확정하지 않으며 실제 객체·관계 명제·고객 UI는 변경하지 않습니다.

[Symbol-guided Geometric Parsing v1](docs/FSCD_SYMBOL_GUIDED_GEOMETRIC_PARSING_V1_2026-12-03.md)은 84A 승인도·실시도의 기존 원형 검토 후보 36개를 Anchor로 삼아 원본 PDF 벡터를 2r·4r·8r에서 독립 탐색한 실험입니다. 108개 탐색과 36개 확대 이미지·육안 기록을 저장했습니다. 주변 문짝·프레임·트랙 일부는 후보에 포함되지만, 벽·치수선·설비가 많이 섞이고 실제 객체 전체의 검출·대응은 미확정입니다. 실시도 2r 미생성 3건과 짧은 선분으로 표현된 문 원호의 미회복을 별도로 기록했습니다. 기존 Map·인식·Library·Ontology·고객 UI를 변경하지 않으며 Grounding이나 변경 탐지를 수행하지 않습니다.

[Geometry Canonicalization v1](docs/FSCD_GEOMETRY_CANONICALIZATION_V1_2026-12-03.md)은 기존 36개 Anchor·108개 국소 관측의 원시 벡터를 유지한 채 직선·원호·사각형의 공통 Native/PDF 모델을 추가합니다. 초기 실험 결과는 그대로 보존했습니다. [수학적 보완 보고서](docs/FSCD_GEOMETRY_CANONICALIZATION_V1_REFINEMENT_2026-12-03.md)(원본 위치를 포함한 로컬 문서)의 규칙 1.1은 기존 `fit_arc`를 초기값으로 재사용하고 Bézier·Polyline 모두 원호 길이 가중 방사 거리 오차를 최소화합니다. 중복 공선 분할점에 대한 일관성과 분할 사각형을 검증했으며, C4의 13선분은 반지름 67.0195 Native px, 회전각 89.8091°, 최대 반경 오차 0.129699 Native px로 표현됩니다. 두 도면 총 Polyline 원호 2개, 복수 선분 통합 직선 9,387개, 사각형 470개입니다. 추가 사각형 3개는 작은 채움 외곽선이며 건축 객체 검출 향상이 아닙니다. 관련 회귀 41개와 전체 61,293개 모델의 수학 감사·보호 파일 3,072개의 불변성을 확인했습니다. 기존 심볼·Map·Ontology·고객 UI는 변경하지 않았습니다.

## 설정과 좌표

모든 픽셀 설정과 출력 좌표는 **현재 배율의 원본 Target 이미지** 기준입니다. PDF 배율을 높이면 같은 실제 변화가 차지하는 픽셀 수가 커집니다.
서로 다른 배율의 PDF는 일반적으로 픽셀 좌표가 같지 않으므로 정렬 생략 옵션을 사용하기 전에 좌표가 실제로 일치하는지 확인해야 합니다.

Stage 04 공통 기하는 픽셀 경계 좌표와 float64 3×3 affine 행렬을 사용합니다. PDF 프레임에는 회전·CropBox·렌더링 및 Pixmap 원점을 반영한 원본 페이지↔Native 변환이 포함됩니다. 기존 ROI의 사각형 및 다각형 래스터화 규약은 그대로 유지합니다. 정합 행렬의 수학적 유효성은 실제 정합 신뢰도와 별개입니다. 상세 계약과 렌더링 검증은 [Stage 04 문서](docs/FSCD_STAGE04_COORDINATE_SYSTEM.md)를 참조하세요.

## Stage 05 정합 결과와 검증

운영 정합은 전체 배열이 픽셀 단위로 동일한지 먼저 확인합니다. 완전히 같을 때만 ORB와 ECC를 생략하고 Identity를 사용합니다. 크기가 같거나 차분량이 작다는 이유만으로 Identity를 선택하지 않습니다. 그 외 기본 경로는 기존 ORB, Hamming 거리, Ratio Test, 양방향 대응 및 Similarity RANSAC입니다.

RANSAC 추정에 사용하지 않은 ORB 대응을 holdout 검증에 사용합니다. 점 수가 충분하면 공통 seed로 일부 대응을 제외하여 변환을 추정하고, holdout의 오차 분포와 ROI 공간 범위를 기록합니다. 기존 3 Target pixel 기준, 최소 holdout 수 8, 최소 검증 inlier 비율 0.5, 최소 X/Y 공간 coverage 0.15와 4×4 grid의 최소 2 cell을 사용합니다. 값은 `Config`의 `registration_validation_*` 설정에서 공통 관리되며, 84A 한 쌍에 최적화한 일반화 기준은 아닙니다.

`run_pipeline()` 결과에는 `alignment_result`가 포함됩니다. 양방향 Pixel Edge 행렬과 Frame/Coordinate ID, fitting/독립 검증 통계, `SUCCESS`/`PARTIAL`/`FAILED`, 별도의 `VERIFIED`/`UNVERIFIED` 상태 및 reason code를 제공합니다. `support_mask`, `reliable_mask`, `comparison_mask`(Comparable), `uncompared_mask`는 Target Native 좌표를 사용합니다. Support는 실제 입력 픽셀이 존재하는 영역이며, Reliable은 exact identity, 전역 기하 검증 또는 명시된 fit-only/사용자 정렬 가정처럼 정합 근거가 인정된 범위입니다. 두 mask의 픽셀 범위가 같더라도 `reliability_source`와 `validation_status`가 근거 수준을 구분합니다. Mask 배열은 계약 생성 후 읽기 전용입니다. 기존 비교 API의 `alignment` metadata와 0/255 `comparison_mask`는 유지됩니다. `registration=False`는 기존 사용자 정렬 생략 옵션으로 남지만 결과는 자동 검증 성공이 아닌 UNVERIFIED 사용자 가정으로 표시됩니다. 실패는 `AlignmentError`에 FAILED 진단을 연결하고 차분을 실행하지 않습니다.

ECC는 독립 검증된 ORB 후보에만 조건부 실행합니다. 동일한 holdout 검증점의 개선과 안정 영역 점수를 모두 확인하며, 개선 근거가 없거나 실행이 실패하면 기존 RANSAC 행렬을 유지합니다. 실제 84A 쌍에서는 ECC가 개선 조건을 만족하지 않아 채택되지 않았습니다. 상세 파이프라인, 결과 지표, 마스크 계약과 한계는 [Stage 05 v1.1 설계 및 통합 결과](docs/FSCD_STAGE05_GEOMETRIC_ALIGNMENT_v1.1.md)를 참조하세요. 이전 설계안인 [Stage 05 상세 설계](docs/FSCD_STAGE05_GEOMETRIC_ALIGNMENT.md)는 보존되어 있습니다.

| 설정 | 기본값 | 의미 |
|---|---:|---|
| `--pixel-tolerance` | 2 | 인접 픽셀의 위치 오차 허용 반경. 0은 위치 오차를 허용하지 않음 |
| `minimum_stroke_width_px` | 2.2 | Raster 후보로 인정할 최소 어두운 선 두께(Target 픽셀) |
| `--color-tolerance` | 35 | 이전 CLI 호환용 설정. 현재 어두운 잉크 마스크 비교에는 사용하지 않음 |
| `--ink-threshold` | 210 | 회색조에서 이 값보다 어두운 픽셀을 잉크로 취급 |
| `--min-change-area` | 12 | 하나의 영역에 필요한 실제 변경 픽셀 수 |
| `--grouping-radius` | 3 | 변경 흔적을 묶을 때 사용하는 팽창 반경. 최대 약 두 배 거리까지 연결 가능 |
| `--roi` | 필수 선택 | Target 좌표의 정규화된 `x1,y1,x2,y2` 건축물 사각형 |
| `--roi-polygon` | 필수 선택 | `--roi` 대신 사용하는 건축물 다각형 JSON 파일 |

결과 JSON의 `bbox`는 `[x1,y1,x2,y2]`이며 오른쪽·아래쪽 좌표는 포함하지 않습니다. CSV는 `x,y,너비,높이`입니다. `data/run_manifest.json`에 입력 해시, 설정, Ref → Target 행렬, 비교 가능 비율을 저장합니다.

## 산출물

```text
comparison_output/
  visual/target_change_regions.png
  visual/target_numbered_regions.png
  visual/aligned_reference.png
  visual/target_roi.png
  masks/added_mask.png
  masks/removed_mask.png
  masks/subject_roi_mask.png
  masks/support_mask.png
  masks/reliable_mask.png
  masks/comparison_mask.png
  masks/uncompared_mask.png
  report/change_report.csv
  data/change_report.json
  data/run_manifest.json
  data/suppressed_regions.json
  evaluation/                    # 정답 영역을 전달한 경우
```

UI 결과는 세션에 보관되며 다운로드로 저장합니다. CLI는 지정한 폴더에 저장합니다.

## 정답 영역 평가

CLI의 `--ground-truth`로 실제 평가를 실행합니다. 고객 UI는 정답 파일을 받지 않습니다. 외부 정답 파일의 좌표는 Target 픽셀 기준 **`[x,y,width,height]`**입니다.

```json
[
  {"ground_truth_id": "GT001", "bbox": [100, 100, 51, 11], "change_types": ["added"]}
]
```

```powershell
python main.py --ref ref.png --target target.png --skip-registration --roi-polygon building_roi.json --ground-truth truth.json
```

Python API에 직접 전달하는 정답은 `normalize_ground_truth()` 또는 `load_ground_truth()`로 변환한 xyxy 형식입니다. 영역 평가와 유형 평가는 별개이며, 유형은 각 대응 영역별로 채점합니다.

ROI 밖이나 비교 불가 영역의 정답은 평가에서 제외합니다. 경계에 걸친 정답은 비교 가능한 부분의 경계상자로 평가하고 부분 평가 목록에 기록합니다. Python API도 `Config(roi=...)` 또는 `Config(roi_polygon=...)`을 명시해야 합니다.

## 검증과 한계

```powershell
python -m unittest discover -s tests -v
```

기본 비교 회귀 검증은 `tests/test_pipeline.py`, 정합 계약 및 통합 검증은 `tests/test_alignment.py`와 `tests/test_runtime_invariants.py`, 실제 Compare 버튼과 결과 무효화 검증은 `tests/test_ui.py`에 있습니다. 동일 이미지, 추가·삭제, 선 연장·두께 변경, 작은 기호, 색 변경, 노이즈, ROI, 이미지 크기 차이, 이동·회전·배율 정렬, 독립 holdout 검증, ECC 채택/거부, SUCCESS/PARTIAL/FAILED mask 계약, CSV/JSON/PNG 일치와 CLI 평가를 검사합니다.

`tests/test_roi.py`는 ROI 필수 지정, 꺾인 외곽 안팎의 검출 분리, 경계 처리와 ROI 기준 평가를 검사합니다. `node tests/roi_frontend_test.mjs`는 그리기 이벤트, 재실행, 확대, 페이지 변경과 초기화 동작을 DOM 모형에서 검사합니다.

`tests/test_coordinates.py`는 좌표 변환, 기존 ROI 호환성 및 회전·CropBox·소수 배율을 포함한 PDF 실제 렌더링 위치를 검사합니다. 기존 별도 ROI OCR의 좌표 매핑은 서로 다른 Ref/Target 영상 크기에서 정확성이 검증되지 않았습니다.

허용 반경보다 작은 실제 변화, 색 차이 허용값 이하의 변화, 최소 면적보다 작은 변경은 놓칠 수 있습니다. 정렬은 하나의 전역 유사변환이며 촬영 원근·종이 휨·서로 다른 부분 배율은 처리하지 않습니다. 텍스트의 의미나 CAD 실측 단위, 벽·문 종류와 이동 여부는 추정하지 않습니다. 샘플 PDF에는 정답 주석이 없어 실제 도면의 precision/recall은 아직 확정할 수 없습니다.

## Python API

기본 비교 API는 `from floorplan_change import Config, run_pipeline`입니다. ROI OCR은 `from floorplan_change import run_roi_ocr`로 별도 실행할 수 있습니다.

`floorplan_change.ui.pdf_loader.load_frame()` 또는 `load_frame_bytes()`로 `REFERENCE`와 `TARGET` 프레임을 만들고 `run_pipeline`에 전달하면 결과와 CLI manifest에 프레임 정보 및 Target에 연결된 수동 ROI가 포함됩니다. 기존 `ndarray` 입력 API도 유지됩니다. 프레임 또는 ROI 마스크는 내부 데이터이며 JSON으로 그대로 직렬화하지 않습니다.

`floorplan_change.coordinates`는 좌표계 연결을 검증하는 점·다각형·box·Boolean Mask 변환과 PDF 페이지↔Native 변환을 제공합니다.
