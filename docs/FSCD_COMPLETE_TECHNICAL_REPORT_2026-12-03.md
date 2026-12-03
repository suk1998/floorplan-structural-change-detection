# FSCD 전체 기술 구현 및 연구 보고서

- 기준: 2026-12-03까지 현재 작업 폴더의 구현과 보존된 실험 결과.
- 범위: 입력·좌표·정합·차분·다중 관측·융합·검증·의미 해석·UI, Symbol Library/Map, 국소 기하 탐색, Geometry Canonicalization.
- 공개 배포 보완: 원본 자료를 변경하지 않는 정규화 Symbol Library 배포 형식.
- 판독 원칙: **구현 존재, 실제 입력 실행, 수학적 검증, 실제 객체 정답, 일반화 성능은 서로 다른 주장이다.**

## 1. 현재 시스템을 한 문장으로 정의하면

전후 도면에서 사용자가 지정한 범위를 정합하고 픽셀·문자 등의 변경 근거를 보존하는 시스템과, 도면별 심볼을 독립적으로 인식하여 주변 벡터의 수학적 구조를 분석하는 연구 기반이다.

현재는 전체 벽·공간·문·창호를 이해한 뒤 모든 구조 변경을 자동 확정하는 완성형 BIM/Understanding 시스템이 아니다. 실제 사건 단위 Precision/Recall/F1과 다른 프로젝트 일반화는 검증되지 않았다.

| 구분 | 현재 상태 | 의미하지 않는 것 |
|---|---|---|
| 입력·ROI·좌표·정합·Raster 비교 | CLI/UI에서 실행 | 자동 건축물 ROI, 객체 동일성 확정 |
| OCR·Evidence·검증·온톨로지 해석 | UI의 조건부 운영 연결 | 모든 후보 자동 확정, CLI와 동일 기능 |
| LSD/G0/G1·Native Vector·협력 재관찰 | 별도 연구 구현 | 고객 Compare에서 전 경로 자동 실행 |
| 공간명/원형 Symbol Library·Map | 독립 도면별 실행 및 실험 | 실제 방/문/창호의 Grounding |
| Unified Symbol Map | 6개 도면의 공통 접근·출처 검증 | 서로 다른 도면의 객체 대응 |
| Symbol-guided Parsing | 36개 Anchor, 108개 국소 범위 실험 | 전체 도면 객체 검출, 실제 객체 대응 확정 |
| Geometry Canonicalization | 직선·원호·사각형 공통 모델 | 문 유형 판별, 변경 탐지 성능 개선 |

## 2. 개발 경위와 기술적 선택

### 2.1 기존 비교 코드 정리와 단계별 계약

초기 비교 경로를 입력, 좌표, 정합, 변경 관측, Evidence Fusion, 검증, 의미 해석, UI 출력으로 분리했다. 원본 승인도/실시도는 별도 자료 폴더에 보존하고 생성 결과와 구분했다.

설계 문서의 목표를 구현 완료로 간주하지 않았다. 자동 ROI가 검증되지 않은 상태에서는 수동 ROI를 필수로 요구하며, 실패 시 전체 페이지로 조용히 대체하지 않는다. 초기 문서의 목표, 과거 실행 결과, 현재 실제 호출 경로는 구분해야 한다.

### 2.2 픽셀 차분의 한계에서 다중 관측으로

Raster는 잉크의 추가·삭제를 빠르게 포착하지만 작은 숫자, 얇은 선, 글꼴·렌더링 차이를 실제 객체 변화와 구분하기 어렵다. 이를 보완하기 위해 LSD 선분, 독립 연결 영역, 영역 형상, OCR, Native PDF 관측을 별도 경로로 구현했다.

그러나 후보 수 증가를 개선으로 해석하지 않았다. 여러 경로가 같은 영상과 정합에 의존하므로 독립적인 다수결로 확률을 만들지 않았고, 근거·대응·불확실성을 보존하는 구조를 채택했다.

### 2.3 OCR의 한계에서 심볼 프레임 기준 인식으로

실시도에는 화면상 문자가 있어도 Native word가 없거나, OCR이 한글·작은 원형 코드·번호를 놓치는 경우가 있었다. 공간명은 실제 사각형 프레임을 먼저 관측하고, 검토한 유형·번호 템플릿을 별도로 비교하는 방향으로 발전했다.

공간명에서 확립한 기하 프레임 기준 정규화를 원형 코드에도 적용했다. 이후 원호·중앙선이 문자 식별을 지배할 수 있음을 별도 비교하고, 코드 존재 후보 판별과 구성요소 식별을 분리했다.

### 2.4 심볼에서 기하학으로

두 Symbol Map을 동일 도면 좌표계에서 통합한 뒤, 원형 심볼 중심을 Anchor로 주변 원본 PDF 벡터를 조사했다. 동일한 문 원호가 cubic이 아니라 짧은 선분들로 저장되는 문제가 확인되어 기하 표현 정규화를 별도 단계로 구현했다.

이 과정에서 Geometric Pattern Library, 실제 객체 대응, 공간 폐합 또는 전후 변경 탐지로 범위를 확대하지 않았다.

## 3. 실제 실행 구조와 모듈

```text
CLI main.py
  -> PDF/이미지 DrawingFrame
  -> 필수 Target ROI
  -> pipeline.run_pipeline
  -> 전역 정합 / 비교 가능 범위 / Raster 차분
  -> Target PNG / CSV / JSON / manifest

UI app.py
  -> 파일·페이지·Target 사각형 ROI
  -> ui.customer_pipeline.run_customer_comparison
  -> 기존 Raster
  -> 검증된 정합에서 로컬 PP-OCRv6 / 선택 가능한 Native Text
  -> 기존 Evidence Fusion / 보수적 검증 / 의미 해석
  -> 양쪽 번호 표시 / 검토 목록 / Target PNG / CSV

독립 연구
  -> LSD / 영역 / Native Vector / 협력 재관찰
  -> 공간명·원형 Symbol Library / 도면별 Map / Ontology Candidate
  -> Unified Symbol Map
  -> 심볼 기반 국소 벡터 탐색
  -> 공통 직선·원호·사각형 모델
```

| 구현 | 역할 |
|---|---|
| [contracts.py](../floorplan_change/contracts.py) | Frame, 좌표, 변환, 위치·정합 상태 계약 |
| [coordinates.py](../floorplan_change/coordinates.py) | affine 검증·합성·위치·bbox·mask 변환 |
| [pdf_loader.py](../floorplan_change/ui/pdf_loader.py), [roi.py](../floorplan_change/roi.py) | 메모리 입력, 렌더, ROI 검사 |
| [registration.py](../floorplan_change/registration.py) | ORB·Similarity RANSAC·holdout·조건부 ECC |
| [pipeline.py](../floorplan_change/pipeline.py), [difference.py](../floorplan_change/difference.py) | 비교 범위, 양방향 잉크 잔차, 그룹화 |
| [lsd_change.py](../floorplan_change/lsd_change.py), [region_geometry.py](../floorplan_change/region_geometry.py) | 선분·영역 연구 관측 |
| [text_observation.py](../floorplan_change/text_observation.py), [text_change.py](../comparison_validation/stage06_text_change/text_change.py) | OCR view/원본 위치, 반복 관측, T1/T2 |
| [native_pdf.py](../comparison_validation/stage06_native_pdf/native_pdf.py) | PDF path/word 추출, 곡선 근사 |
| [evidence_fusion.py](../floorplan_change/evidence_fusion.py) | 공통 Evidence, 관계, 잠정 Event |
| [change_verification.py](../floorplan_change/change_verification.py), [minimum_exit.py](../floorplan_change/minimum_exit.py) | 무결성·대응·물리 검토 |
| [cooperative_fusion.py](../floorplan_change/cooperative_fusion.py), [cooperative_spatial.py](../floorplan_change/cooperative_spatial.py) | Site와 제한 재관찰 연구 |
| [semantic_interpretation.py](../floorplan_change/semantic_interpretation.py) | 기존 스키마 로딩·후보 의미 해석 |
| [drawing_spatial_graph.py](../floorplan_change/drawing_spatial_graph.py), [spatial_graph.py](../floorplan_change/spatial_graph.py) | 공간·개구부·관계 가설 연구 |
| [space_symbol_library.py](../floorplan_change/space_symbol_library.py), [circular_symbol_library.py](../floorplan_change/circular_symbol_library.py) | 심볼 구성요소별 독립 이미지 매칭 |
| [space_symbol_ontology.py](../floorplan_change/space_symbol_ontology.py), [circular_symbol_ontology.py](../floorplan_change/circular_symbol_ontology.py) | 기존 개념·Catalog 후보 연결 |
| [unified_symbol_map.py](../floorplan_change/unified_symbol_map.py) | 공통 관측 접근, 원본 심볼 구조 보존 |
| [symbol_guided_geometry.py](../floorplan_change/symbol_guided_geometry.py) | Anchor 주변 벡터·motif 관측 |
| [geometry_canonicalization.py](../floorplan_change/geometry_canonicalization.py) | 공통 기하 모델과 원본 위상 보존 |
| [public_symbol_library.py](../floorplan_change/public_symbol_library.py) | 원본과 분리된 정규화 템플릿 배포 |

`backend/geometry`의 기존 벡터 추출·`fit_arc`를 재사용한다. 과거 별도 FPUE/React/FastAPI 제품을 설명한 기록은 현재 Python/Streamlit 작업 폴더의 구현 목록과 동일하지 않다.

## 4. 입력·Frame·좌표·ROI

### 4.1 원본과 렌더의 식별

PDF는 선택 페이지를 메모리에서 렌더하고 이미지는 BGR로 디코딩한다. 원본 바이트 SHA-256, 역할, 페이지·배율·회전·렌더 크기를 Frame과 연결한다. 원본 영상 배열은 읽기 전용이다.

- 외부 PDF 페이지 번호는 1-based, `page_index`는 0-based다.
- 이미지의 페이지·PDF 배율은 `null`이다.
- PDF CLI 배율 범위는 0.5~4, 입력 영상은 4천만 픽셀 제한을 검사한다.
- PDF MediaBox, CropBox, 페이지 회전, 렌더 행렬, Pixmap 원점을 별도로 기록한다.
- PDF 원본은 변경하지 않는다.

### 4.2 좌표 변환

PDF User/Page, Native, Normalized, Processing, Comparison, Display를 구분한다. 단위와 좌표 규약, 소유 Frame을 함께 보존한다.

```text
p_native = T_pixmap_origin · M_render · R_page · p_pdf_page
p_target = M_reference_to_target · p_reference
```

공통 변환은 float64 3×3 affine 행렬이며 유한성·가역성·조건수·왕복 오차를 검사한다. perspective 변환은 허용하지 않는다. OpenCV pixel-center 정합은 공통 pixel-edge 계약으로 변환한다.

`OBSERVED`는 실제 관측에 연결된 위치, `PROJECTED`는 변환한 예측 위치, `UNAVAILABLE`은 위치 미확보다. 투영 bbox가 있다는 이유로 상대쪽 객체를 실제 관측했다고 하지 않는다.

### 4.3 ROI와 비교 범위

Target ROI는 필수다. CLI는 정규화 사각형 또는 다각형을 받으며 UI는 사각형 생성·이동·크기 조절을 제공한다. 자기 교차·범위 이탈·비유한값·퇴화 영역은 오류다.

Requested ROI, Reference warp의 Support, 정합 신뢰 범위 Reliable, 최종 Comparable, Uncompared를 분리한다. 비교 불가능한 영역은 변경 없음이나 삭제로 처리하지 않는다. 일반 boolean mask warp와 보간 커널을 고려하는 Support 산출도 구분한다.

## 5. 전역 정합과 Raster

### 5.1 정합

1. 양쪽 배열이 shape와 픽셀까지 완전히 같을 때만 자동 identity를 사용한다.
2. 명시적 정렬 생략은 `USER_ASSUMED_UNVERIFIED`이지 검증 성공이 아니다.
3. 긴 변 최대 1,800px 작업 해상도, ORB 최대 8,000개 특징에서 양방향 Hamming KNN을 실행한다.
4. ratio `<0.75`와 상호 일치를 적용하고 일부 대응을 고정 seed의 독립 holdout으로 남긴다.
5. Similarity RANSAC은 이동·회전·등방 배율을 추정한다. inlier 수·비율·오차·공간 분포·scale을 검사한다.
6. holdout의 잔차·축별 coverage·grid 점유를 검사한다. 근거가 부족한 미검증과 실제 검증 실패를 구분한다.
7. 이미 검증된 후보에서만 제한된 전역 ECC 보정을 시도한다. 국소 warp로 실제 변화를 지우지 않는다.
8. 정합 실패 시 근거 없는 identity로 대체하지 않고 차분을 중단한다.

### 5.2 잉크 차분

비교 가능 영역의 어두운 잉크 집합을 `I_R`, `I_T`, 위치 허용 이웃을 `N`이라 하면:

```text
added   = I_T AND NOT dilate(I_R, N)
removed = I_R AND NOT dilate(I_T, N)
```

기본 2px 위치 허용과 최소 선 두께 2.2px 기준을 사용한다. 주변 이웃 검사에도 ROI 밖 잉크를 넣지 않는다. 거리 변환으로 선 두께를 검사하고 가까운 실제 잔차를 연결하여 후보 영역으로 묶는다.

그룹화에 쓰인 팽창 영역 자체를 변경 픽셀로 채우지 않는다. 면적 기준으로 억제된 후보도 사유와 함께 보존한다. 별도 형상 분류가 존재해도 픽셀 잔차가 실제 벽·문·창호임을 증명하지 않는다.

기존 고정 84A 실험의 Raster 기준선은 retained region 114개, raw 22,519px, retained 21,651px, suppressed region 267개였다. 이는 특정 ROI·배율·정합 조건의 보존 기준이며 임의 입력에서 맞춰야 하는 목표 숫자가 아니다.

## 6. 다중 관측 연구

### 6.1 선분과 영역

- **LSD:** 양쪽 독립 선분을 기존 변환으로 연결하고 중심 거리·방향·길이를 기록한다. 1:N/N:1, 분할·병합·경쟁 대응은 보존한다.
- **G0:** Otsu foreground, 연결 성분, contour와 hole을 관측하고 정합 후 집합 차이를 기록한다.
- **G1:** 기존 영역의 형상·면적·경계·상대 위치를 비교한다.

84A의 과거 연구에서 LSD Reference/Target 1,840/1,752개, 연결 가설 1,133개, REVIEW 606개였으며 그중 530개가 분할·병합 또는 모호 대응이었다. G0는 관측 876/1,954개와 추가·삭제 후보 4,675개, G1은 비교 2,161개를 생성했다. 이 수치는 사건 수·정확도·증분 Recall이 아니다.

### 6.2 OCR·T1·T2

OCR 입력 view는 실제 Crop·tile·회전·padding과 Native 변환을 보유한다. 출력 polygon은 실제 view 역변환으로 원본에 연결한다. recognizer 입력 Crop 전체를 detector가 찾은 문자 경계로 조작하지 않는다.

과거 V5 관측은 331/376개, V6는 314/321개로 총 1,342개다. 반복 view는 같은 역할·엔진·프레임에서 고정 anchor와 연결하며 연쇄 중첩을 무조건 하나의 문자로 합치지 않는다.

- **T1:** 공간 대응 후보에서 문자열·숫자·빈 판독·부분 판독을 비교한다. 불일치만으로 실제 변화나 다른 객체임을 확정하지 않는다.
- **T2-A:** grayscale 잉크의 이웃 허용 방향별 잔차.
- **T2-B:** binary ink 차이.
- **T2-C:** 대응하지 않는 잉크 경계 잔차.

T2는 기존 전역 정합에서 계산하며 국소 정합을 하지 않는다. 같은 영상에서 파생된 세 잔차는 독립적인 세 표가 아니다. OCR polygon을 기반으로 한 범위는 양쪽 OCR이 모두 놓친 모든 문자를 포괄하지 못한다.

과거 446개 대상의 재관찰에서 엔진 출력 일치 74, 미해결 369, 비교 불가 3이었다. 출력 일치는 실제 정답률이 아니다. 생성형 OCR/GLM/VLM의 과거 비교는 보존했지만 현재 운영 경로에 추가하지 않았다.

### 6.3 Native PDF

`get_drawings()`와 Native text 추출을 사용한다. 84A 전체 페이지에서 일반 path는 11,531/17,920개, line은 16,941/175,212개, word는 392/0개였다. Target word 0은 화면상 문자가 없다는 뜻이 아니다.

V1은 선분·곡선 support 비교에서 1,621개 REVIEW, V3는 Native word와 반대편 OCR에서 421개 REVIEW 가설을 만들었다. 중심선 support 정규화 V2는 존재하지만 독립 변경 후보 경로가 완성된 것은 아니다.

PDF clip, fill, opacity, occlusion을 최종 렌더와 완전히 동일하게 재구성하지 않았다. Native primitive 존재와 화면에서 실제 보임은 별도 문제다.

## 7. Evidence·Event·검증·협력

### 7.1 공통 Evidence

Evidence는 ID, source algorithm, 양쪽 Frame·geometry, 비교 좌표·transform, 관측, coverage/comparability, source observation IDs, lineage, uncertainty, reason codes, event eligibility를 갖는다.

원본 OCR과 suppressed Raster는 보존하되 자동 Event 생성 대상이 아닐 수 있다. bbox 중첩은 `POSSIBLE_DUPLICATE`이며 동일 사건 증명이 아니다. 실제 중복 병합에는 검증된 동일 사건 근거가 필요하다.

구체적인 `MOVED`, `TEXT_CHANGED`, `NUMERIC_CHANGED`에는 실제 대상 대응과 해당 before/after 근거가 필요하다. 부족하면 `UNKNOWN_CHANGE`로 남긴다.

과거 Stage 07 결과는 Evidence 4,243개, 잠정 Event 2,622개였다. 모두 실제 사건이라는 의미가 아니며 자동 CONFIRMED는 0개다.

### 7.2 검증과 제한 재관찰

무결성 검사는 ID·Frame·변환·해시·lineage·원본 참조·Event 소속을 확인한다. one-to-one 공간 링크도 자동 실제 동일성으로 간주하지 않는다.

문맥 측정은 대상 바깥 주변 잉크의 정합 일치를 진단하며 새 국소 변환을 적용하지 않는다. 새 detector polygon, 판독 대안, 반대편 경쟁, 양방향 coverage가 부족하면 `AMBIGUOUS`, `UNMATCHED`, `NOT_COMPARABLE`로 남긴다.

OCR과 무관한 실제 물리 변화도 표현할 수 있지만, 자동 잔차는 `OBSERVED_UNVERIFIED`다. 출처 있는 수동 영상 검증 없이 확정하지 않는다. Stage 08 최소 종료의 실제 자동 확정과 suppressed 승격은 0개였다.

### 7.3 Site 기반 협력 연구

Site는 가까운 근거를 재관찰하기 위한 검토 단위이며 사건이 아니다. 기존 Evidence/Event를 삭제하거나 병합하지 않고 hypothesis revision을 추가한다.

OCR 차이 후보가 raw/retained Raster를 조회하고, 물리·문자 불확실 후보가 제한된 로컬 detector/recognizer를 요청한다. 후속 Geometry/Native 관측도 기존 Site 범위에서 수집한다.

기존 실험에서 Site 437개, 신규 OCR 호출 24회, Geometry 12요청 완료, Native 24요청 완료를 기록했다. 같은 면 Native↔LSD의 25개 연결 중 21개는 모호했다. 후속 개별 쌍·투영 구간 측정은 대안을 세분화했지만 이 모호성이 실제 해결됐다는 증거는 없었다.

요청 예산·반환 상한·잘림·실패·미처리를 구분한다. 후보가 늘거나 연결 목록이 바뀐 것은 실제 변경 발견 또는 성능 향상의 증거가 아니다.

## 8. 기존 Ontology와 의미 해석

기존 [TTL 스키마](../ontology/schemas/fpue_understanding_v0_5.ttl), [Python 어휘](../ontology/vocabulary.py), [규칙](../ontology/rules.py)을 재사용한다.

- 스키마 버전: `0.5.1-opening-catalog-and-boxed-labels`.
- 현재 파일 직접 파싱: 970 triples, OWL class 110, datatype property 57, object property 70. 과거 Stage 09 보고서의 803 triples 등은 당시 스키마 inventory이며 현재 값으로 혼용하지 않는다.
- SpaceTerm 14개, CodeFamilyConcept 7개.
- `https://example.org/fpue/understanding/0.5#`와 규칙의 `https://example.org/fpue/ontology#`는 다른 네임스페이스다.

용어·Catalog 연결은 어휘적 후보 연결이지 인식 정답 검증이나 실제 객체 Grounding이 아니다. 의미 해석 sidecar는 원래 Event의 검증 상태를 승격하지 않는다. 없는 단위·공간 귀속·재질·문 유형을 추측하지 않는다.

과거 Stage 09 실제 결과는 PARTIAL 1,477, AMBIGUOUS 1,031, UNAVAILABLE 114, SUPPORTED 0이며 Event 2,622개는 모두 REVIEW/UNKNOWN_CHANGE였다. LabelAssociation 서명 검사는 통과했어도 실제 적용 0, 보류 257이었다.

## 9. 고객 UI와 CLI의 차이

UI는 파일·페이지 선택, Target 사각형 ROI, 비교, 양쪽 번호·한국어 목록, Target PNG/CSV를 제공한다. 페이지 쌍과 ROI별 결과를 구분하며 입력·ROI 변경 시 결과와 다운로드를 무효화한다.

검증된 정합에서 CPU 로컬 PP-OCRv6의 PaddleOCR 3.x `predict()` API를 사용한다. 기본 로컬 진입점은 모델이 없으면 자동 다운로드하지 않고 상태를 알린다. 별도 Cloud 진입점은 기존 모델의 공식 고정 revision을 명시적으로 내려받아 크기·SHA-256을 검증한다. [배포 구성 및 한계](../README.md#streamlit-community-cloud-배포-준비)를 참조한다. PaddleOCR 2.x를 기본 모델로 조용히 대체하지 않는다. Native Text는 지원되는 PDF 쌍에서 조건부로 사용한다.

목록에는 최대 50개를 표시하지만 전체 retained/검토 결과는 내보낸다. Reference 파랑, Target 빨강이며 `PROJECTED` 위치를 실제 관측으로 표현하지 않는다.

CLI는 Raster 비교 엔진이다. UI의 OCR·융합·의미 해석을 모두 실행하는 명령으로 설명하면 안 된다. 선택적 Tesseract ROI OCR은 PP-OCR와 별도 경로다.

## 10. 공간명 Symbol Library v2

### 10.1 표본과 정규화

공간 유형 12종과 숫자를 별도 표본으로 유지하며 기존 원본 라이브러리는 총 18개 구성요소 표본이다. 원본 v2는 Tight mask와 프레임 여백을 보존한 `frame_mask`를 함께 저장한다.

채택한 입력은 **사각형 기준 Crop + 고정 64×32 INTER_NEAREST**다. 입력·표본 모두 같은 방식으로 정규화하며 종횡비 점수 보정은 적용하지 않는다.

번호가 있는 공간명은 잉크 열 사이의 분할 후보에서 유형과 번호를 독립 비교한다. 같은 값의 복수 표본은 보존하고 값별 최고 점수를 사용한다.

### 10.2 점수와 상태

평균을 빼지 않는 정규화 상관을 사용한다. ±3px 이동의 최고 점수를 얻는다.

```text
similarity(q,t) = max_shift sum(q*t) / sqrt(sum(q²)*sum(t²))
numbered_label_score = min(type_score, identifier_score)
```

Top-1 Similarity `>=0.556`은 현재 표본에서 도출한 잠정 검토 기준이다. Matching Margin은 기록하지만 필수 판별 조건이 아니다. 점수는 확률이 아니다.

기준 미달과 후보 미생성도 입력 상자·좌표·원본 관측·사유와 함께 보존한다. 상자 위치는 방의 경계나 면적이 아니다.

### 10.3 여섯 도면 결과

| 도면 | 상자 관측 | 공간명 검토 후보 | 기준 미달 | 후보 미생성 |
|---|---:|---:|---:|---:|
| 84A 승인도 | 45 | 14 | 21 | 10 |
| 84A 실시도 | 39 | 13 | 25 | 1 |
| 84B 승인도 | 52 | 14 | 25 | 13 |
| 84B 실시도 | 45 | 14 | 26 | 5 |
| 84C 승인도 | 45 | 14 | 21 | 10 |
| 84C 실시도 | 40 | 14 | 22 | 4 |
| 합계 | 266 | 83 | 140 | 43 |

검토한 검출 공간명에서 후보가 일치했지만 미검출 상자를 포함하는 전수 검출 재현율은 아니다. 84A 승인도는 라이브러리 원본으로 독립 검증이 아니다. 다른 프로젝트·서체·해상도 일반화는 미검증이다.

벡터 마스킹·최소 폭·밝기 선택·Soft Weight는 별도 실험했지만 실제 실패의 일반적 회복을 입증하지 못해 기본 매칭에 적용하지 않았다.

### 10.4 Ontology Candidate

12개 유형은 기존 SpaceType 개체 11개에 연결된다. 가족욕실·부부욕실은 Bathroom을 공유하되 `Family`/`Primary`를 보존한다. 침실1·2·3은 유형과 문자열 번호를 분리한다.

| 라이브러리 유형 | 기존 `SpaceType_*` 개체 | 구분값 |
|---|---|---|
| 침실 | Bedroom | 번호 별도 |
| 거실 | LivingRoom | 없음 |
| 주방/식당 | KitchenDining | 없음 |
| 현관 | Entrance | 없음 |
| 드레스룸 | DressingRoom | 없음 |
| 실외기실 | OutdoorUnitRoom | 없음 |
| 다용도실 | UtilityRoom | 없음 |
| 가족욕실 | Bathroom | Family |
| 부부욕실 | Bathroom | Primary |
| 발코니 | Balcony | 번호 별도 |
| 하향식피난구 | EvacuationArea | 없음 |
| 팬트리 | Pantry | 없음 |

`ontology_candidate`에는 실제 존재하는 `space_type_iri`, 가능하면 `space_term_iri`, `qualifier`를 기록한다. 발코니2처럼 등록되지 않은 조합은 유형·번호를 유지하고 SpaceTerm만 `null`이다. `grounded_space_id`는 `null`로 둔다.

새 OWL 클래스·SpaceType·SpaceTerm은 만들지 않았다. 매핑 버전과 스키마·어휘 해시를 기록하며 기존 관측·점수·좌표는 변경하지 않았다.

## 11. Circular Symbol Library v1

### 11.1 구성과 기본 매칭

기존 검토 원형 18개에서 유형/번호를 나누어 36개 구성요소 표본을 유지한다. 유형은 WD/FSD/SD/PD/AW/PW/AG 7종, 번호는 1~5 5종이다. 동일 코드의 복수 표본을 삭제하지 않는다.

원 중심선으로 상단 번호·하단 유형을 나누고 각각 64×32 고정 크기로 정규화한다. 문자 Tight Crop, OCR, 새로운 특징 추출 없이 기존 상관 함수를 재사용한다.

유형·번호별 표본 순위와 값 순위를 기록하고 미등록 코드 조합도 보존한다. 구성요소 독립 1위 조합과 `min(type,number)` 코드 순위는 다른 정보다.

### 11.2 프레임·중앙선 제외 별도 실험

원본 PDF의 원호와 중앙선 stroke를 동일 렌더러·절대 픽셀 원점에서 다시 렌더하고 실제 비백색 영역을 제외했다. 마스크는 기존 Crop·분할·정규화와 동일 변환을 거친다. 결과를 보고 폭을 조정하지 않았다.

±3px의 각 이동에서 입력 마스크와 템플릿 마스크의 교집합 `C`를 사용한다.

```text
masked_score = sum_C(q*t) / sqrt(sum_C(q²)*sum_C(t²))
```

분자와 양쪽 분모에 같은 `C`를 사용한다. 기존 0-잉크 패딩은 유효한 흰 배경으로 유지하며 실제 관측 픽셀 수와 패딩 포함 수를 구분한다. 공통 영역이나 잉크 에너지가 없으면 0점이 아니라 점수 미생성이다.

현재 실험은 원호와 중앙선을 **함께** 제외한 효과이며 원호만의 인과적 효과가 아니다. 원 바깥 모서리와 외부 간섭선은 남는다.

### 11.3 독립 다섯 도면의 저장 결과

코드 90개와 비코드 130개를 모두 비교했다.

| 지표 | 전체 반원 | 프레임·중앙선 제외 |
|---|---:|---:|
| 유형 Top-1 정답 | 84/90 | 88/90 |
| 번호 Top-1 정답 | 69/90 | 85/90 |
| 독립 구성요소 조합 정답 | 66/90 | 83/90 |
| min 코드 첫 항목 정답 | 65/90 | 82/90 |
| min 코드 단독 Top-1 정답 | 61/90 | 81/90 |
| 코드 최상위 동점 | 16/90 | 3/90 |
| 완성 후보 미생성 | 0/220 | 115/220 |

미생성 115개는 모두 비코드였다. 유형 기존 오류 6개 중 5개, 번호 오류 21개 중 18개가 회복됐으나 기존 정답에서 신규 유형 오류 1개·번호 오류 2개도 발생했다. 따라서 프레임 제외가 모든 관측에서 우월한 것은 아니다.

min 결합은 한 구성요소의 낮은 점수 때문에 다른 구성요소의 여러 값이 같은 최고 점수를 갖게 할 수 있다. 구성요소가 정확해도 완성 코드 순위가 동점일 수 있어 독립 1위 조합을 별도로 사용한다.

## 12. Circular Symbol Map과 Ontology Candidate

### 12.1 존재 후보와 식별 분리

- 전체 프레임 Code Similarity `>=0.7141`을 잠정 `REVIEW_CANDIDATE` 존재 기준으로 사용한다.
- 주 식별 후보는 프레임 제외 유형·번호의 독립 1위 조합이다.
- 전체 프레임 독립 조합은 보조 후보로 남긴다.
- 유형과 번호의 일치·불일치를 각각 기록한다.
- min 점수·동점은 보존하지만 최종 후보 명칭 결정에는 사용하지 않는다.
- 구성요소 동점·미생성은 강제 확정하거나 보조 후보로 조용히 대체하지 않는다.

6개 도면 각각 원형 44개를 보존하여 전체 264개다. 검토 후보 108개와 나머지 156개를 모두 남긴다. 라이브러리 원본 84A 승인도 결과는 별도 구분한다.

### 12.2 Catalog 연결

기존 7개 유형·14개 Catalog 코드만 재사용한다. 검토 후보 108개 중 106개는 실제 CatalogEntry IRI에 연결되고 미등록 SD/3 두 건은 `null`이다.

기존 조합은 WD/1·2, FSD/1, SD/1, PD/1·2·3, AW/1, PW/1·2·3·4·5, AG/1이다. 초기 어휘 Catalog이며 해당 프로젝트의 실제 범례·문호 일람표 전체를 검증했다는 뜻은 아니다.

Catalog에 있는 잘못 인식된 코드를 정답으로 교정하지 않는다. 코드 유형과 번호, 후보 원문, 주·보조 결과, 점수·동점·좌표를 유지하며 `grounded_opening_id`는 `null`이다. 연결 규칙 버전과 스키마·어휘 해시를 기록한다.

## 13. Unified Symbol Map v1

Ontology 후보 연결이 완료된 두 Map을 같은 도면끼리 통합했다. Frame ID·역할·원본 해시·Native/PDF 좌표와 양방향 변환, 스키마 출처를 검사한다.

원본 심볼별 데이터 전체는 `source_maps`에 보존하고 공통 관측 인덱스에서 원본 pointer를 참조한다. 공통 필드는 kind, observation/symbol ID, candidate, status, geometry, ontology candidate, source/evidence다.

| 도면 | 전체 관측 | 공간명 검토 | 원형 검토 | 나머지 |
|---|---:|---:|---:|---:|
| 84A 승인도 | 89 | 14 | 18 | 57 |
| 84A 실시도 | 83 | 13 | 18 | 52 |
| 84B 승인도 | 96 | 14 | 18 | 64 |
| 84B 실시도 | 89 | 14 | 18 | 57 |
| 84C 승인도 | 89 | 14 | 18 | 57 |
| 84C 실시도 | 84 | 14 | 18 | 52 |
| 합계 | 530 | 83 | 108 | 339 |

중심·폭·높이·반지름은 심볼 프레임에서 직접 얻은 속성이다. 실제 방·문·창호의 폭·면적이 아니다. 검증 Overlay는 공간명 파랑·원형 초록이며 고객 UI는 변경하지 않았다.

## 14. Symbol-guided Geometric Parsing v1

### 14.1 Anchor와 탐색

84A 승인도·실시도의 원형 검토 후보 각 18개, 총 36개 Anchor를 독립 처리했다. 기존 Observation/Symbol/Frame ID, 중심·반지름, 코드 유형·번호, Ontology 후보, 인식 점수·불확실성을 그대로 가져왔다.

각 Anchor 중심에 반지름 2r·4r·8r 디스크를 설정하여 총 108개 국소 범위를 만들었다. 모든 방향을 탐색하며 특정 배치 방향을 고정하지 않았다. 분석 입력은 Overlay가 아닌 원본 PDF다.

### 14.2 관측과 후보

범위와 교차하는 선분·cubic·quad·사각형 및 원본 path 정보를 보존한다. 평행성, 간격, 연결 그룹, 교차·접촉과 기하 motif를 기록한다. 원형 프레임·구분선·문자와 외부 기하의 구분 근거도 보존한다.

후보별로 원본 벡터 ID, bbox·중심, 길이·방향, Anchor 상대 위치, 중심 거리, 실제 기하까지의 최단 거리와 r 정규화 거리를 기록한다. cubic 최단 거리는 거리 함수의 정지점 후보와 양 끝점으로 평가한다.

코드 후보는 기하 필터가 아니다. 코드와 Ontology 후보를 반사실적으로 바꿔도 36개 Anchor의 모든 탐색 범위 기하 결과가 동일함을 확인했다. 잘못된 코드가 다른 기하 가능성을 제거하지 않는다.

### 14.3 결과와 한계

| 항목 | 승인도 | 실시도 |
|---|---:|---:|
| Anchor | 18 | 18 |
| 국소 범위 합집합의 primitive | 10,799 | 77,755 |
| 보존한 원본 path | 7,220 | 12,455 |

실시도 2r에는 후보 미생성 3건이 있었고 8r는 36개 모두 복수 후보였다. 실제 문짝·프레임·트랙 일부가 후보에 포함되지만 벽·치수선·문자·설비도 섞인다.

36개 8r 원본 확대를 육안 검토했으나 이는 부분 지지기하 검토다. 2r/4r 72건을 개별 완전 객체 정답으로 판정한 것이 아니며 실제 객체 전체 포함 여부는 확정하지 않았다.

문은 회전 원호와 문짝 선, 창호는 평행 프레임·트랙이 단서가 될 수 있지만 비독점적이다. 거리만으로 대응하지 않는다. 실시도 C4의 13개 짧은 선분 원호를 기존 원호 조건에서 재조립하지 못한 것이 다음 정규화 단계의 동기가 됐다.

## 15. Geometry Canonicalization v1

15.1~15.5는 보존된 초기 v1 실행 기록이다. 이후 방사 목적함수와 표현 일관성 보완은 15.6을 참조한다.

### 15.1 원본과 공통 모델의 관계

36개 Anchor의 기존 국소 벡터 합집합을 도면별로 한 번 처리하고 기존 108개 범위에 재연결했다. 원본 primitive·path·edge·진행 방향·위상을 삭제하거나 공통 모델로 덮어쓰지 않는다.

공통 모델은 Canonical Geometry ID, Frame, Geometry Type, Native/PDF parameters, fitting errors, source path/primitive IDs, method, status를 갖는다.

범위별로 모든 원본 지지 primitive가 있는 complete support와 일부만 있는 partial support를 나눈다. 이는 모델 전체가 디스크 내부에 있다는 뜻은 아니다.

### 15.2 사전 고정 허용오차

| 조건 | 값 |
|---|---:|
| 끝점 연결·직선 최대 지지 오차 | 0.1 PDF pt |
| 원호 최대 반경 오차 | 0.25 PDF pt |
| 사각형 최대 꼭짓점 오차 | 0.1 PDF pt |
| 직선 방향·사각형 직교/평행 오차 | 1° |
| 원호 normalized RMS | 0.005 이하 |
| 곡률 CV | 0.2 이하 |
| 원호 sweep | 30~360.001° |
| Polyline 최소 선분 / 꼭짓점 회전 | 4개 / 최대 45° |
| circle design condition | 1,000,000 이하 |
| cubic fit / RMS 표본 | 25 / 129개 |

현재 2× Native에서 길이 허용오차는 PDF pt의 2배 px다. 규칙은 실제 결과를 보고 반복 조정하지 않았다. 특정 path ID는 진단에만 사용했으며 검출 조건이 아니다.

### 15.3 직선·원호·사각형

**직선:** 공선·연속 체인을 구성하고 각 원본 선분의 방향과 전체 지지 오차를 검사한다. 시작/끝은 Native 사전순으로 표준화한다. 분기점에서 체인 확장을 멈추며 원래 교차·접촉을 별도 보존한다.

**원호:** cubic은 기존 `fit_arc`를 중심 이동·스케일 정규화한 입력에 재사용한다. Polyline은 연속점의 circle least squares를 계산한다.

```text
radial_residual_i = ||point_i - center|| - radius
radial_RMS = sqrt(mean(radial_residual_i²))
normalized_RMS = radial_RMS / radius
```

Polyline RMS는 꼭짓점과 각 구간 중점 표본의 값이며 연속 길이 가중 적분이 아니다. 최대 오차는 선분 정사영 또는 cubic 거리 제곱 도함수의 실근까지 평가한다. 방향·곡률·sweep·수치 조건이 성립하지 않으면 원본과 거부 사유를 보존한다.

**사각형:** 명시적 rectangle/quad와 폐합 네 직선에서 폐합·직교·평행·꼭짓점 오차를 검사한다. 회전 사각형도 처리하며 폭=긴 축, 높이=짧은 축, 방향=0~180° 표준형이다. 정사각형의 90° 대칭을 처리한다.

### 15.4 실제 결과

| 도면별 고유 집계 | 승인도 | 실시도 |
|---|---:|---:|
| 전체 직선 모델 | 5,976 | 46,422 |
| 복수 선분 통합 직선 | 211 | 9,176 |
| cubic 기반 원호 | 3,390 | 5,033 |
| Polyline 추가 원호 | 0 | 2 |
| 사각형 | 197 | 270 |
| 공통 모델 없는 primitive | 953 | 2,149 |
| 복수 모델 참조 primitive | 20 | 406 |

총 공통 모델 61,290개, 미해결 primitive 3,102개다. 복수 참조 426개는 구성 직선과 상위 원호/사각형 공존을 포함하며 경쟁 객체 426건이 아니다. 원본 edge 80,976개와 직선 edge 접촉·교차 74,240건을 보존했다.

실시도 C4의 13개 선분 전체는 반지름 약 67.0553 Native px, sweep 약 89.8681°, radial RMS 약 0.097122px, normalized RMS 약 0.00144839, 최대 반경 오차 약 0.213616px의 원호 하나로 정규화됐다. 원본 도면 절대 중심 좌표는 공개본에 싣지 않는다.

두 번째 Polyline 원호는 전체 path가 아니라 5구간의 부분 가설이다. 모든 비원형 곡선을 보편적으로 배제했다거나 실제 문을 두 개 더 검출했다고 해석하지 않는다.

### 15.5 검증

분할/단일 직선, cubic/Polyline 원호, rectangle/네 선분 사각형의 동등 표현과 이동·회전·배율 일관성을 검사했다. 표현 순서에 따른 직선 시작점 역전, 사각형 축 교환 문제를 수정했으며 허용오차는 바꾸지 않았다.

61,290개 모델 전체의 원본 참조·단위·오차·범위 연결을 검산하고 RMS/normalized RMS/PDF 오차 단위도 별도로 재계산했다. 원본 비교 이미지와 확대 사례도 검토했다.

하지만 전체 모델의 실제 수학적 정답 GT가 없으므로 오정규화율 0%를 주장하지 않는다. 평면 그래프 완성, 전체 벽/공간 파싱, Geometric Pattern Library, 문 유형·Grounding·전후 변경 탐지는 수행하지 않았다.

### 15.6 방사 목적함수와 분할 표현 일관성 보완

규칙 `geometry_canonicalization/1.1`은 기존 `fit_arc`를 초기값으로 재사용하되 Bézier·Polyline 모두 경로 길이 가중 방사 오차를 최소화한다.
중복 공선 분할점은 corner·곡률 분석에서만 수치적으로 제외하고 원본 점·edge는 보존한다.
분할된 사각형 변도 같은 사각형 후보로 표현하며 projective Native/PDF 변환은 거부한다.
기존 기하 판별 허용오차는 조정하지 않았고, RMS 정의 변경을 버전과 출처로 구분했다.

36개 Anchor·108개 범위의 같은 원시 관측에 적용한 결과는 직선 52,398개, 원호 8,425개, 사각형 470개로 총 61,293개다.
초기 모델의 지지 기하 집합은 모두 유지됐으며 추가 사각형 3개는 작은 채움 외곽선으로 실제 문·창호 검출 증가가 아니다.
C4는 반지름 67.0195 Native px, sweep 89.8091도, 길이 가중 RMS 0.058332px, 최대 반경 편차 0.129699px다.
구·신 RMS는 정의가 달라 직접적인 개선율 계산을 하지 않으며, 같은 새 목적함수에서 초기값의 RMS는 0.098930px였다.

전체 모델의 원본 참조·좌표·허용오차, 원호 8,425개의 고차 적분 RMS, 보호 파일 3,072개와 기존 v1 결과의 불변성을 확인했다.
관련 회귀는 41개 통과했다. 36개 8r 패널의 육안 비교는 전체 모델의 독립 정답 판정이 아니다.
상세 수학·36개 Anchor 표·진단 이미지·미해결 사례는 로컬 전용 상세 보고서에 있다.
이 상세 문서는 원본 좌표를 포함하여 공개 제외 정책을 유지한다.

### 15.7 복합 기하 관계 분석 v1

[composite_geometry.py](../floorplan_change/composite_geometry.py)는 Canonicalization 1.1의 결과를 변경하지 않고 정규화 기하 사이 국소 관계와 복합 가설을 추가한다.
기존 endpoint/contact graph, segment nearest, 평행 관계와 연결 성분 계산을 재사용했다.
기하 생성에는 심볼 코드/Ontology를 입력하지 않으며 생성 뒤에만 기존 어휘와의 넓은 의미 양립성을 기록한다.

36개 Anchor·108개 범위에서 Canonical Node 61,293개와 국소 관계 111,044개를 저장했다.
원호–문짝, 평행 rail/직교 connector/사각형 context, 사각형 내부 선분의 수치와 원본 지지를 보존한다.
LINE뿐 아니라 관측된 RECTANGLE 경계도 문짝의 지지 표현으로 접근하여, 이전에 누락됐던 Polyline 원호 주변의 두 사각형 대안을 함께 확인했다.
이것은 문짝이나 frame의 실제 객체 확정은 아니다.

| 집계 | 승인 | 실시 |
|---|---:|---:|
| Anchor별 범위 중복 통합 atomic 대안 | 9,493 | 52,083 |
| Anchor를 무시한 구조 키 | 7,417 | 33,280 |
| 대안을 공유 참조하는 family | 3,774 | 5,313 |

총 61,576개 대안은 실제 객체 수가 아니며, family 9,087개도 판별로 살아남은 객체 수가 아니다.
같은 원호의 여러 문짝 대안을 참조로 공유할 수 있지만 서로 다른 대안과 지지는 삭제하지 않았다.
문제가 됐던 두 복잡한 8r 범위는 기존 Motif 436/516개에서 새 atomic 대안 18,232/18,074개로 늘었다.
한 범위 내 동일 원호의 단순 중복보다 서로 다른 작은 곡선과 짧은 선분 조합이 주요 원인이다.
결과에 맞춘 최소 반지름/길이비 등의 새 판별값은 추가하지 않았다. **후보 폭증 해결이나 검출 정확도 향상은 달성했다고 주장하지 않는다.**

대표 검토에서 창호/미닫이와 양립하는 rail과 끝단 기하는 관측했지만 둘의 고유 구분은 미확정이다.
AG 주변의 단순 평행 묶음과 이웃 대각선 사각형을 그릴 정답으로 선택하지 않았고, 내부 반복 louvers 확보도 미확정이다.
기존 모든 원본/Canonical Node는 보존했으나 일부 기존 Motif 지지는 새 복합 패턴으로 포장되지 않았다.
따라서 데이터 보존과 완전한 객체 지지 coverage를 구분한다.

[실행기](../comparison_validation/run_composite_geometry.py)와 [독립 감사기](../comparison_validation/audit_composite_geometry.py)를 추가했다.
관련 회귀 50개, 전체 Node/관계/가설 수치 감사와 기존 보호 파일 3,156개의 해시 일치를 확인했다.
실제 기하의 이동·회전·균일 배율·반사 특징 검증에서 최대 오차는 약 1.81×10⁻⁹다.
36개 8r 비교와 선택한 확대 이미지를 육안 검토했으며 모든 대안의 개별 정답 라벨링은 아니다.
기존 Library/Map/Ontology/Canonicalization/UI는 변경하지 않았고 Grounding은 null이다.

전체 범위 표, 수식, 대표 원본 지지와 실패·미확정은 로컬 전용 상세 보고서에 있다.
원본 좌표가 있는 상세 보고서·JSON/CSV/이미지는 기존 정책대로 공개하지 않는다.

### 15.8 크기 기반 복합 기하 판별 v1.1

[scale_aware_geometry.py](../floorplan_change/scale_aware_geometry.py)는 기존 Composite v1의 원호–경계 가설 57,691개를 그대로 입력으로 받는 별도 실험 층이다.
원본 61,576개 가설과 기하 모델/관계는 변경하지 않고, 분석 밖 3,885개도 미평가 참조로 보존한다.
새 모델 fitting/원본 벡터 추출/인식/객체 분류를 추가하지 않았다.

같은 절대 접촉 허용폭이 작은 원호에서 반지름보다 커지는 문제를 확인하고, 상대 접촉과 두 실제 경계 끝점의 네 결합 대응을 비교했다.
각 대응의 pivot/distal/length/angle을 함께 보존하며 독립 최솟값을 조합하지 않는다.
사전 고정한 로그 간격의 τ 7개를 전체 36개 Anchor·108개 범위에 적용했다. 운영 임계값은 선택하지 않았다.

표시용 τ에서 상대 선분 접촉은 113개, 결합 상대 끝점 조건은 48개 atomic 가설을 유지했다.
이는 고유 arc–leaf-boundary 23개, 원호 family 17개이며 실제 객체 수가 아니다.
유지 지지 23개의 원본 확대를 검토했지만 여전히 6개 family에 복수 경계 대안이 남는다.
엄격한 τ에서는 유효한 출입구 주변 지지도 탈락하므로 후보 감소를 검출 정확도나 Recall로 해석할 수 없다.

입력이 이미 절대 접촉을 통과한 가설이어서 상대 조건과 절대/상대 상한 결합의 유지 집합은 같다.
끝점 오차에서 유도되는 길이/방사각의 필요조건도 독립 근거가 아니므로 재적용에 따른 추가 감소를 주장하지 않았다.
문짝과 문틀/닫힘 위치의 의미적 역할, 부분 leaf coverage와 전체 문자/설비 GT는 미확정이다.

[실행기](../comparison_validation/run_scale_aware_geometry.py)와 [독립 감사기](../comparison_validation/audit_scale_aware_geometry.py)는
고유 pair 35,605개의 네 대응 142,420개, 범위별 3,240개 집계와 분모를 검증했다.
관련 회귀 60개와 기존 파일 64,802개의 SHA-256 불변성을 확인했다.
실제 모델 변환에서는 상대 특징/대응은 유지되지만 절대 조건은 배율에 따라 달라지는 반례도 기록했다.
기존 Canonicalization/Symbol/Map/Ontology/UI/원본과 기존 실험 결과는 변경하지 않았다.

로컬 전용 상세 기술 보고서에 분포·수식·전체 범위·실패와 미확정을 기록했다.
원본 좌표가 있는 보고서와 실험 JSON/CSV/이미지는 로컬 전용이며 공개하지 않는다.

## 16. 공개 Symbol Library 분리 구현

### 16.1 필요한 이유와 보존 범위

기존 공간명 JSON은 원본 크기의 `mask`/`frame_mask`와 도면 좌표를, 원형 JSON은 원본 반원 Crop의 `frame_gray`와 위치·Frame 정보를 포함한다. 이 필드를 삭제하면 원형 로더의 크기 검증과 원본 PDF 마스크 재현이 깨진다.

따라서 기존 파일은 로컬에 그대로 보존하고 **별도 `public_symbol_library/1` 형식**을 만들었다. 공개 배포에 원본 JSON을 몰래 덮어쓰지 않았다.

공개본:

- [공간명 정규화 라이브러리](../ontology/public/space_symbol_library.json).
- [원형 정규화 라이브러리](../ontology/public/circular_symbol_library.json).
- 기존 표본 수·유형·번호·복수 표본을 보존한다.
- 실제 matcher가 사용하는 64×32 잉크를 `ink_u8`로 저장한다.
- 원형은 기존 고정 규칙으로 만든 64×32 `valid_mask`도 보존한다.
- 원본 Crop 배열·절대좌표·원본 관측 ID·페이지 metadata는 싣지 않는다.
- 표본 ID는 원본 정렬 순서를 유지하는 공개용 ID다.
- 원본 라이브러리 파일 해시·원래 method·마스크 규칙 해시와 비배포 출처 상태를 기록한다.

정규화는 기존 INTER_NEAREST 한 번의 결과를 저장하는 것이며 새 Tight Crop·특징·가중치·임계값을 추가하지 않는다. 공개 템플릿도 원본에서 유래한 시각 특징이며, 권한 없이 자유롭게 배포할 수 있는 독립 저작물이라고 주장하지 않는다.

### 16.2 로더와 실행 영향

기존 로더는 두 형식을 구분한다. 기본 위치에 로컬 원본 라이브러리가 있으면 기존 동작을 유지하고, 원본이 없는 공개 checkout에서는 공개본을 선택한다. 명시적으로 잘못 지정한 파일은 다른 파일로 대체하지 않고 오류다.

전체 프레임 점수와 독립 구성요소 매칭은 공개본으로 실행할 수 있다. 프레임 제외의 템플릿 측 입력도 저장 마스크로 실행 가능하다. 새 입력의 마스크 생성에는 해당 입력 PDF·벡터·stroke 정보가 필요하다.

공개본에는 원본 관측 ID가 없으므로 원형 매칭의 `exact_library_source_observation`, `shares_library_source_pdf_page`는 `null`이다. 이를 `false`로 만들어 독립 평가 데이터라고 오인시키지 않는다.

공개본의 JSON·표본 ID·library digest는 원본과 다르다. 인식 점수가 같아도 과거 출력 전체의 byte-identical 재현은 아니다. 공개 템플릿을 원본 표본처럼 연장하거나 과거 실험의 원본 provenance 검증에 넣지 않는다.

JSON 규칙·라이브러리와 TTL은 Git 줄바꿈 자동 변환에서 제외하여, CRLF/LF 변환으로 기록된 파일 해시가 달라지지 않게 했다.

### 16.3 공개본만으로 재현할 수 없는 것

1. 원본 PDF의 source hash·페이지·절대 픽셀 원점과 템플릿 Crop의 대조.
2. 과거 여섯 Map의 좌표·관측 ID·원본 라이브러리 digest 일치 검증.
3. 과거 36개 Anchor/108개 범위·61,290개 모델의 전체 재생성.
4. 과거 OCR replay 관측과 모델 가중치가 필요한 동일 실행.

공개본으로 가능한 것은 정규화 템플릿 기반 매칭, Masked NCC, 합성 입력의 계약·회귀 테스트와 자신의 권한 있는 새 입력 분석이다. 비배포 자료가 필요한 테스트는 명시적으로 SKIP하며 성공으로 세지 않는다.

## 17. 공개 저장소 구성과 데이터 제외 정책

공개 대상은 Python/UI 소스, 테스트, 의존성 명세, 기존 Ontology 스키마·어휘, 공개 정규화 Library, 이 종합 보고서와 선택한 좌표 없는 집계다.

| 공개 집계 | 의미 |
|---|---|
| [공간명 6개 도면 CSV](../comparison_validation/boxed_label_symbol_matching/spatial_symbol_map/summary.csv) | 관측·검토·미생성 수 |
| [Unified 집계](../comparison_validation/unified_symbol_map_v1/summary.json) | 530개 보존과 후보 구성 |
| [국소 기하 집계](../comparison_validation/symbol_guided_geometric_parsing_v1/summary.json) | 36 Anchor/108범위의 처리 상태 |
| [정규화 집계](../comparison_validation/geometry_canonicalization_v1/summary.json) | 모델 종류·수·오차 분포 |
| [정규화 규칙](../comparison_validation/geometry_canonicalization_v1/rule.json) | 사전 고정 허용오차 |
| [원형 마스크 규칙](../comparison_validation/circular_code_symbols/frame_exclusion_rule_v1.json) | 기존 프레임 제외 규칙 |

원본 PDF, GT·주석 이미지, test_images, 원본 심볼 JSON, 원본 Crop·Overlay·수동 검토 이미지, 개별 좌표를 포함한 Map/geometry JSON/CSV, 모델 가중치·환경·캐시·개인 경로가 포함된 원본 감사 기록은 제외한다.

기존 개별 단계 문서는 원본 위치·이미지·로컬 산출물을 참조할 수 있으므로 로컬에 보존하고 공개 기술 설명은 이 보고서로 통합한다. README의 과거 상세 실험 링크는 로컬 전용 자료를 가리킬 수 있다. 비배포는 원본 삭제를 의미하지 않는다.

과거 공간명 정규화·간섭 억제 실험의 세션 경로 의존 보조 스크립트 6개와 GT 검토 좌표를 내장한 사후 검토 스크립트 2개도 로컬에 보존한다. 운영 경로에서 시각화 helper를 재사용하는 검토 모듈의 고정 사례 좌표는 별도 비배포 `private_case_review.json`으로 옮겼다. 로컬에서는 같은 좌표를 읽으며 공개본에서 해당 사례 재생성은 이 입력을 요구한다. 채택된 인식 알고리즘은 공개 소스에 포함하며, 채택하지 않은 과거 실험을 공개본만으로 완전 재생성한다고 주장하지 않는다.

100 MiB를 초과하는 원시 JSON을 일반 Git에 넣지 않는다. LICENSE는 임의로 정하지 않았으며 공개 저장소라는 사실만으로 코드·도면·파생 자료의 무제한 재배포 권한을 부여하지 않는다.

## 18. 설치·실행·검증

프로젝트 루트에서 Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

OCR 운영 연결을 사용하려면 별도 의존성을 설치하고 라이선스·권한이 있는 모델을 로컬에 준비한다. 기본 의존성은 NumPy/OpenCV/SciPy/PyMuPDF/RDFLib/Streamlit이며 PP-OCR 명세는 별도다. 명세는 버전 범위가 있어 전체 환경 lockfile과 동일하지 않다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ppocr-research-cpu.txt
.\.venv\Scripts\python.exe main.py --ref reference.pdf --target target.pdf --ref-page 1 --target-page 1 --zoom 2 --roi "0.1,0.1,0.9,0.9" --output comparison_output
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
node --test tests\roi_frontend_test.mjs tests\event_viewer_frontend_test.mjs
```

파일명과 ROI는 문법 예시이며 자신의 입력에 맞춰 지정해야 한다. `--skip-registration`은 실제로 정렬된 입력에서만 사용한다. 공개 배포에는 샘플 원본 PDF나 로컬 모델이 없다.

권한 있는 원본 자료를 가진 유지보수자는 새 출력 폴더로 공개 라이브러리를 다시 생성할 수 있다.

```powershell
.\.venv\Scripts\python.exe -m floorplan_change.public_symbol_library --space-library ontology\space_symbol_library.json --circular-library ontology\circular_symbol_library.json --source-pdf source_drawings\reference.pdf --output new_public_libraries
```

실제 PDF는 원본 원형 라이브러리의 hash·Frame·페이지·렌더 설정과 일치해야 한다. 기존 출력 폴더를 덮어쓰지 않는다.

과거 단계별 테스트 개수는 당시 실행 기록이다. 이번 배포의 실제 테스트 수·SKIP·정규화 동등성 검증은 [배포 검증 결과](../publication_validation.json)에 별도로 기록한다. 테스트 통과를 실제 건축 객체 인식 정확도로 해석하지 않는다.

이번 변경 관련 로컬 회귀 65개는 모두 통과했다. 공개 파일만 추출한 별도 폴더의 전체 Python 회귀는 349개 중 336개 통과, 비배포 자료 관련 12개 SKIP, 기존 감사 실패 1개였다. 공개 기본 라이브러리 선택과 운영 모듈 import도 별도 확인했다. 이 환경의 PATH에는 Node.js가 없어 프런트엔드 두 스크립트는 실행하지 못했다. 새 UI 동작을 추가한 것은 아니다.

기존 전체 회귀에는 알려진 의존성 감사 실패 1건이 있다. `test_production_and_ppocr_research_dependencies_are_separate`는 함수 안에서 선택적으로 호출하는 `paddleocr` import까지 일괄 집계하여 빈 목록 조건에 실패한다. 원본 작업 폴더에서도 같은 실패를 재현했다. 이번 공개 배포 변경과 무관한 기존 검사라 숨기거나 SKIP 처리하지 않았으며, 전체 회귀가 모두 통과했다고 보고하지 않는다. 모델 import를 차단한 기본 Raster 실행 검사는 별도로 실행된다.

추가로 과거 고정 사례 사후 검토 실행기를 현재 환경에서 호출하면, 새 비공개 좌표를 읽기 전의 기존 `validate_inputs()`에서 Raster 기준선 불일치로 중단됐다. 현재 호출 결과는 region 22, raw 1,255px, retained 980px, suppressed region 102개였으며 과거 114/22,519/21,651/267과 달랐다. 원인이나 현재 기본 설정과 과거 환경의 동등성은 이번 배포에서 조사·수정하지 않았다. 따라서 과거 기준선 숫자와 해당 사후 검토의 현재 재실행 성공을 혼동하면 안 된다.

## 19. 남은 기술 과제와 다음 단계의 경계

1. **평가 데이터:** 양쪽 정확한 Native 위치·객체 대응·완전성을 갖춘 독립 사건 GT가 필요하다.
2. **일반화:** 현재 동일 프로젝트 표본에서 도출한 0.556/0.7141을 다른 서체·스케일·도면으로 검증해야 한다.
3. **기하 가시성:** PDF clip·fill·occlusion과 실제 렌더 지지, 짧은 선분·중복·분기 해석을 보완해야 한다.
4. **객체 가설:** 원호·직선·사각형에서 실제 문·창호·그릴로 가는 패턴 및 반례 검증은 아직 별도 단계다.
5. **Grounding:** 심볼과 실제 객체를 거리만으로 연결하지 않고 독립 기하·문맥·모호성을 검증해야 한다.
6. **공간 이해:** 라벨 상자에서 공간 폐합·방 경계·출입 연결을 직접 추정하지 않는다.
7. **변경 탐지:** 도면별 객체 확정과 전후 대응 이후에야 실제 구조 변경 명제를 평가할 수 있다.
8. **운영 통합:** Symbol/Unified/Canonicalization 연구를 고객 UI에 넣기 전 별도 승인과 회귀·사용성 검증이 필요하다.

현재의 성과는 **근거를 잃지 않는 비교 기반, 독립 심볼 인식, 기존 개념 후보 연결, 좌표 일관성 및 공통 수학 기하 표현**이다. 실제 건축 객체의 자동 이해·Grounding·변경 확정까지 완료했다고 표현하지 않는다.
