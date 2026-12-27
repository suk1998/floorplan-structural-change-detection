# Deployment validation

[한국어](VALIDATION.md)

2026-12-26. The [Ubuntu CPU validation run](https://github.com/suk1998/floorplan-structural-change-detection/actions/runs/51960556978) passed dependency installation, pip check, 115 tests, live OCR/fusion, PNG/CSV delivery and HTTP health on Ubuntu 24.04 / Python 3.12.16 without GPU.

A separate clean Windows Python 3.12.9 environment passed the same requirements, pip check, 115 tests, real CPU OCR/output checks and local HTTP health.

Two new synthetic vector PDFs and a nondefault ROI were used. Official UploadedFile objects were injected only at the upload-widget boundary. PDF parsing, registration, differences, OCR, fusion and rendering ran normally. Completed experiment-result replay was forbidden. No original drawings, ground truth or experiment caches were used; OCR reported `LOCAL_CPU_INFERENCE`. Two geometric regions and two representative events were produced. Selection, ROI-edit invalidation, Target PNG, six-column CSV and detailed JSON were verified.

Initial validation exposed an OpenCV/PaddleX dependency conflict. The compatible combination is NumPy 1.26.4, opencv-contrib-python 4.10.0.84 and SciPy 1.15.3. Public templates lacking original pixels previously aborted glyph rechecks; those rechecks now preserve unresolved readings. Scoring, thresholds and geometric decision rules were not changed.

JavaScript VM tests cover ROI coordinates, move/resize/clear, shared numbers, selection, zoom and synchronized pan. Browser DOM/OS file-picker visual inspection and registration of a hosted Streamlit Cloud app are outside this validation.

Publication excludes original PDFs/images, ground-truth spreadsheets, intermediate results, OCR caches, models and personal information. Two existing public symbol libraries are normalized runtime templates without original coordinates, crops or observation IDs. Local research originals remain separate. Private spatial assets are not distributed, limiting room-ownership explanations. Synthetic smoke tests are not actual-building accuracy benchmarks. Final user review remains separate.

2026-12-27: [Runtime observation update / 동적 관측 연결](RUNTIME_OBSERVATIONS_2026-12-27.en.md).
