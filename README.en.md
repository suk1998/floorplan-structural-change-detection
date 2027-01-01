# FSCD — Floorplan change comparison
### A computer vision-based system for detecting structural changes in architectural floor plans

[한국어](README.md) · [Architecture](docs/ARCHITECTURE.en.md) · [Deployment](docs/DEPLOYMENT.en.md) · [Validation](docs/VALIDATION.en.md)

FSCD is designed to automatically detect changes between approved architectural drawings (Reference) and construction drawings (Target), providing both visual and textual explanations of the identified changes.

Beyond conventional pixel-level comparison, FSCD integrates observations extracted from PDF vector geometry, raster images, text, architectural symbols, and spatial boundaries to establish object correspondence and analyze structural relationships.

## Key Features

Drawing Registration and Geometric Change Detection: Analysis of geometric differences in walls, openings, doors, and windows.

Text and Symbol Recognition: Detection of dimensional and annotation changes using native PDF text, OCR, and a dedicated architectural symbol library.

Spatial Context Analysis: Interpretation of change locations based on spatial boundaries and relationships between objects.

Cooperative Fusion: Integration of complementary observations, object correspondence, and consolidation of multiple findings into representative change events.

Explainable Change Detection: Evidence-based change descriptions with explicit handling of uncertainty.

Visualization and Export: Synchronized Reference–Target comparison, enlarged views of selected changes, and PNG and CSV export.

## Development Philosophy

Rather than relying exclusively on predefined human knowledge of objects and relationships, FSCD aims to construct objects and relationships from directly observed drawing information and understand how they change.

This observation-driven approach explores how machines can develop structural and spatial understanding beyond conventional visual difference detection.

## Current Status and Limitations

The current public release supports CPU-based execution and has been validated in Windows and Linux environments.

Uploaded PDFs now generate observation maps and Reference CTX at runtime; insufficient source geometry or unmatched library symbols can still limit spatial interpretation. Further generalization testing on unseen architectural drawings is required, particularly for spatial relationships and structural change classification.

## Workflow

Upload PDFs → select pages → understand Reference → draw and confirm Target ROI → find differences → select changes and inspect paired enlarged views → export Target PNG and six-column CSV.

CSV columns are number, space, changed object, change type, description, and verification status (Korean labels). Detailed evidence and internal identifiers remain in a collapsed review panel and JSON. Geometric candidates survive unresolved semantic interpretation.

## Run

Use **Python 3.12**.

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python scripts/check_deployment.py
python -m streamlit run deploy/streamlit_app.py
```

The root `requirements.txt` installs the core geometry/UI dependencies plus the optional CPU PP-OCR runtime separated in `requirements-ppocr-research-cpu.txt`. The base pipeline can run geometric comparison without OCR. The first OCR execution provisions approximately 140 MB of official PP-OCRv6 weights from pinned revisions with SHA-256 verification. Model download requires internet; PDFs are not sent to an external OCR API. If OCR installation, model provisioning or inference fails, geometric results and candidates remain available while text interpretation is limited.

## Community Cloud

| Setting | Value |
|---|---|
| Repository | `suk1998/floorplan-structural-change-detection` |
| Branch | `main` |
| Main file path | `deploy/streamlit_app.py` |
| Python version | `3.12` |

Select Python in Advanced settings. The user registers the Cloud app; repository visibility remains unchanged.

## Scope and limitations

No source PDFs, ground-truth images/spreadsheets, intermediate results, private CTX/Unified Map artifacts, OCR caches, weights, or personal information are distributed. Required reusable source helpers and existing coordinate-free normalized public symbol templates are retained. Original crops and source observation IDs are excluded.

Existing space-name/circular-symbol recognition, Unified Symbol Map, boundary/aperture observations, CTX and object relations are generated at runtime from the uploaded PDF. Saved research observations are no longer mandatory inputs. Unsupported scans, frames and ambiguous boundaries remain unresolved; complete room understanding is not guaranteed. See the [runtime observation record](docs/RUNTIME_OBSERVATIONS_2026-12-27.en.md). Public templates do not supply original glyph pixels, so unavailable glyph rechecks retain unresolved readings. No new detector, ontology, or route algorithm is introduced.

## Validation

```sh
python -m unittest discover -s tests -p 'test_*.py'
python scripts/cloud_smoke.py
```

GitHub Actions validates dependencies, pip check, regression tests, real CPU OCR/fusion and PNG/CSV delivery from synthetic PDFs, and Streamlit HTTP health on Ubuntu 24.04 / Python 3.12. Synthetic smoke tests are not building-level accuracy benchmarks. Final visual/user review remains separate; the project is not marked complete.

## Streamlit Application

https://floorplan-structural-change-detection.streamlit.app/

To test the application, a pair of architectural floor plan PDFs—an approved design drawing (Reference) and a construction drawing (Target)—is required.

See the [2026-12-28 performance report](docs/PERFORMANCE_2026-12-28.en.md) for CPU measurements, output equivalence and tradeoffs.
