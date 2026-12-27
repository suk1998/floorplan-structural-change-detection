# FSCD — Floorplan change comparison

[한국어](README.md) · [Architecture](docs/ARCHITECTURE.en.md) · [Deployment](docs/DEPLOYMENT.en.md) · [Validation](docs/VALIDATION.en.md)

A Streamlit application that compares Reference and Target PDFs, marks corresponding changes with shared numbers, and provides Korean explanations.

## Workflow

Upload PDFs → select pages → understand Reference → draw and confirm Target ROI → find differences → select changes and inspect paired enlarged views → export Target PNG and six-column CSV.

CSV columns are number, space, changed object, change type, description, and verification status (Korean labels). Detailed evidence and internal identifiers remain in a collapsed review panel and JSON. Geometric candidates survive unresolved semantic interpretation.

## Run

Use **Python 3.12**.

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r deploy/requirements.txt
python -m streamlit run deploy/streamlit_app.py
```

The first comparison provisions approximately 140 MB of official CPU PP-OCRv6 weights from pinned revisions with SHA-256 verification. Model download requires internet; PDFs are not sent to an external OCR API. Geometry remains available if OCR provisioning fails.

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
