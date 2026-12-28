# Deployment and operation

[한국어](DEPLOYMENT.md)

Repository: `suk1998/floorplan-structural-change-detection` · Branch: `main` · Main file path: **`deploy/streamlit_app.py`** · Python: **3.12**.

Community Cloud reads `deploy/requirements.txt`, which includes root requirements. Linux packages in `packages.txt` are also required. GPU, CUDA, Tesseract and external OCR services are not required by the default path.

The user registers the Cloud application and selects Python 3.12 in Advanced settings. No API secret is required. Uploaded PDFs are not added to GitHub, even when the repository is public.

The first comparison downloads and verifies official model weights. Cold starts and CPU OCR take time; throughput for large drawings on free Cloud resources is not guaranteed. PDFs are handled in server memory and temporary files; source temporary files are removed after analysis. Local OCR observation caches and runtime model copies are server runtime data excluded from Git. Cloud uses a remote server; process sensitive plans in a local/private environment consistent with organizational policy.

Upload limit is 100 MB per file; rendering retains the existing 40-million-pixel limit. PDF pages and output images consume memory. Select only required pages and a suitable ROI. Registration failure is reported separately from no changes.

Reproduce validation with `.github/workflows/linux-cpu.yml`. CI uses synthetic PDFs only and does not upload plans, ground truth or observation caches as artifacts. Cloud account registration, a hosted app URL and visual browser review are outside this validation.

Official guidance: [dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), [deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

CPU workers default to a ceiling of two, reduced for smaller Linux quotas. Already loaded BLAS pools are also limited. After deployment, export performance diagnostics to inspect actual pools, CPU throttling and RSS. [Measurements and limits](PERFORMANCE_2026-12-28.en.md).
