# Deployment and operation

[한국어](DEPLOYMENT.md)

Repository: `suk1998/floorplan-structural-change-detection` · Branch: `main` · Main file path: **`deploy/streamlit_app.py`** · Python: **3.12**.

The root `requirements.txt` remains the Cloud installation entry point. It separates core geometry/UI dependencies from the optional CPU PP-OCR runtime declared in `requirements-ppocr-research-cpu.txt` while including that file for official Cloud installs. No dependency forwarder is kept beside the entrypoint. Existing pins, including `threadpoolctl==3.6.0`, remain unchanged. Linux packages in `packages.txt` are also required. GPU, CUDA, Tesseract and external OCR services are not required by the default path.

Install from the repository root with `python -m pip install -r requirements.txt`, then run `python scripts/check_deployment.py` with that same interpreter. Startup performs the same check and logs the actual interpreter, selected manifest, installed version and module origin. It neither installs packages at runtime nor bypasses CPU controls.

If the error persists, check the selected manifest in Cloud installation logs and the Repository, Branch and Main file path settings above. After the new dependency build finishes, reboot from Manage app if the old environment remains. Refreshing the browser alone does not reinstall Python dependencies. [Fix record](DEPENDENCY_FIX_2026-12-28.en.md).

The user registers the Cloud application and selects Python 3.12 in Advanced settings. No API secret is required. Uploaded PDFs are not added to GitHub, even when the repository is public.

The first OCR execution downloads and verifies official model weights. If the OCR package, model or inference is unavailable, text interpretation is limited while existing geometric results and candidates are preserved. Cold starts and CPU OCR take time; throughput for large drawings on free Cloud resources is not guaranteed. PDFs are handled in server memory and temporary files; source temporary files are removed after analysis. Local OCR observation caches and runtime model copies are server runtime data excluded from Git. Cloud uses a remote server; process sensitive plans in a local/private environment consistent with organizational policy.

Upload limit is 100 MB per file; rendering retains the existing 40-million-pixel limit. PDF pages and output images consume memory. Select only required pages and a suitable ROI. Registration failure is reported separately from no changes.

Reproduce validation with `.github/workflows/linux-cpu.yml`. CI uses synthetic PDFs only and does not upload plans, ground truth or observation caches as artifacts. Cloud account registration, a hosted app URL and visual browser review are outside this validation.

Official guidance: [dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), [deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

CPU workers default to a ceiling of two, reduced for smaller Linux quotas. Already loaded BLAS pools are also limited. After deployment, export performance diagnostics to inspect actual pools, CPU throttling and RSS. [Measurements and limits](PERFORMANCE_2026-12-28.en.md).
