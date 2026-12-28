# Streamlit Cloud dependency installation path fix

2026-12-28 · [한국어](DEPENDENCY_FIX_2026-12-28.md)

## Findings

At the reported failure, remote `main` pinned `threadpoolctl==3.6.0` in root `requirements.txt`, while the entrypoint directory contained `deploy/requirements.txt` with `-r ../requirements.txt`. Community Cloud [prioritizes the entrypoint directory](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), so its selected file and the actual dependency list were separate.

The existing include parsed correctly with pip from both repository-root and `deploy` working directories, returning all 14 direct dependencies including threadpoolctl. It is therefore not universally an invalid relative path. Historical Cloud build logs and its actual interpreter were not directly collected, so selection, missed rebuilds, stale environments and deployment-coordinate issues cannot be distinguished conclusively.

## Changes

- Removed the forwarding `deploy/requirements.txt`; root `requirements.txt` is the sole manifest. All 14 original dependency pins/ranges remain unchanged.
- Unified README, deployment docs and CI around `python -m pip install -r requirements.txt`.
- Added stdlib-only `deploy/environment_check.py` to inspect manifest selection, Python executable/version, installed threadpoolctl version and module origin. Paths are anchored to `__file__`, not CWD.
- The existing entrypoint checks this before importing analysis libraries. Missing packages, version mismatches and shadowing manifests produce actionable failures. No runtime pip installation, swallowed ImportError or disabled CPU controls are introduced.
- Run `python scripts/check_deployment.py` using the deployment interpreter. Its `FSCD deployment environment:` log should show `status: READY`, `selected_manifest: requirements.txt` and `installed_threadpoolctl: 3.6.0`.

CPU optimizations, detection thresholds, OCR resolution, observation/CTX/registration/fusion calculations and UI/output formats remain unchanged. Startup diagnostics contain no PDF contents, source observations or secret environment variables.

## Validation approach

Assert that numpy and threadpoolctl are absent in a new environment before installing the root manifest. Linux CI also creates an empty venv, preventing preinstalled packages from hiding omissions. The stdlib check itself must run before any external packages are installed.

Regression checks cover the sole root manifest, rejection of shadowing entrypoint manifests, missing/wrong-version diagnostics, a truly empty interpreter, and real Streamlit AppTest startup from an unrelated CWD. Existing CPU/detection, selection/ROI, PNG and CSV tests remain. No research artifacts or input PDFs are published as installation fixtures.

## Cloud confirmation

Keep Repository `suk1998/floorplan-structural-change-detection`, Branch `main`, Main file path `deploy/streamlit_app.py`, Python `3.12`. After dependency rebuilding completes, inspect startup logs. Use Manage app → Reboot if the old environment persists. [Official deployment guidance](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) notes that dependency changes take installation time; refreshing a browser alone cannot verify installation. Final confirmation from Cloud administrator logs remains separate.
