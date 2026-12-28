# FSCD CPU runtime measurement and optimization

2026-12-28 · [한국어](PERFORMANCE_2026-12-28.md)

## Measurement scope

Instrumentation covers PDF rendering, native geometry observations/indexes, Unified Map and boundaries, Reference CTX/object relations, Target local relations, registration, OCR and Cooperative Fusion. `floorplan_change/performance.py` records wall time, process CPU time, utilization relative to one core, and starting/ending/sampled peak RSS. Sampling is every 50ms and can miss transient peaks. Parent stages include children; exclusive durations are also reported. Stage memory peaks must not be added together.

Linux reports container `cpu.stat` usage/throttled time and counts, `cpu.max`, `memory.max` and `memory.current`. Container counters include other processes; process CPU/RSS can include other sessions. Windows cgroup values are unavailable (`null`), not zero. Actual-PDF numbers in this report are local Windows CPU measurements, not direct Community Cloud measurements.

The baseline is a separate copy of deployment commit `3984fcd` with instrumentation and an isolated evidence directory. Both runs use the same 84B PDF pages, confirmed ROI, render scale 2.0, existing PP-OCRv6 models and full-ROI/overlapping-tile views. Cold means a new process/output directory without a model instance or observation/OCR cache. OS file caches were not controlled. Original models and prior research artifacts remain unchanged.

The full optimized benchmark ran code `099acf7`. Subsequent operational safeguards (repeated actions, cache identity/revision checks and already loaded BLAS controls) received the regression checks and actual 168-record OCR comparison described below. These figures are not a fresh full cold benchmark of the final commit.

## Actual-PDF measurements

These are single local measurements, not averages or guaranteed Cloud latency. OCR averaged approximately 7.83 CPU cores before and 2.00 after. Intentionally limiting concurrency increased local cold wall time.

| Metric | Before | After |
|---|---:|---:|
| Cold full-workflow wall | 446.33s | 624.13s |
| Cold process CPU | 2,261.06s | 1,103.92s (51.2% lower) |
| Cold sampled peak RSS | 1,429.68MiB | 1,644.79MiB (15.0% higher) |
| Comparison with cached OCR: wall | 200.56s | 102.68s (48.8% lower) |
| Comparison with cached OCR: CPU | 206.31s | 104.69s |
| Native index constructions | 4 | 2 |
| CTX/object-relation builds | 3 | 2 plus one Reference restore |

Cached comparisons start after Reference understanding. The baseline uses a new process with an existing disk OCR cache; the optimized run stays in the process that completed its cold run. Their resident-model states differ, so warm RSS is not used as a comparative metric. The optimized warm verifier also retains cold results/masks/canonical JSON while checking the next result, adding validation-only memory. Increased cold RSS reflects resident-model and index retention; it is not reported as a memory improvement.

| Stage | Before wall / CPU (s) | After wall / CPU (s) | Before / after peak RSS (MiB) |
|---|---:|---:|---:|
| PDF render | 0.16 / 0.38 | 0.22 / 0.23 | 153 / 154 |
| Native primitive observations | 5.55 / 5.52 | 10.45 / 10.47 | 541 / 474 |
| Unified Map and boundaries | 24.04 / 24.17 | 44.83 / 44.92 | 753 / 740 |
| Native indexes | 86.49 / 86.17 | 44.64 / 44.69 | 1,287 / 1,458 |
| CTX/object relations and restore | 12.99 / 12.97 | 9.39 / 9.38 | 1,034 / 1,524 |
| Registration | 0.75 / 3.75 | 2.71 / 4.62 | 694 / 682 |
| OCR and text comparison | 265.04 / 2,076.25 | 476.57 / 954.39 | 1,186 / 1,180 |
| Fusion exclusive work | 56.69 / 57.20 | 44.82 / 44.75 | 1,430 / 1,645 |

Primitive observations are included in Unified Map/boundary processing. Fusion subtracts direct child stage durations; its RSS still covers the whole parent stage. Other rows aggregate repeated calls with the same label. Do not sum this table to derive total time.

## Output equivalence

- All 39 geometric regions, 72 representative events, alignment matrices, added/removed masks, Unified Map and CTX matched.
- Events, rows, paired viewer data, object correspondences, Reference relations, Target candidates and Korean explanations matched. PNG and six-column CSV matched byte-for-byte.
- All non-confidence fields of 901 OCR records, including text, coordinates and IDs, matched exactly. **370 `engine_score` values differed by at most `1.2755393981933594e-05`.** Internal JSON retained 69 differing `target_engine_score` fields derived from these scores. The entire internal JSON is not claimed to be bit-exact.
- Scores were not rounded or overwritten and thresholds were not adjusted. Final decisions did not change on this input; equivalent decisions at near-threshold scores on other inputs are not guaranteed.
- The optimized warm comparison exactly matched its cold semantic result and masks after excluding execution metadata.

This is preservation testing on existing 84B development/regression data, not an unseen-plan accuracy benchmark or a full re-evaluation of 84A/84C. `scripts/compare_performance.py` separates exact user-output matches from retained raw confidence differences.

## Changes

1. Reuse the Reference CTX/object relations already generated by Reference understanding, including repeated clicks for the same session input. Retry failed results. Copy mutable relation state on reuse. Cache identity covers frame/source SHA, page, role, scale, algorithm/rule sources and public libraries.
2. Reuse Native indexes inside one comparison request only, keyed by frame, both alignment matrices, ROI and comparison shape. Release request indexes after the request.
3. Pass already extracted PDF paths into vector observations and CAD door/window queries instead of repeating `get_drawings()`.
4. Reduce local visual evidence over the identical clipped pixel slice rather than allocating full-page temporary masks. Floor/ceil rules, exclusions, pixel tolerance, scores and thresholds remain identical. Tests compare exact counts and ratios against the previous full-array reductions for fractional, negative, empty and out-of-range boxes and exclusion masks.
5. Keep at most one existing CPU OCR reader per process and serialize construction/prediction with a lock. The resource retains no input images or observations. Weight path/size/mtime and CPU thread configuration identify the reader. Models, resolution, tiles and recognition options are unchanged.
6. Limit numerical pools before import and explicitly set OpenCV/Paddle workers. `threadpoolctl==3.6.0` also limits BLAS already loaded by Streamlit and refreshes the limit after model loading. The default ceiling is two, reduced by smaller Linux integer CPU quotas with a minimum of one. This does not mean the entire process has only two service threads. Following the [API scope](https://github.com/joblib/threadpoolctl/blob/3.6.0/README.md), the process uses one shared configuration rather than session-specific thread settings. After this final safeguard, all text, coordinates and confidence scores in an actual Reference FULL_ROI view (168 records) exactly matched the measured two-thread run.
7. Keep existing exact-input OCR caching and reuse one Target observation packet within the current Reference run. Failed packets are not cached. OCR keys include frames, ROI, the alignment into Reference, active weights identity, CPU thread count and view/reader source fingerprints.
8. Keep one readonly Reference and Target frame per session, avoiding repeated serialization/copies. Bound encoded originals, CTX preview, Target PNG and evidence JSON to six session entries. Invalidate result assets when analysis resets.

Reference understanding and comparison share the Cloud admission lock. This reduces simultaneous expensive work across sessions; it cannot eliminate single-job demand or platform quotas.

## Deployment diagnostics

Use the existing **상세 검토 → 단계별 처리 시간·CPU·메모리 → 성능 진단 JSON 내보내기** section. PDF input distinguishes the last actual render from the latest cached lookup. Reference understanding and comparison are separate actions, including queue wait and model provisioning. Loaded numerical pools and actual thread counts are reported. Failed analysis retains available profile information. Diagnostics add no PDF content, OCR strings or space names.

`FSCD_CPU_THREADS` defaults to two and is capped at two. `FSCD_OPTIMIZATIONS=0` disables reuse and pool control for regression diagnostics without changing detection settings. Optimization is enabled by default. `FSCD_RUNTIME_DIR` isolates validation OCR caches/runtime model copies from prior research.

Set environment variables before process startup. Run before/after diagnostics in separate new processes; changing values in a running server does not automatically restore its existing native pools.

## Preservation and limits

All 134 local regression tests passed, together with the same tests on Ubuntu 24.04 / Python 3.12, frontend selection/ROI checks, real CPU OCR, identical consecutive predictions from the shared reader, PNG/six-column CSV/performance export and Streamlit HTTP health. [Final-code Linux validation](https://github.com/suk1998/floorplan-structural-change-detection/actions/runs/52226722315). SHA-256 checks also preserved all 66 sealed prior research artifacts. This does not replace direct measurements from Community Cloud.

The original six-column CSV, numbering, PNG and Korean explanation formats remain. Input drawings, ROI coordinates, observations, caches, change images and detailed profiles stay in private local validation storage; only code, tests and aggregate results are published.

The first baseline attempt lacked permission to read local OCR models and is excluded from valid comparisons. Its evidence was retained and the run repeated with authorized model access without modifying source models. A missing role in a test fixture was also corrected before the complete regression run.

Reduced CPU demand does not guarantee zero throttling under every Community Cloud quota. Model downloads, initial OCR and new PDF/ROI observations remain expensive. Actual Cloud figures must come from diagnostics generated after deployment. Cache bounds and shared-resource protection follow [Streamlit resource guidance](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app) and [cache recommendations](https://docs.streamlit.io/knowledge-base/deploy/resource-limits). Final user review remains separate; the project is not marked complete.
