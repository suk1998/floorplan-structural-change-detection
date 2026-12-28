# Runtime architecture

[한국어](ARCHITECTURE.md)

`deploy/streamlit_app.py` → `fscd_app.py` → `ui/final_workflow.py` → `quality_fusion/engine.py` → existing live geometric detection and Cooperative Fusion.

Uploaded PDF bytes and pages define coordinate frames. Confirmed Target ROI drives registration, raster differences, native-vector observations and CPU OCR. The UI does not replay completed experiment detection results.

Existing libraries, native-vector extraction, boundary selection and CTX functions generate observations from the current PDF for correspondence and explanation. A session-scoped ContextVar isolates inputs; the upload path does not read saved research observations. Relations are not forced from prior knowledge. Missing evidence, conflicts and alternatives remain unresolved; semantic failure does not remove geometric candidates. Detection thresholds and matching/classification rules are preserved.

Deployment changes connect the final UI, provision models, serialize CPU analysis, declare dependencies, and handle public templates that lack original glyph pixels. Original geometry is not reconstructed and scoring rules are not changed.

Some Python helpers under `comparison_validation/` and `research_tools/` remain because the engine imports them. Their experiment data and outputs are excluded. Superseded UI, unused experiment runners/reports and obsolete dependency files are removed from the release tree; local research originals remain separately preserved.

One event number is shared across both drawings, selection crops, PNG and CSV. Korean explanations use available space, relative position, object and direction evidence; uncertain movement is described as a possibility. Directions refer to the drawing.

Runtime [profiling, reuse and CPU controls](PERFORMANCE_2026-12-28.en.md) preserve detection rules and OCR resolution. Export runtime diagnostics from the detailed review section.
