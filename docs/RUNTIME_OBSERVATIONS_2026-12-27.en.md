# Runtime observations from uploaded PDFs

2026-12-27 · [한국어](RUNTIME_OBSERVATIONS_2026-12-27.md)

## Cause

The previous Reference-understanding path searched for frame-matched research Unified Maps and CTX-related files. Those observation files were excluded from public deployment, leaving space/object information empty. The pure lexical/catalog schema required by existing space-name and circular-symbol library functions was also absent.

## Connected execution

```text
Uploaded PDF bytes and page
 -> existing native segments, curves, rectangular/circular frame observations
 -> existing space-name and circular-symbol template matching
 -> existing frame-exclusion masks and symbol-map integration
 -> current-PDF Unified Symbol Map
 -> existing line merging, parallel boundaries, auxiliary CAD observations,
    boundary selection and original closed-outline guards
 -> existing floor/CTX function slices, side queries and object composition
 -> existing constrained assignment, cross-drawing correspondence and Fusion
```

Changes provide runtime input adapters and package existing code. Functions under `runtime_observations/vendor/` are extracted unchanged and checked against function AST hashes in `algorithm_manifest.json`. Recognition thresholds, boundary/aperture decisions, costs/margins, Raster filters and Fusion rules are unchanged. The UI file and six-column CSV/PNG formats are unchanged.

Space names use existing rectangular observations and normalized public templates. Circular symbols use existing half-frame matching and original-PDF frame-exclusion masks. The catalog supplies lexical candidates/provenance, not predetermined spatial connections. Ties, low readings, alternatives and uncertain roles remain represented.

## Removing saved-observation dependencies

For drawings without CAD door layers, the existing layer-independent `space_grounding_geometry.opening_observations()` also supplies arc/gap hypotheses. Original curve item IDs and finite spans enter the unchanged portal endpoint-support/wall-conflict constraints. The adapter does not assert passability or force an active span.

`ui/final_workflow.py` generates an observation packet from actual uploaded bytes. The same-frame Reference packet may be reused in comparison; Target observations are generated independently from its PDF. A `ContextVar` scope supplies packets to existing asset-query and CTX input functions. Missing frames in an active run do not fall back to disk research files. Scope restoration prevents cross-session mixing.

Observations stay in memory. No Unified Map, CTX or boundary research result is downloaded or bundled in GitHub. Existing model provisioning and input-specific OCR caches remain separate. Legacy research calls retain their explicit saved-asset path, while final UI uploads use runtime observation scopes.

Generation failures produce explicit unavailable packets. Source SHA mismatches are rejected. CTX failure retains already-read space labels, and independent geometric detection remains available. Missing evidence never forces completed rooms or passability relations.

## Validation scope

Actual PDFs were processed in the public deployment tree without existing Unified Map/CTX/boundary result files, while research observation JSON reads were forbidden. Only the upload-widget boundary used official injected UploadedFile objects; extraction, recognition and CTX functions executed normally.

| Reference | Space-name candidates | CTX components | Door/window composition candidates | Direct-connection candidates |
|---|---:|---:|---:|---:|
| 84A | 14 | 56 | 20 | 11 |
| 84B | 14 | 53 | 19 | 10 |
| 84C | 14 | 63 | 19 | 10 |

CTX component counts are not room counts. Unnamed, leaking and small components remain; existing quality rules exclude unusable components from hard constraints. Multiple names in open living/kitchen/entrance areas are retained. Counts are not complete spatial/object accuracy measurements.

Added tests cover dynamic recognition from a new PDF built with public templates, forbidden saved-data reads, frame identity, session isolation, geometric preservation after observation failure, and unchanged function ASTs. Real-plan images, coordinates, readings and caches remain in local validation storage. Browser visual review and final user approval are not claimed.

## Final actual-input and deployment validation

A new code-only directory processed the actual 84B Reference and Target PDFs without saved observations or OCR caches, running fresh CPU OCR. Each Unified Map produced 14 space-name candidates and 18 circular-symbol review candidates. Reference produced 53 CTX components and 19 door/window object candidates. Fusion received 32 anchor-match candidates; all 39 original geometric change regions were preserved. The 72 representative events are not a ground-truth change count.

Target retained 4 door candidates and 101 parallel-structure window alternatives. These alternatives are not verified objects; uncertain composition and connections remain recorded. Full Target CTX was not required. PNG and six-column CSV downloads were checked using actual analysis results. Only the file-upload widget boundary used official injected file objects; manual browser operation remains a separate review.

Initial validation exposed integer-key handling in the evidence exporter and an adapter incorrectly admitting Target fill-only PDF paths. The evidence writer was corrected and the original visible-stroke filter restored exactly. Existing layer-independent arc/opening observation functions were also connected. Failed artifacts remain local; no per-drawing exception or threshold was added.

Ubuntu 24.04 / Python 3.12 passed 123 regression tests, frontend selection/ROI tests, real CPU OCR with PNG/CSV smoke checks, and Streamlit HTTP health. [Linux validation run](https://github.com/suk1998/floorplan-structural-change-detection/actions/runs/52104212924). Generation errors reach the existing UI error list while preserving geometry. Private drawings, research observations and caches are excluded from the public repository. Final user review remains pending.

## Remaining limits

Unsupported vector frames, scanned PDFs, unseen labels/codes, insufficient boundaries, absent CAD layers and open spaces can leave unresolved results. No new model or per-plan exception is introduced. Full-page cold CPU OCR can be slow. The existing unresolved policy for glyph reassessment without private original pixels also remains.
