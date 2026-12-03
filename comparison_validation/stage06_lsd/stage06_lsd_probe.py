"""Reproduce the fixed Stage 05 baseline and run isolated Stage 06 LSD."""
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from floorplan_change.config import Config
from floorplan_change.lsd_change import LSDSettings, run_lsd_comparison
from floorplan_change.pipeline import run_pipeline
from floorplan_change.ui.pdf_loader import load_frame

DIAGNOSTICS_PATH = (
    ROOT / "comparison_validation" / "stage05_final_stabilization"
    / "run_diagnostics.json"
)
REFERENCE_PATH = ROOT / "source_drawings" / "\uC790\uC774\uC0AC\uC5C5\uC2B9\uC778\uB3C4\uC11C.pdf"
TARGET_PATH = ROOT / "source_drawings" / "\uC790\uC774\uC2E4\uC2DC\uB3C4\uC11C.pdf"
EXPECTED_COUNTS = {
    "change_regions": 114,
    "raw_changed_pixels": 22519,
    "retained_changed_pixels": 21651,
    "suppressed_regions": 267,
}


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _image_hash(image):
    return _sha256(np.ascontiguousarray(image).tobytes())


def _draw_observations(image, observations, output_path, roi_mask):
    canvas = image.copy()
    for observation in observations:
        points = np.rint(observation["points_opencv_center"]).astype(np.int32)
        cv2.line(canvas, tuple(points[0]), tuple(points[1]), (0, 210, 255), 1, cv2.LINE_AA)
    if roi_mask is not None:
        contours, _ = cv2.findContours(
            np.uint8(roi_mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (255, 0, 255), 2)
    if not cv2.imwrite(str(output_path), canvas):
        raise OSError(f"Could not write image: {output_path}")


def _draw_candidates(image, candidates, output_path):
    canvas = image.copy()
    for candidate in candidates:
        for geometry in candidate["geometry_target_native"]:
            points = np.rint(geometry["points_target_edge"]).astype(np.int32)
            color = (0, 0, 255) if geometry["role"] == "REFERENCE_PROJECTED" else (255, 0, 255)
            cv2.line(canvas, tuple(points[0]), tuple(points[1]), color, 2, cv2.LINE_AA)
    if not cv2.imwrite(str(output_path), canvas):
        raise OSError(f"Could not write image: {output_path}")


def _blend_evidence(target, raster_mask, lsd_mask, output_path):
    raster_only = raster_mask & ~lsd_mask
    lsd_only = lsd_mask & ~raster_mask
    common = raster_mask & lsd_mask
    union = raster_mask | lsd_mask
    color = np.zeros_like(target)
    color[raster_only] = (0, 165, 255)
    color[lsd_only] = (255, 0, 255)
    color[common] = (0, 220, 0)
    visual = cv2.addWeighted(target, .66, color, .85, 0.)
    if not cv2.imwrite(str(output_path), visual):
        raise OSError(f"Could not write image: {output_path}")
    return {
        "raster_only": raster_only,
        "lsd_only": lsd_only,
        "common": common,
        "union": union,
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    diagnostics = json.loads(DIAGNOSTICS_PATH.read_text(encoding="utf-8"))
    reference = load_frame(REFERENCE_PATH, "REFERENCE", page=4, zoom=2.)
    target = load_frame(TARGET_PATH, "TARGET", page=4, zoom=2.)
    inputs = diagnostics["inputs"]
    actual_pdf_hashes = {
        "reference": _sha256(REFERENCE_PATH.read_bytes()),
        "target": _sha256(TARGET_PATH.read_bytes()),
    }
    expected_pdf_hashes = {
        "reference": inputs["reference_pdf_sha256"],
        "target": inputs["target_pdf_sha256"],
    }
    if actual_pdf_hashes != expected_pdf_hashes:
        raise RuntimeError(f"PDF source hash mismatch: {actual_pdf_hashes}")
    expected_render_hashes = {
        "reference": inputs["reference_render_sha256"],
        "target": inputs["target_render_sha256"],
    }
    actual_render_hashes = {
        "reference": _image_hash(reference.image),
        "target": _image_hash(target.image),
    }
    if actual_render_hashes != expected_render_hashes:
        raise RuntimeError(f"Rendered image hash mismatch: {actual_render_hashes}")

    config = Config(**inputs["config"])
    baseline_started = time.perf_counter()
    baseline = run_pipeline(reference, target, config=config)
    baseline_runtime = time.perf_counter() - baseline_started
    baseline_counts = {
        "change_regions": len(baseline["changes"]),
        "raw_changed_pixels": int(baseline["manifest"]["raw_changed_pixels"]),
        "retained_changed_pixels": int(
            np.count_nonzero(baseline["added_mask"] | baseline["removed_mask"])),
        "suppressed_regions": len(baseline["rejected_candidates"]),
    }
    if baseline_counts != EXPECTED_COUNTS:
        raise RuntimeError(
            f"Reproduced Stage 05 baseline mismatch: {baseline_counts}; "
            f"expected {EXPECTED_COUNTS}")

    settings = LSDSettings()
    lsd = run_lsd_comparison(
        reference, target, baseline["alignment_result"], settings=settings)
    target_roi = np.asarray(baseline["subject_roi_mask"], dtype=bool)
    lsd_mask = np.zeros(target.image.shape[:2], dtype=bool)
    for candidate in lsd["candidates"]:
        for geometry in candidate["geometry_target_native"]:
            points = np.rint(geometry["points_target_edge"]).astype(np.int32)
            cv2.line(lsd_mask.view(np.uint8), tuple(points[0]), tuple(points[1]), 1, 3)
    lsd_mask &= target_roi
    raster_mask = (
        baseline["added_mask"].astype(bool) | baseline["removed_mask"].astype(bool))
    comparison = _blend_evidence(
        target.image, raster_mask, lsd_mask, OUTPUT / "raster_lsd_overlap.png")

    _draw_observations(
        reference.image, lsd["reference_observations"],
        OUTPUT / "reference_lsd_observations.png", None)
    _draw_observations(
        target.image, lsd["target_observations"],
        OUTPUT / "target_lsd_observations.png", target_roi)
    _draw_candidates(
        target.image, lsd["candidates"], OUTPUT / "lsd_change_candidates.png")

    colors = {
        "raster_only": (0, 165, 255),
        "lsd_only": (255, 0, 255),
        "common": (0, 220, 0),
        "union": (0, 0, 255),
    }
    for name, mask in comparison.items():
        visual = target.image.copy()
        visual[mask] = colors[name]
        if not cv2.imwrite(str(OUTPUT / f"{name}.png"), visual):
            raise OSError(f"Could not write {name} visualization.")
        if name != "union":
            overlay_path = OUTPUT / f"{name}_overlay.png"
            if not cv2.imwrite(
                    str(overlay_path),
                    cv2.addWeighted(target.image, .65, visual, .35, 0.)):
                raise OSError(f"Could not write overlay image: {overlay_path}")

    relation_counts = {}
    for candidate in lsd["candidates"]:
        relation = candidate["relation_hypothesis"]
        relation_counts[relation] = relation_counts.get(relation, 0) + 1
    alignment = baseline["alignment_result"]
    report = {
        "experiment": "Stage 06 Task 03 isolated LSD comparison",
        "scope": "84A page 4 at 2x, existing manual Target ROI; no production integration",
        "environment": {
            "python": sys.version.split()[0],
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "opencv_threads": cv2.getNumThreads(),
            "opencv_opencl": bool(cv2.ocl.useOpenCL()),
        },
        "inputs": {
            "reference_path": str(REFERENCE_PATH.relative_to(ROOT)),
            "target_path": str(TARGET_PATH.relative_to(ROOT)),
            "page": 4,
            "render_scale": 2.0,
            "reference_pdf_sha256": actual_pdf_hashes["reference"],
            "target_pdf_sha256": actual_pdf_hashes["target"],
            "reference_render_sha256": actual_render_hashes["reference"],
            "target_render_sha256": actual_render_hashes["target"],
            "reference_shape": list(reference.image.shape),
            "target_shape": list(target.image.shape),
            "config": inputs["config"],
        },
        "initial_settings": lsd["settings"],
        "stage05_baseline": {
            "alignment_status": alignment.status,
            "validation_status": alignment.validation_status,
            "reliability_source": alignment.reliability_source,
            "comparison_coverage": alignment.coverage_ratio,
            "counts": baseline_counts,
            "expected_counts": EXPECTED_COUNTS,
            "reproduced": True,
            "runtime_seconds": baseline_runtime,
            "matrix_reference_to_target_pixel_edge": (
                alignment.reference_to_target.matrix.tolist()),
            "raster_mask_sha256": _image_hash(
                np.uint8(raster_mask)),
        },
        "lsd_path_run": lsd["path_run"],
        "observation_counts": {
            "reference": len(lsd["reference_observations"]),
            "target": len(lsd["target_observations"]),
            "reference_fragments_in_comparison_coverage": len(lsd["reference_fragments"]),
            "target_fragments_in_comparison_coverage": len(lsd["target_fragments"]),
            "associations": len(lsd["associations"]),
            "candidates": len(lsd["candidates"]),
            "candidate_relation_counts": relation_counts,
        },
        "pixel_overlap_diagnostic_not_event_metrics": {
            key: int(np.count_nonzero(mask)) for key, mask in comparison.items()
        },
        "mask_hashes": {
            "raster": _image_hash(np.uint8(raster_mask)),
            "lsd_candidate_lines": _image_hash(np.uint8(lsd_mask)),
            "union": _image_hash(np.uint8(raster_mask | lsd_mask)),
        },
        "ground_truth_limitations": [
            "The existing 84A workbook contains event descriptions, but no Native-frame bbox or pixel geometry.",
            "The existing GT PNG is 2379x973, not the 2382x1684 Target Native render; no defensible coordinate mapping or completeness contract was found.",
            "No quantitative TP, FP, FN, Precision, Recall, F1, incremental TP/Recall, or FN recovery rate is reported.",
        ],
        "visualizations": [
            "reference_lsd_observations.png",
            "target_lsd_observations.png",
            "lsd_change_candidates.png",
            "raster_only.png",
            "lsd_only.png",
            "common.png",
            "union.png",
            "raster_lsd_overlap.png",
        ],
        "candidate_evidence": lsd["candidates"],
        "associations": lsd["associations"],
    }
    (OUTPUT / "lsd_evidence.json").write_text(
        json.dumps({
            "report": report,
            "reference_observations": lsd["reference_observations"],
            "target_observations": lsd["target_observations"],
            "reference_fragments": lsd["reference_fragments"],
            "target_fragments": lsd["target_fragments"],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUT / "experiment_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(OUTPUT),
        "baseline_counts": baseline_counts,
        "runtime_baseline_seconds": baseline_runtime,
        "path_run": lsd["path_run"],
        "observation_counts": report["observation_counts"],
        "pixel_overlap_diagnostic_not_event_metrics":
            report["pixel_overlap_diagnostic_not_event_metrics"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
