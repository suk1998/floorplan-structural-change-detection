"""Spatial-footprint comparison only; never treats overlap as event identity."""

import time

import cv2
import numpy as np

from comparison_validation.stage06_text_change.run_experiment import HERE, read, save, validate_inputs, write
from comparison_validation.stage06_text_change.text_change import local_visual_masks, observation_coverage


def main():
    started = time.perf_counter()
    correspondence = read(HERE / "text_correspondence_evidence.json")
    candidates = read(HERE / "t1_ocr_change_evidence.json")["candidates"]
    _, target, raster, _, _, baseline = validate_inputs()
    alignment = raster["alignment_result"]
    coverage = observation_coverage(correspondence["groups"], target.image.shape[:2],
                                    alignment.comparable_mask)
    methods = local_visual_masks(alignment.aligned_reference, target.image, coverage)
    visual = np.logical_or.reduce([added | removed for added, removed in methods.values()])
    ocr_footprint = np.zeros(coverage.shape, np.uint8)
    for candidate in candidates:
        x1, y1, x2, y2 = candidate["comparison_bbox"]
        cv2.rectangle(ocr_footprint, (int(np.floor(x1)), int(np.floor(y1))),
                      (int(np.ceil(x2)) - 1, int(np.ceil(y2)) - 1), 1, -1)
    text_footprint = ocr_footprint.astype(bool) | visual
    kept = (raster["added_mask"] | raster["removed_mask"]) > 0
    parts = {
        "raster_only_changes.png": ("Raster pixels outside text footprint", kept & ~text_footprint),
        "text_path_only_changes.png": ("Text footprint outside Raster pixels", text_footprint & ~kept),
        "raster_text_common_changes.png": ("Raster pixels inside text footprint", kept & text_footprint),
        "raster_text_union_changes.png": ("Raster pixels and text footprint", kept | text_footprint),
    }
    counts = {}
    for name, (title, mask) in parts.items():
        canvas = target.image.copy()
        contours, _ = cv2.findContours(np.uint8(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (0, 0, 255), 1)
        cv2.rectangle(canvas, (10, 10), (1100, 50), (255, 255, 255), -1)
        cv2.putText(canvas, title + " - footprint only, NOT event identity", (15, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1, cv2.LINE_AA)
        save(HERE / name, canvas)
        counts[name] = int(mask.sum())
    write(HERE / "raster_text_incremental_report.json", {
        "status": "NOT_EVALUATED",
        "raster_baseline_observed": baseline,
        "method": "Target Native pixel-footprint intersection; T1 bbox footprints are filled "
                  "hypothesis support, not changed pixels. T2 is the union of method masks.",
        "footprint_pixel_counts_not_event_counts": counts,
        "event_identity": "NOT_EVALUATED",
        "incremental_actual_change": "NOT_EVALUATED",
        "reason": "No exhaustive native GT binding or per-event evidence attribution; "
                  "unrelated geometry and OCR boxes can overlap.",
        "posthoc_case_review": "diagnostics/diagnostic_evidence.json",
        "runtime_seconds": time.perf_counter() - started,
    })
    print("Spatial comparison saved; event-level incremental contribution NOT_EVALUATED.")


if __name__ == "__main__":
    main()
