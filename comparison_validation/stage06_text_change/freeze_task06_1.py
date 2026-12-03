"""Freeze Task 06-1 objects and bounded local crops before any GT review."""

import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_text_change.run_experiment import PRIOR, read, validate_inputs, write
from comparison_validation.stage06_text_change.task06_1 import logical_objects, object_correspondence
from comparison_validation.stage06_text_change.text_change import associate_repeated_views, project_observations
from floorplan_change.coordinates import transform_mask, transform_polygon

OUT = Path(__file__).resolve().parent / "task06-1"


def evenly_spaced(items, limit):
    if len(items) <= limit:
        return items
    return [items[int(i)] for i in np.linspace(0, len(items) - 1, limit, dtype=int)]


def main():
    started = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    crop_dir = OUT / "local_crops"
    crop_dir.mkdir(exist_ok=True)
    reference, target, raster, _, prior, baseline = validate_inputs()
    alignment = raster["alignment_result"]
    groups = project_observations(associate_repeated_views(prior["original_observations"]),
                                  alignment.reference_to_target, alignment.comparable_mask)
    cross = read(PRIOR / "cross_recognition_evidence.json")["results"]
    cross += read(PRIOR / "cross_korean_recognition.json")["results"]
    objects = logical_objects(groups, cross)
    source_ids = [oid for obj in objects for oid in obj["member_observation_ids"]]
    original_ids = [o["observation_id"] for o in prior["original_observations"]]
    if len(source_ids) != len(original_ids) or set(source_ids) != set(original_ids):
        raise RuntimeError("Object hypotheses do not preserve all original observations exactly once")
    links, rejected, statuses = object_correspondence(objects)
    by_id = {obj["object_id"]: obj for obj in objects}
    write(OUT / "logical_text_objects.json", {
        "status": "HYPOTHESES_NOT_GROUND_TRUTH", "input_observations": len(original_ids),
        "source_observations_preserved_exactly_once": True,
        "method": "same-engine fixed-anchor IoU >= .7; cross-engine mutual unique IoU >= .7, same orientation, no Korean/numeric conflict; non-transitive",
        "objects": objects})
    write(OUT / "refined_text_correspondence.json", {
        "baseline_actual": baseline,
        "reference_to_target": {"transform_id": alignment.reference_to_target.transform_id,
                                "matrix_pixel_edge": alignment.reference_to_target.matrix.tolist()},
        "target_to_reference": {"transform_id": alignment.target_to_reference.transform_id,
                                "matrix_pixel_edge": alignment.target_to_reference.matrix.tolist()},
        "links": links, "type_conflicts": rejected, "object_statuses": statuses,
        "limitations": "Spatial links remain hypotheses. Opposite semantic types are retained separately, not asserted as absence."})

    strata = {}
    for status in statuses:
        if status["status"].startswith("UNMATCHED_"):
            strata.setdefault((by_id[status["object_id"]]["frame_role"], "UNMATCHED"), set()).add(status["object_id"])
    for link in links:
        if link["status"] != "ONE_TO_ONE":
            for oid in (link["reference_id"], link["target_id"]):
                strata.setdefault((by_id[oid]["frame_role"], "AMBIGUOUS"), set()).add(oid)
    for link in rejected:
        for oid in (link["reference_id"], link["target_id"]):
            strata.setdefault((by_id[oid]["frame_role"], "TYPE_CONFLICT"), set()).add(oid)
    frames = {"REFERENCE": reference, "TARGET": target}
    roi_target = np.asarray(raster["subject_roi_mask"], dtype=bool)
    roi_ref = transform_mask(roi_target, alignment.target_to_reference,
                             source=target.native_coordinate, destination=reference.native_coordinate)
    rois = {"REFERENCE": roi_ref, "TARGET": roi_target}
    selected = []
    seen = set()
    for role in ("REFERENCE", "TARGET"):
        for stratum, limit in (("TYPE_CONFLICT", 6), ("UNMATCHED", 12), ("AMBIGUOUS", 6)):
            ids = sorted(strata.get((role, stratum), set()) - seen,
                         key=lambda oid: (by_id[oid]["native_bbox"][1], by_id[oid]["native_bbox"][0], oid))
            for oid in evenly_spaced(ids, limit):
                seen.add(oid)
                selected.append({"object_id": oid, "stratum": stratum, "source_role": role})
    samples = []
    crop_index = {}
    for selection in selected:
        obj = by_id[selection["object_id"]]
        source_role = obj["frame_role"]
        other_role = "TARGET" if source_role == "REFERENCE" else "REFERENCE"
        transform = alignment.reference_to_target if source_role == "REFERENCE" else alignment.target_to_reference
        projected = transform_polygon(np.asarray(obj["native_polygon"], dtype=float), transform)
        for kind, role, polygon in (("SOURCE_CROSS", source_role, np.asarray(obj["native_polygon"])),
                                    ("OPPOSITE_REOBSERVATION", other_role, projected)):
            frame = frames[role]
            h, w = frame.image.shape[:2]
            left = max(0, math.floor(polygon[:, 0].min()) - 2)
            top = max(0, math.floor(polygon[:, 1].min()) - 2)
            right = min(w, math.ceil(polygon[:, 0].max()) + 2)
            bottom = min(h, math.ceil(polygon[:, 1].max()) + 2)
            if left >= right or top >= bottom or not np.all(rois[role][top:bottom, left:right]):
                selection[kind + "_status"] = "NOT_COMPARABLE_OR_OUTSIDE_ROI"
                continue
            crop_key = (role, left, top, right, bottom)
            if crop_key in crop_index:
                existing = crop_index[crop_key]
                existing["consumers"].append({"object_id": obj["object_id"], "sample_kind": kind})
                selection[kind + "_sample_id"] = existing["sample_id"]
                continue
            crop = frame.image[top:bottom, left:right].copy()
            sample_id = f"local-{len(samples) + 1:04d}"
            path = crop_dir / (sample_id + ".png")
            if not cv2.imwrite(str(path), crop):
                raise OSError(f"Cannot save {path}")
            anchor = obj["source_observations"][0]
            samples.append({"sample_id": sample_id, "object_id": obj["object_id"],
                            "sample_kind": kind, "stratum": selection["stratum"],
                            "source_observation_id": anchor["observation_id"],
                            "detector_id": anchor["engine_id"],
                            "frame_role": role, "frame_id": frame.frame_id,
                            "coordinate_id": frame.native_coordinate.coordinate_id,
                            "native_crop_bbox_xyxy_edge": [left, top, right, bottom],
                            "native_to_crop": [[1, 0, -left], [0, 1, -top], [0, 0, 1]],
                            "crop_path": str(path), "preprocessing_method": "NATIVE_CROP_PADDING_2",
                            "projected_from_frame": source_role if kind == "OPPOSITE_REOBSERVATION" else None,
                            "transform_id": transform.transform_id if kind == "OPPOSITE_REOBSERVATION" else None,
                            "consumers": [{"object_id": obj["object_id"], "sample_kind": kind}]})
            crop_index[crop_key] = samples[-1]
            selection[kind + "_sample_id"] = sample_id
    report = {"selection_rule": "Per frame: up to 6 type-conflict, 12 unmatched, 6 ambiguous objects, evenly spaced by native y/x. Detector evidence only; no GT, case strings or expected text. Both original and projected opposite crop; skip incomplete ROI.",
              "selection_frozen_before_inference": True, "selection_uses_gt": False,
              "selection": selected, "samples": samples,
              "baseline_actual": baseline, "elapsed_seconds": time.perf_counter() - started}
    write(OUT / "local_reobservation_evidence.json", report)
    print("objects", len(objects), "links", len(links), "type-conflicts", len(rejected),
          "selected", len(selected), "crops", len(samples), "baseline", baseline)


if __name__ == "__main__":
    main()
