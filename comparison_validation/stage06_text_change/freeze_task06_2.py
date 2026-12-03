"""Freeze all eligible GT-independent local observations and exact-input cache."""

import hashlib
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
from comparison_validation.stage06_text_change.task06_2 import select_reobservation
from comparison_validation.stage06_text_change.text_change import spatial_correspondence
from floorplan_change.coordinates import transform_mask, transform_polygon

HERE = Path(__file__).resolve().parent
OUT = HERE / "task06-2"


def image_digest(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Cannot read crop {path}")
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()


def load_cache():
    cache = {}
    files = [PRIOR / "cross_recognition_evidence.json", PRIOR / "cross_korean_recognition.json",
             HERE / "task06-1" / "local_paddle_recognition.json"]
    for path in files:
        data = read(path)
        samples = {s["sample_id"]: s for s in data["samples"]}
        for result in data["results"]:
            sample = samples[result["sample_id"]]
            key = (sample["frame_id"], tuple(sample["native_crop_bbox_xyxy_edge"]),
                   image_digest(sample["crop_path"]), result["recognizer_id"], result["recognizer_model"])
            cache.setdefault(key, (path, result))
    return cache


def main():
    start = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    crop_dir = OUT / "local_crops"
    crop_dir.mkdir(exist_ok=True)
    ref, target, raster, _, prior, baseline = validate_inputs()
    alignment = raster["alignment_result"]
    objects = read(HERE / "task06-1" / "logical_text_objects.json")["objects"]
    all_ids = [oid for obj in objects for oid in obj["member_observation_ids"]]
    original_ids = [x["observation_id"] for x in prior["original_observations"]]
    if len(all_ids) != len(set(all_ids)) or set(all_ids) != set(original_ids):
        raise ValueError("Original observations are not preserved exactly once")
    adapted = [{"anchor_observation_id": o["object_id"], "frame_role": o["frame_role"],
                "comparison_bbox": o["comparison_bbox"], "comparison_status": o["comparison_status"]}
               for o in objects]
    links, _ = spatial_correspondence(adapted)
    decisions = select_reobservation(objects, links)
    by_id = {o["object_id"]: o for o in objects}
    frames = {"REFERENCE": ref, "TARGET": target}
    roi_target = np.asarray(raster["subject_roi_mask"], dtype=bool)
    roi_ref = transform_mask(roi_target, alignment.target_to_reference,
                             source=target.native_coordinate, destination=ref.native_coordinate)
    roi = {"REFERENCE": roi_ref, "TARGET": roi_target}
    model_names = {"ppocrv5": "korean_PP-OCRv5_mobile_rec", "ppocrv6": "PP-OCRv6_medium_rec"}
    cache = load_cache()
    crops = {}
    cached_results = []
    for decision in decisions:
        if decision["selection_status"] != "SELECTED":
            continue
        obj = by_id[decision["object_id"]]
        source_role = obj["frame_role"]
        other_role = "TARGET" if source_role == "REFERENCE" else "REFERENCE"
        transform = alignment.reference_to_target if source_role == "REFERENCE" else alignment.target_to_reference
        polygon = np.asarray(obj["native_polygon"], dtype=float)
        other_polygon = transform_polygon(polygon, transform)
        for kind, role, points in (("SOURCE_CROSS", source_role, polygon),
                                   ("OPPOSITE_REOBSERVATION", other_role, other_polygon)):
            frame = frames[role]
            h, w = frame.image.shape[:2]
            x1, y1 = max(0, math.floor(points[:, 0].min()) - 2), max(0, math.floor(points[:, 1].min()) - 2)
            x2, y2 = min(w, math.ceil(points[:, 0].max()) + 2), min(h, math.ceil(points[:, 1].max()) + 2)
            if x1 >= x2 or y1 >= y2 or not np.all(roi[role][y1:y2, x1:x2]):
                decision[kind + "_status"] = "REOBSERVATION_NOT_COMPARABLE"
                continue
            image = frame.image[y1:y2, x1:x2].copy()
            digest = hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()
            key = (frame.frame_id, x1, y1, x2, y2, digest)
            if key not in crops:
                sample_id = f"R062-{len(crops)+1:05d}"
                path = crop_dir / (sample_id + ".png")
                if not cv2.imwrite(str(path), image):
                    raise OSError(f"Cannot save {path}")
                anchor = obj["source_observations"][0]
                sample = {"sample_id": sample_id, "frame_role": role, "frame_id": frame.frame_id,
                          "coordinate_id": frame.native_coordinate.coordinate_id,
                          "native_crop_bbox_xyxy_edge": [x1, y1, x2, y2],
                          "native_to_crop": [[1, 0, -x1], [0, 1, -y1], [0, 0, 1]],
                          "crop_path": str(path), "pixel_sha256": digest,
                          "source_observation_id": anchor["observation_id"],
                          "detector_id": anchor["engine_id"], "consumers": [],
                          "preprocessing_method": "NATIVE_CROP_PADDING_2",
                          "result_status_by_engine": {}}
                crops[key] = sample
                for engine, name in model_names.items():
                    cache_key = (frame.frame_id, (x1, y1, x2, y2), digest, engine, name)
                    if cache_key in cache:
                        cache_path, old = cache[cache_key]
                        cached_results.append({"sample_id": sample_id, "recognizer_id": engine,
                                               "recognizer_model": name, "raw_text": old["raw_text"],
                                               "engine_score": old["engine_score"],
                                               "cache_source_file": str(cache_path),
                                               "cache_source_sample_id": old["sample_id"],
                                               "execution_status": "REUSED_IDENTICAL_FRAME_BBOX_PIXELS_MODEL",
                                               "runtime_seconds": 0.0})
                        sample["result_status_by_engine"][engine] = "REUSED"
                    else:
                        sample["result_status_by_engine"][engine] = "NOT_PROCESSED"
            sample = crops[key]
            sample["consumers"].append({"object_id": obj["object_id"], "kind": kind,
                                        "source_frame_role": source_role,
                                        "projection_transform_id": transform.transform_id if kind == "OPPOSITE_REOBSERVATION" else None})
            decision[kind + "_sample_id"] = sample["sample_id"]
    report = {"selection_rule": "All comparable unmatched, ambiguous/split/merge, missing, partial, internally conflicting, or opposite-side disagreeing observations; no GT, labels, expected text, or code allowlist.",
              "gt_used": False, "selection_frozen_before_inference": True,
              "decisions": decisions, "samples": list(crops.values()), "cached_results": cached_results,
              "input_observations_preserved": len(all_ids), "baseline_actual": baseline,
              "elapsed_seconds": time.perf_counter() - start}
    write(OUT / "local_reobservation_evidence.json", report)
    write(OUT / "refined_text_correspondence.json", {
        "links": links,
        "type_policy": "All geometrically overlapping links preserved; type mismatch is review evidence, never a rejection.",
        "reference_to_target": {"transform_id": alignment.reference_to_target.transform_id,
                                "matrix_pixel_edge": alignment.reference_to_target.matrix.tolist()},
        "target_to_reference": {"transform_id": alignment.target_to_reference.transform_id,
                                "matrix_pixel_edge": alignment.target_to_reference.matrix.tolist()},
        "baseline_actual": baseline})
    print("objects", len(objects), "links", len(links), "selected",
          sum(d["selection_status"] == "SELECTED" for d in decisions), "crops", len(crops),
          "cache hits", len(cached_results), "baseline", baseline)


if __name__ == "__main__":
    main()
