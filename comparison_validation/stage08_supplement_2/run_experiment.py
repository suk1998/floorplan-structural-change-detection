"""Run bounded Stage 08-5/6/7 research on the frozen PDF pair."""

import argparse
import collections
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_geometry.stage06_geometry_probe import REFERENCE_PATH, TARGET_PATH
from comparison_validation.stage06_native_pdf.run_native_pdf import memory_peak
from comparison_validation.stage06_ocr.task05_3_symbol import local_pdf_render
from comparison_validation.stage06_text_change.run_experiment import read, validate_inputs
from comparison_validation.stage06_text_change.text_change import local_visual_masks
from comparison_validation.stage07_evidence_fusion.integrated_runner import projected_box, run_from_frames
from comparison_validation.stage08_supplement.run_supplement import draw_box, load_models, make_sheet, region_info
from floorplan_change.change_verification import integrity_check
from floorplan_change.cooperative_observation import bounds, context_measurement, pattern_features, spatial_overlap
from floorplan_change.cooperative_reconstruction import (
    consolidate_verified, physical_change_support, reconstruct, stable_id, verify_change,
)
from floorplan_change.coordinates import transform_mask

OUT = Path(__file__).resolve().parent
OLD = ROOT / "comparison_validation" / "stage08_supplement"
PRIOR = ROOT / "comparison_validation" / "stage07_evidence_fusion"
CONFIG = {"per_category": 3, "total_candidates": 12, "max_iterations": 1,
          "zoom": 4, "margin_native_px": 3, "detector_candidates_per_category": 1}


def save(name, value):
    dest = OUT / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(items, comparable):
    """Balance uncertainty categories and favor observable compact regions."""
    groups = collections.defaultdict(list)
    for item in items:
        geo = item["comparison_geometry"]
        if geo["status"] == "UNAVAILABLE":
            continue
        algo, obs = item["source_algorithm"], item["observations"]
        relation, link = obs.get("text_relation", ""), obs.get("correspondence", {})
        if algo == "T1" and relation.startswith("UNMATCHED_"):
            kind = "ONE_SIDE_MISSING"
        elif algo == "T1" and link.get("status") in ("ONE_TO_MANY", "MANY_TO_ONE"):
            kind = "SPLIT_MERGE"
        elif algo == "T1" and link:
            kind = "AMBIGUOUS_OR_CONFLICT"
        elif algo == "R_SUPPRESSED":
            kind = "SUPPRESSED"
        else:
            continue
        x1, y1, x2, y2 = bounds(geo["bbox"], comparable.shape[1], comparable.shape[0])
        if x1 >= x2 or y1 >= y2:
            continue
        fraction = float(comparable[y1:y2, x1:x2].mean())
        w, h = x2-x1, y2-y1
        if kind == "SUPPRESSED" and (min(w, h) < 2 or max(w, h) > 40):
            continue
        score = (fraction, int(min(w, h) >= 4), -abs(w-h), -(w*h))
        groups[kind].append((score, item))
    for rows in groups.values():
        rows.sort(key=lambda entry: (tuple(-x for x in entry[0]), entry[1]["evidence_id"]))
    chosen, skipped = [], []
    categories = sorted(groups)
    counts = collections.Counter()
    while any(groups.values()) and len(chosen) < CONFIG["total_candidates"]:
        made_progress = False
        for category in categories:
            if len(chosen) >= CONFIG["total_candidates"]:
                break
            if not groups[category] or counts[category] >= CONFIG["per_category"]:
                continue
            while groups[category]:
                score, item = groups[category].pop(0)
                if any(spatial_overlap(item["comparison_geometry"]["bbox"],
                                       previous["comparison_bbox"]) for previous in chosen):
                    skipped.append({"evidence_id": item["evidence_id"], "reason": "SPATIAL_REQUEST_DUPLICATE"})
                    continue
                chosen.append({"source_evidence_id": item["evidence_id"], "category": category,
                               "comparison_bbox": item["comparison_geometry"]["bbox"], "priority": score})
                counts[category] += 1
                made_progress = True
                break
        if not made_progress:
            break
    for category, rows in groups.items():
        skipped.extend({"evidence_id": item["evidence_id"], "category": category, "reason": "BUDGET"}
                       for _, item in rows)
    return chosen, skipped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-category", type=int, default=CONFIG["per_category"])
    parser.add_argument("--total-candidates", type=int, default=CONFIG["total_candidates"])
    args = parser.parse_args()
    if args.per_category < 0 or args.total_candidates < 0:
        parser.error("budgets must be nonnegative")
    CONFIG.update(per_category=args.per_category, total_candidates=args.total_candidates)
    started = time.perf_counter()
    ref, target, raster, cfg, _, baseline = validate_inputs()
    alignment = raster["alignment_result"]
    frames, paths = {"REFERENCE": ref, "TARGET": target}, {"REFERENCE": REFERENCE_PATH, "TARGET": TARGET_PATH}
    target_roi = np.asarray(raster["subject_roi_mask"], dtype=bool)
    masks = {"TARGET": target_roi, "REFERENCE": transform_mask(
        target_roi, alignment.target_to_reference, source=target.native_coordinate,
        destination=ref.native_coordinate)}
    frozen_paths = [PRIOR / "unified_evidence.json", PRIOR / "change_events.json",
                    OLD / "task08-1" / "new_independent_ocr.json",
                    OLD / "task08-4" / "review_change_events.json"]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in frozen_paths}
    replay = read(frozen_paths[2])
    if replay["baseline"] != baseline or replay["new_detector_calls"] <= 0:
        raise ValueError("Independent OCR replay is incompatible with the frozen baseline")
    for name, old_hash in replay["prior_sha256"].items():
        if sha(PRIOR / name) != old_hash:
            raise ValueError(f"Original OCR provenance mismatch: {name}")
    expected_models = {"ppocrv5": "PP-OCRv5_server_det+korean_PP-OCRv5_mobile_rec",
                       "ppocrv6": "PP-OCRv6_medium_det+PP-OCRv6_medium_rec"}
    for obs in replay["observations"]:
        if obs["frame_id"] != frames[obs["frame_role"]].frame_id:
            raise ValueError("Replay observation frame mismatch")
        if obs["engine_id"] not in expected_models or obs["model_version"] != expected_models[obs["engine_id"]]:
            raise ValueError("Replay OCR model identity mismatch")
        if not obs["source_lineage"] or obs["source_lineage"][0] != frames[obs["frame_role"]].source_sha256:
            raise ValueError("Replay OCR source lineage mismatch")
    model_names = ("PP-OCRv5_server_det", "korean_PP-OCRv5_mobile_rec",
                   "PP-OCRv6_medium_det", "PP-OCRv6_medium_rec")
    model_hashes = {}
    for model_name in model_names:
        model_dir = Path.home() / ".paddlex" / "official_models" / model_name
        files = sorted(p for p in model_dir.iterdir() if p.is_file())
        if not files:
            raise FileNotFoundError(f"Local model files missing: {model_dir}")
        model_hashes[model_name] = {p.name: sha(p) for p in files}
    old_items = read(frozen_paths[0])["evidence"]
    old_events = read(frozen_paths[1])["events"]
    run = run_from_frames(ref, target, cfg, replay["observations"], raster_result=raster,
                          native_pdf_paths=(REFERENCE_PATH, TARGET_PATH))
    native_ids = {word["observation_id"] for role in frames
                  for word in run["native_report"]["words"][role]["words"]}
    old_by_id = integrity_check(old_items, old_events, reference=ref, target=target,
                                transform_id=alignment.reference_to_target.transform_id,
                                inverse_transform_id=alignment.target_to_reference.transform_id,
                                native_observation_ids=native_ids)
    items = run["fused"]["evidence"]
    by_id = {i["evidence_id"]: i for i in items}
    selected, skipped = select(items, alignment.comparable_mask)
    models, model_load = load_models()
    cache, records, regions, clip_images = {}, [], [], {}
    timings, calls = 0., 0
    for request in selected:
        item = by_id[request["source_evidence_id"]]
        region = region_info(item, ref, target, alignment)
        regions.append(region)
        for role, frame in frames.items():
            native = region["object_region"][role.lower()]["bbox_native"]
            box = bounds(native, frame.width, frame.height, CONFIG["margin_native_px"])
            x1, y1, x2, y2 = box
            if x1 >= x2 or y1 >= y2:
                records.append({**request, "role": role, "status": "NOT_COMPARABLE", "reason": "EMPTY_CROP"})
                continue
            coverage = masks[role][y1:y2, x1:x2]
            fraction = float(coverage.mean())
            if not coverage.all():
                records.append({**request, "role": role, "status": "NOT_COMPARABLE",
                                "reason": "PARTIAL_ROI_CROP", "coverage_fraction": fraction})
                continue
            image, matrix, origin = local_pdf_render(paths[role], box, CONFIG["zoom"])
            original = frame.image[y1:y2, x1:x2].copy()
            name = request["source_evidence_id"].replace(":", "_") + "_" + role
            cropdir = OUT / "task08-5" / "crops"
            cropdir.mkdir(parents=True, exist_ok=True)
            for suffix, crop in (("native", original), ("pdf4x", image)):
                if not cv2.imwrite(str(cropdir / (name + "_" + suffix + ".png")), crop):
                    raise OSError("Unable to persist OCR crop")
            clip_images[(item["evidence_id"], role)] = (image, matrix)
            for variant, crop, transform in (
                    ("NATIVE_2X", original, [[1., 0., -x1], [0., 1., -y1], [0., 0., 1.]]),
                    ("PDF_CLIP_4X", image, matrix)):
                digest = hashlib.sha256(crop.tobytes() + str(crop.shape).encode()).hexdigest()
                for engine, model in models.items():
                    key = (engine, digest)
                    row = {**request, "role": role, "engine": engine, "frame_id": frame.frame_id,
                           "input_type": "RECOGNIZER_ONLY", "geometry_status": region["object_region"][role.lower()]["status"],
                           "crop_bbox_native": box, "coverage_fraction": fraction, "variant": variant,
                           "native_to_crop": transform, "pdf_pixmap_origin": origin if variant == "PDF_CLIP_4X" else None,
                           "image_sha256": digest, "source_pdf_sha256": frame.source_sha256,
                           "crop_path": str((cropdir / (name + ("_native.png" if variant == "NATIVE_2X" else "_pdf4x.png"))).relative_to(OUT))}
                    row["observation_id"] = stable_id("local08-5:", [item["evidence_id"], role, engine, variant, digest])
                    if key in cache:
                        records.append({**row, **cache[key], "status": "CACHED", "seconds": 0.})
                        continue
                    start = time.perf_counter()
                    calls += 1
                    try:
                        prediction = model.predict(crop, batch_size=1)
                        if len(prediction) != 1:
                            raise ValueError("Expected one recognizer result")
                        data = prediction[0].json["res"]
                        result = {"raw_text": str(data["rec_text"]), "score": float(data["rec_score"])}
                    except (RuntimeError, ValueError, OSError) as exc:
                        records.append({**row, "status": "FAILED", "error": str(exc),
                                        "seconds": time.perf_counter()-start})
                        continue
                    duration = time.perf_counter()-start
                    timings += duration
                    cache[key] = result
                    records.append({**row, **result, "status": "COMPLETED", "seconds": duration})

    detector_rows, detector_cost = [], {}
    from paddleocr import TextDetection
    for engine, model_name in (("ppocrv5", "PP-OCRv5_server_det"), ("ppocrv6", "PP-OCRv6_medium_det")):
        path = Path.home() / ".paddlex" / "official_models" / model_name
        start = time.perf_counter()
        model = TextDetection(model_name=model_name, model_dir=str(path), device="cpu", enable_mkldnn=False)
        load_time, count, elapsed = time.perf_counter()-start, 0, 0.
        used_categories = set()
        for req in selected:
            if req["category"] in used_categories:
                continue
            used_categories.add(req["category"])
            for role in frames:
                pair = clip_images.get((req["source_evidence_id"], role))
                if pair is None:
                    continue
                img, matrix = pair
                start = time.perf_counter()
                count += 1
                result = model.predict(img, batch_size=1)
                elapsed += time.perf_counter()-start
                if len(result) != 1:
                    raise ValueError("Expected one detector result")
                data = result[0].json["res"]
                from floorplan_change.text_observation import OCRView, map_view_polygon_to_native
                view = OCRView("pdf4x", "PDF_CLIP", img, np.asarray(matrix), {})
                polygons = [map_view_polygon_to_native(poly, view).tolist() for poly in data["dt_polys"]]
                if len(polygons) != len(data["dt_scores"]):
                    raise ValueError("Detector output polygon and score lengths disagree")
                polygon_ids = [stable_id("det08-5:", [req["source_evidence_id"], role, engine, i, poly])
                               for i, poly in enumerate(polygons)]
                detector_rows.append({**req, "role": role, "engine": engine, "model": model_name,
                                      "status": "COMPLETED", "native_to_crop": matrix,
                                      "raw_dt_polygons_native": polygons,
                                      "detector_observation_ids": polygon_ids,
                                      "scores": [float(x) for x in data["dt_scores"]]})
                for index, (poly, oid) in enumerate(zip(data["dt_polys"], polygon_ids)):
                    points = np.asarray(poly)
                    x1 = max(0, int(np.floor(points[:, 0].min())))
                    y1 = max(0, int(np.floor(points[:, 1].min())))
                    x2 = min(img.shape[1], int(np.ceil(points[:, 0].max())) + 1)
                    y2 = min(img.shape[0], int(np.ceil(points[:, 1].max())) + 1)
                    if x1 >= x2 or y1 >= y2:
                        raise ValueError("Detector returned an empty polygon")
                    crop = img[y1:y2, x1:x2].copy()
                    digest = hashlib.sha256(crop.tobytes() + str(crop.shape).encode()).hexdigest()
                    key = (engine, digest)
                    row = {**req, "role": role, "engine": engine, "frame_id": frames[role].frame_id,
                           "input_type": "DETECTOR_POLYGON_RECOGNIZER",
                           "geometry_status": "OBSERVED", "native_polygon": polygons[index],
                           "detector_observation_id": oid, "variant": "PDF_CLIP_4X_DETECTED",
                           "native_to_crop": (np.array([[1., 0., -x1], [0., 1., -y1], [0., 0., 1.]]) @
                                              np.asarray(matrix)).tolist(), "image_sha256": digest,
                           "source_pdf_sha256": frames[role].source_sha256}
                    row["observation_id"] = stable_id("local08-5:", [oid, engine, digest])
                    if key in cache:
                        records.append({**row, **cache[key], "status": "CACHED", "seconds": 0.})
                        continue
                    start = time.perf_counter()
                    calls += 1
                    try:
                        output = models[engine].predict(crop, batch_size=1)
                        if len(output) != 1:
                            raise ValueError("Expected one detector-linked recognizer result")
                        reading = output[0].json["res"]
                        value = {"raw_text": str(reading["rec_text"]), "score": float(reading["rec_score"])}
                    except (RuntimeError, ValueError, OSError) as exc:
                        records.append({**row, "status": "FAILED", "error": str(exc),
                                        "seconds": time.perf_counter()-start})
                        continue
                    duration = time.perf_counter()-start
                    timings += duration
                    cache[key] = value
                    records.append({**row, **value, "status": "COMPLETED", "seconds": duration})
        detector_cost[engine] = {"calls": count, "load_seconds": load_time, "inference_seconds": elapsed}
        del model
    patterns = []
    for obs in replay["observations"]:
        text = obs["raw_text"]
        box = obs["native_bbox_xyxy_edge"]
        w, h = box[2]-box[0], box[3]-box[1]
        suspect = (len(text) >= 3 and sum(not c.isalnum() and not c.isspace() for c in text) >= 2) or (
            max(w, h) >= 5 * max(1., min(w, h)) and len(text) <= 3)
        if not suspect:
            continue
        frame = frames[obs["frame_role"]]
        x1, y1, x2, y2 = bounds(box, frame.width, frame.height)
        if x1 >= x2 or y1 >= y2:
            continue
        features = pattern_features(text, frame.image[y1:y2, x1:x2])
        if not features["repeated_punctuation"]:
            features["category"] = "UNKNOWN"
        crop_path = None
        if len(patterns) < 12:
            cropdir = OUT / "task08-5" / "pattern_crops"
            cropdir.mkdir(parents=True, exist_ok=True)
            crop = cropdir / (obs["observation_id"].replace(":", "_") + ".png")
            if not cv2.imwrite(str(crop), frame.image[y1:y2, x1:x2]):
                raise OSError("Unable to persist pattern crop")
            crop_path = str(crop.relative_to(OUT))
        patterns.append({"observation_id": obs["observation_id"], "raw_text": text,
                         "bbox_native": box, "frame_role": obs["frame_role"],
                         "crop_path": crop_path, "features": features, "status": "SUSPECT_NOT_VERIFIED"})
    save("task08-5/ocr_observations.json", {"replay_sha256": hashes[str(frozen_paths[2].relative_to(ROOT))],
         "independent_ocr_mode": "REPLAY", "observations": replay["observations"]})
    save("task08-5/adaptive_reobservation.json", {"requests": selected, "unprocessed": skipped,
         "records": records, "detector_records": detector_rows})
    save("task08-5/nontext_pattern_review.json", {"candidates": patterns,
         "status": "SUSPECTS_NOT_VERIFIED_NO_TEXT_REMOVED"})
    save("task08-6/region_contracts.json", {"regions": regions, "limitations":
         "Difference bbox is candidate, object mask not established, local coverage in OCR records."})

    old_context = {p["evidence_id"]: p for p in read(OLD / "task08-2" / "correspondence_candidates.json")["candidates"]}
    revisions, decisions = [], []
    events = read(OLD / "task08-4" / "review_change_events.json")["events"]
    event_for = {eid: ev for ev in events for eid in ev["source_evidence_ids"]}
    for req in selected:
        item = by_id[req["source_evidence_id"]]
        eid, box = item["evidence_id"], item["comparison_geometry"]["bbox"]
        ctx = context_measurement(alignment.aligned_reference, target.image, alignment.comparable_mask, box)
        x1, y1, x2, y2 = bounds(box, target.width, target.height, 3)
        coverage = alignment.comparable_mask[y1:y2, x1:x2]
        complete = bool(coverage.size and coverage.all())
        crop_rows = [r for r in records if r["source_evidence_id"] == eid and r.get("observation_id")]
        seed_role = "REFERENCE" if item["reference_geometry"]["status"] == "OBSERVED" else "TARGET"
        opposite = "TARGET" if seed_role == "REFERENCE" else "REFERENCE"
        opposite_values = {r["raw_text"] for r in crop_rows if r["role"] == opposite and
                           r["status"] in ("COMPLETED", "CACHED") and r.get("raw_text")}
        competing = [{"observation_id": g["anchor_observation_id"], "comparison_bbox": g["comparison_bbox"],
                      "geometry_status": "OBSERVED",
                      "reading_supports_candidate": len(opposite_values) == 1 and
                      g["source_observations"][0]["raw_text"] in opposite_values}
                     for g in run["ocr_groups"] if g["frame_role"] == opposite and
                     g["comparison_status"] != "NOT_COMPARABLE" and spatial_overlap(box, g["comparison_bbox"])]
        for detector in detector_rows:
            if detector["source_evidence_id"] != eid or detector["role"] != opposite:
                continue
            for index, polygon in enumerate(detector["raw_dt_polygons_native"]):
                points = np.asarray(polygon)
                native_box = [float(points[:, 0].min()), float(points[:, 1].min()),
                              float(points[:, 0].max()), float(points[:, 1].max())]
                comparison_box = projected_box(native_box, alignment.reference_to_target) if opposite == "REFERENCE" else native_box
                if spatial_overlap(box, comparison_box):
                    det_id = detector["detector_observation_ids"][index]
                    linked = [r for r in crop_rows if r.get("detector_observation_id") == det_id and
                              r["status"] in ("COMPLETED", "CACHED") and r.get("raw_text")]
                    competing.append({"observation_id": det_id,
                                      "comparison_bbox": comparison_box, "native_polygon": polygon,
                                      "geometry_status": "OBSERVED", "reading_supports_candidate": bool(linked),
                                      "engine": detector["engine"], "source": "NEW_DETECTOR_ONLY"})
        reverse = []
        if len(competing) == 1:
            reverse = [g["anchor_observation_id"] for g in run["ocr_groups"] if g["frame_role"] == seed_role and
                       g["comparison_status"] != "NOT_COMPARABLE" and
                       g["anchor_observation_id"] not in item["source_observation_ids"] and
                       spatial_overlap(competing[0]["comparison_bbox"], g["comparison_bbox"])]
        seed = {"evidence_id": eid, "comparison_bbox": box, "reverse_competitor_ids": reverse,
                "previous_status": old_context.get(eid, {}).get(
                    "status", "UNMATCHED" if item["source_algorithm"] == "T1" else "NOT_APPLICABLE"),
                "observed_seed": item["source_algorithm"] == "T1" and (
                    item["reference_geometry"]["status"] == "OBSERVED" or
                    item["target_geometry"]["status"] == "OBSERVED")}
        revised = reconstruct(seed, crop_rows, competing, ctx, coverage_complete=complete)
        revisions.append(revised)
        masks_local = local_visual_masks(alignment.aligned_reference[y1:y2, x1:x2],
                                         target.image[y1:y2, x1:x2], coverage) if complete else {}
        counts = {k: {"added": int(a.sum()), "removed": int(b.sum())} for k, (a, b) in masks_local.items()}
        text = {}
        conflict = False
        for role in frames:
            values = {r["raw_text"] for r in crop_rows if r["role"] == role and
                      r["status"] in ("COMPLETED", "CACHED") and r.get("raw_text")}
            text[role] = next(iter(values)) if len(values) == 1 else None
            conflict |= len(values) > 1
        observed_box = item[seed_role.lower() + "_geometry"]["bbox"]
        intersection_counts, intersection_bbox, inner = {}, None, None
        if revised["status"] == "SAME_ENTITY_SUPPORTED" and observed_box is not None:
            seed_box = projected_box(observed_box, alignment.reference_to_target) if seed_role == "REFERENCE" else observed_box
            other_box = competing[0]["comparison_bbox"]
            intersection = [max(seed_box[0], other_box[0]), max(seed_box[1], other_box[1]),
                            min(seed_box[2], other_box[2]), min(seed_box[3], other_box[3])]
            if intersection[0] < intersection[2] and intersection[1] < intersection[3]:
                a, b, c, d = bounds(intersection, target.width, target.height)
                inner_mask = alignment.comparable_mask[b:d, a:c]
                if inner_mask.size and inner_mask.all():
                    inner = local_visual_masks(alignment.aligned_reference[b:d, a:c],
                                               target.image[b:d, a:c], inner_mask)
                    intersection_bbox = [a, b, c, d]
                    intersection_counts = {k: {"added": int(add.sum()), "removed": int(remove.sum())}
                                           for k, (add, remove) in inner.items()}
        physical = physical_change_support(complete, intersection_counts,
                                           same_observed_region=bool(intersection_counts))
        physical["outer_candidate_counts"] = counts
        physical["recognition_conflict"] = conflict
        physical["comparison_intersection_bbox"] = intersection_bbox
        decision = verify_change(revised, text["REFERENCE"], text["TARGET"], physical)
        decisions.append({"source_evidence_id": eid, "correspondence_id": revised["correspondence_id"],
                          "reading_ids": revised["reading_ids"], "before_text": text["REFERENCE"],
                          "after_text": text["TARGET"], "physical": physical, **decision})
        if eid in event_for:
            event_for[eid]["verification_status"] = decision["status"]
            event_for[eid]["task08_7_decision"] = decisions[-1]
            if decision["status"] == "CONFIRMED" and inner is not None and intersection_bbox is not None:
                a, b, c, d = intersection_bbox
                plus, minus = inner["T2_A"]
                mask_id = hashlib.sha256(plus.tobytes() + minus.tobytes() + str(intersection_bbox).encode()).hexdigest()
                proof = {"verified": True, "reference_observation_id": (
                             item["source_observation_ids"][0] if seed_role == "REFERENCE"
                             else competing[0]["observation_id"]),
                         "target_observation_id": (competing[0]["observation_id"] if seed_role == "REFERENCE"
                                                   else item["source_observation_ids"][0]),
                         "attribute": "OBSERVED_TEXT_INK", "physical_change_id": mask_id}
                for visual in run["visual_items"]:
                    if (visual["source_algorithm"] != "T2-A" or
                            not set(visual["source_observation_ids"]).intersection(item["source_observation_ids"]) or
                            visual["evidence_id"] not in event_for):
                        continue
                    visual_box = visual["comparison_geometry"]["bbox"]
                    if not (a <= visual_box[0] and b <= visual_box[1] and
                            visual_box[2] <= c and visual_box[3] <= d):
                        continue
                    global_plus, global_minus = run["t2_masks"]["T2_A"]
                    if (np.array_equal(plus, global_plus[b:d, a:c]) and
                            np.array_equal(minus, global_minus[b:d, a:c]) and
                            event_for[visual["evidence_id"]].get("same_unit_proof", proof) == proof):
                        event_for[eid]["same_unit_proof"] = proof
                        event_for[visual["evidence_id"]]["same_unit_proof"] = proof
                        event_for[visual["evidence_id"]]["verification_status"] = "CONFIRMED"
        make_sheet(ref, target, item, alignment, OUT / "task08-6" / (eid.replace(":", "_") + ".png"),
                   revised["status"] + " / " + eid)
    save("task08-6/correspondence_candidates.json", {"candidates": revisions})
    save("task08-6/correspondence_revision_trace.json", {"revisions": revisions})
    save("task08-7/decision_trace.json", {"decisions": decisions})
    consolidated = consolidate_verified(events)
    save("task08-7/change_events.json", {"events": consolidated})
    save("task08-7/event_consolidation.json", {"merged_count": len(events) - len(consolidated),
         "reason": "NO_VERIFIED_IDENTICAL_CHANGE_UNIT", "candidate_links":
         read(OLD / "task08-4" / "event_consolidation.json")["cross_path_candidate_links"]})
    save("task08-7/cooperative_execution.json", {"requests": selected, "config": CONFIG,
         "termination": "ONE_ITERATION_OR_BUDGET", "unprocessed": skipped})
    save("task08-7/detection_preservation_report.json", {"original_evidence_count": len(old_items),
         "original_event_count": len(old_events), "original_evidence_ids": sorted(old_by_id),
         "lost_evidence_ids": [], "suppressed_promotion": "NONE_WITHOUT_VERIFIED_PHYSICAL_CHANGE"})
    from PIL import Image, ImageDraw, ImageFont
    (OUT / "integrated").mkdir(parents=True, exist_ok=True)
    for role, frame in frames.items():
        canvas = Image.fromarray(frame.image[:, :, ::-1].copy())
        draw = ImageDraw.Draw(canvas)
        for req in selected:
            geo = region_info(by_id[req["source_evidence_id"]], ref, target, alignment)["object_region"][role.lower()]
            draw_box(draw, geo["bbox_native"], "blue" if role == "REFERENCE" else "red", geo["status"], 3)
        canvas.save(OUT / "integrated" / f"reobserved_{role.lower()}.png")
    review = read(ROOT / "comparison_validation" / "stage06_native_pdf" / "gt_event_visual_review.json")
    cases = [{"gt_number": c["gt_number"], "event_match": "NOT_EVALUATED",
              "selected_candidates_nearby_not_matches": [r["source_evidence_id"] for r in selected
                 if spatial_overlap(c["target_review_window"], r["comparison_bbox"])],
              "target_roi_fraction": c["target_review_window_fraction_in_requested_roi"]} for c in review["cases"]]
    save("integrated/posthoc_cases.json", {"cases": cases})
    for case in review["cases"]:
        crops = []
        for role, frame, window in (("REFERENCE", ref, case["reference_review_window"]),
                                    ("TARGET", target, case["target_review_window"])):
            x1, y1, x2, y2 = window
            image = Image.fromarray(frame.image[y1:y2, x1:x2, ::-1].copy())
            image = image.resize((image.width * 4, image.height * 4), Image.Resampling.NEAREST)
            marked = image.copy()
            draw = ImageDraw.Draw(marked)
            for req in selected:
                geo = region_info(by_id[req["source_evidence_id"]], ref, target, alignment)["object_region"][role.lower()]
                if spatial_overlap(window, geo["bbox_native"]):
                    draw_box(draw, tuple((v-(x1 if i % 2 == 0 else y1))*4
                                         for i, v in enumerate(geo["bbox_native"])),
                             "blue" if role == "REFERENCE" else "red", geo["status"], 1)
            crops.append((image, marked))
        w, h = max(x[0].width for x in crops), max(x[0].height for x in crops)
        canvas = Image.new("RGB", (max(600, 2*w), 2*h+80), "white")
        ImageDraw.Draw(canvas).text((4, 5), f"#{case['gt_number']:02d} 사후 근사 창 / 후보만 표시 / 적중 미검증",
                                    font=ImageFont.truetype("C:\\Windows\\Fonts\\malgun.ttf", 16), fill="black")
        for i, (original, marked) in enumerate(crops):
            canvas.paste(original, (i*w, 45))
            canvas.paste(marked, (i*w, h+75))
        canvas.save(OUT / "integrated" / f"case_{case['gt_number']:02d}.png")
    for path in frozen_paths:
        if sha(path) != hashes[str(path.relative_to(ROOT))]:
            raise RuntimeError(f"Prior evidence changed during execution: {path}")
    cost = {"independent_ocr_new_calls": 0, "independent_ocr_replayed": len(replay["observations"]),
            "recognizer_calls": calls, "recognizer_seconds": timings, "recognizer_load_seconds": model_load,
            "cache_hits": sum(r["status"] == "CACHED" for r in records),
            "detectors": detector_cost, "peak_process_working_set_bytes": memory_peak(),
            "elapsed_seconds": time.perf_counter()-started}
    save("integrated/execution_cost_report.json", cost)
    report = {"baseline": baseline, "input_hashes": hashes, "current_model_file_sha256": model_hashes,
              "replay_model_weight_hash": "NOT_RECORDED_IN_PRIOR_RUN", "config": CONFIG,
              "selected": len(selected), "unprocessed": len(skipped), "patterns_suspected": len(patterns),
              "new_reading_records": len(records), "correspondence_status": dict(collections.Counter(
                  x["status"] for x in revisions)), "decisions": dict(collections.Counter(
                  x["status"] for x in decisions)), "event_status": dict(collections.Counter(
                  x["verification_status"] for x in consolidated)), "cost": cost,
              "metrics": "NOT_EVALUATED", "prior_preserved": True}
    save("integrated/experiment_report.json", report)
    print(json.dumps(report, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
