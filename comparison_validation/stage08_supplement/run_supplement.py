"""Run ordered adaptive OCR, context and cooperative verification on actual frames."""

import collections
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_geometry.stage06_geometry_probe import REFERENCE_PATH, TARGET_PATH
from comparison_validation.stage06_native_pdf.run_native_pdf import memory_peak
from comparison_validation.stage06_text_change.run_experiment import read, validate_inputs
from comparison_validation.stage06_text_change.text_change import local_visual_masks
from comparison_validation.stage07_evidence_fusion.integrated_runner import projected_box, run_from_frames
from floorplan_change.change_verification import consolidate, integrity_check
from floorplan_change.cooperative_observation import (
    bounds, context_measurement, correspondence, diagnose_requests, expand_intersecting_components,
    pattern_features, review_diagnosis, spatial_overlap,
)
from floorplan_change.coordinates import transform_mask
from floorplan_change.text_observation import OCRView, make_local_crop_view, map_view_polygon_to_native

OUT = Path(__file__).resolve().parent
PRIOR = ROOT / "comparison_validation" / "stage07_evidence_fusion"
BASELINE = ROOT / "comparison_validation" / "stage08_change_verification"
MODEL_NAMES = {"ppocrv5": "korean_PP-OCRv5_mobile_rec", "ppocrv6": "PP-OCRv6_medium_rec"}


def save(folder, name, payload):
    path = OUT / folder
    path.mkdir(parents=True, exist_ok=True)
    (path / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_models():
    from paddleocr import TextRecognition
    models, times = {}, {}
    for engine, name in MODEL_NAMES.items():
        path = Path.home() / ".paddlex" / "official_models" / name
        if not path.is_dir():
            raise FileNotFoundError(f"Existing recognizer unavailable: {path}")
        start = time.perf_counter()
        models[engine] = TextRecognition(model_name=name, model_dir=str(path),
                                         device="cpu", enable_mkldnn=False)
        times[engine] = time.perf_counter() - start
    return models, times


def region_info(item, ref, target, alignment):
    comp = item["comparison_geometry"]["bbox"]
    if comp is None:
        raise ValueError("Selected candidate has no comparison region.")
    reference = item["reference_geometry"]
    target_geo = item["target_geometry"]
    if reference["status"] == "OBSERVED" and item["source_algorithm"] == "T1":
        ref_box, ref_status = reference["bbox"], "OBSERVED"
    else:
        ref_box = projected_box(comp, alignment.target_to_reference)
        ref_status = "PROJECTED"
    if target_geo["status"] == "OBSERVED" and item["source_algorithm"] == "T1":
        tgt_box, tgt_status = target_geo["bbox"], "OBSERVED"
    else:
        tgt_box, tgt_status = comp, "PROJECTED"
    context = bounds(comp, target.width, target.height, 24)
    return {
        "source_evidence_id": item["evidence_id"],
        "difference_region": {"comparison_bbox": comp, "status": "DERIVED_CANDIDATE",
                              "mask_source": "Stage07_Raster_or_OCR_candidate"},
        "object_region": {"reference": {"frame_id": ref.frame_id, "bbox_native": ref_box,
                                         "status": ref_status},
                          "target": {"frame_id": target.frame_id, "bbox_native": tgt_box,
                                     "status": tgt_status},
                          "comparison_bbox": comp, "status": "CANDIDATE_NOT_OBJECT_BOUNDARY"},
        "context_region": {"comparison_bbox": context,
                           "reference_native_bbox": projected_box(context, alignment.target_to_reference),
                           "target_native_bbox": context,
                           "reference_status": "PROJECTED", "target_status": "OBSERVED_CONTEXT"},
        "coverage": item["coverage"], "comparability": item["comparability"],
        "reference_frame_id": ref.frame_id, "target_frame_id": target.frame_id,
        "transform_id": alignment.reference_to_target.transform_id,
        "inverse_transform_id": alignment.target_to_reference.transform_id,
    }


def recognise(requests, by_id, frames, masks, alignment, models, cache, outfolder):
    records = []
    elapsed = 0.0
    calls = 0
    for request in requests:
        item = by_id[request["source_evidence_id"]]
        region = region_info(item, frames["REFERENCE"], frames["TARGET"], alignment)
        for role in ("REFERENCE", "TARGET"):
            frame = frames[role]
            location = region["object_region"][role.lower()]
            box = location["bbox_native"]
            x1, y1, x2, y2 = bounds(box, frame.width, frame.height)
            if x1 >= x2 or y1 >= y2:
                records.append({**request, "role": role, "status": "NOT_COMPARABLE",
                                "reason": "EMPTY_PROJECTED_REGION"})
                continue
            extent = expand_intersecting_components(frame.image, box, masks[role])
            box = extent["bbox_native"]
            view = make_local_crop_view(frame.image, masks[role], box, scale=1, padding_fraction=.25)
            cx1, cy1, cx2, cy2 = view.metadata["native_crop_bbox_xyxy_edge"]
            crop_mask = masks[role][cy1:cy2, cx1:cx2]
            if not view.image.size or not crop_mask.any():
                records.append({**request, "role": role, "status": "NOT_COMPARABLE",
                                "reason": "NO_OBSERVATION_COVERAGE"})
                continue
            variants = [("ORIGINAL", view.image, view.native_to_view)]
            if view.image.shape[0] > 1.8 * view.image.shape[1]:
                rotation = np.array([[0., 1., 0.], [-1., 0., float(view.image.shape[1])], [0., 0., 1.]])
                variants.append(("ROTATE_90_CCW", cv2.rotate(view.image, cv2.ROTATE_90_COUNTERCLOCKWISE),
                                 rotation @ view.native_to_view))
            for variant, image, matrix in variants:
                crop_hash = hashlib.sha256(image.tobytes() + str(image.shape).encode()).hexdigest()
                crop_name = f"crop_{request['source_evidence_id'].replace(':', '_')}_{role}_{variant}.png"
                path = OUT / outfolder / crop_name
                path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(path), image):
                    raise OSError(f"Cannot save crop: {path}")
                for engine, model in models.items():
                    key = (engine, crop_hash, variant)
                    row = {**request, "role": role, "engine": engine,
                           "recognizer_model": MODEL_NAMES[engine], "input_type": "RECOGNIZER_ONLY",
                           "frame_id": frame.frame_id, "source_region_status": location["status"],
                           "object_extent_candidate": extent,
                           "crop_bbox_native": view.metadata["native_crop_bbox_xyxy_edge"],
                           "native_to_crop": matrix.tolist(), "crop_scale": 1,
                           "transform": variant, "crop_path": str(path.relative_to(OUT)),
                           "coverage_fraction": float(crop_mask.mean()),
                           "blank_input": not bool(np.any(image < 245)), "cache_key": crop_hash}
                    if key in cache:
                        records.append({**row, **cache[key], "status": "CACHED", "seconds": 0.0})
                        continue
                    start = time.perf_counter()
                    calls += 1
                    try:
                        prediction = model.predict(image, batch_size=1)
                        if len(prediction) != 1:
                            raise ValueError("Expected exactly one recognizer output")
                        payload = prediction[0].json["res"]
                        result = {"raw_text": payload["rec_text"], "score": float(payload["rec_score"])}
                    except (RuntimeError, ValueError, OSError) as exc:
                        records.append({**row, "status": "FAILED", "error": str(exc),
                                        "seconds": time.perf_counter() - start})
                        continue
                    duration = time.perf_counter() - start
                    elapsed += duration
                    cache[key] = result
                    records.append({**row, **result, "status": "COMPLETED", "seconds": duration})
    return records, {"recognizer_calls": calls, "inference_seconds": elapsed}


def redetect(selected, recognition_rows, by_id):
    """Re-run existing detectors on bounded missing-observation crops."""
    from paddleocr import TextDetection
    names = {"ppocrv5": "PP-OCRv5_server_det", "ppocrv6": "PP-OCRv6_medium_det"}
    chosen = []
    for reason in ("BOTH_OCR_UNOBSERVED_SMALL_RASTER", "ONE_SIDE_MISSING"):
        chosen.extend([r for r in selected if r["reason"] == reason][:2])
    outputs, times = [], {}
    for engine, name in names.items():
        path = Path.home() / ".paddlex" / "official_models" / name
        if not path.is_dir():
            raise FileNotFoundError(f"Existing detector unavailable: {path}")
        start = time.perf_counter()
        detector = TextDetection(model_name=name, model_dir=str(path), device="cpu", enable_mkldnn=False)
        load_time = time.perf_counter() - start
        calls, seconds = 0, 0.0
        for request in chosen:
            item = by_id[request["source_evidence_id"]]
            relation = item["observations"].get("text_relation", "")
            roles = (["TARGET"] if relation.startswith("UNMATCHED_REFERENCE") else
                     ["REFERENCE"] if relation.startswith("UNMATCHED_TARGET") else
                     ["REFERENCE", "TARGET"])
            for role in roles:
                row = next((r for r in recognition_rows if r["source_evidence_id"] == item["evidence_id"] and
                            r["role"] == role and r.get("crop_path")), None)
                if row is None:
                    outputs.append({**request, "role": role, "engine": engine,
                                    "status": "NOT_PROCESSED", "reason": "CROP_UNAVAILABLE"})
                    continue
                image = cv2.imread(str(OUT / row["crop_path"]))
                if image is None:
                    raise OSError("Previously created crop could not be read.")
                view = OCRView("redetection", "LOCAL_CROP", image,
                               np.asarray(row["native_to_crop"], dtype=float), {})
                start = time.perf_counter()
                calls += 1
                try:
                    result = detector.predict(image, batch_size=1)
                    if len(result) != 1:
                        raise ValueError("Expected one text detector output")
                    payload = result[0].json["res"]
                    polygons, scores = payload["dt_polys"], [float(s) for s in payload["dt_scores"]]
                    if len(polygons) != len(scores):
                        raise ValueError("Detector polygon/score length mismatch")
                    native = [map_view_polygon_to_native(poly, view).tolist() for poly in polygons]
                except (RuntimeError, ValueError, OSError) as exc:
                    outputs.append({**request, "role": role, "engine": engine,
                                    "status": "FAILED", "error": str(exc)})
                    continue
                duration = time.perf_counter()-start
                seconds += duration
                outputs.append({**request, "role": role, "engine": engine, "status": "COMPLETED",
                                "input_type": "DETECTOR_ONLY", "crop_path": row["crop_path"],
                                "native_to_crop": row["native_to_crop"], "frame_id": row["frame_id"],
                                "raw_dt_polygons_native": native, "raw_dt_scores": scores,
                                "seconds": duration, "interpretation": "DETECTION_NOT_RECOGNITION"})
        times[engine] = {"load_seconds": load_time, "calls": calls, "inference_seconds": seconds}
        del detector
    return outputs, times


def draw_box(draw, box, color, status, width=2):
    if status != "PROJECTED":
        draw.rectangle(box, outline=color, width=width)
        return
    x1, y1, x2, y2 = box
    for start in range(int(x1), int(x2), 8):
        draw.line((start, y1, min(start + 4, x2), y1), fill=color, width=width)
        draw.line((start, y2, min(start + 4, x2), y2), fill=color, width=width)
    for start in range(int(y1), int(y2), 8):
        draw.line((x1, start, x1, min(start + 4, y2)), fill=color, width=width)
        draw.line((x2, start, x2, min(start + 4, y2)), fill=color, width=width)


def make_sheet(ref, target, item, alignment, path, title):
    region = region_info(item, ref, target, alignment)
    crops = []
    for role, frame in (("reference", ref), ("target", target)):
        box = region["context_region"][role + "_native_bbox"] if role == "reference" else region["context_region"]["target_native_bbox"]
        x1, y1, x2, y2 = bounds(box, frame.width, frame.height)
        img = Image.fromarray(frame.image[y1:y2, x1:x2, ::-1].copy())
        img = img.resize((img.width * 3, img.height * 3), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(img)
        ob = region["object_region"][role]["bbox_native"]
        draw_box(draw, tuple((v - (x1 if i % 2 == 0 else y1)) * 3 for i, v in enumerate(ob)),
                 "blue" if role == "reference" else "red", region["object_region"][role]["status"])
        crops.append(img)
    w, h = max(350, *(im.width for im in crops)), max(im.height for im in crops)
    canvas = Image.new("RGB", (2*w, h+60), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:\\Windows\\Fonts\\malgun.ttf", 15)
    draw.text((4, 2), title, font=font, fill="black")
    draw.text((4, 27), "Reference / 파랑: 실선 관측, 점선 투영", font=font, fill="blue")
    draw.text((w+4, 27), "Target / 빨강: 실선 관측, 점선 투영", font=font, fill="red")
    canvas.paste(crops[0], (0, 60))
    canvas.paste(crops[1], (w, 60))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main():
    started = time.perf_counter()
    ref, target, raster, cfg, _, baseline = validate_inputs()
    alignment = raster["alignment_result"]
    frames = {"REFERENCE": ref, "TARGET": target}
    target_mask = np.asarray(raster["subject_roi_mask"], dtype=bool)
    masks = {"TARGET": target_mask,
             "REFERENCE": transform_mask(target_mask, alignment.target_to_reference,
                                         source=target.native_coordinate,
                                         destination=ref.native_coordinate)}
    fresh = read(OUT / "task08-1" / "new_independent_ocr.json")
    if fresh["baseline"] != baseline or fresh["new_detector_calls"] <= 0:
        raise ValueError("Fresh OCR input or Raster baseline is invalid.")
    for name, old_hash in fresh["prior_sha256"].items():
        if hashlib.sha256((PRIOR / name).read_bytes()).hexdigest() != old_hash:
            raise ValueError(f"Prior evidence has changed: {name}")
    prior = read(PRIOR / "unified_evidence.json")["evidence"]
    prior_events = read(PRIOR / "change_events.json")["events"]
    run = run_from_frames(ref, target, cfg, fresh["observations"], raster_result=raster,
                          native_pdf_paths=(REFERENCE_PATH, TARGET_PATH))
    native_ids = {word["observation_id"] for role in frames
                  for word in run["native_report"]["words"][role]["words"]}
    original_by_id = integrity_check(prior, prior_events, reference=ref, target=target,
                                     transform_id=alignment.reference_to_target.transform_id,
                                     inverse_transform_id=alignment.target_to_reference.transform_id,
                                     native_observation_ids=native_ids)
    items = run["fused"]["evidence"]
    by_id = {item["evidence_id"]: item for item in items}

    # 08-1: fresh observations, pattern diagnostics and actual crop recognition.
    patterns = []
    for obs in fresh["observations"]:
        text = obs["raw_text"]
        if not any(char in text for char in (".", "·", "•", "_", "-")):
            continue
        frame = frames[obs["frame_role"]]
        x1, y1, x2, y2 = bounds(obs["native_bbox_xyxy_edge"], frame.width, frame.height)
        if x1 == x2 or y1 == y2:
            continue
        features = pattern_features(text, frame.image[y1:y2, x1:x2])
        if features["repeated_punctuation"]:
            crop_path = None
            if len(patterns) < 30:
                path = OUT / "task08-1" / ("pattern_" + obs["observation_id"].replace(":", "_") + ".png")
                path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(path), frame.image[y1:y2, x1:x2]):
                    raise OSError(f"Cannot save pattern crop: {path}")
                crop_path = str(path.relative_to(OUT))
            patterns.append({"observation_id": obs["observation_id"], "engine": obs["engine_id"],
                             "frame_role": obs["frame_role"], "bbox_native": [x1, y1, x2, y2],
                             "raw_text": text, "crop_path": crop_path, "features": features})
    selected, unselected = diagnose_requests(items, run["raw_ocr_items"], per_category=3)
    models, model_load = load_models()
    cache = {}
    r1, cost1 = recognise(selected, by_id, frames, masks, alignment, models, cache, "task08-1")
    detections, det_cost = redetect(selected, r1, by_id)
    regions = [region_info(by_id[r["source_evidence_id"]], ref, target, alignment) for r in selected]
    save("task08-1", "ocr_observation_audit.json", {
        "fresh_observations": len(fresh["observations"]), "new_detector_calls": fresh["new_detector_calls"],
        "by_engine": dict(collections.Counter(o["engine_id"] for o in fresh["observations"])),
        "raw_detector_pre_recognition": "DT_POLYS_AVAILABLE; LOCAL_DETECTOR_ONLY_RERUN_RECORDED",
        "existing_1342_preserved": sum(i["source_algorithm"] in ("ppocrv5", "ppocrv6") for i in prior),
        "spatial_link_shape_candidates": dict(collections.Counter(link["status"] for link in run["ocr_links"])),
        "error_labels": "HYPOTHESES_NOT_GROUND_TRUTH", "selected_requests": selected,
        "selected_regions": regions})
    save("task08-1", "non_text_pattern_review.json", {"suspected": patterns,
         "interpretation": "Geometry hypothesis only; no source OCR or physical evidence removed."})
    save("task08-1", "adaptive_ocr_reobservation.json", {"records": r1, "unprocessed": unselected,
         "detector_only_records": detections, "detector_cost": det_cost,
         "cost": cost1, "cache_reused": sum(r["status"] == "CACHED" for r in r1)})

    # 08-2: all fresh T1 links are measured against surrounding comparable ink.
    text = run["text_items"]
    contexts, pairs = [], []
    for item in text:
        ctx = context_measurement(alignment.aligned_reference, target.image,
                                  alignment.comparable_mask, item["comparison_geometry"]["bbox"])
        decision = correspondence(item, ctx)
        regions_item = region_info(item, ref, target, alignment)
        contexts.append(regions_item)
        pairs.append({"evidence_id": item["evidence_id"], **decision})
    by_ref, by_target = collections.defaultdict(list), collections.defaultdict(list)
    for pair in pairs:
        link = pair.get("candidate")
        if link:
            by_ref[link["reference_id"]].append(pair["evidence_id"])
            by_target[link["target_id"]].append(pair["evidence_id"])
    for pair in pairs:
        link = pair.get("candidate")
        if link:
            pair["competing_candidate_ids"] = sorted((set(by_ref[link["reference_id"]]) |
                                                       set(by_target[link["target_id"]])) - {pair["evidence_id"]})
            pair["all_spatial_competitors_including_same_text"] = [
                other for other in run["ocr_links"]
                if (other["reference_id"] == link["reference_id"] or
                    other["target_id"] == link["target_id"]) and other != link]
    save("task08-2", "context_regions.json", {"regions": contexts, "local_transform": "NOT_APPLIED"})
    save("task08-2", "correspondence_candidates.json", {"candidates": pairs})
    save("task08-2", "correspondence_verification.json", {
        "status_counts": dict(collections.Counter(p["status"] for p in pairs)),
        "method": "GLOBAL_ALIGNMENT_WITH_SURROUNDING_INK_NOT_STRING_EQUALITY"})
    for index, pair in enumerate(pairs[:8]):
        make_sheet(ref, target, by_id[pair["evidence_id"]], alignment,
                   OUT / "task08-2" / f"context_{index+1:02d}.png",
                   pair["status"] + " / " + pair["evidence_id"])

    # 08-3: request new recognition on ambiguous contextual candidates not handled in 08-1.
    used = {r["source_evidence_id"] for r in selected}
    candidates = [p for p in pairs if p["status"] == "AMBIGUOUS" and p["evidence_id"] not in used]
    candidates.sort(key=lambda p: (-len(p.get("competing_candidate_ids", [])), p["evidence_id"]))
    cooperative = [{"source_evidence_id": p["evidence_id"], "reason": "CONTEXT_AMBIGUITY",
                    "comparison_bbox": by_id[p["evidence_id"]]["comparison_geometry"]["bbox"]}
                   for p in candidates[:3]]
    r3, cost3 = recognise(cooperative, by_id, frames, masks, alignment, models, cache, "task08-3")
    rereads = collections.defaultdict(list)
    for row in r1 + r3:
        rereads[row["source_evidence_id"]].append(row)
    pair_by_id = {p["evidence_id"]: p for p in pairs}
    updates, trace = [], []
    for eid, rows in sorted(rereads.items()):
        item = by_id[eid]
        obs = item["observations"]
        x1, y1, x2, y2 = bounds(item["comparison_geometry"]["bbox"], target.width, target.height, 4)
        coverage = alignment.comparable_mask[y1:y2, x1:x2]
        if coverage.size and coverage.all():
            local = local_visual_masks(alignment.aligned_reference[y1:y2, x1:x2],
                                       target.image[y1:y2, x1:x2], coverage)
            local_counts = {k: {"added": int(a.sum()), "removed": int(b.sum())}
                            for k, (a, b) in local.items()}
            physical = {"status": "COMPLETED", "comparison_bbox": [x1, y1, x2, y2],
                        "counts": local_counts, "interpretation": "RESIDUAL_NOT_INDEPENDENT_PROOF"}
        else:
            physical = {"status": "NOT_COMPARABLE", "comparison_bbox": [x1, y1, x2, y2],
                        "reason": "INCOMPLETE_COMPARABLE_MASK"}
        comparisons = []
        for row in rows:
            if row["status"] not in ("COMPLETED", "CACHED"):
                continue
            original = obs.get("before" if row["role"] == "REFERENCE" else "after")
            value = row["raw_text"]
            relation = ("MISSING" if not value else "NO_ORIGINAL" if not original else
                        "AGREES" if value == original else "CONFLICTS")
            comparisons.append({"role": row["role"], "engine": row["engine"], "relation": relation,
                                "raw_text": value, "crop_path": row["crop_path"]})
        before = {"status": "REVIEW", "reason": "UNVERIFIED_INDEPENDENT_CANDIDATE"}
        new_polygons = sum(len(d.get("raw_dt_polygons_native", []))
                           for d in detections if d["source_evidence_id"] == eid)
        diagnosis = review_diagnosis(comparisons, obs.get("before"), obs.get("after"), new_polygons, physical)
        after = {"status": "REVIEW", "reason": diagnosis,
                 "recognition_relations": sorted({c["relation"] for c in comparisons}),
                 "correspondence": pair_by_id.get(eid, {}).get("status", "NOT_EVALUATED"),
                 "new_raw_detector_polygons": new_polygons,
                 "detector_interpretation": "CANDIDATE_LOCATION_NOT_VERIFIED_TEXT",
                 "local_visual": physical}
        updates.append({"source_evidence_id": eid, "recognition_comparisons": comparisons, "local_visual": physical,
                        "interpretation": "CROP_RECOGNITION_NOT_INDEPENDENT_TRUTH"})
        trace.append({"source_evidence_id": eid, "before": before, "after": after,
                      "effect": "DIAGNOSIS_CHANGED_NOT_CONFIRMED"})
    save("task08-3", "cooperative_requests.json", {"requests": cooperative,
         "unprocessed": [{"source_evidence_id": p["evidence_id"], "status": "NOT_PROCESSED_BUDGET"}
                         for p in candidates[3:]], "budget": 3, "termination": "BUDGET_OR_EXHAUSTED"})
    save("task08-3", "cooperative_execution.json", {"records": r3, "cost": cost3,
         "methods": ["EXISTING_PP_RECOGNIZER_ONLY", "CONTEXT_COMPARISON"],
         "new_local_detector_calls": 0})
    save("task08-3", "evidence_updates.json", {"updates": updates})
    save("task08-3", "decision_trace.json", {"decisions": trace})

    # 08-4: preserve baseline and attach genuinely regenerated evidence and decisions.
    consolidated, mapping = consolidate(prior_events, original_by_id)
    representatives = {event["event_id"]: event for event in consolidated}
    new_evidence = {}
    reused_events, fresh_only_events = 0, []
    for event in run["fused"]["events"]:
        old_id = event["event_id"]
        sources = event["source_evidence_ids"]
        same = (old_id in mapping and all(eid in original_by_id and
                                           by_id[eid] == original_by_id[eid] for eid in sources))
        if same:
            representative = representatives[mapping[old_id]]
            reused_events += 1
        else:
            representative = dict(event)
            representative["event_id"] = "fresh:" + old_id
            representative["source_event_ids"] = [representative["event_id"]]
            representative["source_evidence_ids"] = ["fresh:" + eid for eid in sources]
            representative["related_event_ids"] = []
            for eid in sources:
                copied = dict(by_id[eid])
                copied["evidence_id"] = "fresh:" + eid
                new_evidence[copied["evidence_id"]] = copied
            fresh_only_events.append(representative)
        representative["fresh_execution_event_id"] = old_id
        representative["cooperative_decisions"] = [
            {"source_evidence_id": eid, "context": pair_by_id.get(eid),
             "reobservation": next((row for row in trace if row["source_evidence_id"] == eid), None)}
            for eid in sources if eid in pair_by_id or eid in rereads]
    consolidated.extend(fresh_only_events)
    audit = []
    event_for_evidence = {eid: ev["event_id"] for ev in prior_events for eid in ev["source_evidence_ids"]}
    for item in prior:
        eid = item["evidence_id"]
        old_event = event_for_evidence.get(eid)
        representative = mapping.get(old_event)
        audit.append({"evidence_id": eid, "original_event_id": old_event,
                      "representative_event_id": representative,
                      "status": "MERGED" if old_event and representative != old_event else
                                "REVIEW" if old_event else "RETAINED"})
    if len(audit) != len(prior) or len({a["evidence_id"] for a in audit}) != len(prior):
        raise RuntimeError("Stage 07 evidence preservation failed")
    for event in consolidated:
        event["verification_status"] = "REVIEW"
    (OUT / "integrated").mkdir(parents=True, exist_ok=True)
    for role, frame in frames.items():
        image = Image.fromarray(frame.image[:, :, ::-1].copy())
        draw = ImageDraw.Draw(image)
        for eid in rereads:
            geo = region_info(by_id[eid], ref, target, alignment)["object_region"][role.lower()]
            draw_box(draw, geo["bbox_native"], "blue" if role == "REFERENCE" else "red", geo["status"], 3)
        image.save(OUT / "integrated" / f"reobserved_{role.lower()}.png")
    text_visual_by_observation = collections.defaultdict(list)
    for item in run["visual_items"]:
        for obs_id in item["source_observation_ids"]:
            text_visual_by_observation[obs_id].append(item["evidence_id"])
    cross_path = []
    for item in run["text_items"]:
        links = sorted({v for oid in item["source_observation_ids"]
                        for v in text_visual_by_observation[oid]})
        if links:
            cross_path.append({"text_evidence_id": item["evidence_id"],
                               "visual_evidence_ids": links,
                               "relation": "COMPLEMENTARY_CANDIDATES_NOT_VERIFIED_SAME_CHANGE",
                               "context_status": pair_by_id[item["evidence_id"]]["status"]})
    save("task08-4", "verified_change_events.json", {"events": []})
    save("task08-4", "review_change_events.json", {"events": consolidated})
    save("task08-4", "excluded_candidates.json", {"events": []})
    save("task08-4", "not_comparable_events.json", {"events": []})
    save("task08-4", "event_consolidation.json", {"mapping": mapping,
         "merged_count": len(prior_events)-len(representatives),
         "fresh_events_identical_to_baseline": reused_events,
         "fresh_only_event_count": len(fresh_only_events),
         "cross_path_candidate_links": cross_path,
         "cross_algorithm_event_merge": "NOT_VERIFIED",
         "reason": "Spatial overlap and shared OCR source do not establish same changed attribute."})
    save("task08-4", "fresh_evidence.json", {"evidence": list(new_evidence.values())})
    save("task08-4", "detection_preservation_report.json", {
        "original_evidence_count": len(prior), "original_event_count": len(prior_events),
        "stage08_event_count": len(consolidated), "fresh_only_event_count": len(fresh_only_events),
        "fresh_identical_events_reused": reused_events, "missing_evidence": [], "audit": audit})

    # GT windows are opened only after all automated decisions.
    review = read(ROOT / "comparison_validation" / "stage06_native_pdf" / "gt_event_visual_review.json")
    cases = [{"gt_number": case["gt_number"],
              "nearby_evidence_ids_not_matches": [i["evidence_id"] for i in items
                if i["event_eligible"] and i["comparison_geometry"]["status"] != "UNAVAILABLE" and
                spatial_overlap(case["target_review_window"], i["comparison_geometry"]["bbox"])],
              "event_match": "NOT_EVALUATED",
              "target_review_window_fraction_in_requested_roi": case["target_review_window_fraction_in_requested_roi"]}
             for case in review["cases"]]
    for case in review["cases"]:
        crops = []
        for role, frame, window in (("REFERENCE", ref, case["reference_review_window"]),
                                    ("TARGET", target, case["target_review_window"])):
            x1, y1, x2, y2 = window
            image = Image.fromarray(frame.image[y1:y2, x1:x2, ::-1].copy())
            image = image.resize((image.width * 4, image.height * 4), Image.Resampling.NEAREST)
            marked = image.copy()
            draw = ImageDraw.Draw(marked)
            for item in items:
                geo = item[role.lower() + "_geometry"]
                if (not item["event_eligible"] or geo["status"] == "UNAVAILABLE" or
                        not spatial_overlap(window, geo["bbox"])):
                    continue
                draw_box(draw, tuple((v - (x1 if i % 2 == 0 else y1)) * 4
                                     for i, v in enumerate(geo["bbox"])),
                         "blue" if role == "REFERENCE" else "red", geo["status"], width=1)
            crops.append((image, marked))
        w, h = max(x[0].width for x in crops), max(x[0].height for x in crops)
        canvas = Image.new("RGB", (2*w, 2*h+80), "white")
        d = ImageDraw.Draw(canvas)
        font = ImageFont.truetype("C:\\Windows\\Fonts\\malgun.ttf", 16)
        d.text((5, 5), f"#{case['gt_number']:02d} 사후 근사 창 / REVIEW / 창 중첩은 적중 아님",
               font=font, fill="black")
        for i, (original, marked) in enumerate(crops):
            canvas.paste(original, (i*w, 45))
            canvas.paste(marked, (i*w, h+75))
        (OUT / "integrated").mkdir(parents=True, exist_ok=True)
        canvas.save(OUT / "integrated" / f"case_{case['gt_number']:02d}.png")
    save("integrated", "posthoc_cases.json", {"cases": cases})
    for name, old_hash in fresh["prior_sha256"].items():
        if hashlib.sha256((PRIOR / name).read_bytes()).hexdigest() != old_hash:
            raise RuntimeError(f"Original evidence changed during execution: {name}")
    save("integrated", "experiment_report.json", {
        "raster_baseline": baseline, "fresh_detector_calls": fresh["new_detector_calls"],
        "fresh_observations": len(fresh["observations"]), "prior_evidence": len(prior),
        "prior_events": len(prior_events), "fresh_event_candidates": len(run["fused"]["events"]),
        "task08_1_new_recognizer_calls": cost1["recognizer_calls"],
        "task08_3_new_recognizer_calls": cost3["recognizer_calls"],
        "new_local_detector_calls": sum(v["calls"] for v in det_cost.values()),
        "local_detector_cost": det_cost,
        "models_loading_seconds": model_load, "new_ocr_independent_timing": fresh["timings"],
        "new_ocr_process_peak_bytes": fresh["peak_process_working_set_bytes"],
        "integrated_peak_bytes": memory_peak(), "integrated_seconds": time.perf_counter()-started,
        "context_status_counts": dict(collections.Counter(p["status"] for p in pairs)),
        "final_status_counts": dict(collections.Counter(e["verification_status"] for e in consolidated)),
        "pattern_suspects": len(patterns), "merged_events": len(prior_events)-len(representatives),
        "fresh_only_events": len(fresh_only_events), "fresh_identical_events_reused": reused_events,
        "cross_path_candidate_links": len(cross_path),
        "precision_recall_f1_incremental_recall": "NOT_EVALUATED",
        "input_mode": "LIVE_PDF_NEW_PP_OCR_AND_NEW_TARGETED_RECOGNITION_PLUS_BASELINE_AUDIT",
        "stages_connected": ["08-1", "08-2", "08-3", "08-4"]})
    print("Completed:", len(fresh["observations"]), "fresh observations,",
          cost1["recognizer_calls"] + cost3["recognizer_calls"], "new recognizer calls,",
          len(patterns), "pattern suspects,", len(prior), "baseline evidence", flush=True)


if __name__ == "__main__":
    main()
