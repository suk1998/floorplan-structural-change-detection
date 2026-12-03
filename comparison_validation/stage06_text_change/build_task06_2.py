"""Generate Task 06-2 evidence before any post-hoc GT review."""

import collections
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_text_change.run_experiment import read, rect_union, validate_inputs, write
from comparison_validation.stage06_text_change.task06_1 import text_kind
from comparison_validation.stage06_text_change.task06_2 import classify_glm_output, compact, evidence_relation

HERE = Path(__file__).resolve().parent
OUT = HERE / "task06-2"


def original_texts(obj):
    return {compact(a["raw_text"]) for a in obj["recognition_alternatives"] if compact(a["raw_text"])}


def get_local(decision, results, glm):
    readings = []
    for kind in ("SOURCE_CROSS", "OPPOSITE_REOBSERVATION"):
        sample_id = decision.get(kind + "_sample_id")
        if not sample_id:
            continue
        for engine in ("ppocrv5", "ppocrv6"):
            record = results.get((sample_id, engine))
            if record:
                readings.append({"sample_id": sample_id, "sample_kind": kind,
                                 "recognizer_id": engine, "raw_text": record["raw_text"],
                                 "execution_status": record["execution_status"]})
        if sample_id in glm:
            record = glm[sample_id]
            readings.append({"sample_id": sample_id, "sample_kind": kind,
                             "recognizer_id": record["recognizer_id"],
                             "raw_text": record["raw_text"], "generation_status": record["generation_status"],
                             "validity_status": classify_glm_output(record["raw_text"], record["generation_status"]),
                             "execution_status": record["execution_status"]})
    return readings


def eligible_strings(obj, local):
    values = original_texts(obj)
    for reading in local:
        if reading["sample_kind"] != "SOURCE_CROSS":
            continue
        if reading.get("validity_status", "OUTPUT_UNVERIFIED") != "OUTPUT_UNVERIFIED":
            continue
        value = compact(reading["raw_text"])
        if value:
            values.add(value)
    return values


def crop_pair_comparisons(local):
    pairs = []
    for engine in ("ppocrv5", "ppocrv6", "zai-org/GLM-OCR"):
        source = [r for r in local if r["sample_kind"] == "SOURCE_CROSS" and r["recognizer_id"] == engine]
        opposite = [r for r in local if r["sample_kind"] == "OPPOSITE_REOBSERVATION" and r["recognizer_id"] == engine]
        if not source or not opposite:
            continue
        a, b = source[0], opposite[0]
        valid = all(r.get("validity_status", "OUTPUT_UNVERIFIED") == "OUTPUT_UNVERIFIED" for r in (a, b))
        left, right = compact(a["raw_text"]), compact(b["raw_text"])
        status = ("INVALID_OUTPUT_REVIEW" if not valid else
                  "RECOGNITION_UNAVAILABLE" if not left or not right else
                  "SAME_CROP_OUTPUT_REVIEW" if left == right else "DIFFERENT_CROP_OUTPUT_REVIEW")
        pairs.append({"recognizer_id": engine, "source_sample_id": a["sample_id"],
                      "opposite_sample_id": b["sample_id"], "source_raw_text": a["raw_text"],
                      "opposite_raw_text": b["raw_text"], "status": status,
                      "limitation": "Both readings are input-crop-level, not a new character detection."})
    return pairs


def local_pixel_evidence(ref, target, mask, left, right):
    box = [max(left[0], right[0]), max(left[1], right[1]),
           min(left[2], right[2]), min(left[3], right[3])]
    h, w = mask.shape
    x1, y1 = max(0, math.floor(box[0])), max(0, math.floor(box[1]))
    x2, y2 = min(w, math.ceil(box[2])), min(h, math.ceil(box[3]))
    if x1 >= x2 or y1 >= y2:
        return {"status": "NOT_COMPARABLE", "exact_same_pixels": False}
    valid = mask[y1:y2, x1:x2].astype(bool)
    if not valid.all():
        return {"status": "NOT_COMPARABLE", "comparison_bbox": [x1, y1, x2, y2],
                "exact_same_pixels": False}
    r, t = ref[y1:y2, x1:x2], target[y1:y2, x1:x2]
    changed = np.any(r != t, axis=2)
    return {"status": "COMPARABLE", "comparison_bbox": [x1, y1, x2, y2],
            "exact_same_pixels": bool(not np.any(changed & valid)),
            "different_rgb_pixel_count": int(np.count_nonzero(changed & valid)),
            "limitations": "Exact equality supports only local pixel sameness; nonzero differences may be alignment, rendering or antialiasing."}


def main():
    started = time.perf_counter()
    _, target, raster, _, _, baseline = validate_inputs()
    alignment = raster["alignment_result"]
    objects = read(HERE / "task06-1" / "logical_text_objects.json")["objects"]
    by_id = {o["object_id"]: o for o in objects}
    corr = read(OUT / "refined_text_correspondence.json")
    frozen = read(OUT / "local_reobservation_evidence.json")
    paddle_results = list(frozen["cached_results"])
    paddle_costs = {}
    for engine in ("ppocrv5", "ppocrv6"):
        path = OUT / (engine + "_new_recognition.json")
        if path.exists():
            data = read(path)
            paddle_results.extend(data["results"])
            paddle_costs[engine] = {"new_calls": len(data["results"]),
                                    "load_seconds": data.get("model_load_seconds"),
                                    "inference_seconds": data["inference_seconds"]}
        else:
            paddle_costs[engine] = {"new_calls": 0, "load_seconds": None, "inference_seconds": 0}
    results = {(r["sample_id"], r["recognizer_id"]): r for r in paddle_results}
    glm_data = read(OUT / "glm_recognition.json") if (OUT / "glm_recognition.json").exists() else {
        "results": [], "new_call_count": 0, "reuse_count": 0, "status": "NOT_PROCESSED"}
    glm = {r["sample_id"]: r for r in glm_data["results"]}
    decisions = {d["object_id"]: d for d in frozen["decisions"]}
    local = {oid: get_local(decision, results, glm) for oid, decision in decisions.items()}
    for decision in frozen["decisions"]:
        if decision["selection_status"] != "SELECTED":
            continue
        oid = decision["object_id"]
        sample_ids = [decision.get(k + "_sample_id") for k in ("SOURCE_CROSS", "OPPOSITE_REOBSERVATION")]
        if not all(sample_ids):
            decision["processing_status"] = "REOBSERVATION_NOT_COMPARABLE"
            continue
        missing = [(s, e) for s in sample_ids for e in ("ppocrv5", "ppocrv6") if (s, e) not in results]
        if missing:
            decision["processing_status"] = "REOBSERVATION_NOT_PROCESSED"
            decision["missing_results"] = missing
            continue
        source_values = [compact(results[(sample_ids[0], e)]["raw_text"]) for e in ("ppocrv5", "ppocrv6")]
        opposite_values = [compact(results[(sample_ids[1], e)]["raw_text"]) for e in ("ppocrv5", "ppocrv6")]
        unresolved = (not all(source_values + opposite_values) or
                      len(set(source_values)) > 1 or len(set(opposite_values)) > 1)
        decision["processing_status"] = "REOBSERVATION_UNRESOLVED" if unresolved else "REOBSERVATION_COMPLETED"
        decision["readings"] = local[oid]
    frozen["cached_result_count"] = len(frozen["cached_results"])
    frozen["paddle_result_files"] = ["ppocrv5_new_recognition.json", "ppocrv6_new_recognition.json"]
    frozen["glm_result_file"] = "glm_recognition.json" if glm else "NOT_PROCESSED"
    write(OUT / "local_reobservation_evidence.json", frozen)

    previous_visual = read(HERE / "t2_local_visual_evidence.json")["candidates"]
    t2_by_obs = collections.defaultdict(list)
    for item in previous_visual:
        for oid in item["source_observation_ids"]:
            t2_by_obs[oid].append(item["candidate_id"])
    linked_objects = set()
    candidates, sameness = [], []
    for link in corr["links"]:
        ref, tgt = by_id[link["reference_id"]], by_id[link["target_id"]]
        linked_objects.update((ref["object_id"], tgt["object_id"]))
        before, after = eligible_strings(ref, local[ref["object_id"]]), eligible_strings(tgt, local[tgt["object_id"]])
        kinds_a = {text_kind(t) for t in before} - {"UNKNOWN", "OTHER"}
        kinds_b = {text_kind(t) for t in after} - {"UNKNOWN", "OTHER"}
        type_mismatch = bool(kinds_a and kinds_b and kinds_a.isdisjoint(kinds_b))
        visual = local_pixel_evidence(alignment.aligned_reference, target.image, alignment.comparable_mask,
                                      ref["comparison_bbox"], tgt["comparison_bbox"])
        ids = ref["member_observation_ids"] + tgt["member_observation_ids"]
        t2 = sorted({t for oid in ids for t in t2_by_obs.get(oid, [])})
        differs = bool(before and after and any(a != b for a in before for b in after))
        relation = evidence_relation(comparable=visual["status"] == "COMPARABLE",
                                     ocr_difference=differs, t2_positive=bool(t2),
                                     exact_same_pixels=visual["exact_same_pixels"],
                                     correspondence_unique=link["status"] == "ONE_TO_ONE" and link["bbox_iou"] >= .7)
        if type_mismatch:
            correspondence_status = "TYPE_MISMATCH_POSSIBLY_DISTINCT_REVIEW"
        else:
            correspondence_status = "SPATIAL_" + link["status"] + "_REVIEW"
        attribute = ("OCR_DISAGREEMENT" if differs and visual["exact_same_pixels"] else
                     "OCR_ALTERNATIVES_DIFFER_REVIEW" if differs else
                     "SAME_TEXT_SAME_PIXELS_SUPPORTED" if len(before) == 1 and before == after and
                     visual["exact_same_pixels"] and link["status"] == "ONE_TO_ONE" and link["bbox_iou"] >= .7 else
                     "SAME_TEXT_DIFFERENT_PIXELS_REVIEW" if before and before == after else
                     "PARTIAL_OR_UNAVAILABLE_REVIEW")
        row = {"reference_object_id": ref["object_id"], "target_object_id": tgt["object_id"],
               "correspondence": link, "correspondence_status": correspondence_status,
               "reference_text_alternatives": sorted(before), "target_text_alternatives": sorted(after),
               "attribute_status": attribute, "local_pixel_evidence": visual,
               "evidence_relation": relation, "t2_candidate_ids": t2,
               "reference_crop_readings": local[ref["object_id"]],
               "target_crop_readings": local[tgt["object_id"]],
               "reference_projected_crop_comparisons": crop_pair_comparisons(local[ref["object_id"]]),
               "target_projected_crop_comparisons": crop_pair_comparisons(local[tgt["object_id"]]),
               "source_observation_ids": ids,
               "comparison_bbox": rect_union(ref["comparison_bbox"], tgt["comparison_bbox"])}
        sameness.append(row)
        if attribute != "SAME_TEXT_SAME_PIXELS_SUPPORTED" or t2:
            candidates.append({"candidate_id": f"TC062-{len(candidates)+1:05d}",
                               "status": "REVIEW", **row})
    for obj in objects:
        if obj["object_id"] in linked_objects:
            continue
        status = "NOT_COMPARABLE" if obj["comparison_status"] == "NOT_COMPARABLE" else "UNMATCHED_REVIEW"
        comparisons = crop_pair_comparisons(local[obj["object_id"]])
        t2 = sorted({t for oid in obj["member_observation_ids"] for t in t2_by_obs.get(oid, [])})
        candidates.append({"candidate_id": f"TC062-{len(candidates)+1:05d}",
                           "status": "REVIEW" if status != "NOT_COMPARABLE" else status,
                           "reference_object_id": obj["object_id"] if obj["frame_role"] == "REFERENCE" else None,
                           "target_object_id": obj["object_id"] if obj["frame_role"] == "TARGET" else None,
                           "correspondence_status": status,
                           "attribute_status": ("OPPOSITE_CROP_DIFFERENCE_REVIEW"
                                                if any(p["status"] == "DIFFERENT_CROP_OUTPUT_REVIEW" for p in comparisons)
                                                else "PARTIAL_OR_UNAVAILABLE_REVIEW"),
                           "source_text_alternatives": sorted(eligible_strings(obj, local[obj["object_id"]])),
                           "local_crop_readings": local[obj["object_id"]], "crop_pair_comparisons": comparisons,
                           "evidence_relation": ("NOT_COMPARABLE" if status == "NOT_COMPARABLE" else
                                                 "POSSIBLE_DUPLICATE" if t2 else "OCR_ONLY"),
                           "t2_candidate_ids": t2,
                           "source_observation_ids": obj["member_observation_ids"],
                           "comparison_bbox": obj["comparison_bbox"]})
    write(OUT / "sameness_verification_evidence.json", {
        "status": "EXPERIMENTAL_REVIEW_NOT_TRUTH",
        "method": "Correspondence hypothesis and text/visual attributes are separate; type mismatch never removes a spatial link.",
        "records": sameness})
    write(OUT / "text_change_candidates.json", {"status": "REVIEW_NOT_GROUND_TRUTH", "candidates": candidates})

    old_symbols = read(HERE / "task06-1" / "symbol_change_candidates.json")["candidates"]
    old_text = {x["candidate_id"]: x for x in read(HERE / "task06-1" / "text_change_candidates.json")["candidates"]}
    symbol_candidates = []
    for old in old_symbols:
        old_candidate = old_text[old["text_candidate_id"]]
        ids = [oid for oid in (old_candidate["reference_object_id"], old_candidate["target_object_id"]) if oid]
        symbol_candidates.append({"candidate_id": f"SC062-{len(symbol_candidates)+1:05d}",
                                  "status": "PARTIAL_SYMBOL_CHANGE_REVIEW",
                                  "previous_symbol_candidate_id": old["candidate_id"],
                                  "object_ids": ids, "neighbor_hypotheses": old["nearby_letter_object_ids"],
                                  "local_readings_by_object": {oid: local[oid] for oid in ids},
                                  "comparison_bbox": old["comparison_bbox"],
                                  "limitation": "Proximity is not proof of a symbol, text or index identity; original partial evidence preserved."})
    write(OUT / "symbol_change_candidates.json", {"status": "PARTIAL_HYPOTHESES", "candidates": symbol_candidates})
    movements = read(HERE / "task06-1" / "text_movement_candidates.json")["candidates"]
    for move in movements:
        move["reference_reobservation"] = local[move["reference_object_id"]]
        move["target_reobservation"] = local[move["target_object_id"]]
    write(OUT / "text_movement_candidates.json", {"status": "REVIEW_ONLY", "candidates": movements})

    union = []
    used = set()
    for candidate in candidates:
        t2 = candidate.get("t2_candidate_ids", [])
        used.update(t2)
        union.append({"union_id": "U-" + candidate["candidate_id"], "candidate_id": candidate["candidate_id"],
                      "relation": candidate["evidence_relation"], "t2_candidate_ids": t2,
                      "comparison_bbox": candidate["comparison_bbox"]})
    for item in previous_visual:
        if item["candidate_id"] not in used:
            union.append({"union_id": "U-" + item["candidate_id"], "relation": "VISUAL_ONLY",
                          "t2_candidate_ids": [item["candidate_id"]], "comparison_bbox": item["comparison_bbox"]})
    if {t for item in union for t in item["t2_candidate_ids"]} != {x["candidate_id"] for x in previous_visual}:
        raise RuntimeError("Original T2 evidence was not preserved")
    write(OUT / "text_change_union_evidence.json", {"status": "REVIEW_NOT_EVENT_TRUTH",
          "candidates": union, "original_t2_candidates": len(previous_visual),
          "original_t2_source": str(HERE / "t2_local_visual_evidence.json"),
          "t2_mask": "Task 06 original comparable polygon union; no projected crop treated as detector polygon.",
          "new_projected_crop_t2": "NOT_ADDED", "limitation": "POSSIBLE_DUPLICATE is a shared-source lead, not event identity."})
    selected = [d for d in frozen["decisions"] if d["selection_status"] == "SELECTED"]
    processing = collections.Counter(d.get("processing_status", "REOBSERVATION_NOT_PROCESSED") for d in selected)
    cost = {"baseline_actual": baseline, "objects_total": len(objects), "eligible_count": len(selected),
            "processing_status_counts": dict(processing), "unique_crops": len(frozen["samples"]),
            "paddle_exact_input_reuse_count": len(frozen["cached_results"]), "paddle": paddle_costs,
            "glm": {k: v for k, v in glm_data.items() if k != "results"},
            "preparation_seconds": frozen["elapsed_seconds"], "candidate_generation_seconds": time.perf_counter() - started,
            "total_elapsed_seconds": "NOT_MEASURED_ACROSS_SEPARATE_PROCESSES",
            "peak_vram_mib": glm_data.get("peak_vram_mib"),
            "previous_recognition_costs": "Reused, not remeasured"}
    write(OUT / "execution_cost_report.json", cost)
    print("processing", dict(processing), "text", len(candidates), "symbol", len(symbol_candidates),
          "movement", len(movements), "union", len(union), "baseline", baseline)


if __name__ == "__main__":
    main()
