"""Generate Task 06-1 review candidates strictly before post-hoc GT review."""

import math
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_ocr.task05_3_probe import overlap_metrics
from comparison_validation.stage06_text_change.run_experiment import PRIOR, read, rect_union, write
from comparison_validation.stage06_text_change.task06_1 import (
    bbox_orientation, normalize_text, recognition_alternative, text_kind,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "task06-1"


def nonempty(obj):
    return {a["normalized_text"] for a in obj["recognition_alternatives"] if a["normalized_text"]}


def original_texts(obj):
    return {a["normalized_text"] for a in obj["recognition_alternatives"]
            if a["normalized_text"] and a["source_kind"] == "ORIGINAL_OCR"}


def relation(left, right):
    if not left or not right:
        return "RECOGNITION_UNAVAILABLE"
    if left == right and len(left) == 1:
        return "SAME_OBSERVED_TEXT"
    if left & right:
        return "CONFLICT_WITH_SHARED_ALTERNATIVE_REVIEW"
    return "DIFFERENT_OBSERVED_TEXT_REVIEW"


def center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def movement_candidates(objects, statuses):
    by_id = {o["object_id"]: o for o in objects}
    unmatched = [by_id[s["object_id"]] for s in statuses if s["status"].startswith("UNMATCHED_")]
    refs = [o for o in unmatched if o["frame_role"] == "REFERENCE"]
    tgts = [o for o in unmatched if o["frame_role"] == "TARGET"]
    candidates = []
    for ref in refs:
        for tgt in tgts:
            common = original_texts(ref) & original_texts(tgt)
            common = {s for s in common if len(s) >= 2}
            if not common or bbox_orientation(ref["comparison_bbox"]) != bbox_orientation(tgt["comparison_bbox"]):
                continue
            rw = ref["comparison_bbox"][2] - ref["comparison_bbox"][0]
            tw = tgt["comparison_bbox"][2] - tgt["comparison_bbox"][0]
            rh = ref["comparison_bbox"][3] - ref["comparison_bbox"][1]
            th = tgt["comparison_bbox"][3] - tgt["comparison_bbox"][1]
            if not (.5 <= rw / tw <= 2 and .5 <= rh / th <= 2):
                continue
            x1, y1 = center(ref["comparison_bbox"])
            x2, y2 = center(tgt["comparison_bbox"])
            dx, dy = x2 - x1, y2 - y1
            distance = math.hypot(dx, dy)
            if not 10 <= distance <= 300:
                continue
            candidates.append({"candidate_id": f"MOVE-{len(candidates)+1:05d}",
                               "status": "REVIEW_NOT_CONFIRMED_MOVE",
                               "reference_object_id": ref["object_id"], "target_object_id": tgt["object_id"],
                               "reference_bbox": ref["comparison_bbox"], "target_bbox": tgt["comparison_bbox"],
                               "comparison_bbox": rect_union(ref["comparison_bbox"], tgt["comparison_bbox"]),
                               "shared_original_texts": sorted(common), "displacement": [dx, dy]})
    for item in candidates:
        peers = []
        a = center(item["reference_bbox"])
        for other in candidates:
            if item is other or item["reference_object_id"] == other["reference_object_id"] or item["target_object_id"] == other["target_object_id"]:
                continue
            b = center(other["reference_bbox"])
            if (math.dist(a, b) <= 150 and
                    math.dist(item["displacement"], other["displacement"]) <= 10):
                peers.append(other["candidate_id"])
        item["nearby_similar_displacement_candidate_ids"] = peers
        item["limitation"] = "Repeated numbers, same displacement or lack of detection alone do not prove movement or absence."
    return candidates


def nearby_letter_objects(obj, objects):
    x, y = center(obj["comparison_bbox"])
    height = obj["comparison_bbox"][3] - obj["comparison_bbox"][1]
    matches = []
    for other in objects:
        if other["frame_role"] != obj["frame_role"] or other["object_id"] == obj["object_id"]:
            continue
        if not any(text_kind(t) == "LATIN" for t in original_texts(other)):
            continue
        ox, oy = center(other["comparison_bbox"])
        if abs(ox - x) <= max(15, height * 2) and abs(oy - y) <= max(25, height * 3):
            matches.append(other["object_id"])
    return matches


def paired_crop_relations(frozen, paddle, glm):
    results = {}
    for result in paddle["results"] + glm["results"]:
        results[(result["sample_id"], result["recognizer_id"])] = result["raw_text"]
    paired = {}
    engines = ("ppocrv5", "ppocrv6", "zai-org/GLM-OCR")
    for selection in frozen["selection"]:
        source = selection.get("SOURCE_CROSS_sample_id")
        opposite = selection.get("OPPOSITE_REOBSERVATION_sample_id")
        if not source or not opposite:
            continue
        evidence = []
        for engine in engines:
            if (source, engine) not in results or (opposite, engine) not in results:
                continue
            a, b = results[source, engine], results[opposite, engine]
            evidence.append({"recognizer_id": engine, "source_sample_id": source,
                             "opposite_sample_id": opposite, "source_raw_text": a,
                             "opposite_raw_text": b,
                             "relation": relation({normalize_text(a)} - {""}, {normalize_text(b)} - {""}),
                             "status": "CROP_LEVEL_REVIEW_NO_ABSENCE_PROOF"})
        paired[selection["object_id"]] = evidence
    return paired


def existing_glm_crop_changes(matrix):
    records = read(PRIOR / "glm_complementary_evidence.json")["records"]
    refs = [r for r in records if r["frame_role"] == "REFERENCE"]
    targets = [r for r in records if r["frame_role"] == "TARGET"]
    result = []
    for ref in refs:
        x1, y1, x2, y2 = ref["native_input_crop_bbox_xyxy_edge"]
        points = np.asarray([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]]) @ np.asarray(matrix).T
        points = points[:, :2] / points[:, 2, None]
        box = [float(points[:, 0].min()), float(points[:, 1].min()),
               float(points[:, 0].max()), float(points[:, 1].max())]
        for tgt in targets:
            target_box = tgt["native_input_crop_bbox_xyxy_edge"]
            iou, _ = overlap_metrics(box, target_box)
            if iou < .5:
                continue
            rel = relation({normalize_text(ref["raw_text"])} - {""},
                           {normalize_text(tgt["raw_text"])} - {""})
            if rel in ("SAME_OBSERVED_TEXT", "RECOGNITION_UNAVAILABLE"):
                continue
            result.append({"reference_crop_id": ref["crop_id"], "target_crop_id": tgt["crop_id"],
                           "reference_native_crop_bbox": ref["native_input_crop_bbox_xyxy_edge"],
                           "target_native_crop_bbox": target_box, "projected_reference_crop_bbox": box,
                           "bbox_iou": iou, "reference_raw_text": ref["raw_text"], "target_raw_text": tgt["raw_text"],
                           "relation": rel, "reference_crop_path": ref["crop_path"], "target_crop_path": tgt["crop_path"],
                           "source_observation_ids": sorted(set(ref["overlapping_detector_observation_ids"] +
                                                                tgt["overlapping_detector_observation_ids"])),
                           "status": "CROP_LEVEL_UNVERIFIED_UNKNOWN_EOS_NO_CHARACTER_BOX"})
    return result


def main():
    started = time.perf_counter()
    objects_report = read(OUT / "logical_text_objects.json")
    objects = objects_report["objects"]
    by_id = {o["object_id"]: o for o in objects}
    by_observation = {oid: obj for obj in objects for oid in obj["member_observation_ids"]}
    corr = read(OUT / "refined_text_correspondence.json")
    frozen = read(OUT / "local_reobservation_evidence.json")
    paddle = read(OUT / "local_paddle_recognition.json")
    glm = read(OUT / "local_glm_recognition.json")
    paired = paired_crop_relations(frozen, paddle, glm)
    prior_glm_changes = existing_glm_crop_changes(corr["reference_to_target"]["matrix_pixel_edge"])
    sample_by_id = {s["sample_id"]: s for s in frozen["samples"]}
    local_by_object = {}
    for result in paddle["results"] + glm["results"]:
        sample = sample_by_id[result["sample_id"]]
        for consumer in sample["consumers"]:
            oid = consumer["object_id"]
            local_by_object.setdefault(oid, []).append({
                "sample_id": result["sample_id"], "sample_kind": consumer["sample_kind"],
                "input_frame_role": sample["frame_role"], "input_frame_id": sample["frame_id"],
                "input_crop_bbox": sample["native_crop_bbox_xyxy_edge"],
                "recognizer_id": result["recognizer_id"], "raw_text": result["raw_text"],
                "runtime_seconds": result["runtime_seconds"],
                "generation_status": result.get("generation_status", "NOT_APPLICABLE"),
                "scope": "INPUT_CROP_ONLY_NOT_CHARACTER_COORDINATES"})
            if consumer["sample_kind"] == "SOURCE_CROSS":
                by_id[oid]["recognition_alternatives"].append(recognition_alternative(
                    result["raw_text"], result["sample_id"], result["recognizer_id"],
                    source_kind="LOCAL_SOURCE_CROP", bbox=sample["native_crop_bbox_xyxy_edge"]))
    component_manifest = read(PRIOR / "symbol_component_evidence.json")
    component_results = read(PRIOR / "symbol_component_paddle_recognition.json")["results"]
    component_results += read(PRIOR / "glm_component_recognition.json")["results"]
    p6 = []
    for result in component_results:
        oid = result["source_observation_id"]
        if oid in by_observation and result["preprocessing_method"].startswith("P5_"):
            by_observation[oid]["recognition_alternatives"].append(recognition_alternative(
                result["raw_text"], result["sample_id"], result["recognizer_id"],
                source_kind="PRIOR_P5_RECOGNITION", bbox=result["native_crop_bbox_xyxy_edge"]))
        elif result["preprocessing_method"] == "P6_rearranged":
            p6.append(result)
    write(OUT / "complementary_recognition_evidence.json", {
        "status": "UNVERIFIED_ALTERNATIVES",
        "objects_with_alternatives": [{"object_id": o["object_id"],
                                       "alternatives": o["recognition_alternatives"],
                                       "local_crop_results": local_by_object.get(o["object_id"], [])}
                                      for o in objects],
        "p5_p6_original_manifest": component_manifest,
        "p6_crop_level_results": p6,
        "prior_glm_crop_pair_changes": prior_glm_changes,
        "limitations": "P6 synthetic coordinates are not native. GLM and opposite-side crops are crop-level, not character detections."})
    frozen["paddle_result_file"] = "local_paddle_recognition.json"
    frozen["glm_result_file"] = "local_glm_recognition.json"
    frozen["execution_status"] = "COMPLETED"
    frozen["recognition_limitations"] = "Empty output is not proof of no text. Crop-level outputs have no inferred character coordinates."
    write(OUT / "local_reobservation_evidence.json", frozen)

    candidates = []
    for link in corr["links"]:
        ref, tgt = by_id[link["reference_id"]], by_id[link["target_id"]]
        initial = relation(original_texts(ref), original_texts(tgt))
        combined = relation(nonempty(ref), nonempty(tgt))
        if initial == "SAME_OBSERVED_TEXT" and combined == "SAME_OBSERVED_TEXT":
            continue
        candidates.append({"candidate_id": f"TEXT-{len(candidates)+1:05d}", "status": "REVIEW",
                           "reference_object_id": ref["object_id"], "target_object_id": tgt["object_id"],
                           "correspondence": link, "original_text_relation": initial,
                           "combined_text_relation": combined,
                           "reference_text_alternatives": ref["recognition_alternatives"],
                           "target_text_alternatives": tgt["recognition_alternatives"],
                           "local_crop_results": local_by_object.get(ref["object_id"], []) + local_by_object.get(tgt["object_id"], []),
                           "paired_crop_relations": paired.get(ref["object_id"], []) + paired.get(tgt["object_id"], []),
                           "source_observation_ids": ref["member_observation_ids"] + tgt["member_observation_ids"],
                           "comparison_bbox": rect_union(ref["comparison_bbox"], tgt["comparison_bbox"])})
    for status in corr["object_statuses"]:
        if not status["status"].startswith("UNMATCHED_"):
            continue
        obj = by_id[status["object_id"]]
        local = local_by_object.get(obj["object_id"], [])
        candidates.append({"candidate_id": f"TEXT-{len(candidates)+1:05d}", "status": "REVIEW",
                           "reference_object_id": obj["object_id"] if obj["frame_role"] == "REFERENCE" else None,
                           "target_object_id": obj["object_id"] if obj["frame_role"] == "TARGET" else None,
                           "original_text_relation": status["status"] + "_NOT_ADDITION_OR_DELETION",
                           "combined_text_relation": "OPPOSITE_CROP_READINGS_REQUIRE_REVIEW" if local else "NOT_REOBSERVED",
                           "source_text_alternatives": obj["recognition_alternatives"],
                           "local_crop_results": local, "paired_crop_relations": paired.get(obj["object_id"], []),
                           "source_observation_ids": obj["member_observation_ids"],
                           "comparison_bbox": obj["comparison_bbox"]})
    for change in prior_glm_changes:
        candidates.append({"candidate_id": f"TEXT-{len(candidates)+1:05d}", "status": "REVIEW",
                           "reference_object_id": None, "target_object_id": None,
                           "original_text_relation": "GLM_PRIOR_CROP_LEVEL_NOT_CHARACTER",
                           "combined_text_relation": change["relation"], "glm_crop_pair": change,
                           "source_observation_ids": change["source_observation_ids"],
                           "comparison_bbox": rect_union(change["projected_reference_crop_bbox"],
                                                         change["target_native_crop_bbox"])})
    write(OUT / "text_change_candidates.json", {"status": "REVIEW_NOT_EVENT_GROUND_TRUTH",
          "selection_uses_gt": False, "candidates": candidates})

    symbols = []
    for candidate in candidates:
        present = [by_id[oid] for oid in (candidate["reference_object_id"], candidate["target_object_id"]) if oid]
        if not any(any(re.fullmatch(r"\d", t) for t in original_texts(o)) for o in present):
            continue
        neighbor_ids = {o["object_id"]: nearby_letter_objects(o, objects) for o in present}
        if not any(neighbor_ids.values()):
            continue
        symbols.append({"candidate_id": f"SYMBOL-{len(symbols)+1:05d}",
                        "status": "PARTIAL_SYMBOL_CHANGE_REVIEW",
                        "text_candidate_id": candidate["candidate_id"],
                        "comparison_bbox": candidate["comparison_bbox"], "nearby_letter_object_ids": neighbor_ids,
                        "limitation": "Proximity alone does not establish one symbol; missing component is not inferred."})
    write(OUT / "symbol_change_candidates.json", {"candidates": symbols,
          "status": "PARTIAL_SYMBOL_HYPOTHESES", "prior_component_manifest": "complementary_recognition_evidence.json"})
    moves = movement_candidates(objects, corr["object_statuses"])
    write(OUT / "text_movement_candidates.json", {"candidates": moves, "status": "REVIEW_ONLY"})

    previous_visual = read(HERE / "t2_local_visual_evidence.json")
    visual = previous_visual["candidates"]
    associated = set()
    union = []
    for candidate in candidates:
        ids = set(candidate["source_observation_ids"])
        matches = [v for v in visual if ids.intersection(v["source_observation_ids"])]
        associated.update(v["candidate_id"] for v in matches)
        union.append({"union_id": "U-" + candidate["candidate_id"],
                      "relation": ("POSSIBLE_DUPLICATE" if matches and "glm_crop_pair" in candidate else
                                   "CORROBORATED" if matches else "OCR_ONLY"),
                      "relation_status": "SPATIAL_SOURCE_ASSOCIATION_NOT_EVENT_CONFIRMATION",
                      "text_candidate_id": candidate["candidate_id"],
                      "t2_candidate_ids": [v["candidate_id"] for v in matches],
                      "comparison_bbox": candidate["comparison_bbox"]})
    for v in visual:
        if v["candidate_id"] not in associated:
            union.append({"union_id": "U-" + v["candidate_id"], "relation": "VISUAL_ONLY",
                          "t2_candidate_ids": [v["candidate_id"]], "comparison_bbox": v["comparison_bbox"]})
    write(OUT / "text_change_union_evidence.json", {
        "status": "REVIEW_ONLY_NOT_EVENT_FUSION", "candidates": union,
        "original_t2_source": str(HERE / "t2_local_visual_evidence.json"),
        "original_t2_candidates_preserved": len(visual),
        "reobservation_t2": "NOT_ADDED; frozen local crops did not create detector polygons",
        "coverage": "original comparable detector polygon union, not the full comparable mask",
        "limitations": "CORROBORATED means shared source observation and visual residual, not verified same change; overlapping residuals may be alignment artifacts."})
    write(OUT / "execution_cost_report.json", {
        "preparation_seconds": frozen["elapsed_seconds"], "paddle": paddle["costs"],
        "glm": {k: v for k, v in glm.items() if k != "results"},
        "candidate_generation_seconds": time.perf_counter() - started,
        "reused": "Prior Task 05-3 cross, GLM common crop, P5/P6 and Task 06 T2; previous runtime not repeated.",
        "glm_prior_common_crop_usage": "Not assigned to individual characters; P5/P6 reused by source only."})
    print("text", len(candidates), "symbol", len(symbols), "movement", len(moves),
          "union", len(union), "original T2", len(visual))


if __name__ == "__main__":
    main()
