"""Build review-only fusion evidence from actual frames and independent OCR observations."""

import hashlib
import math
import time

import cv2
import numpy as np
import pymupdf

from comparison_validation.stage06_native_pdf.run_native_pdf import bbox_overlap, box as points_box, text_links
from comparison_validation.stage06_text_change.text_change import (
    associate_repeated_views, local_visual_masks, observation_coverage,
    project_observations, spatial_correspondence, text_relation,
)
from floorplan_change.coordinates import transform_points
from floorplan_change.difference import difference_masks
from floorplan_change.evidence_fusion import bounded_reobserve, fuse_evidence, possible_relationships
from floorplan_change.pipeline import run_pipeline


def location(frame, bbox, status, transform_id=None, reasons=()):
    return {"frame_id": frame.frame_id, "coordinate_id": frame.native_coordinate.coordinate_id,
            "status": status, "bbox": list(bbox) if bbox is not None else None,
            "transform_id": transform_id, "reason_codes": list(reasons)}


def unavailable(frame, reason):
    return location(frame, None, "UNAVAILABLE", reasons=[reason])


def projected_box(box, transform):
    x1, y1, x2, y2 = box
    corners = transform_points([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], transform)
    return [float(corners[:, 0].min()), float(corners[:, 1].min()),
            float(corners[:, 0].max()), float(corners[:, 1].max())]


def record(identifier, algorithm, ref, target, alignment, box, source_ids, observations,
           *, reference_geometry=None, target_geometry=None, eligible=True, coverage="COMPARABLE_MASK",
           reasons=()):
    comparison = (location(target, box, "OBSERVED") if box is not None
                  else unavailable(target, "COMPARISON_GEOMETRY_NOT_AVAILABLE"))
    comparison["geometry_kind"] = "DERIVED_COMPARISON_REGION_NOT_OBJECT"
    return {
        "evidence_id": identifier, "source_algorithm": algorithm,
        "reference_frame_id": ref.frame_id, "target_frame_id": target.frame_id,
        "reference_geometry": reference_geometry or unavailable(ref, "NO_OBSERVED_REFERENCE_GEOMETRY"),
        "target_geometry": target_geometry or unavailable(target, "NO_OBSERVED_TARGET_GEOMETRY"),
        "comparison_geometry": comparison, "transform_id": alignment.reference_to_target.transform_id,
        "observations": observations, "coverage": coverage, "comparability": "REVIEW",
        "source_observation_ids": list(source_ids), "lineage": {
            "reference_source_sha256": ref.source_sha256, "target_source_sha256": target.source_sha256,
            "source_observation_ids": list(source_ids)},
        "uncertainty": ["NOT_A_CONFIRMED_CHANGE_EVENT"], "reason_codes": list(reasons),
        "event_eligible": eligible,
    }


def raster_evidence(ref, target, raster, cfg):
    alignment = raster["alignment_result"]
    raw_added, raw_removed = difference_masks(
        alignment.aligned_reference, target.image, alignment.comparable_mask, cfg)
    retained = []
    for candidate in raster["changes"]:
        box = candidate["bbox"]
        identifier = "R:" + candidate["change_id"]
        retained.append(record(
            identifier, "R", ref, target, alignment, box, [identifier],
            {"before": None, "after": None, "raster_region": candidate,
             "raw_mask": "raster_raw_masks.npz", "retained_masks": "raster_raw_masks.npz"},
            reference_geometry=location(ref, projected_box(box, alignment.target_to_reference),
                                        "PROJECTED", alignment.target_to_reference.transform_id),
            target_geometry=location(target, box, "OBSERVED"),
            reasons=["REGION_IS_DERIVED_DIFFERENCE_NOT_OBJECT"]))
    suppressed = []
    for i, candidate in enumerate(raster["rejected_candidates"], 1):
        identifier = f"R:suppressed:{i:05d}"
        box = candidate["bbox"]
        suppressed.append(record(
            identifier, "R_SUPPRESSED", ref, target, alignment, box, [identifier],
            {"before": None, "after": None, "raster_region": candidate,
             "raw_mask": "raster_raw_masks.npz"},
            reference_geometry=location(ref, projected_box(box, alignment.target_to_reference),
                                        "PROJECTED", alignment.target_to_reference.transform_id),
            target_geometry=location(target, box, "OBSERVED"),
            eligible=False, reasons=["BELOW_EXISTING_RASTER_MIN_AREA"]))
    return retained, suppressed, raw_added, raw_removed


def text_evidence(ref, target, raster, observations):
    alignment = raster["alignment_result"]
    groups = project_observations(associate_repeated_views(observations),
                                  alignment.reference_to_target, alignment.comparable_mask)
    links, statuses = spatial_correspondence(groups)
    by_id = {group["anchor_observation_id"]: group for group in groups}
    out = []
    for link in links:
        left, right = by_id[link["reference_id"]], by_id[link["target_id"]]
        a, b = left["source_observations"][0], right["source_observations"][0]
        relation = text_relation(a["raw_text"], b["raw_text"])
        if relation in ("SAME_OBSERVED_TEXT", "RECOGNITION_UNAVAILABLE"):
            continue
        x1 = min(left["comparison_bbox"][0], right["comparison_bbox"][0])
        y1 = min(left["comparison_bbox"][1], right["comparison_bbox"][1])
        x2 = max(left["comparison_bbox"][2], right["comparison_bbox"][2])
        y2 = max(left["comparison_bbox"][3], right["comparison_bbox"][3])
        source = [o["observation_id"] for group in (left, right) for o in group["source_observations"]]
        identifier = "T1:" + hashlib.sha256("|".join(sorted(source)).encode()).hexdigest()[:20]
        out.append(record(identifier, "T1", ref, target, alignment, [x1, y1, x2, y2], source,
                          {"before": a["raw_text"], "after": b["raw_text"],
                           "text_relation": relation, "correspondence": link,
                           "source_engines": [a["engine_id"], b["engine_id"]]},
                          reference_geometry=location(ref, a["native_bbox_xyxy_edge"], "OBSERVED"),
                          target_geometry=location(target, b["native_bbox_xyxy_edge"], "OBSERVED"),
                          reasons=["SPATIAL_CORRESPONDENCE_NOT_VERIFIED"]))
    for status in statuses:
        if not status["status"].startswith("UNMATCHED_"):
            continue
        group = by_id[status["observation_id"]]
        obs = group["source_observations"][0]
        ids = [o["observation_id"] for o in group["source_observations"]]
        identifier = "T1:unmatched:" + obs["observation_id"]
        ref_geometry = (location(ref, obs["native_bbox_xyxy_edge"], "OBSERVED")
                        if obs["frame_role"] == "REFERENCE" else
                        unavailable(ref, "NO_REFERENCE_DETECTION"))
        target_geometry = (location(target, obs["native_bbox_xyxy_edge"], "OBSERVED")
                           if obs["frame_role"] == "TARGET" else
                           unavailable(target, "NO_TARGET_DETECTION"))
        item = record(identifier, "T1", ref, target, alignment, group["comparison_bbox"], ids,
                          {"before": obs["raw_text"] if obs["frame_role"] == "REFERENCE" else None,
                           "after": obs["raw_text"] if obs["frame_role"] == "TARGET" else None,
                           "text_relation": status["status"] + "_NOT_CONFIRMED_CHANGE"},
                          reference_geometry=ref_geometry, target_geometry=target_geometry,
                          reasons=["OPPOSITE_OCR_MISSED_OR_NOT_DETECTED"])
        if obs["frame_role"] == "REFERENCE":
            item["comparison_geometry"]["status"] = "PROJECTED"
            item["comparison_geometry"]["transform_id"] = alignment.reference_to_target.transform_id
        out.append(item)
    coverage = observation_coverage(groups, target.image.shape[:2], alignment.comparable_mask)
    masks = local_visual_masks(alignment.aligned_reference, target.image, coverage)
    visual = []
    for group in groups:
        if group["comparison_status"] == "NOT_COMPARABLE":
            continue
        x1, y1, x2, y2 = group["comparison_bbox"]
        h, w = coverage.shape
        ix1, iy1, ix2, iy2 = max(0, math.floor(x1)), max(0, math.floor(y1)), min(w, math.ceil(x2)), min(h, math.ceil(y2))
        if ix1 >= ix2 or iy1 >= iy2:
            continue
        local = np.zeros((iy2 - iy1, ix2 - ix1), np.uint8)
        points = np.rint(np.asarray(group["comparison_polygon"]) - [ix1 + .5, iy1 + .5]).astype(np.int32)
        cv2.fillPoly(local, [points], 1)
        local = local.astype(bool)
        for method, (added, removed) in masks.items():
            plus = int(np.count_nonzero(added[iy1:iy2, ix1:ix2] & local))
            minus = int(np.count_nonzero(removed[iy1:iy2, ix1:ix2] & local))
            if not (plus or minus):
                continue
            obs = group["source_observations"][0]
            ids = [o["observation_id"] for o in group["source_observations"]]
            identifier = method + ":" + group["anchor_observation_id"]
            ref_geometry = (location(ref, obs["native_bbox_xyxy_edge"], "OBSERVED")
                            if obs["frame_role"] == "REFERENCE" else unavailable(ref, "NO_REFERENCE_DETECTION"))
            target_geometry = (location(target, obs["native_bbox_xyxy_edge"], "OBSERVED")
                               if obs["frame_role"] == "TARGET" else unavailable(target, "NO_TARGET_DETECTION"))
            item = record(identifier, method.replace("_", "-"), ref, target, alignment,
                                 group["comparison_bbox"], ids,
                                 {"before": None, "after": None, "added_pixels": plus, "removed_pixels": minus},
                                 reference_geometry=ref_geometry, target_geometry=target_geometry,
                                 coverage="OCR_DETECTOR_POLYGON_INTERSECT_COMPARABLE_MASK",
                                 reasons=["RESIDUAL_MAY_INCLUDE_ALIGNMENT_AND_RENDERING"])
            if obs["frame_role"] == "REFERENCE":
                item["comparison_geometry"]["status"] = "PROJECTED"
                item["comparison_geometry"]["transform_id"] = alignment.reference_to_target.transform_id
            visual.append(item)
    return out, visual, groups, links, masks


def original_ocr_evidence(ref, target, alignment, observations):
    evidence = []
    for obs in observations:
        reference = obs["frame_role"] == "REFERENCE"
        if not reference and obs["frame_role"] != "TARGET":
            raise ValueError("Unexpected OCR observation role.")
        expected = ref.frame_id if reference else target.frame_id
        if obs["frame_id"] != expected:
            raise ValueError("OCR role and frame ID do not match.")
        native_box = obs["native_bbox_xyxy_edge"]
        comp = projected_box(native_box, alignment.reference_to_target) if reference else native_box
        item = record(
            "OBS:" + obs["observation_id"], obs["engine_id"], ref, target, alignment,
            comp, [obs["observation_id"]], {"before": None, "after": None, "raw_observation": obs},
            reference_geometry=(location(ref, native_box, "OBSERVED") if reference
                                else unavailable(ref, "OPPOSITE_OBSERVATION_NOT_ASSERTED")),
            target_geometry=(unavailable(target, "OPPOSITE_OBSERVATION_NOT_ASSERTED") if reference
                             else location(target, native_box, "OBSERVED")),
            eligible=False, coverage="INDEPENDENT_OCR_VIEW",
            reasons=["OBSERVATION_NOT_A_CHANGE_CANDIDATE"])
        if reference:
            item["comparison_geometry"]["status"] = "PROJECTED"
            item["comparison_geometry"]["transform_id"] = alignment.reference_to_target.transform_id
        evidence.append(item)
    return evidence


def native_text_evidence(ref, target, raster, observations, reference_path, target_path):
    """Reuse the Stage 06 Native Text/OCR linking logic on verified PDF inputs."""
    alignment = raster["alignment_result"]
    ys, xs = np.nonzero(alignment.requested_mask)
    if not len(xs):
        raise ValueError("Requested ROI is empty.")
    roi_bounds = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    texts = {}
    words_by_id = {}
    for frame, path in ((ref, reference_path), (target, target_path)):
        if frame.source_type != "PDF" or frame.pdf_metadata is None:
            raise ValueError("Native text requires PDF frames.")
        pdf_bytes = path if isinstance(path, bytes) else path.read_bytes()
        if hashlib.sha256(pdf_bytes).hexdigest() != frame.source_sha256:
            raise ValueError("Native PDF bytes do not match the drawing frame.")
        native_matrix = frame.pdf_metadata.page_to_native
        words = []
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            for index, word in enumerate(doc[frame.page_index].get_text("words")):
                x1, y1, x2, y2, text, *indices = word
                native = transform_points([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], native_matrix)
                native_box = points_box(native)
                comp_box = (projected_box(native_box, alignment.reference_to_target)
                            if frame.role == "REFERENCE" else native_box)
                if not bbox_overlap(comp_box, roi_bounds):
                    continue
                item = {"observation_id": f"{frame.role}:word:{index}", "role": frame.role,
                        "text": text, "bbox_native": native_box, "bbox_comparison": comp_box,
                        "source_indices": indices}
                words.append(item)
                words_by_id[item["observation_id"]] = item
        texts[frame.role] = {"words": words}
    ocr = []
    for obs in observations:
        comp_box = (projected_box(obs["native_bbox_xyxy_edge"], alignment.reference_to_target)
                    if obs["frame_role"] == "REFERENCE" else obs["native_bbox_xyxy_edge"])
        ocr.append({**obs, "comparison_bbox": comp_box})
    links, candidates, unmatched_words, unlinked_ocr = text_links(texts, ocr)
    ocr_by_id = {obs["observation_id"]: obs for obs in ocr}
    result = []
    for candidate in candidates:
        word = words_by_id[candidate["native_word_id"]]
        other = ocr_by_id[candidate["opposite_ocr_id"]]
        reference_word = word["role"] == "REFERENCE"
        ref_box = word["bbox_native"] if reference_word else other["native_bbox_xyxy_edge"]
        tgt_box = other["native_bbox_xyxy_edge"] if reference_word else word["bbox_native"]
        result.append(record(
            candidate["candidate_id"], "V3", ref, target, alignment, candidate["comparison_bbox"],
            [word["observation_id"], other["observation_id"]],
            {"before": word["text"] if reference_word else other["raw_text"],
             "after": other["raw_text"] if reference_word else word["text"],
             "native_candidate": candidate},
            reference_geometry=location(ref, ref_box, "OBSERVED"),
            target_geometry=location(target, tgt_box, "OBSERVED"),
            coverage="NATIVE_WORDS_INTERSECT_ROI_BOUNDING_BOX_AND_OCR_DETECTIONS",
            reasons=["BBOX_OVERLAP_NOT_VERIFIED_TEXT_IDENTITY"]))
    return result, {"word_counts": {role: len(data["words"]) for role, data in texts.items()},
                    "same_side_links": links, "unmatched_words": unmatched_words,
                    "unlinked_ocr": unlinked_ocr, "words": texts}


def run_from_frames(ref, target, cfg, ocr_observations, *, native_pdf_paths=None,
                    reobserve=None, max_reobservation_calls=0, raster_result=None):
    """Run the Raster pipeline and fuse actual independent PP-OCR observations."""
    start = time.perf_counter()
    raster = run_pipeline(ref, target, config=cfg) if raster_result is None else raster_result
    alignment = raster["alignment_result"]
    if (alignment.reference_frame_id, alignment.target_frame_id) != (ref.frame_id, target.frame_id):
        raise ValueError("Raster result does not belong to the supplied drawing frames.")
    if alignment.status == "FAILED" or alignment.validation_status != "VERIFIED":
        raise ValueError("Fusion requires independently verified alignment.")
    valid_ids = {ref.frame_id, target.frame_id}
    if any(item["frame_id"] not in valid_ids for item in ocr_observations):
        raise ValueError("OCR evidence belongs to a different drawing frame.")
    if any(item["engine_id"] not in ("ppocrv5", "ppocrv6") for item in ocr_observations):
        raise ValueError("Only PP-OCRv5 and PP-OCRv6 observations are supported.")
    if len({item["observation_id"] for item in ocr_observations}) != len(ocr_observations):
        raise ValueError("OCR observation IDs must be unique.")
    raster_items, suppressed, raw_added, raw_removed = raster_evidence(ref, target, raster, cfg)
    text, visual, groups, links, masks = text_evidence(ref, target, raster, ocr_observations)
    if native_pdf_paths is None:
        native, native_report = [], {"status": "NOT_REQUESTED"}
    else:
        if len(native_pdf_paths) != 2:
            raise ValueError("Both original PDF paths are required for Native Text.")
        native, native_report = native_text_evidence(ref, target, raster, ocr_observations, *native_pdf_paths)
    requests, crop_by_key = [], {}
    if reobserve is not None:
        for item in text:
            box = item["comparison_geometry"]["bbox"]
            x1, y1, x2, y2 = (math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3]))
            if (x1 < 0 or y1 < 0 or x2 > target.width or y2 > target.height or
                    x1 >= x2 or y1 >= y2 or not alignment.comparable_mask[y1:y2, x1:x2].all()):
                continue
            for role, image in (("REFERENCE_ALIGNED", alignment.aligned_reference), ("TARGET", target.image)):
                crop = image[y1:y2, x1:x2].copy()
                for engine in ("ppocrv5", "ppocrv6"):
                    fingerprint = hashlib.sha256(crop.tobytes() + str(crop.shape).encode() + engine.encode()).hexdigest()
                    crop_by_key[fingerprint] = crop
                    requests.append({"cache_key": fingerprint, "source_evidence_ids": [item["evidence_id"]],
                                     "reason_codes": item["reason_codes"], "engine": engine,
                                     "input_role": role, "comparison_bbox": [x1, y1, x2, y2]})
        report = bounded_reobserve(requests, lambda request: reobserve(request["engine"], crop_by_key[request["cache_key"]]),
                                   max_calls=max_reobservation_calls)
    else:
        report = {"records": [], "calls": 0, "max_calls": 0, "termination": "REOBSERVATION_DISABLED"}
    reobservation_items, sharing_relations = [], []
    for index, result in enumerate(report["records"]):
        if result["status"] not in ("COMPLETED", "CACHED"):
            continue
        parent_id = result["source_evidence_ids"][0]
        box = result["comparison_bbox"]
        identifier = f"reobservation:{index:05d}"
        item = record(identifier, "PP_REOBSERVATION", ref, target, alignment, box, [parent_id],
                      {"before": None, "after": None, "recognition": result["result"],
                       "input_role": result["input_role"], "engine": result["engine"],
                       "input_bbox_only_not_detection": True},
                      reference_geometry=unavailable(ref, "CROP_NOT_TEXT_DETECTION"),
                      target_geometry=unavailable(target, "CROP_NOT_TEXT_DETECTION"),
                      eligible=False, coverage="COMPARABLE_INPUT_CROP",
                      reasons=["RECOGNITION_INPUT_CROP_NOT_DETECTOR_LOCATION"])
        reobservation_items.append(item)
        sharing_relations.append({"relationship_id": "sharing:" + identifier,
                                  "evidence_ids": [parent_id, identifier],
                                  "relation": "COMPLEMENTARY",
                                  "reason_codes": ["PARENT_CROP_RECOGNITION_NOT_EVENT_MATCH"]})
    raw_ocr = original_ocr_evidence(ref, target, alignment, ocr_observations)
    all_items = raster_items + suppressed + raw_ocr + text + visual + native + reobservation_items
    relations = possible_relationships(all_items)
    fused = fuse_evidence(all_items, relations + sharing_relations)
    return {"raster": raster, "raw_added": raw_added, "raw_removed": raw_removed,
            "ocr_observations": ocr_observations, "ocr_groups": groups, "ocr_links": links,
            "t2_masks": masks, "raster_items": raster_items, "suppressed_items": suppressed,
            "text_items": text, "visual_items": visual, "native_items": native,
            "native_report": native_report, "raw_ocr_items": raw_ocr,
            "reobservation_items": reobservation_items, "fused": fused,
            "reobservation": report, "elapsed_seconds": time.perf_counter() - start}


def run_from_inputs(ref, target, cfg, ocr_detector, *, native_pdf_paths=None,
                    reobserve=None, max_reobservation_calls=0):
    """Run independent OCR from frames without gating it on Raster candidates."""
    raster = run_pipeline(ref, target, config=cfg)
    alignment = raster["alignment_result"]
    if alignment.status == "FAILED" or alignment.validation_status != "VERIFIED":
        raise ValueError("Independent OCR requires independently verified alignment.")
    observations, detector_timing = ocr_detector(ref, target, raster)
    result = run_from_frames(ref, target, cfg, observations, native_pdf_paths=native_pdf_paths,
                             reobserve=reobserve, max_reobservation_calls=max_reobservation_calls,
                             raster_result=raster)
    result["ocr_detector_timing"] = detector_timing
    return result
