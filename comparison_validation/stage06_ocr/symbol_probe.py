"""Run independent Stage 06 symbol detection and bounded crop recognition."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from floorplan_change.config import Config
from floorplan_change.coordinates import transform_mask
from floorplan_change.pipeline import run_pipeline
from floorplan_change.symbol_observation import (
    SymbolSettings,
    link_symbol_observations,
    make_symbol_crop_views,
    observe_symbols,
)
from floorplan_change.text_observation import (
    compose_stacked_code_candidates,
    normalize_observed_text,
)
from floorplan_change.ui.pdf_loader import load_frame
from comparison_validation.stage06_ocr.ocr_runner import (
    DIAGNOSTICS_PATH,
    REFERENCE_PATH,
    TARGET_PATH,
    _hash_array,
    _jsonable,
    _load_ppocr,
    _load_vl,
    _paddle_observations,
    _run_vl_view,
    _sha256,
)


DEFAULT_OUTPUT = Path(__file__).resolve().parent
PP_EVIDENCE_PATH = DEFAULT_OUTPUT / "ppocr_ocr_evidence.json"
VL_EVIDENCE_PATH = DEFAULT_OUTPUT / "vl_ocr_evidence.json"
OCR_CROP_REUSE_IOU = .8
SYMBOL_ENLARGEMENT_SCALE = 2.
SYMBOL_CROP_PADDING = .15
SYMBOL_RECOGNITION_SAMPLE_PER_STRATUM = 8
SYMBOL_VL_MAX_NEW_TOKENS = 128
SYMBOL_VL_MAX_PIXELS = 112896
SYMBOL_VL_PROMPT = (
    "Read all visible text inside this architectural drawing symbol exactly. "
    "Do not infer missing or unclear characters.")


def _load_context():
    print("Loading frozen 84A inputs.", flush=True)
    diagnostics = json.loads(DIAGNOSTICS_PATH.read_text(encoding="utf-8"))
    inputs = diagnostics["inputs"]
    for path, key in ((REFERENCE_PATH, "reference_pdf_sha256"),
                      (TARGET_PATH, "target_pdf_sha256")):
        if _sha256(path.read_bytes()) != inputs[key]:
            raise RuntimeError("The original PDF source hash differs from the frozen baseline.")
    reference = load_frame(REFERENCE_PATH, "REFERENCE", page=4, zoom=2.)
    target = load_frame(TARGET_PATH, "TARGET", page=4, zoom=2.)
    print("Validating Stage 05 raster baseline.", flush=True)
    for frame, key in ((reference, "reference_render_sha256"),
                       (target, "target_render_sha256")):
        if _hash_array(frame.image) != inputs[key]:
            raise RuntimeError("The rendered input differs from the frozen Stage 05 baseline.")
    raster = run_pipeline(reference, target, config=Config(**inputs["config"]))
    expected = {
        "change_regions": 114,
        "raw_changed_pixels": 22519,
        "retained_changed_pixels": 21651,
        "suppressed_regions": 267,
    }
    actual = {
        "change_regions": len(raster["changes"]),
        "raw_changed_pixels": int(raster["manifest"]["raw_changed_pixels"]),
        "retained_changed_pixels": int(np.count_nonzero(
            raster["added_mask"] | raster["removed_mask"])),
        "suppressed_regions": len(raster["rejected_candidates"]),
    }
    if actual != expected:
        raise RuntimeError("Raster baseline mismatch; symbol run refused: " + str(actual))
    print("Frozen raster baseline verified.", flush=True)
    target_roi = np.asarray(raster["subject_roi_mask"], dtype=bool)
    reference_roi = transform_mask(
        target_roi, raster["alignment_result"].target_to_reference,
        source=target.native_coordinate,
        destination=reference.native_coordinate)
    return {
        "diagnostics": diagnostics,
        "frames": ((reference, reference_roi), (target, target_roi)),
        "alignment_transform_id": raster[
            "alignment_result"].target_to_reference.transform_id,
        "raster_baseline": actual,
        "raster_expected": expected,
    }


def _json_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(value), ensure_ascii=False, indent=2),
        encoding="utf-8")


def _draw_observation(canvas, observation, color, label=None):
    center = tuple(np.rint(observation["native_center_xy"]).astype(int))
    axes = tuple(np.maximum(
        1, np.rint(np.asarray(observation["native_axes_xy"]) * .5).astype(int)))
    cv2.ellipse(
        canvas, center, axes, observation["native_angle_degrees"],
        0., 360., color, 2, cv2.LINE_AA)
    cv2.circle(canvas, center, 3, color, -1, cv2.LINE_AA)
    for divider in observation.get("internal_dividers", []):
        points = np.rint(
            np.asarray(divider["native_endpoints_xy"]) - .5
        ).astype(np.int32)
        cv2.line(canvas, tuple(points[0]), tuple(points[1]),
                 (0, 255, 255), 2, cv2.LINE_AA)
    if label is not None:
        cv2.putText(
            canvas, str(label), (center[0] + 4, center[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1, cv2.LINE_AA)


def _save_overlay(frame, path, observations, *, title, color_by_method=None):
    canvas = frame.image.copy()
    color_by_method = color_by_method or {}
    for index, observation in enumerate(observations, 1):
        color = color_by_method.get(
            observation["source_method"], (0, 0, 255))
        _draw_observation(canvas, observation, color, index)
    cv2.rectangle(canvas, (10, 10), (760, 42), (255, 255, 255), -1)
    cv2.putText(
        canvas, title, (18, 33), cv2.FONT_HERSHEY_SIMPLEX,
        .56, (0, 0, 0), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError("Could not save symbol overlay: " + str(path))


def _point_inside_ellipse(point, observation):
    center = np.asarray(observation["native_center_xy"], dtype=float)
    axes = np.maximum(np.asarray(observation["native_axes_xy"], dtype=float), 1.)
    angle = math.radians(observation["native_angle_degrees"])
    rotation = np.asarray([
        [math.cos(angle), math.sin(angle)],
        [-math.sin(angle), math.cos(angle)],
    ])
    local = (np.asarray(point, dtype=float) - center) @ rotation.T
    return float(np.linalg.norm(local / (axes * .5))) <= 1.


def _link_prior_text_and_codes(geometry, pp_path, vl_path):
    prior = {"ppocr": {}, "vl": {}}
    for engine, path in (("ppocr", pp_path), ("vl", vl_path)):
        if not path.exists():
            prior[engine]["status"] = "PRIOR_EVIDENCE_UNAVAILABLE"
            continue
        evidence = json.loads(path.read_text(encoding="utf-8"))
        prior[engine]["status"] = "READ_FOR_POST_RUN_SPATIAL_DIAGNOSTICS"
        by_frame = {}
        for item in evidence.get("observations", []):
            by_frame.setdefault(item.get("frame_role"), []).append(
                item.get("observation", item))
        prior[engine]["observations_by_frame"] = by_frame

    for frame_role in ("REFERENCE", "TARGET"):
        frame_prior = {}
        for engine in ("ppocr", "vl"):
            linked = []
            for item in prior[engine].get(
                    "observations_by_frame", {}).get(frame_role, []):
                bbox = item.get("bbox_native_xyxy_edge")
                if bbox is None:
                    continue
                center = [(bbox[0] + bbox[2]) * .5,
                          (bbox[1] + bbox[3]) * .5]
                linked.append((item, center))
            frame_prior[engine] = linked
        for observation in (
                geometry[frame_role]["hough_observations"] +
                geometry[frame_role]["contour_ellipse_observations"]):
            if not observation["circle_like"]:
                continue
            observation["prior_ocr_observation_ids"] = {}
            for engine, values in frame_prior.items():
                observation["prior_ocr_observation_ids"][engine] = [
                    item["observation_id"] for item, center in values
                    if _point_inside_ellipse(center, observation)
                ]
            observation["prior_ocr_overlap_status"] = (
                "LOCATED_TEXT_OVERLAP" if any(
                    observation["prior_ocr_observation_ids"].values())
                else "NO_LOCATED_TEXT_OVERLAP")

    pp_evidence = None
    if pp_path.exists():
        pp_evidence = json.loads(pp_path.read_text(encoding="utf-8"))
    if pp_evidence is not None:
        for frame_role in ("REFERENCE", "TARGET"):
            candidates = pp_evidence.get("stacked_code_candidates", [])
            candidates = [
                item for item in candidates
                if item.get("frame_role") == frame_role
            ]
            observations_by_id = {
                item["observation"]["observation_id"]: item["observation"]
                for item in pp_evidence.get("observations", [])
                if item.get("frame_role") == frame_role
            }
            for observation in (
                    geometry[frame_role]["hough_observations"] +
                    geometry[frame_role]["contour_ellipse_observations"]):
                if not observation["circle_like"]:
                    continue
                linked_candidates = []
                for candidate in candidates:
                    bbox = candidate.get("bbox_native_xyxy_edge")
                    if bbox is None:
                        continue
                    corners = (
                        [bbox[0], bbox[1]], [bbox[2], bbox[1]],
                        [bbox[2], bbox[3]], [bbox[0], bbox[3]],
                    )
                    if not all(
                            _point_inside_ellipse(point, observation)
                            for point in corners):
                        continue
                    centers = []
                    for source_id in candidate.get("source_observation_ids", []):
                        source = observations_by_id.get(source_id)
                        bbox = source.get("bbox_native_xyxy_edge") if source else None
                        if bbox is not None:
                            centers.append([
                                (bbox[0] + bbox[2]) * .5,
                                (bbox[1] + bbox[3]) * .5,
                            ])
                    if centers:
                        linked_candidates.append({
                            "candidate_id": candidate["observation_id"],
                            "normalized_text": candidate.get("normalized_text"),
                            "source_observation_ids":
                                candidate.get("source_observation_ids", []),
                            "link_status":
                                "GEOMETRICALLY_INSIDE_SYMBOL_BOUNDARY_REVIEW",
                        })
                observation["stacked_code_hypotheses_inside_boundary"] = (
                    linked_candidates)
    return prior


def run_geometry(output_dir):
    print("Starting independent geometry observations.", flush=True)
    context = _load_context()
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    reports = {}
    frame_lookup = {}
    for frame, roi_mask in context["frames"]:
        print("Observing " + frame.role + " symbols.", flush=True)
        frame_lookup[frame.role] = frame
        frame_started = time.perf_counter()
        report = observe_symbols(
            frame.image, roi_mask, frame_role=frame.role,
            frame_id=frame.frame_id,
            coordinate_id=frame.native_coordinate.coordinate_id,
            settings=SymbolSettings())
        report["runtime_seconds"] = time.perf_counter() - frame_started
        print(
            frame.role + ": Hough=%d, contours=%d" % (
                len(report["hough_observations"]),
                len(report["contour_ellipse_observations"])),
            flush=True)
        hough = report["hough_observations"]
        ellipse_all = report["contour_ellipse_observations"]
        ellipse_circle_like = [
            item for item in ellipse_all if item["circle_like"]
        ]
        all_observations = hough + ellipse_all
        report["spatial_links"] = link_symbol_observations(
            hough + ellipse_circle_like)
        report["hough_count"] = len(hough)
        report["contour_ellipse_count"] = len(ellipse_all)
        report["circle_like_contour_count"] = sum(
            item["circle_like"] for item in ellipse_all)
        report["eligible_crop_candidate_count"] = sum(
            item["recognition_eligibility"] == "ELIGIBLE_CIRCLE_LIKE"
            for item in all_observations)
        report["recognition_crop_reuse_group_count"] = len(
            _recognition_groups(all_observations))
        print(
            frame.role + ": circle-like observations=%d; crop groups=%d" % (
                report["eligible_crop_candidate_count"],
                report["recognition_crop_reuse_group_count"]),
            flush=True)
        reports[frame.role] = report

    prior_status = _link_prior_text_and_codes(
        reports, PP_EVIDENCE_PATH, VL_EVIDENCE_PATH)
    color_by_method = {
        "HOUGH_CIRCLE": (0, 0, 255),
        "CONTOUR_ELLIPSE": (255, 160, 0),
    }
    for frame_role, frame in frame_lookup.items():
        report = reports[frame_role]
        hough = report["hough_observations"]
        ellipse = [
            item for item in report["contour_ellipse_observations"]
            if item["circle_like"]
        ]
        links = report["spatial_links"]
        linked_hough = {
            link["observation_ids"][0] for link in links
        }
        linked_ellipse = {
            member_id for link in links
            for member_id in link["observation_ids"][1:]
        }
        hough_only = [item for item in hough
                      if item["observation_id"] not in linked_hough]
        ellipse_only = [
            item for item in ellipse
            if item["circle_like"] and
            item["observation_id"] not in linked_ellipse
        ]
        prefix = frame_role.lower()
        _save_overlay(
            frame, output_dir / (prefix + "_hough_observations.png"),
            hough, title="Hough circles: red; yellow: possible divider",
            color_by_method=color_by_method)
        _save_overlay(
            frame, output_dir / (prefix + "_contour_ellipse_observations.png"),
            ellipse, title="Contour/ellipse observations: blue; yellow: possible divider",
            color_by_method=color_by_method)
        _save_overlay(
            frame, output_dir / (prefix + "_hough_only.png"),
            hough_only, title="Hough-only spatially unlinked observations",
            color_by_method=color_by_method)
        _save_overlay(
            frame, output_dir / (prefix + "_contour_ellipse_only.png"),
            ellipse_only, title="Circle-like contour-only spatially unlinked observations",
            color_by_method=color_by_method)
        common = [
            item for item in hough + ellipse
            if item["observation_id"] in linked_hough | linked_ellipse
        ]
        _save_overlay(
            frame, output_dir / (prefix + "_common_observations.png"),
            common, title="Spatially linked Hough and contour observations",
            color_by_method=color_by_method)
        _save_overlay(
            frame, output_dir / (prefix + "_combined_observations.png"),
            hough + ellipse,
            title="Combined observations; Hough red; contour/ellipse blue",
            color_by_method=color_by_method)
        report["hough_only_count"] = len(hough_only)
        report["contour_ellipse_only_circle_like_count"] = len(ellipse_only)
        report["common_observation_link_count"] = len(links)
        report["candidate_status"] = "INDEPENDENT_OBSERVATIONS_ONLY"
        report["pair_comparison_status"] = "NOT_EVALUATED"

    candidate_counts = {
        role: reports[role]["eligible_crop_candidate_count"]
        for role in reports
    }
    evidence = {
        "experiment": "Stage 06 Task 05-1 independent symbol observation",
        "status": "COMPLETED",
        "scope": (
            "84A page 4; frozen original PDFs; 2x rendering; fixed Stage 05 ROI "
            "and alignment; no GT-guided detection or crop selection"),
        "baseline_preservation": {
            "raster_counts": context["raster_baseline"],
            "expected_raster_counts": context["raster_expected"],
            "unchanged": context["raster_baseline"] == context["raster_expected"],
        },
        "input_hashes": context["diagnostics"]["inputs"],
        "alignment_transform_id": context["alignment_transform_id"],
        "initial_settings": SymbolSettings().__dict__,
        "crop_settings": {
            "enlargement_scale": SYMBOL_ENLARGEMENT_SCALE,
            "padding_fraction": SYMBOL_CROP_PADDING,
            "crop_reuse_iou": OCR_CROP_REUSE_IOU,
            "crop_reuse_note": (
                "Only recognition crop reuse; detector observations are never removed "
                "and all linked source IDs remain in evidence."),
        },
        "prior_ocr_link_status": {
            engine: value.get("status")
            for engine, value in prior_status.items()
        },
        "gt_used_for_detection_or_crop_selection": False,
        "pdf_high_resolution_rerender": "NOT_USED; only native 2x render and crop resizing",
        "frames": reports,
        "runtime_seconds": time.perf_counter() - started,
        "observation_coverage_status": "NOT_QUANTIFIED",
        "event_comparison_status": "NOT_EVALUATED",
        "symbol_pair_candidate_counts": candidate_counts,
        "notes": [
            "Contour ellipse records are retained even when not circle-like; recognition eligibility is a separate field.",
            "Spatial overlaps are diagnostics, not proof of same symbol or detector correctness.",
            "A circle/ellipse detection is not by itself a building-symbol classification.",
            "Line segments are possible internal dividers, not confirmed semantic separators.",
        ],
    }
    output_path = output_dir / "symbol_geometry_evidence.json"
    print("Writing symbol evidence and overlays.", flush=True)
    _json_write(output_path, evidence)
    return output_path


def _recognition_groups(observations):
    eligible = [
        item for item in observations
        if item.get("recognition_eligibility") == "ELIGIBLE_CIRCLE_LIKE"
    ]
    groups = []
    for observation in eligible:
        bbox = observation["native_bbox_xyxy_edge"]
        match = None
        for group in groups:
            representative = group["observations"][0]
            if _box_iou(bbox, representative["native_bbox_xyxy_edge"]) >= OCR_CROP_REUSE_IOU:
                match = group
                break
        if match is None:
            groups.append({"observations": [observation]})
        else:
            match["observations"].append(observation)
    return groups


def _recognition_stratum(group):
    source_methods = {
        item["source_method"] for item in group["observations"]
    }
    method_class = (
        "COMMON" if len(source_methods) > 1 else
        "HOUGH_ONLY" if "HOUGH_CIRCLE" in source_methods else
        "CONTOUR_ELLIPSE_ONLY")
    has_divider = any(
        item.get("internal_dividers") for item in group["observations"])
    return method_class + ("_WITH_DIVIDER" if has_divider else "_NO_DIVIDER")


def _sample_recognition_groups(groups, sample_per_stratum):
    buckets = {}
    for group in groups:
        buckets.setdefault(_recognition_stratum(group), []).append(group)
    strata = {}
    for stratum, members in sorted(buckets.items()):
        members.sort(key=lambda group: (
            (group["observations"][0]["native_center_xy"][1]),
            (group["observations"][0]["native_center_xy"][0]),
            group["observations"][0]["observation_id"]))
        count = min(sample_per_stratum, len(members))
        indices = (
            np.rint(np.linspace(0, len(members) - 1, count)).astype(int)
            if count else np.asarray([], dtype=int))
        strata[stratum] = {
            "candidate_group_count": len(members),
            "selected_group_count": count,
            "selection": (
                "DETERMINISTIC_SPATIAL_STRATIFIED_SAMPLE; evenly spaced by "
                "native y/x order; no GT or prior OCR used"),
        }
    selected = []
    unprocessed = []
    for stratum, members in sorted(buckets.items()):
        count = min(sample_per_stratum, len(members))
        indices = (
            np.rint(np.linspace(0, len(members) - 1, count)).astype(int)
            if count else np.asarray([], dtype=int))
        selected_index_set = set(int(index) for index in indices)
        selected.extend(
            (stratum, group) for index, group in enumerate(members)
            if index in selected_index_set)
        unprocessed.extend(
            (stratum, group) for index, group in enumerate(members)
            if index not in selected_index_set)
    return selected, unprocessed, strata


def _box_iou(first, second):
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    intersection = max(0., min(ax2, bx2) - max(ax1, bx1)) * max(
        0., min(ay2, by2) - max(ay1, by1))
    area_a = max(0., ax2 - ax1) * max(0., ay2 - ay1)
    area_b = max(0., bx2 - bx1) * max(0., by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.


def _group_observation(group):
    members = group["observations"]
    bboxes = np.asarray(
        [item["native_bbox_xyxy_edge"] for item in members], dtype=float)
    return {
        **members[0],
        "observation_id": "crop-group:" + members[0]["observation_id"],
        "native_bbox_xyxy_edge": [
            float(np.min(bboxes[:, 0])), float(np.min(bboxes[:, 1])),
            float(np.max(bboxes[:, 2])), float(np.max(bboxes[:, 3])),
        ],
        "internal_dividers": [
            divider for item in members
            for divider in item.get("internal_dividers", [])
        ],
        "source_observation_ids": [
            item["observation_id"] for item in members
        ],
    }


def _run_recognition(engine, output_dir, geometry_path):
    if engine not in ("ppocr", "vl"):
        raise ValueError("Symbol recognition engine must be ppocr or vl.")
    geometry = json.loads(Path(geometry_path).read_text(encoding="utf-8"))
    context = _load_context()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_load_started = time.perf_counter()
    if engine == "ppocr":
        model = _load_ppocr()
        torch = vl_model = processor = None
    else:
        torch, vl_model, processor = _load_vl()
        model = None
    load_seconds = time.perf_counter() - model_load_started
    evidence_frames = {}
    total_runtime_started = time.perf_counter()
    crop_root = output_dir / "symbol_crops"
    for frame, roi_mask in context["frames"]:
        frame_evidence = geometry["frames"][frame.role]
        observations = (
            frame_evidence["hough_observations"] +
            frame_evidence["contour_ellipse_observations"])
        all_groups = _recognition_groups(observations)
        selected_groups, unprocessed_groups, sampling = _sample_recognition_groups(
            all_groups, SYMBOL_RECOGNITION_SAMPLE_PER_STRATUM)
        group_results = []
        all_pp_observations = []
        all_vl_results = []
        frame_runtime_started = time.perf_counter()
        for group_index, (stratum, group) in enumerate(selected_groups, 1):
            group_observation = _group_observation(group)
            source_ids = group_observation["source_observation_ids"]
            crop_id = "crop-%04d" % group_index
            views = make_symbol_crop_views(
                frame.image, roi_mask, group_observation,
                enlargement_scale=SYMBOL_ENLARGEMENT_SCALE,
                padding_fraction=SYMBOL_CROP_PADDING)
            crop_dir = crop_root / engine / frame.role.lower() / crop_id
            crop_dir.mkdir(parents=True, exist_ok=True)
            view_results = []
            group_pp_texts = []
            group_vl_texts = []
            for view in views:
                view_path = crop_dir / (view.view_id.rsplit("-", 1)[-1] + ".png")
                if not cv2.imwrite(str(view_path), view.image):
                    raise OSError("Could not save symbol crop: " + str(view_path))
                if engine == "ppocr":
                    observations_from_crop, seconds = _paddle_observations(
                        model, view, frame, "PP-OCRv5-SYMBOL-CROP", source_ids)
                    for item in observations_from_crop:
                        item["symbol_crop_view_method"] = view.method
                        item["symbol_crop_view_metadata"] = view.metadata
                        item["frame_role"] = frame.role
                    all_pp_observations.extend(observations_from_crop)
                    group_pp_texts.extend(
                        item["raw_text"] for item in observations_from_crop
                        if item.get("raw_text"))
                    view_results.append({
                        "view_id": view.view_id,
                        "view_method": view.method,
                        "status": "SUCCEEDED",
                        "runtime_seconds": seconds,
                        "observation_count": len(observations_from_crop),
                        "observations": observations_from_crop,
                        "crop_image": str(view_path.relative_to(output_dir)),
                        "coordinate_id": frame.native_coordinate.coordinate_id,
                    })
                else:
                    for mode, prompt, parse_spotting in (
                            ("SPOTTING", "Spotting:", True),
                            ("LOCAL_TEXT_READING", SYMBOL_VL_PROMPT, False)):
                        started = time.perf_counter()
                        block, text_observations, raw, seconds, generation = (
                            _run_vl_view(
                                torch, vl_model, processor, view, frame,
                                source_ids,
                                max_new_tokens=SYMBOL_VL_MAX_NEW_TOKENS,
                                max_pixels=SYMBOL_VL_MAX_PIXELS,
                                prompt_text=prompt,
                                parse_spotting=parse_spotting))
                        normalized_text, numeric_value = normalize_observed_text(
                            raw.replace("</s>", "").strip())
                        for item in text_observations:
                            item["frame_role"] = frame.role
                            item["symbol_crop_view_method"] = view.method
                        vl_result = {
                            "result_id": (
                                crop_id + ":" + view.view_id + ":" + mode),
                            "crop_group_id": crop_id,
                            "symbol_crop_view_id": view.view_id,
                            "symbol_crop_view_method": view.method,
                            "recognition_mode": mode,
                            "prompt": prompt,
                            "status": "SUCCEEDED",
                            "runtime_seconds": seconds,
                            "generation": generation,
                            "raw_model_output": raw,
                            "normalized_text": normalized_text,
                            "numeric_value_without_unit": numeric_value,
                            "symbol_text_status": (
                                "PARTIAL_RECOGNITION"
                                if generation["status"] ==
                                "TRUNCATED_MAX_NEW_TOKENS" else
                                "TEXT_OBSERVATION_CAPTURED"
                                if normalized_text else
                                "NO_TEXT_OBSERVED"),
                            "block_observation": {
                                **block,
                                "frame_role": frame.role,
                                "location_status": (
                                    "SYMBOL_BOUNDARY_ONLY"
                                    if mode == "LOCAL_TEXT_READING"
                                    else block.get("location_status")),
                            },
                            "text_observations": text_observations,
                            "crop_image": str(view_path.relative_to(output_dir)),
                            "coordinate_id": frame.native_coordinate.coordinate_id,
                            "total_call_wall_seconds": time.perf_counter() - started,
                        }
                        all_vl_results.append(vl_result)
                        group_vl_texts.append(
                            normalized_text if normalized_text else "")
                        view_results.append({
                            "result_id": vl_result["result_id"],
                            "view_id": view.view_id,
                            "view_method": view.method,
                            "recognition_mode": mode,
                            "status": "SUCCEEDED",
                            "generation": generation,
                            "text_observation_count": len(text_observations),
                            "crop_image": str(view_path.relative_to(output_dir)),
                        })
            group_results.append({
                "crop_group_id": crop_id,
                "frame_role": frame.role,
                "source_symbol_observation_ids": source_ids,
                "source_methods": sorted({
                    item["source_method"] for item in group["observations"]
                }),
                "native_bbox_xyxy_edge": group_observation[
                    "native_bbox_xyxy_edge"],
                "native_center_xy": group_observation["native_center_xy"],
                "native_axes_xy": group_observation["native_axes_xy"],
                "native_angle_degrees":
                    group_observation["native_angle_degrees"],
                "native_boundary_polygon":
                    group_observation["native_boundary_polygon"],
                "internal_dividers": group_observation["internal_dividers"],
                "ppocr_texts": group_pp_texts,
                "vl_texts": [item for item in group_vl_texts if item],
                "ppocr_stacked_code_hypotheses": [],
                "top_bottom_crop_status": (
                    "GENERATED" if any(view.method in (
                        "SYMBOL_UPPER_HALF_CROP",
                        "SYMBOL_LOWER_HALF_CROP") for view in views)
                    else "NOT_GENERATED_NO_HORIZONTAL_DIVIDER"),
                "recognition_crop_reuse_iou": OCR_CROP_REUSE_IOU,
                "recognition_sampling_stratum": stratum,
                "source_observations_preserved": True,
                "view_results": view_results,
            })
            if engine == "ppocr":
                full_crop_observations = [
                    observation
                    for view_result in view_results
                    if view_result["view_method"] == "SYMBOL_FULL_CROP"
                    for observation in view_result["observations"]
                ]
                for candidate in compose_stacked_code_candidates(
                        full_crop_observations):
                    bbox = candidate.get("bbox_native_xyxy_edge")
                    corners = (
                        [bbox[0], bbox[1]], [bbox[2], bbox[1]],
                        [bbox[2], bbox[3]], [bbox[0], bbox[3]],
                    ) if bbox is not None else []
                    group_results[-1]["ppocr_stacked_code_hypotheses"].append({
                        "candidate_id": candidate["observation_id"],
                        "normalized_text": candidate["normalized_text"],
                        "source_observation_ids":
                            candidate["source_observation_ids"],
                        "candidate_status": candidate["candidate_status"],
                        "link_status": (
                            "GEOMETRICALLY_INSIDE_SYMBOL_BOUNDARY_REVIEW"
                            if corners and all(
                                _point_inside_ellipse(
                                    point, group_observation)
                                for point in corners)
                            else "NOT_FULLY_INSIDE_SYMBOL_BOUNDARY"),
                    })
        evidence_frames[frame.role] = {
            "frame_id": frame.frame_id,
            "coordinate_id": frame.native_coordinate.coordinate_id,
            "execution_status": "SUCCEEDED",
            "observation_status": (
                "RECOGNITION_OUTPUT_CAPTURED"
                if selected_groups else
                "NOT_EVALUATED_BOUNDED_RECOGNITION_SAMPLE"
                if all_groups else "NO_ELIGIBLE_SYMBOL_OBSERVATION"),
            "comparison_status": "NOT_EVALUATED",
            "candidate_status": "NOT_APPLICABLE",
            "geometry_observation_count": len(observations),
            "eligible_geometry_observation_count": sum(
                item["recognition_eligibility"] == "ELIGIBLE_CIRCLE_LIKE"
                for item in observations),
            "recognition_crop_group_count": len(all_groups),
            "recognition_crop_group_sample_count": len(selected_groups),
            "recognition_crop_groups_not_evaluated_count": len(unprocessed_groups),
            "recognition_sampling_per_stratum": sampling,
            "recognition_not_evaluated_groups": [
                {
                    "stratum": stratum,
                    "source_symbol_observation_ids": [
                        item["observation_id"] for item in group["observations"]
                    ],
                    "status": "NOT_EVALUATED_BOUNDED_RECOGNITION_SAMPLE",
                }
                for stratum, group in unprocessed_groups
            ],
            "recognition_crop_views": sum(
                len(item["view_results"]) for item in group_results),
            "ppocr_stacked_code_hypothesis_count": sum(
                len(item["ppocr_stacked_code_hypotheses"])
                for item in group_results),
            "ppocr_stacked_code_hypotheses_inside_boundary_count": sum(
                hypothesis["link_status"] ==
                "GEOMETRICALLY_INSIDE_SYMBOL_BOUNDARY_REVIEW"
                for item in group_results
                for hypothesis in item["ppocr_stacked_code_hypotheses"]),
            "runtime_seconds": time.perf_counter() - frame_runtime_started,
            "recognition_crop_groups": group_results,
            "ppocr_text_observations": all_pp_observations,
            "vl_recognition_results": all_vl_results,
        }
        _save_recognition_overlay(
            frame, evidence_frames[frame.role], output_dir / (
                frame.role.lower() + "_" + engine +
                "_symbol_recognition_overlay.png"))
    report = {
        "experiment": "Stage 06 Task 05-1 independent symbol recognition",
        "engine": engine,
        "status": "COMPLETED",
        "scope": geometry["scope"],
        "geometry_evidence": str(Path(geometry_path).name),
        "baseline_preservation": geometry["baseline_preservation"],
        "models": (
            {"ppocr": "PP-OCRv5_server_det+korean_PP-OCRv5_mobile_rec"}
            if engine == "ppocr" else
            {"vl": "PaddlePaddle/PaddleOCR-VL-1.6",
             "max_new_tokens": SYMBOL_VL_MAX_NEW_TOKENS,
             "max_pixels": SYMBOL_VL_MAX_PIXELS,
             "prompt_modes": ["SPOTTING", "LOCAL_TEXT_READING"]}),
        "crop_settings": {
            "enlargement_scale": SYMBOL_ENLARGEMENT_SCALE,
            "padding_fraction": SYMBOL_CROP_PADDING,
            "reuse_iou": OCR_CROP_REUSE_IOU,
            "sample_per_geometric_stratum": (
                SYMBOL_RECOGNITION_SAMPLE_PER_STRATUM),
            "all_geometry_observations_retained": True,
            "sample_selection_uses_gt_or_prior_ocr": False,
        },
        "frames": evidence_frames,
        "model_load_seconds": load_seconds,
        "runtime_seconds": time.perf_counter() - total_runtime_started,
        "raw_model_outputs_preserved": True,
        "character_boxes_fabricated": False,
        "observation_coverage_status": "NOT_QUANTIFIED",
        "event_comparison_status": "NOT_EVALUATED",
    }
    output_path = output_dir / ("symbol_" + engine + "_recognition_evidence.json")
    _json_write(output_path, report)
    return output_path


def _save_recognition_overlay(frame, frame_report, output_path):
    canvas = frame.image.copy()
    for result in frame_report["recognition_crop_groups"]:
        center = tuple(np.rint(result["native_center_xy"]).astype(int))
        axes = tuple(np.maximum(
            1, np.rint(np.asarray(result["native_axes_xy"]) * .5).astype(int)))
        cv2.ellipse(
            canvas, center, axes, result["native_angle_degrees"],
            0., 360., (255, 160, 0), 2, cv2.LINE_AA)
        for divider in result["internal_dividers"]:
            points = np.rint(
                np.asarray(divider["native_endpoints_xy"]) - .5
            ).astype(np.int32)
            cv2.line(canvas, tuple(points[0]), tuple(points[1]),
                     (0, 255, 255), 2, cv2.LINE_AA)
        labels = []
        if result["ppocr_texts"]:
            labels.append(("PP", " / ".join(result["ppocr_texts"][:2])))
        if result["vl_texts"]:
            labels.append(("VL", " / ".join(result["vl_texts"][:2])))
        for index, (engine, raw) in enumerate(labels):
            safe = " ".join(str(raw).split())[:28]
            cv2.putText(
                canvas, engine + ":" + safe,
                (center[0], center[1] + 15 * (index + 1)),
                cv2.FONT_HERSHEY_SIMPLEX, .38,
                (0, 0, 255) if engine == "PP" else (255, 0, 255),
                1, cv2.LINE_AA)
    if not cv2.imwrite(str(output_path), canvas):
        raise OSError("Could not save symbol recognition overlay: " + str(output_path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("geometry", "ppocr", "vl"), required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--geometry-evidence", type=Path,
        default=DEFAULT_OUTPUT / "symbol_geometry_evidence.json")
    arguments = parser.parse_args()
    if arguments.stage == "geometry":
        result = run_geometry(arguments.output)
    else:
        result = _run_recognition(
            arguments.stage, arguments.output, arguments.geometry_evidence)
    print(result)


if __name__ == "__main__":
    main()
