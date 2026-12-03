"""Bounded, experimental OCR evidence analysis; not a production fusion pipeline."""

import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from floorplan_change.text_observation import normalize_observed_text
from comparison_validation.stage06_ocr.symbol_probe import _load_context

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "task05-3"
OLD = BASE / "task05-2-1"
MANIFEST = BASE / "task05-2_common_crop_manifest.json"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def overlap_metrics(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    intersection = max(0., min(ax2, bx2) - max(ax1, bx1)) * max(
        0., min(ay2, by2) - max(ay1, by1))
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    if area_a <= 0 or area_b <= 0:
        raise ValueError("Invalid detection bbox")
    return intersection / (area_a + area_b - intersection), intersection / min(area_a, area_b)


def region_groups(observations):
    """Keep source observations intact; connected groups are spatial hypotheses."""
    identifiers = [obs["observation_id"] for obs in observations]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Observation IDs must be unique")
    parents = list(range(len(observations)))
    links = []

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for i, first in enumerate(observations):
        a = first["native_bbox_xyxy_edge"]
        overlap_metrics(a, a)
        for j in range(i + 1, len(observations)):
            second = observations[j]
            if (first["frame_id"], first["coordinate_id"]) != (
                    second["frame_id"], second["coordinate_id"]):
                continue
            iou, containment = overlap_metrics(a, second["native_bbox_xyxy_edge"])
            same_engine = first["engine_id"] == second["engine_id"]
            matched = iou >= .5 if same_engine else (iou >= .15 or containment >= .5)
            if not matched:
                continue
            root_a, root_b = find(i), find(j)
            parents[root_b] = root_a
            links.append({
                "observation_ids": [first["observation_id"], second["observation_id"]],
                "relation": "SAME_ENGINE_REPEAT" if same_engine else "CROSS_ENGINE_SPATIAL",
                "iou": iou, "intersection_over_smaller": containment,
            })

    clusters = {}
    for i, obs in enumerate(observations):
        clusters.setdefault(find(i), []).append(obs)
    groups = []
    for members in clusters.values():
        ids = sorted(obs["observation_id"] for obs in members)
        engines = sorted({obs["engine_id"] for obs in members})
        texts = {
            engine: sorted({normalize_observed_text(obs["raw_text"])[0]
                            for obs in members if obs["engine_id"] == engine
                            and obs.get("raw_text", "").strip()})
            for engine in engines
        }
        v5 = set(texts.get("ppocrv5", []))
        v6 = set(texts.get("ppocrv6", []))
        if not v5 or not v6:
            relation = "RECOGNITION_UNAVAILABLE" if len(engines) == 2 else "SINGLE_ENGINE"
        elif v5 == v6:
            relation = "AGREEMENT"
        elif v5 & v6:
            relation = "AGREEMENT_AND_CONFLICT"
        else:
            relation = "CONFLICT_OR_SEGMENTATION_DIFFERENCE"
        partial_candidate = any(
            left != right and (left in right or right in left)
            for left in v5 for right in v6)
        groups.append({
            "group_id": "spatial:" + hashlib.sha256(
                "\n".join(ids).encode()).hexdigest()[:20],
            "frame_role": members[0]["frame_role"],
            "frame_id": members[0]["frame_id"],
            "coordinate_id": members[0]["coordinate_id"],
            "observation_ids": ids,
            "engines": engines,
            "normalized_texts_by_engine": texts,
            "spatial_status": "COMMON" if len(engines) > 1 else engines[0] + "_ONLY",
            "text_relation": relation,
            "partial_or_segmentation_status": (
                "POSSIBLE_PARTIAL_OR_SEGMENTATION" if partial_candidate
                else "NOT_ESTABLISHED"),
            "empty_recognition_observation_ids": [
                obs["observation_id"] for obs in members if not obs.get("raw_text", "").strip()
            ],
            "review_status": "NOT_VISUALLY_VALIDATED",
        })
    return groups, links


def save_overlay(frame, path, observations, title, *, crop_boxes=()):
    canvas = frame.image.copy()
    colors = {"ppocrv5": (255, 136, 0), "ppocrv6": (101, 155, 0)}
    for obs in observations:
        polygon = np.asarray(obs["native_polygon"], dtype=np.float64)
        if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
            raise ValueError("Invalid observed native polygon")
        cv2.polylines(canvas, [np.rint(polygon).astype(np.int32)], True,
                      colors[obs["engine_id"]], 1, cv2.LINE_AA)
    for box in crop_boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 1)
    cv2.rectangle(canvas, (10, 10), (1000, 44), (255, 255, 255), -1)
    cv2.putText(canvas, title, (15, 33), cv2.FONT_HERSHEY_SIMPLEX,
                .55, (0, 0, 0), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Could not write overlay: {path}")


def build_union(context):
    source = load_json(OLD / "independent_ocr_evidence.json")
    observations = []
    frames = {frame.role: (frame, roi) for frame, roi in context["frames"]}
    for engine in ("ppocrv5", "ppocrv6"):
        report = source["engines"][engine]
        if report["status"] != "COMPLETED":
            raise ValueError(f"{engine} evidence is unavailable")
        for original in report["observations"]:
            obs = dict(original)
            frame, roi = frames[obs["frame_role"]]
            if obs["frame_id"] != frame.frame_id or obs["coordinate_id"] != frame.native_coordinate.coordinate_id:
                raise ValueError("Observation does not match frozen native frame")
            x1, y1, x2, y2 = obs["native_bbox_xyxy_edge"]
            h, w = roi.shape
            left, top = max(0, math.floor(x1)), max(0, math.floor(y1))
            right, bottom = min(w, math.ceil(x2)), min(h, math.ceil(y2))
            if left >= right or top >= bottom:
                raise ValueError(f"Detection outside image: {obs['observation_id']}")
            inside = float(np.mean(roi[top:bottom, left:right]))
            obs["roi_bbox_fraction"] = inside
            obs["roi_status"] = ("OUTSIDE_ROI" if inside == 0 else
                                 "INSIDE_ROI" if inside == 1 else "PARTIAL_ROI")
            observations.append(obs)
    groups, links = region_groups(observations)
    report = {
        "experiment": "Task 05-3 independent V5/V6 spatial evidence union",
        "matching_criterion": {
            "same_engine": "bbox IoU >= 0.5",
            "different_engine": "bbox IoU >= 0.15 or intersection / smaller bbox >= 0.5",
            "scope": "same frame and coordinate ID only",
            "limitations": "Connected overlap groups may merge neighboring or split text; not verified unique characters.",
        },
        "original_observations": observations,
        "groups": groups,
        "links": links,
        "fixed_inputs": context["diagnostics"]["inputs"],
        "roi_mask_sha256": {
            role: hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()
            for role, (_, mask) in frames.items()
        },
        "raster_baseline_verified": context["raster_baseline"],
        "alignment_transform_id": context["alignment_transform_id"],
    }
    write_json(OUTPUT / "multi_ocr_detection_union.json", report)
    by_id = {obs["observation_id"]: obs for obs in observations}
    for role, (frame, _) in frames.items():
        own = [obs for obs in observations if obs["frame_role"] == role]
        for engine, suffix in (("ppocrv5", "v5"), ("ppocrv6", "v6")):
            selected = [obs for obs in own if obs["engine_id"] == engine]
            save_overlay(frame, OUTPUT / f"{role.lower()}_{suffix}.png",
                         selected, f"{role} {suffix.upper()} detector observations")
            only_ids = {oid for group in groups
                        if group["frame_role"] == role
                        and group["spatial_status"] == engine + "_ONLY"
                        for oid in group["observation_ids"]}
            save_overlay(frame, OUTPUT / f"{role.lower()}_{suffix}_only.png",
                         [by_id[oid] for oid in only_ids],
                         f"{role} {suffix.upper()} spatially unlinked (unverified)")
        save_overlay(frame, OUTPUT / f"{role.lower()}_v5_v6_union.png", own,
                     f"{role} V5 blue + V6 green detector observations")
    return report


def select_cross_samples(report, per_stratum=3):
    """Freeze a small, spatially spread sample before recognizer inference."""
    observations = {obs["observation_id"]: obs for obs in report["original_observations"]}
    selected = []
    for role in ("REFERENCE", "TARGET"):
        for label in ("ppocrv5_ONLY", "ppocrv6_ONLY", "CONFLICT"):
            candidates = [
                group for group in report["groups"]
                if group["frame_role"] == role and (
                    group["spatial_status"] == label
                    if label != "CONFLICT" else
                    group["text_relation"] in ("CONFLICT_OR_SEGMENTATION_DIFFERENCE",
                                               "AGREEMENT_AND_CONFLICT"))
            ]
            candidates = [g for g in candidates if any(
                observations[oid]["roi_status"] == "INSIDE_ROI"
                for oid in g["observation_ids"])]
            candidates.sort(key=lambda group: (
                min(observations[oid]["native_bbox_xyxy_edge"][1]
                    for oid in group["observation_ids"]),
                min(observations[oid]["native_bbox_xyxy_edge"][0]
                    for oid in group["observation_ids"]),
                group["group_id"]))
            if not candidates:
                continue
            indices = np.linspace(0, len(candidates) - 1,
                                  min(per_stratum, len(candidates)), dtype=int)
            for index in indices:
                group = candidates[int(index)]
                for engine in group["engines"]:
                    eligible = [observations[oid] for oid in group["observation_ids"]
                                if observations[oid]["engine_id"] == engine
                                and observations[oid]["roi_status"] == "INSIDE_ROI"]
                    if not eligible:
                        continue
                    eligible.sort(key=lambda obs: (
                        obs["source_view"] != "FULL_ROI", obs["observation_id"]))
                    selected.append({
                        "sample_id": f"cross-{len(selected) + 1:03d}",
                        "sampling_stratum": label,
                        "group_id": group["group_id"],
                        "source_observation_id": eligible[0]["observation_id"],
                        "frame_role": role,
                        "detector_id": engine,
                    })
    return selected


def select_korean_cross_samples(report, per_frame=3):
    observations = {obs["observation_id"]: obs for obs in report["original_observations"]}
    selected = []
    for role in ("REFERENCE", "TARGET"):
        candidates = []
        for group in report["groups"]:
            if group["frame_role"] != role or group["spatial_status"] != "COMMON":
                continue
            members = [observations[oid] for oid in group["observation_ids"]]
            if not any(obs["engine_id"] == "ppocrv5"
                       and re.search(r"[\uac00-\ud7a3]", obs["raw_text"])
                       for obs in members):
                continue
            failures = [obs for obs in members if obs["engine_id"] == "ppocrv6"
                        and not obs["raw_text"].strip()
                        and obs["roi_status"] == "INSIDE_ROI"]
            if failures:
                failures.sort(key=lambda obs: (
                    -(obs["native_bbox_xyxy_edge"][2] - obs["native_bbox_xyxy_edge"][0]),
                    obs["observation_id"]))
                candidates.append((group, failures[0]))
        candidates.sort(key=lambda item: (
            item[1]["native_bbox_xyxy_edge"][1], item[1]["native_bbox_xyxy_edge"][0]))
        if candidates:
            indices = np.linspace(0, len(candidates) - 1,
                                  min(per_frame, len(candidates)), dtype=int)
            for index in indices:
                group, obs = candidates[int(index)]
                selected.append({
                    "sample_id": f"korean-cross-{len(selected) + 1:03d}",
                    "sampling_stratum": "V6_EMPTY_WITH_V5_HANGUL_NEARBY",
                    "group_id": group["group_id"],
                    "source_observation_id": obs["observation_id"],
                    "frame_role": role, "detector_id": "ppocrv6",
                })
    return selected


def prepare_cross_crops(context, union, samples=None, manifest_name="cross_sample_manifest.json"):
    if samples is None:
        samples = select_cross_samples(union)
    if not samples:
        raise ValueError("No cross-recognition sample was selected")
    observations = {obs["observation_id"]: obs for obs in union["original_observations"]}
    frames = {frame.role: (frame, roi) for frame, roi in context["frames"]}
    crop_dir = OUTPUT / "cross_crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    for sample in samples:
        obs = observations[sample["source_observation_id"]]
        frame, roi = frames[sample["frame_role"]]
        x1, y1, x2, y2 = obs["native_bbox_xyxy_edge"]
        left, top = max(0, math.floor(x1) - 2), max(0, math.floor(y1) - 2)
        right = min(frame.image.shape[1], math.ceil(x2) + 2)
        bottom = min(frame.image.shape[0], math.ceil(y2) + 2)
        crop = frame.image[top:bottom, left:right].copy()
        crop[~roi[top:bottom, left:right]] = 255
        path = crop_dir / (sample["sample_id"] + ".png")
        if not cv2.imwrite(str(path), crop):
            raise OSError(f"Could not write cross-recognition crop {path}")
        sample.update({
            "frame_id": frame.frame_id,
            "coordinate_id": frame.native_coordinate.coordinate_id,
            "native_crop_bbox_xyxy_edge": [left, top, right, bottom],
            "native_to_crop": [[1, 0, -left], [0, 1, -top], [0, 0, 1]],
            "original_raw_text": obs["raw_text"],
            "crop_path": str(path),
            "crop_padding_native_px": 2,
            "outside_roi_masked_white": True,
            "selection_uses_gt": False,
        })
    write_json(OUTPUT / manifest_name, {
        "selection_rule": ("Up to 3 per frame and spatial stratum, evenly spaced by native position; "
                           "Korean follow-up uses V6 empty regions linked to V5 Hangul."),
        "selection_frozen_before_recognition": True, "samples": samples,
    })
    return samples


def run_paddle_recognition(samples, output_path):
    from paddleocr import TextRecognition
    names = {
        "ppocrv5": "korean_PP-OCRv5_mobile_rec",
        "ppocrv6": "PP-OCRv6_medium_rec",
    }
    results = []
    costs = {}
    for engine, name in names.items():
        model_dir = Path.home() / ".paddlex" / "official_models" / name
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Existing model weights not found: {model_dir}")
        started = time.perf_counter()
        recognizer = TextRecognition(model_name=name, model_dir=str(model_dir),
                                     device="cpu", enable_mkldnn=False)
        load_seconds = time.perf_counter() - started
        inference_seconds = 0.
        for sample in samples:
            started = time.perf_counter()
            prediction = recognizer.predict(sample["crop_path"], batch_size=1)
            elapsed = time.perf_counter() - started
            inference_seconds += elapsed
            if len(prediction) != 1:
                raise ValueError(f"Expected one recognizer result for {sample['sample_id']}")
            payload = prediction[0].json["res"]
            raw = payload["rec_text"]
            results.append({
                "sample_id": sample["sample_id"],
                "source_observation_id": sample["source_observation_id"],
                "frame_role": sample["frame_role"], "frame_id": sample["frame_id"],
                "coordinate_id": sample["coordinate_id"],
                "native_crop_bbox_xyxy_edge": sample["native_crop_bbox_xyxy_edge"],
                "detector_id": sample["detector_id"], "recognizer_id": engine,
                "recognizer_model": name, "raw_text": raw,
                "normalized_text": normalize_observed_text(raw)[0],
                "preprocessing_method": sample.get(
                    "preprocessing_method", "NATIVE_CROP_WITH_PADDING_AND_ROI_MASK"),
                "input_crop_path": sample["crop_path"],
                "engine_score": float(payload["rec_score"]),
                "recognition_status": "OUTPUT_CAPTURED_UNVERIFIED" if raw.strip() else "EMPTY_OUTPUT",
                "source_lineage": [sample["source_observation_id"]],
                "runtime_seconds": elapsed,
            })
        costs[engine] = {"execution_device": "CPU", "model_load_seconds": load_seconds,
                         "inference_seconds": inference_seconds, "call_count": len(samples),
                         "peak_vram_mib": 0}
        del recognizer
    report = {
        "method": "recognizer-only on the same frozen detector crops; no detector rerun",
        "samples": samples, "results": results, "costs": costs,
        "validity_review": "NOT_VISUALLY_VALIDATED",
    }
    write_json(output_path, report)
    return report
