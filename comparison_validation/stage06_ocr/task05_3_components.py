"""Use existing text observations to prepare bounded symbol component inputs."""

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

from comparison_validation.stage06_ocr.task05_3_probe import BASE, OUTPUT, load_json, write_json


def _inside_ellipse(x, y, geometry):
    cx, cy = geometry["native_center_xy"]
    a, b = [axis / 2 for axis in geometry["native_axes_xy"]]
    angle = math.radians(geometry["native_angle_degrees"])
    dx, dy = x - cx, y - cy
    local_x = math.cos(angle) * dx + math.sin(angle) * dy
    local_y = -math.sin(angle) * dx + math.cos(angle) * dy
    return (local_x / a) ** 2 + (local_y / b) ** 2 <= 1


def select_components(record, geometry, observations):
    bbox = record["native_crop_bbox_xyxy_edge"]
    options = {"numeric": [], "letters": []}
    for obs in observations:
        if obs["frame_id"] != record["frame_id"] or not obs["raw_text"].strip():
            continue
        x1, y1, x2, y2 = obs["native_bbox_xyxy_edge"]
        if not (bbox[0] <= x1 < x2 <= bbox[2] and bbox[1] <= y1 < y2 <= bbox[3]):
            continue
        if not _inside_ellipse((x1 + x2) / 2, (y1 + y2) / 2, geometry):
            continue
        text = obs["raw_text"].strip()
        kind = ("numeric" if re.fullmatch(r"[0-9]+", text) else
                "letters" if re.fullmatch(r"[A-Za-z]+", text) else None)
        if kind:
            options[kind].append(obs)
    selected = {}
    for kind, members in options.items():
        if not members:
            continue
        members.sort(key=lambda obs: (
            obs["engine_id"] != "ppocrv5",
            -((obs["native_bbox_xyxy_edge"][2] - obs["native_bbox_xyxy_edge"][0]) *
              (obs["native_bbox_xyxy_edge"][3] - obs["native_bbox_xyxy_edge"][1])),
            obs["observation_id"]))
        selected[kind] = members[0]
    return selected


def prepare_components():
    started = time.perf_counter()
    prep = load_json(OUTPUT / "symbol_preprocessing_evidence.json")
    geometry = load_json(BASE / "symbol_ppocr_recognition_evidence.json")
    observations = load_json(OUTPUT / "multi_ocr_detection_union.json")["original_observations"]
    output_dir = OUTPUT / "symbol_preprocessing"
    records, samples = [], []
    for record in prep["records"]:
        group = next(group for group in geometry["frames"][record["frame_role"]]["recognition_crop_groups"]
                     if group["crop_group_id"] == record["geometry_group_id"])
        components = select_components(record, group, observations)
        original = cv2.imread(record["source_crop_path"])
        if original is None:
            raise FileNotFoundError(record["source_crop_path"])
        x0, y0, _, _ = record["native_crop_bbox_xyxy_edge"]
        prepared = {}
        entries = []
        for kind, obs in components.items():
            x1, y1, x2, y2 = obs["native_bbox_xyxy_edge"]
            left = max(0, math.floor(x1) - x0 - 1)
            top = max(0, math.floor(y1) - y0 - 1)
            right = min(original.shape[1], math.ceil(x2) - x0 + 1)
            bottom = min(original.shape[0], math.ceil(y2) - y0 + 1)
            part = original[top:bottom, left:right]
            if not part.size:
                raise ValueError(f"Empty observed component for {obs['observation_id']}")
            scale = min(4., 60. / part.shape[0])
            resized = cv2.resize(part, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            canvas = cv2.copyMakeBorder(resized, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            method = "P5_observed_" + kind
            path = output_dir / f"{record['crop_id']}_{method}.png"
            if not cv2.imwrite(str(path), canvas):
                raise OSError(f"Could not write {path}")
            # Use actual rounded resize dimensions rather than requested scale.
            sx, sy = resized.shape[1] / part.shape[1], resized.shape[0] / part.shape[0]
            native_to_part = [[sx, 0, 8 - sx * (x0 + left)],
                              [0, sy, 8 - sy * (y0 + top)], [0, 0, 1]]
            component = {
                "kind_hypothesis": kind, "selection_raw_text": obs["raw_text"],
                "source_observation_id": obs["observation_id"],
                "native_crop_bbox_xyxy_edge": [x0 + left, y0 + top, x0 + right, y0 + bottom],
                "native_to_variant": native_to_part, "path": str(path),
                "method": method,
            }
            entries.append(component)
            prepared[kind] = (canvas, component)
            samples.append({
                "sample_id": record["crop_id"] + "__" + method,
                "source_observation_id": obs["observation_id"],
                "frame_role": record["frame_role"], "frame_id": record["frame_id"],
                "coordinate_id": record["coordinate_id"],
                "native_crop_bbox_xyxy_edge": component["native_crop_bbox_xyxy_edge"],
                "detector_id": obs["engine_id"], "crop_path": str(path),
                "preprocessing_method": method,
            })
        if set(prepared) == {"numeric", "letters"}:
            number, n_meta = prepared["numeric"]
            letters, l_meta = prepared["letters"]
            height = max(number.shape[0], letters.shape[0])
            combined = np.full((height, number.shape[1] + letters.shape[1] + 8, 3), 255, np.uint8)
            combined[:number.shape[0], :number.shape[1]] = number
            offset = number.shape[1] + 8
            combined[:letters.shape[0], offset:offset + letters.shape[1]] = letters
            method = "P6_rearranged"
            path = output_dir / f"{record['crop_id']}_{method}.png"
            if not cv2.imwrite(str(path), combined):
                raise OSError(f"Could not write {path}")
            entries.append({
                "method": method, "path": str(path),
                "source_components": [n_meta, l_meta],
                "second_component_offset_xy": [offset, 0],
                "coordinate_status": "SYNTHETIC_REARRANGED; use per-component transforms only",
            })
            samples.append({
                "sample_id": record["crop_id"] + "__" + method,
                "source_observation_id": record["crop_id"],
                "frame_role": record["frame_role"], "frame_id": record["frame_id"],
                "coordinate_id": record["coordinate_id"],
                "native_crop_bbox_xyxy_edge": record["native_crop_bbox_xyxy_edge"],
                "detector_id": "multiple_observed_components",
                "crop_path": str(path), "preprocessing_method": method,
            })
        records.append({
            "crop_id": record["crop_id"], "frame_role": record["frame_role"],
            "components": entries,
            "status": "BOTH_COMPONENTS_OBSERVED" if len(prepared) == 2 else "PARTIAL_COMPONENT_OBSERVATION",
            "selection_note": "Only existing detector bboxes and observed text categories; no inferred missing characters.",
        })
    report = {"records": records, "recognition_samples": samples,
              "preprocessing_runtime_seconds": time.perf_counter() - started}
    write_json(OUTPUT / "symbol_component_evidence.json", report)
    return report


if __name__ == "__main__":
    result = prepare_components()
    print("Prepared", len(result["recognition_samples"]), "component inputs.")
