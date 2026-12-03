"""Assemble Task 05-3 experimental evidence and source-crop review sheets."""

import json
import math
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_ocr.task05_3_probe import (
    BASE, MANIFEST, OUTPUT, load_json, overlap_metrics, save_overlay, write_json,
)
from comparison_validation.stage06_ocr.task05_2_2_probe import _load_common_frame
from floorplan_change.text_observation import normalize_observed_text

FONT = Path(r"C:\Windows\Fonts\malgun.ttf")


def _text_lines(draw, value, font, max_width):
    lines = []
    for paragraph in str(value).split("\n"):
        line = ""
        for character in paragraph:
            if line and draw.textlength(line + character, font=font) > max_width:
                lines.append(line)
                line = ""
            line += character
        lines.append(line)
    return lines


def _draw_row(draw, x, y, width, values, font):
    lines = _text_lines(draw, values, font, width)
    for index, line in enumerate(lines):
        draw.text((x, y + index * 23), line, font=font, fill="black")
    return len(lines) * 23


def _scaled_crop(path, size):
    with Image.open(path) as source:
        image = source.convert("RGB")
    scale = min(size[0] / image.width, size[1] / image.height)
    return image.resize((max(1, round(image.width * scale)),
                         max(1, round(image.height * scale))),
                        Image.Resampling.NEAREST)


def _sheet(title, rows, path):
    if not FONT.exists():
        raise FileNotFoundError(f"Korean-capable font not available: {FONT}")
    font = ImageFont.truetype(str(FONT), 18)
    heading = ImageFont.truetype(str(FONT), 24)
    # Measure output text to avoid silently clipping long model generations.
    scratch = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    measured = []
    for row in rows:
        line_counts = [len(_text_lines(scratch, value, font, 320))
                       for value in row["texts"]]
        measured.append(max(160, 70 + 23 * max(line_counts, default=0)))
    image = Image.new("RGB", (1800, 100 + sum(measured)), "white")
    draw = ImageDraw.Draw(image)
    draw.text((15, 8), title, font=heading, fill="black")
    draw.text((15, 43), "Original input images and model output; not validated accuracy",
              font=font, fill="black")
    y = 90
    for row, height in zip(rows, measured):
        draw.rectangle((8, y, 1792, y + height - 3), outline=(180, 180, 180))
        draw.text((15, y + 4), row["label"], font=font, fill=(160, 20, 20))
        crop = _scaled_crop(row["path"], (240, max(80, height - 45)))
        image.paste(crop, (15, y + 35))
        for index, value in enumerate(row["texts"]):
            _draw_row(draw, 275 + index * 370, y + 35, 320, value, font)
        y += height
    image.save(path)


def build_glm_evidence(union):
    manifest = load_json(MANIFEST)
    glm = load_json(BASE / "task05-2-2" / "glm_ocr_evidence.json")
    results = {row["crop_id"]: row for row in glm["crops"]}
    if set(results) != {entry["crop_id"] for entry in manifest["entries"]}:
        raise ValueError("GLM common crop results do not match frozen manifest")
    observations = union["original_observations"]
    records = []
    for entry in manifest["entries"]:
        result = results[entry["crop_id"]]
        box = entry["native_crop_bbox_xyxy_edge"]
        nearby = []
        for obs in observations:
            if obs["frame_role"] != entry["frame_role"]:
                continue
            iou, containment = overlap_metrics(box, obs["native_bbox_xyxy_edge"])
            if iou > 0 or containment > 0:
                nearby.append(obs["observation_id"])
        text = result.get("raw_output", "")
        records.append({
            "crop_id": entry["crop_id"], "frame_role": entry["frame_role"],
            "frame_id": next(obs["frame_id"] for obs in observations
                             if obs["frame_role"] == entry["frame_role"]),
            "coordinate_id": next(obs["coordinate_id"] for obs in observations
                                  if obs["frame_role"] == entry["frame_role"]),
            "native_input_crop_bbox_xyxy_edge": box,
            "crop_path": entry["crop_path"], "recognizer_id": glm["model_id"],
            "raw_text": text, "normalized_text": normalize_observed_text(text)[0],
            "execution_status": result["status"],
            "recognition_status": "OUTPUT_CAPTURED_UNVERIFIED" if text.strip() else "EMPTY_OUTPUT",
            "source_lineage": entry["source_observation_ids"],
            "overlapping_detector_observation_ids": nearby,
            "spatial_relation": "INPUT_CROP_OVERLAP_ONLY_NOT_CHARACTER_ASSOCIATION",
            "generation_completion": "UNKNOWN_IN_REUSED_EVIDENCE",
        })
    report = {
        "records": records, "status": "REUSED_UNVERIFIED_CROP_READINGS",
        "no_character_location_invented": True,
        "source": str(BASE / "task05-2-2" / "glm_ocr_evidence.json"),
    }
    write_json(OUTPUT / "glm_complementary_evidence.json", report)
    return report


def _recognition_with_input_metadata(filename):
    path = OUTPUT / filename
    report = load_json(path)
    samples = {sample["sample_id"]: sample for sample in report["samples"]}
    for result in report["results"]:
        sample = samples[result["sample_id"]]
        result["input_crop_path"] = sample["crop_path"]
        result["preprocessing_method"] = sample.get(
            "preprocessing_method", "NATIVE_CROP_WITH_PADDING_AND_ROI_MASK")
    write_json(path, report)
    return report


def build_report():
    union = load_json(OUTPUT / "multi_ocr_detection_union.json")
    cross = _recognition_with_input_metadata("cross_recognition_evidence.json")
    focused = _recognition_with_input_metadata("cross_korean_recognition.json")
    prep = load_json(OUTPUT / "symbol_preprocessing_evidence.json")
    paddle = _recognition_with_input_metadata("symbol_paddle_recognition.json")
    glm_symbol = load_json(OUTPUT / "glm_symbol_recognition.json")
    components = load_json(OUTPUT / "symbol_component_evidence.json")
    component_paddle = _recognition_with_input_metadata("symbol_component_paddle_recognition.json")
    component_glm = load_json(OUTPUT / "glm_component_recognition.json")
    reviews = load_json(OUTPUT / "case_reviews.json")
    old_glm = load_json(BASE / "task05-2-2" / "glm_ocr_evidence.json")
    glm_crop = build_glm_evidence(union)
    cross_samples = cross["samples"] + focused["samples"]
    cross_results = cross["results"] + focused["results"]
    cross_lookup = {(r["sample_id"], r["recognizer_id"]): r for r in cross_results}
    old_glm_lookup = {r["crop_id"]: r for r in old_glm["crops"]}
    paddle_lookup = {(r["sample_id"], r["recognizer_id"]): r
                     for r in paddle["results"]}
    glm_lookup = {r["sample_id"]: r for r in glm_symbol["results"]}
    component_paddle_lookup = {(r["sample_id"], r["recognizer_id"]): r
                               for r in component_paddle["results"]}
    component_glm_lookup = {r["sample_id"]: r for r in component_glm["results"]}
    symbol_comparison = []
    for item in prep["records"]:
        for variant in item["variants"]:
            sample_id = item["crop_id"] + "__" + variant["method"]
            if variant["method"] == "P0_original":
                prior = old_glm_lookup[item["crop_id"]]
                glm_result = {"raw_text": prior.get("raw_output", ""),
                              "generation_status": "UNKNOWN_REUSED_OUTPUT"}
            else:
                glm_result = glm_lookup[sample_id]
            glm_result = dict(glm_result)
            glm_result["normalized_text"] = normalize_observed_text(
                glm_result["raw_text"])[0]
            symbol_comparison.append({
                "crop_id": item["crop_id"], "frame_role": item["frame_role"],
                "method": variant["method"], "variant_path": variant["image_path"],
                "v5": paddle_lookup[(sample_id, "ppocrv5")],
                "v6": paddle_lookup[(sample_id, "ppocrv6")], "glm": glm_result,
                "review_status": "NOT_VISUALLY_VALIDATED",
            })
    for sample in components["recognition_samples"]:
        sample_id = sample["sample_id"]
        symbol_comparison.append({
            "crop_id": sample_id.split("__")[0], "frame_role": sample["frame_role"],
            "method": sample["preprocessing_method"], "variant_path": sample["crop_path"],
            "v5": component_paddle_lookup[(sample_id, "ppocrv5")],
            "v6": component_paddle_lookup[(sample_id, "ppocrv6")],
            "glm": {**component_glm_lookup[sample_id],
                    "normalized_text": normalize_observed_text(
                        component_glm_lookup[sample_id]["raw_text"])[0]},
            "review_status": "NOT_VISUALLY_VALIDATED",
        })
    for item in prep["records"]:
        component_record = next(c for c in components["records"] if c["crop_id"] == item["crop_id"])
        item["P5_detector_component_status"] = component_record["status"]
        item["P5_P6_component_evidence"] = "symbol_component_evidence.json"
        item["P6_status"] = ("REARRANGED_OBSERVED_COMPONENTS"
                             if component_record["status"] == "BOTH_COMPONENTS_OBSERVED"
                             else "NOT_EVALUATED_PARTIAL_COMPONENT_OBSERVATION")
    write_json(OUTPUT / "symbol_preprocessing_evidence.json", prep)
    write_json(OUTPUT / "symbol_recognition_comparison.json", {
        "records": symbol_comparison, "original_crop_count": len(prep["records"]),
        "models": ["korean_PP-OCRv5_mobile_rec", "PP-OCRv6_medium_rec", old_glm["model_id"]],
        "PP_inference_mode": "recognizer-only on whole variant, no separate detector",
        "P0_GLM": "reused existing common-crop output; completion status unavailable",
    })

    detector_ids = [obs["observation_id"] for obs in union["original_observations"]]
    cross_ids = [f'{r["sample_id"]}:{r["recognizer_id"]}' for r in cross_results]
    glm_ids = [r["crop_id"] for r in glm_crop["records"]]
    v5_ids = [o["observation_id"] for o in union["original_observations"] if o["engine_id"] == "ppocrv5"]
    v6_ids = [o["observation_id"] for o in union["original_observations"] if o["engine_id"] == "ppocrv6"]
    stages = {
        "C1": {"detector_observation_ids": v5_ids},
        "C2": {"detector_observation_ids": v6_ids},
        "C3": {"detector_observation_ids": detector_ids},
        "C4": {"detector_observation_ids": detector_ids, "cross_recognition_ids": cross_ids},
        "C5": {"detector_observation_ids": detector_ids, "cross_recognition_ids": cross_ids,
               "glm_input_crop_ids": glm_ids},
    }
    write_json(OUTPUT / "fused_text_observations.json", {
        "status": "EXPERIMENTAL_EVIDENCE_UNION_NOT_PRODUCTION_FUSION",
        "stages": stages,
        "sources": ["multi_ocr_detection_union.json", "cross_recognition_evidence.json",
                    "cross_korean_recognition.json", "glm_complementary_evidence.json"],
        "cross_and_glm_text_not_automatically_replaced": True,
    })
    counts = {}
    for role in ("REFERENCE", "TARGET"):
        groups = [g for g in union["groups"] if g["frame_role"] == role]
        counts[role] = {
            "group_hypotheses": len(groups),
            "spatial_status": dict(Counter(g["spatial_status"] for g in groups)),
            "text_relation": dict(Counter(g["text_relation"] for g in groups)),
        }
    write_json(OUTPUT / "incremental_contribution_report.json", {
        "counts_are_spatial_hypotheses_not_unique_characters_or_accuracy": True,
        "per_frame": counts,
        "incremental_valid_observation_counts": "NOT_EVALUATED_EXHAUSTIVELY",
        "reviewed_examples": reviews["cases"],
        "reviewed_C1_to_C3": "At least one V6-unlinked visible number in the selected sample; not an exhaustive count.",
        "reviewed_C3_to_C4": "No new character established by the reviewed Korean case; V5 already observed it.",
        "reviewed_C4_to_C5": "One crop-level symbol number visually observed in the selected example; no GLM character bbox.",
        "C1_to_C3_preserves_all_detector_observations": set(v5_ids + v6_ids) == set(detector_ids),
        "C3_to_C5_preserves_all_detector_observations": True,
        "cross_and_glm_status": "OUTPUTS_AVAILABLE; additional validity needs visual review",
    })
    write_json(OUTPUT / "execution_cost_report.json", {
        "cross_initial": cross["costs"], "cross_korean_followup": focused["costs"],
        "symbol_paddle": paddle["costs"],
        "symbol_component_paddle": component_paddle["costs"],
        "symbol_glm": {k: glm_symbol[k] for k in (
            "model_id", "device", "torch_version", "cuda_version", "model_load_seconds",
            "max_new_tokens", "call_count", "peak_vram_mib")},
        "symbol_component_glm": {k: component_glm[k] for k in (
            "model_id", "device", "torch_version", "cuda_version", "model_load_seconds",
            "max_new_tokens", "call_count", "peak_vram_mib")},
        "preprocessing_seconds": prep["preprocessing_runtime_seconds"],
        "component_preprocessing_seconds": components["preprocessing_runtime_seconds"],
        "symbol_glm_inference_seconds": sum(r["runtime_seconds"] for r in glm_symbol["results"]),
        "component_glm_inference_seconds": sum(r["runtime_seconds"] for r in component_glm["results"]),
        "old_independent_and_glm_costs": "Reused previous evidence; not remeasured.",
        "device_comparison_warning": "CPU and GPU times are not comparable model-speed benchmarks.",
    })
    for role in ("REFERENCE", "TARGET"):
        cross_rows = []
        for sample in cross_samples:
            if sample["frame_role"] != role:
                continue
            v5 = cross_lookup[(sample["sample_id"], "ppocrv5")]["raw_text"]
            v6 = cross_lookup[(sample["sample_id"], "ppocrv6")]["raw_text"]
            cross_rows.append({
                "label": sample["sample_id"], "path": sample["crop_path"],
                "texts": [
                    f'Detector: {sample["detector_id"]}\nOriginal: {sample["original_raw_text"]}',
                    f'V5 recognizer:\n{v5 if v5 else "[empty]"}',
                    f'V6 recognizer:\n{v6 if v6 else "[empty]"}',
                    f'Stratum:\n{sample["sampling_stratum"]}',
                ],
            })
        _sheet(f"{role}: cross-recognition source crop review",
               cross_rows, OUTPUT / f"{role.lower()}_cross_recognition_review.png")
        symbol_rows = []
        for record in symbol_comparison:
            if record["frame_role"] != role:
                continue
            symbol_rows.append({
                "label": record["crop_id"] + " / " + record["method"],
                "path": record["variant_path"],
                "texts": [
                    "V5:\n" + (record["v5"]["raw_text"] or "[empty]"),
                    "V6:\n" + (record["v6"]["raw_text"] or "[empty]"),
                    "GLM:\n" + (record["glm"]["raw_text"] or "[empty]"),
                    "GLM completion:\n" + record["glm"]["generation_status"],
                ],
            })
        for item in prep["records"]:
            if item["frame_role"] != role:
                continue
            symbol_rows.append({
                "label": item["crop_id"] + " / P3 removed-pixel mask",
                "path": item["P3_removed_mask_path"],
                "texts": [
                    "White pixels: all RGB pixels changed by P3.",
                    "Original remains preserved.",
                    "Removed may include drawing text.",
                    "Interior stroke loss: not automatically verified.",
                ],
            })
            symbol_rows.append({
                "label": item["crop_id"] + " / P4 not applied (original shown)",
                "path": item["source_crop_path"],
                "texts": [
                    "V5: not run",
                    "V6: not run",
                    "GLM: not run",
                    "No boundary-only connected component was safely established.",
                ],
            })
        _sheet(f"{role}: symbol preprocessing and three-model OCR",
               symbol_rows, OUTPUT / f"{role.lower()}_symbol_preprocessing_comparison.png")

    sample_by_id = {sample["sample_id"]: sample for sample in cross_samples}
    prep_by_id = {item["crop_id"]: item for item in prep["records"]}
    incremental_rows = []
    for case in reviews["cases"]:
        if "sample_id" in case:
            sample = sample_by_id[case["sample_id"]]
            row_path = sample["crop_path"]
            values = [
                f'{sample["detector_id"]} original:\n{sample["original_raw_text"] or "[empty]"}',
                "V5:\n" + (cross_lookup[(sample["sample_id"], "ppocrv5")]["raw_text"] or "[empty]"),
                "V6:\n" + (cross_lookup[(sample["sample_id"], "ppocrv6")]["raw_text"] or "[empty]"),
                case["finding"],
            ]
        else:
            item = prep_by_id[case["crop_id"]]
            row_path = item["source_crop_path"]
            records = [r for r in symbol_comparison if r["crop_id"] == case["crop_id"]]
            original = next(r for r in records if r["method"] == "P0_original")
            variant_method = ("P6_rearranged" if case["kind"] == "PREPROCESSING_RECOGNIZER_IMPROVEMENT"
                              else "P3_ellipse_mask" if case["kind"] == "PREPROCESSING_SCOPE_CHANGE"
                              else "P2_adaptive" if case["kind"] == "PREPROCESSING_RECOGNITION_DEGRADATION"
                              else "P0_original")
            variant = next(r for r in records if r["method"] == variant_method)
            values = [
                "V5 full-crop rec:\n" + (original["v5"]["raw_text"] or "[empty]"),
                "V6 full-crop rec:\n" + (original["v6"]["raw_text"] or "[empty]"),
                "GLM " + variant_method + ":\n" + (variant["glm"]["raw_text"] or "[empty]"),
                case["finding"],
            ]
        incremental_rows.append({"label": case["case_id"], "path": row_path, "texts": values})
    _sheet("Reviewed incremental and preprocessing examples",
           incremental_rows, OUTPUT / "incremental_contribution_review.png")

    class Frame:
        pass

    for role in ("REFERENCE", "TARGET"):
        frame = Frame()
        frame.image = _load_common_frame(role)
        observations = {obs["observation_id"]: obs for obs in union["original_observations"]}
        own = [obs for obs in observations.values() if obs["frame_role"] == role]
        selected = [observations[s["source_observation_id"]]
                    for s in cross_samples if s["frame_role"] == role]
        crop_boxes = [r["native_input_crop_bbox_xyxy_edge"] for r in glm_crop["records"]
                      if r["frame_role"] == role]
        save_overlay(frame, OUTPUT / f"{role.lower()}_cross_review_candidates.png",
                     selected, f"{role} cross-read source detections (unverified)")
        save_overlay(frame, OUTPUT / f"{role.lower()}_glm_crop_inputs.png", [],
                     f"{role} GLM input crops RED (not text detections)", crop_boxes=crop_boxes)
        save_overlay(frame, OUTPUT / f"{role.lower()}_integrated_review.png", own,
                     f"{role} V5 blue + V6 green; GLM crop RED, all unverified",
                     crop_boxes=crop_boxes)
        glm_review_boxes = [r["native_input_crop_bbox_xyxy_edge"] for r in glm_crop["records"]
                            if r["frame_role"] == role and
                            any(c.get("crop_id") == r["crop_id"]
                                and c["kind"] == "GLM_CROP_LEVEL_ADDITIONAL_CHARACTER"
                                for c in reviews["cases"])]
        save_overlay(frame, OUTPUT / f"{role.lower()}_glm_reviewed_contribution.png", [],
                     f"{role} reviewed GLM crop-level contribution RED (no character bbox)",
                     crop_boxes=glm_review_boxes)
        save_overlay(frame, OUTPUT / f"{role.lower()}_cross_verified_increment.png", [],
                     f"{role} cross-read: no reviewed NEW character beyond C3")
    print("Created spatial, recognition and preprocessing review artifacts.")


if __name__ == "__main__":
    build_report()
