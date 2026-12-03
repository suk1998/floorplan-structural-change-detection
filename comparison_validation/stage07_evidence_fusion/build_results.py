"""Reproduce the fixed Stage 07 experiment without using GT for candidate generation."""

import collections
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
from comparison_validation.stage07_evidence_fusion.integrated_runner import (
    location, projected_box, record, run_from_inputs, unavailable,
)
from floorplan_change.evidence_fusion import fuse_evidence, possible_relationships

OUT = Path(__file__).resolve().parent
CV = ROOT / "comparison_validation"


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def optional_replay(ref, target, alignment):
    sources = {
        "L": (CV / "stage06_lsd" / "lsd_evidence.json", ("report", "candidate_evidence")),
        "G0": (CV / "stage06_geometry" / "geometry_evidence.json", ("report", "geometry_candidates")),
        "G1": (CV / "stage06_geometry" / "shape_comparison" / "geometry_shape_evidence.json", ("candidates",)),
        "V1": (CV / "stage06_native_pdf" / "v1_geometry_change_evidence.json", ("candidates",)),
    }
    results = []
    for algorithm, (path, keys) in sources.items():
        payload = read(path)
        for key in keys:
            payload = payload[key]
        for candidate in payload:
            ref_geometry = unavailable(ref, "NATIVE_GEOMETRY_NOT_RECONSTRUCTED")
            target_geometry = unavailable(target, "NATIVE_GEOMETRY_NOT_RECONSTRUCTED")
            source_ids = []
            if algorithm == "L":
                geometries = candidate["geometry_target_native"]
                points = [p for geometry in geometries for p in geometry["points_target_edge"]]
                x, y = zip(*points)
                bbox = [min(x), min(y), max(x), max(y)]
                if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
                    bbox = None
                source_ids = candidate["reference_observation_ids"] + candidate["target_observation_ids"]
            elif algorithm == "G0":
                bbox = candidate["bbox_xyxy_edge"]
                source_ids = candidate["parent_evidence_ids"]
            elif algorithm == "G1":
                a, b = candidate["reference_bbox_xyxy_target_edge"], candidate["target_bbox_xyxy_edge"]
                bbox = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                source_ids = [candidate["reference_evidence_id"], candidate["target_evidence_id"]]
            else:
                bbox = candidate["comparison_bbox"]
                source_ids = candidate["source_observation_ids"]
            if bbox is not None:
                if algorithm in ("G1",) or (algorithm == "V1" and candidate["source_role"] == "REFERENCE") or (
                        algorithm == "G0" and candidate["relation_hypothesis"] == "REMOVED_GEOMETRY_REGION"):
                    ref_geometry = location(ref, projected_box(bbox, alignment.target_to_reference),
                                            "PROJECTED", alignment.target_to_reference.transform_id)
                if algorithm == "G1":
                    target_geometry = location(target, candidate["target_bbox_xyxy_edge"], "OBSERVED")
                elif algorithm == "V1" and candidate["source_role"] == "TARGET":
                    target_geometry = location(target, bbox, "OBSERVED")
                elif algorithm == "G0" and candidate["relation_hypothesis"] == "ADDED_GEOMETRY_REGION":
                    target_geometry = location(target, bbox, "OBSERVED")
            results.append(record(
                algorithm + ":" + candidate["candidate_id"], algorithm, ref, target, alignment, bbox,
                source_ids, {"before": None, "after": None, "original_candidate": candidate},
                reference_geometry=ref_geometry, target_geometry=target_geometry,
                coverage="STAGE06_FROZEN_EVIDENCE_REPLAY", reasons=["REPLAY_REVIEW_ONLY"]))
            results[-1]["lineage"]["source_evidence_file"] = str(path.relative_to(ROOT))
    return results


def font(size):
    return ImageFont.truetype("C:\\Windows\\Fonts\\malgun.ttf", size)


def save_event_overlay(ref, target, events, by_id):
    reference = Image.fromarray(ref.image[:, :, ::-1].copy())
    target_image = Image.fromarray(target.image[:, :, ::-1].copy())
    ref_draw, tgt_draw = ImageDraw.Draw(reference), ImageDraw.Draw(target_image)
    small = font(12)
    index = {}
    for number, event in enumerate(events, 1):
        index[str(number)] = event["event_id"]
        for key in event["source_evidence_ids"]:
            item = by_id[key]
            for draw, role, color in ((ref_draw, "reference", "blue"), (tgt_draw, "target", "red")):
                geo = item[role + "_geometry"]
                if geo["status"] == "UNAVAILABLE":
                    continue
                x1, y1, x2, y2 = geo["bbox"]
                draw.rectangle((x1, y1, x2, y2), outline=color, width=1)
                draw.text((x1, y1), str(number) + ("?" if geo["status"] == "PROJECTED" else ""),
                          fill=color, font=small)
    canvas = Image.new("RGB", (reference.width + target_image.width, max(reference.height, target_image.height) + 60), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 5), "REVIEW 이벤트 가설 — 번호는 확정 변경이 아님. ? 는 투영 위치", fill="black", font=font(19))
    draw.text((10, 30), "REFERENCE: blue", fill="blue", font=font(16))
    draw.text((reference.width + 10, 30), "TARGET: red", fill="red", font=font(16))
    canvas.paste(reference, (0, 60))
    canvas.paste(target_image, (reference.width, 60))
    canvas.save(OUT / "change_events_paired.png")
    return index


def save_evidence_overlay(ref, target, alignment, items, name, title):
    images = [Image.fromarray(frame.image[:, :, ::-1].copy()) for frame in (ref, target)]
    draws = [ImageDraw.Draw(image) for image in images]

    def rectangle(draw, box, color, projected):
        x1, y1, x2, y2 = box
        if not projected:
            draw.rectangle((x1, y1, x2, y2), outline=color, width=1)
            return
        for start in range(int(x1), int(x2), 8):
            draw.line((start, y1, min(start + 4, x2), y1), fill=color)
            draw.line((start, y2, min(start + 4, x2), y2), fill=color)
        for start in range(int(y1), int(y2), 8):
            draw.line((x1, start, x1, min(start + 4, y2)), fill=color)
            draw.line((x2, start, x2, min(start + 4, y2)), fill=color)

    for item in items:
        for draw, role, color in zip(draws, ("reference", "target"), ("blue", "red")):
            geo = item[role + "_geometry"]
            if geo["status"] != "UNAVAILABLE":
                rectangle(draw, geo["bbox"], color, geo["status"] == "PROJECTED")
        if item["source_algorithm"] == "PP_REOBSERVATION":
            box = item["comparison_geometry"]["bbox"]
            rectangle(draws[1], box, "darkorange", True)
            rectangle(draws[0], projected_box(box, alignment.target_to_reference), "darkorange", True)
    canvas = Image.new("RGB", (sum(image.width for image in images),
                                max(image.height for image in images) + 60), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 4), title, fill="black", font=font(18))
    draw.text((10, 30), "파랑: Reference / 빨강: Target / 점선: 투영 / 주황: 재판독 입력 Crop", fill="black", font=font(16))
    canvas.paste(images[0], (0, 60))
    canvas.paste(images[1], (images[0].width, 60))
    canvas.save(OUT / name)


def case_images(ref, target, fused, event_index):
    review = read(CV / "stage06_native_pdf" / "gt_event_visual_review.json")
    by_id = {item["evidence_id"]: item for item in fused["evidence"]}
    event_by_evidence = {eid: event for event in fused["events"] for eid in event["source_evidence_ids"]}
    event_numbers = {event_id: number for number, event_id in event_index.items()}
    frame_images = {"REFERENCE": Image.fromarray(ref.image[:, :, ::-1].copy()),
                    "TARGET": Image.fromarray(target.image[:, :, ::-1].copy())}
    cases = []
    for case in review["cases"]:
        box = case["target_review_window"]
        nearby = []
        for item in fused["evidence"]:
            if not item["event_eligible"] or item["comparison_geometry"]["status"] == "UNAVAILABLE":
                continue
            other = item["comparison_geometry"]["bbox"]
            if box[0] < other[2] and other[0] < box[2] and box[1] < other[3] and other[1] < box[3]:
                nearby.append(item["evidence_id"])
        cases.append({"gt_number": case["gt_number"], "review_window": box,
                      "candidate_ids_near_window_not_event_matches": nearby,
                      "nearby_evidence_counts_not_event_matches": dict(collections.Counter(
                          by_id[key]["source_algorithm"] for key in nearby)),
                      "event_ids_near_window_not_event_matches": sorted({
                          event_by_evidence[key]["event_id"] for key in nearby if key in event_by_evidence}),
                      "event_detection": "NOT_EVALUATED",
                      "target_review_window_fraction_in_requested_roi": case["target_review_window_fraction_in_requested_roi"]})
        panels, originals = [], []
        for role, window in (("REFERENCE", case["reference_review_window"]), ("TARGET", box)):
            crop = frame_images[role].crop(tuple(window))
            crop = crop.resize((crop.width * 4, crop.height * 4), Image.Resampling.NEAREST)
            originals.append(crop.copy())
            d = ImageDraw.Draw(crop)
            for key in nearby:
                geo = by_id[key][role.lower() + "_geometry"]
                if geo["status"] == "UNAVAILABLE":
                    continue
                x1, y1, x2, y2 = geo["bbox"]
                if not (window[0] < x2 and x1 < window[2] and window[1] < y2 and y1 < window[3]):
                    continue
                coords = ((x1 - window[0]) * 4, (y1 - window[1]) * 4,
                          (x2 - window[0]) * 4, (y2 - window[1]) * 4)
                color = "blue" if role == "REFERENCE" else "red"
                d.rectangle(coords, outline=color, width=2)
                number = event_numbers[event_by_evidence[key]["event_id"]]
                d.text((max(0, coords[0]), max(0, coords[1])),
                       number + ("?" if geo["status"] == "PROJECTED" else ""), fill=color, font=font(12))
            panels.append(crop)
        w, h = max(im.width for im in panels), max(im.height for im in panels)
        canvas = Image.new("RGB", (w * 2, h * 2 + 110), "white")
        d = ImageDraw.Draw(canvas)
        d.text((5, 5), f"#{case['gt_number']:02d} 기존 GT 근사 창 / REVIEW / 창 중첩은 사건 적중 아님", font=font(18), fill="black")
        d.text((5, 40), "REFERENCE", font=font(16), fill="blue")
        d.text((w + 5, 40), "TARGET", font=font(16), fill="red")
        canvas.paste(originals[0], (0, 75))
        canvas.paste(originals[1], (w, 75))
        d.text((5, h + 78), "근처 후보 마킹 / ? = 투영 위치", font=font(14), fill="black")
        canvas.paste(panels[0], (0, h + 105))
        canvas.paste(panels[1], (w, h + 105))
        canvas.save(OUT / f"case_{case['gt_number']:02d}_comparison.png")
    return cases


def main():
    overall = time.perf_counter()
    ref, target, _, cfg, _, baseline = validate_inputs()
    old_obs = []
    live_cost = {}
    for engine in ("ppocrv5", "ppocrv6"):
        data = read(OUT / (engine + "_live_observations.json"))
        if data["baseline"] != baseline:
            raise ValueError(f"{engine} OCR baseline does not match the live pipeline.")
        old_obs.extend(data["observations"])
        live_cost[engine] = data["timing"]
    models = {}
    model_names = {"ppocrv5": "korean_PP-OCRv5_mobile_rec", "ppocrv6": "PP-OCRv6_medium_rec"}
    def recognize(engine, crop):
        from paddleocr import TextRecognition
        name = model_names[engine]
        model_dir = Path.home() / ".paddlex" / "official_models" / name
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Local model missing: {model_dir}")
        if engine not in models:
            models[engine] = TextRecognition(model_name=name, model_dir=str(model_dir),
                                             device="cpu", enable_mkldnn=False)
        result = models[engine].predict(crop, batch_size=1)
        if len(result) != 1:
            raise ValueError("Expected one recognition result.")
        payload = result[0].json["res"]
        return {"raw_text": payload["rec_text"], "score": float(payload["rec_score"]),
                "status": "UNVERIFIED_CROP_RECOGNITION"}

    def reuse_actual_observations(_ref, _target, _raster):
        return old_obs, {"mode": "PRIOR_ACTUAL_PP_OCR_OUTPUT_REUSED", "original_cost": live_cost}

    run = run_from_inputs(ref, target, cfg, reuse_actual_observations,
                          native_pdf_paths=(REFERENCE_PATH, TARGET_PATH),
                          reobserve=recognize, max_reobservation_calls=12)
    del models
    raster = run["raster"]
    np.savez_compressed(OUT / "raster_raw_masks.npz", raw_added=run["raw_added"], raw_removed=run["raw_removed"],
                        retained_added=raster["added_mask"] > 0, retained_removed=raster["removed_mask"] > 0,
                        comparable=raster["alignment_result"].comparable_mask)
    optional = optional_replay(ref, target, raster["alignment_result"])
    configs = {
        "A": run["raster_items"] + run["suppressed_items"],
        "B": run["raster_items"] + run["suppressed_items"] + run["raw_ocr_items"] + run["text_items"],
        "C": run["raster_items"] + run["suppressed_items"] + run["raw_ocr_items"] + run["text_items"] + run["visual_items"] + run["native_items"],
    }
    configs["D"] = configs["C"] + optional
    configs["E"] = configs["C"] + run["reobservation_items"]
    comparisons = {}
    final = run["fused"]
    for name in ("A", "B", "C", "D", "E"):
        started = time.perf_counter()
        if name == "E":
            fused = final
        else:
            relations = possible_relationships(configs[name])
            fused = fuse_evidence(configs[name], relations)
        counts = collections.Counter(item["source_algorithm"] for item in fused["evidence"])
        comparisons[name] = {
            "evidence_count": len(fused["evidence"]), "evidence_by_algorithm": dict(counts),
            "relationship_count": len(fused["relationships"]), "event_hypothesis_count": len(fused["events"]),
            "fusion_seconds": (time.perf_counter() - started) if name != "E" else None,
            "event_precision_recall_increment": "NOT_EVALUATED",
            "input_mode": ("LIVE_PDF_RASTER_ONLY" if name == "A" else
                           "LIVE_PDF_PP_OCR_FROM_PRIOR_REAL_EXECUTION" +
                           ("_PLUS_FROZEN_OPTIONAL_REPLAY" if name == "D" else "")),
        }
    evidence_ids = {item["evidence_id"] for item in final["evidence"]}
    expected_ids = {item["evidence_id"] for item in configs["E"]}
    if evidence_ids != expected_ids:
        raise RuntimeError("Evidence was lost during fusion.")
    by_id = {item["evidence_id"]: item for item in final["evidence"]}
    event_index = save_event_overlay(ref, target, final["events"], by_id)
    cases = case_images(ref, target, final, event_index)
    alignment = raster["alignment_result"]
    for algorithm in ("R", "R_SUPPRESSED", "ppocrv5", "ppocrv6", "T1", "T2-A", "T2-B", "T2-C", "V3",
                      "L", "G0", "G1", "V1"):
        items = [item for item in configs["D"] if item["source_algorithm"] == algorithm]
        save_evidence_overlay(ref, target, alignment, items, "independent_" + algorithm + ".png",
                              algorithm + " 독립 근거 / 박스는 확정 변경이 아님")
    save_evidence_overlay(ref, target, alignment, configs["C"], "integration_before_reobservation.png",
                          "Raster + OCR + T2 + V3 / 재관찰 전 / 검토용")
    save_evidence_overlay(ref, target, alignment, configs["E"], "integration_after_reobservation.png",
                          "재관찰 후 / 주황 점선은 입력 Crop, 검출 문자 위치 아님")
    write("unified_evidence.json", {"status": "REVIEW_ONLY", "evidence": final["evidence"],
                                   "optional_geometry_replay": optional,
                                   "native_text_observations": run["native_report"]})
    write("evidence_relationships.json", {"relationships": final["relationships"]})
    write("reobservation_report.json", run["reobservation"])
    write("change_events.json", {"events": final["events"], "display_number_to_event_id": event_index})
    write("fusion_comparison_report.json", {"configurations": comparisons, "cases": cases,
          "limitations": ["Spatial overlap is a review relation, not evidence of same event.",
                          "No GT used for candidates or reobservation; cases evaluated afterward.",
                          "Task 06 and Stage 06 native experiment remain PARTIAL."]})
    write("evidence_preservation_report.json", {
        "original_ocr_observations": len(old_obs), "preserved_ocr_evidence": len(run["raw_ocr_items"]),
        "raster_retained": len(run["raster_items"]), "raster_suppressed": len(run["suppressed_items"]),
        "expected_evidence": len(expected_ids), "actual_evidence": len(evidence_ids),
        "lost_evidence_ids": sorted(expected_ids - evidence_ids),
        "raster_baseline": baseline,
        "raw_and_retained_masks": "raster_raw_masks.npz",
        "note": "Suppressed raw Raster evidence is retained as non-event evidence; this does not change Raster output."})
    write("execution_cost_report.json", {
        "stage07_fusion_and_reobservation_seconds": run["elapsed_seconds"],
        "report_total_seconds_excluding_live_ocr": time.perf_counter() - overall,
        "live_ppocr_cost": live_cost, "reobservation_new_calls": run["reobservation"]["calls"],
        "peak_process_working_set_bytes": memory_peak(), "cuda": "disabled for this execution",
        "warning": "Different configurations reuse observations and the timing scopes are not comparable end-to-end."})
    print("Completed Stage 07: ", json.dumps(comparisons, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
