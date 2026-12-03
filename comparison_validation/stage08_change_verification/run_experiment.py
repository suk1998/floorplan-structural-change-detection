"""Run conservative Stage 08 verification against the fixed, actual PDF pair."""

import collections
import hashlib
import json
import math
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_geometry.stage06_geometry_probe import REFERENCE_PATH, TARGET_PATH
from comparison_validation.stage06_native_pdf.run_native_pdf import memory_peak
from comparison_validation.stage06_text_change.run_experiment import read, validate_inputs
from comparison_validation.stage06_text_change.text_change import local_visual_masks
from comparison_validation.stage07_evidence_fusion.integrated_runner import run_from_frames
from floorplan_change.change_verification import (
    assess_change, assess_sameness, consolidate, integrity_check, select_reobservations, stable_key,
    verify_events,
)

OUT = Path(__file__).resolve().parent
PRIOR = ROOT / "comparison_validation" / "stage07_evidence_fusion"
CV = ROOT / "comparison_validation"


def write(name, payload):
    (OUT / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def local_reobserve(selected, by_id, alignment, target):
    records, cache = [], {}
    for request in selected:
        item = by_id[request["evidence_id"]]
        box = item["comparison_geometry"]["bbox"]
        x1 = max(0, math.floor(box[0]) - 4)
        y1 = max(0, math.floor(box[1]) - 4)
        x2 = min(target.width, math.ceil(box[2]) + 4)
        y2 = min(target.height, math.ceil(box[3]) + 4)
        coverage = alignment.comparable_mask[y1:y2, x1:x2]
        row = {**request, "comparison_bbox": [x1, y1, x2, y2],
               "method": "STAGE06_LOCAL_VISUAL_MASKS", "padding_pixels": 4}
        if not coverage.size or not coverage.all():
            records.append({**row, "status": "NOT_COMPARABLE", "reason": "INCOMPLETE_COMPARABLE_MASK"})
            continue
        left = alignment.aligned_reference[y1:y2, x1:x2]
        right = target.image[y1:y2, x1:x2]
        digest = hashlib.sha256(left.tobytes() + right.tobytes() + coverage.tobytes()).hexdigest()
        key = stable_key("STAGE06_LOCAL_VISUAL_MASKS", left.shape, digest)
        if key in cache:
            result = cache[key]
            cached = True
        else:
            masks = local_visual_masks(left, right, coverage)
            result = {name: {"added": int(a.sum()), "removed": int(b.sum())}
                      for name, (a, b) in masks.items()}
            cache[key] = result
            cached = False
        residual = sum(v["added"] + v["removed"] for v in result.values())
        records.append({**row, "status": "COMPLETED", "cache_key": key, "cached": cached,
                        "counts": result, "residual_pixels": residual,
                        "interpretation": "RESIDUAL_NOT_INDEPENDENT_PROOF_OF_CHANGE"})
    return records, len(cache)


def comparable(item, mask):
    geo = item["comparison_geometry"]
    if geo["status"] == "UNAVAILABLE":
        return False
    x1, y1, x2, y2 = geo["bbox"]
    h, w = mask.shape
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        return False
    left, top, right, bottom = math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)
    return left < right and top < bottom and bool(mask[top:bottom, left:right].all())


def font(size):
    return ImageFont.truetype("C:\\Windows\\Fonts\\malgun.ttf", size)


def overlay(ref, target, events, by_id, filename, title):
    images = [Image.fromarray(frame.image[:, :, ::-1].copy()) for frame in (ref, target)]
    for event in events:
        for eid in event["source_evidence_ids"]:
            item = by_id[eid]
            for image, role, color in zip(images, ("reference", "target"), ("blue", "red")):
                geo = item[role + "_geometry"]
                if geo["status"] == "UNAVAILABLE":
                    continue
                draw = ImageDraw.Draw(image)
                x1, y1, x2, y2 = geo["bbox"]
                if geo["status"] == "PROJECTED":
                    for x in range(int(x1), int(x2), 8):
                        draw.line((x, y1, min(x + 4, x2), y1), fill=color)
                        draw.line((x, y2, min(x + 4, x2), y2), fill=color)
                    for y in range(int(y1), int(y2), 8):
                        draw.line((x1, y, x1, min(y + 4, y2)), fill=color)
                        draw.line((x2, y, x2, min(y + 4, y2)), fill=color)
                else:
                    draw.rectangle((x1, y1, x2, y2), outline=color, width=1)
    canvas = Image.new("RGB", (images[0].width + images[1].width,
                                max(im.height for im in images) + 60), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 3), title, font=font(18), fill="black")
    draw.text((8, 30), "파랑: Reference / 빨강: Target / 점선: 투영 / 박스는 객체 형상이 아님",
              font=font(15), fill="black")
    canvas.paste(images[0], (0, 60))
    canvas.paste(images[1], (images[0].width, 60))
    canvas.save(OUT / filename)


def case_sheets(ref, target, events, by_id):
    review = read(CV / "stage06_native_pdf" / "gt_event_visual_review.json")
    results = []
    images = {"REFERENCE": Image.fromarray(ref.image[:, :, ::-1].copy()),
              "TARGET": Image.fromarray(target.image[:, :, ::-1].copy())}
    for case in review["cases"]:
        box = case["target_review_window"]
        nearby = []
        for event in events:
            if any(by_id[e]["comparison_geometry"]["status"] != "UNAVAILABLE" and
                   overlap(box, by_id[e]["comparison_geometry"]["bbox"])
                   for e in event["source_evidence_ids"]):
                nearby.append(event)
        results.append({"gt_number": case["gt_number"], "event_ids_near_window": [
            e["event_id"] for e in nearby], "event_match": "NOT_EVALUATED",
            "target_review_window_fraction_in_requested_roi": case["target_review_window_fraction_in_requested_roi"]})
        panels = []
        for role, window in (("REFERENCE", case["reference_review_window"]), ("TARGET", box)):
            crop = images[role].crop(tuple(window)).resize(
                ((window[2] - window[0]) * 4, (window[3] - window[1]) * 4), Image.Resampling.NEAREST)
            original = crop.copy()
            draw = ImageDraw.Draw(crop)
            for event in nearby:
                for eid in event["source_evidence_ids"]:
                    geo = by_id[eid][role.lower() + "_geometry"]
                    if geo["status"] == "UNAVAILABLE" or not overlap(window, geo["bbox"]):
                        continue
                    x1, y1, x2, y2 = geo["bbox"]
                    draw.rectangle(((x1-window[0])*4, (y1-window[1])*4,
                                    (x2-window[0])*4, (y2-window[1])*4),
                                   outline="blue" if role == "REFERENCE" else "red", width=2)
                    if geo["status"] == "PROJECTED":
                        draw.text((max(0, (x1-window[0])*4), max(0, (y1-window[1])*4)),
                                  "?", font=font(12), fill="blue" if role == "REFERENCE" else "red")
            panels.append((original, crop))
        w = max(p[0].width for p in panels)
        h = max(p[0].height for p in panels)
        canvas = Image.new("RGB", (2*w, 2*h+110), "white")
        d = ImageDraw.Draw(canvas)
        d.text((5, 5), f"#{case['gt_number']:02d} 근사 창 / REVIEW / 창 중첩은 사건 적중 아님",
               font=font(18), fill="black")
        d.text((5, 35), "REFERENCE", font=font(16), fill="blue")
        d.text((w+5, 35), "TARGET", font=font(16), fill="red")
        for i, (original, marked) in enumerate(panels):
            canvas.paste(original, (i*w, 65))
            canvas.paste(marked, (i*w, h+105))
        d.text((5, h+72), "주변 후보 / ? = 투영 위치", font=font(15), fill="black")
        canvas.save(OUT / f"case_{case['gt_number']:02d}.png")
    return results


def small_change_sheet(ref, target, observations, by_id):
    rows = [r for r in observations if r["category"] == "SMALL_SUPPRESSED"]
    canvas = Image.new("RGB", (1100, 60 + 120 * max(1, len(rows))), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), "억제된 작은 영역 재관찰 / 검토용, 복구 확정 아님", font=font(18), fill="black")
    images = [Image.fromarray(frame.image[:, :, ::-1].copy()) for frame in (ref, target)]
    for index, row in enumerate(rows):
        y = 60 + index * 120
        item = by_id[row["evidence_id"]]
        for side, (image, role, color) in enumerate(zip(images, ("reference", "target"), ("blue", "red"))):
            geo = item[role + "_geometry"]
            box = geo["bbox"]
            if box is None:
                continue
            x1, y1, x2, y2 = box
            window = (max(0, math.floor(x1)-12), max(0, math.floor(y1)-12),
                      min(image.width, math.ceil(x2)+12), min(image.height, math.ceil(y2)+12))
            crop = image.crop(window)
            scale = min(420 / crop.width, 90 / crop.height, 4)
            crop = crop.resize((max(1, round(crop.width * scale)),
                                max(1, round(crop.height * scale))), Image.Resampling.NEAREST)
            crop_draw = ImageDraw.Draw(crop)
            coords = ((x1-window[0])*scale, (y1-window[1])*scale,
                      (x2-window[0])*scale, (y2-window[1])*scale)
            crop_draw.rectangle(coords, outline=color, width=1)
            image_x = 200 + side * 445
            canvas.paste(crop, (image_x, y + 20))
            d = ImageDraw.Draw(canvas)
            d.text((image_x, y), role.upper() + (" ?" if geo["status"] == "PROJECTED" else ""),
                   fill=color, font=font(13))
        draw.text((8, y), row["evidence_id"], fill="black", font=font(12))
        draw.text((8, y + 22), row["status"], fill="black", font=font(12))
        draw.text((8, y + 44), "미검증", fill="black", font=font(12))
    canvas.save(OUT / "small_change_review.png")


def main():
    started = time.perf_counter()
    ref, target, raster, cfg, _, baseline = validate_inputs()
    alignment = raster["alignment_result"]
    prior = read(PRIOR / "unified_evidence.json")["evidence"]
    prior_events = read(PRIOR / "change_events.json")["events"]
    observations = []
    for model in ("ppocrv5", "ppocrv6"):
        observations.extend(read(PRIOR / (model + "_live_observations.json"))["observations"])
    live = run_from_frames(ref, target, cfg, observations,
                           native_pdf_paths=(REFERENCE_PATH, TARGET_PATH), raster_result=raster)
    native_ids = {word["observation_id"] for role in ("REFERENCE", "TARGET")
                  for word in live["native_report"]["words"][role]["words"]}
    original_by_id = integrity_check(prior, prior_events, reference=ref, target=target,
                                     transform_id=alignment.reference_to_target.transform_id,
                                     inverse_transform_id=alignment.target_to_reference.transform_id,
                                     native_observation_ids=native_ids)
    live_by_id = {e["evidence_id"]: e for e in live["fused"]["evidence"]}
    prior_base = {e["evidence_id"] for e in prior if e["source_algorithm"] != "PP_REOBSERVATION"}
    if set(live_by_id) != prior_base:
        raise RuntimeError("Regenerated PDF evidence IDs differ from Stage 07.")
    for eid in prior_base:
        if live_by_id[eid] != original_by_id[eid]:
            raise RuntimeError(f"Regenerated evidence differs from Stage 07: {eid}")
    sameness = {eid: (assess_sameness(item) if comparable(item, alignment.comparable_mask) else
                      {"status": "NOT_COMPARABLE", "reason_codes": ["INCOMPLETE_COMPARABLE_MASK"]})
                for eid, item in original_by_id.items()}
    selected, unselected = select_reobservations(prior, per_category=8)
    observations8, calls = local_reobserve(selected, original_by_id, alignment, target)
    local_by_id = {r["evidence_id"]: r for r in observations8}
    recognition_by_parent = collections.defaultdict(list)
    for item in prior:
        if item["source_algorithm"] != "PP_REOBSERVATION":
            continue
        obs = item["observations"]
        recognition_by_parent[item["source_observation_ids"][0]].append({
            "evidence_id": item["evidence_id"], "engine": obs["engine"],
            "input_role": obs["input_role"], "raw_text": obs["recognition"]["raw_text"]})
    assessments = {eid: assess_change(item, sameness[eid], local_by_id.get(eid),
                                       recognition_context=recognition_by_parent[eid])
                   for eid, item in original_by_id.items()}
    consolidated, mapping = consolidate(prior_events, original_by_id)
    consolidated = verify_events(consolidated, assessments)
    audit = []
    event_for_evidence = {eid: event["event_id"] for event in prior_events for eid in event["source_evidence_ids"]}
    event_status = {event["event_id"]: event["verification_status"] for event in consolidated}
    for item in prior:
        eid = item["evidence_id"]
        old_event = event_for_evidence.get(eid)
        representative = mapping.get(old_event)
        status = ("MERGED" if old_event and representative != old_event else
                  "NOT_COMPARABLE" if old_event and event_status[representative] == "NOT_COMPARABLE" else
                  "EXCLUDED_WITH_EVIDENCE" if old_event and event_status[representative] == "EXCLUDED" else
                  "REVIEW" if old_event and event_status[representative] == "REVIEW" else
                  "NOT_COMPARABLE" if not old_event and assessments[eid]["status"] == "NOT_COMPARABLE" else
                  "RETAINED")
        audit.append({"evidence_id": eid, "status": status, "original_event_id": old_event,
                      "representative_event_id": representative})
    if len(audit) != len(prior) or len({a["evidence_id"] for a in audit}) != len(prior):
        raise RuntimeError("Evidence preservation audit is incomplete.")
    statuses = collections.Counter(e["verification_status"] for e in consolidated)
    cases = case_sheets(ref, target, consolidated, original_by_id)
    overlay(ref, target, prior_events, original_by_id, "stage07_events.png", "Stage 07 전체 잠정 Event / REVIEW")
    overlay(ref, target, consolidated, original_by_id, "stage08_events.png", "Stage 08 검증 결과 / REVIEW")
    overlay(ref, target, [e for e in consolidated if e["verification_status"] == "CONFIRMED"],
            original_by_id, "confirmed.png", "CONFIRMED / 검증된 사건 없음")
    overlay(ref, target, [e for e in consolidated if e["verification_status"] in ("CONFIRMED", "REVIEW")],
            original_by_id, "confirmed_and_review.png", "CONFIRMED + REVIEW / 미검증 후보 포함")
    overlay(ref, target, [e for e in consolidated if e["verification_status"] == "EXCLUDED"],
            original_by_id, "excluded.png", "EXCLUDED / 객관적으로 제외된 후보 없음")
    overlay(ref, target, prior_events, original_by_id, "consolidation_before.png", "중복 통합 전 / 확정 변경 아님")
    overlay(ref, target, consolidated, original_by_id, "consolidation_after.png", "중복 통합 후 / 확정 변경 아님")
    small_change_sheet(ref, target, observations8, original_by_id)
    write("sameness_verification.json", {"assessments": sameness})
    write("change_verification.json", {"assessments": assessments, "cases": cases})
    write("reobservation_verification.json", {"selection_per_category": 8, "selected": observations8,
          "unselected": unselected, "unique_calls": calls, "termination": "CATEGORY_BUDGET"})
    write("event_consolidation.json", {"original_to_representative": mapping,
          "merged_count": len(prior_events) - len(consolidated),
          "method": "EXACT_T1_OBSERVATION_PAIR_AND_BEFORE_AFTER_NOT_SPATIAL_OVERLAP"})
    write("verified_change_events.json", {"events": [e for e in consolidated if e["verification_status"] == "CONFIRMED"]})
    write("review_change_events.json", {"events": [e for e in consolidated if e["verification_status"] in ("REVIEW", "NOT_COMPARABLE")]})
    write("excluded_candidates.json", {"events": [e for e in consolidated if e["verification_status"] == "EXCLUDED"]})
    write("detection_preservation_report.json", {
        "original_evidence_count": len(prior), "original_event_count": len(prior_events),
        "stage08_event_count": len(consolidated), "statuses": dict(statuses),
        "merged_event_count": len(prior_events)-len(consolidated), "evidence_audit": audit,
        "additional_local_observations": len(observations8), "missing_evidence": [],
        "raster_baseline": baseline,
        "input_mode": "LIVE_PDF_RASTER_T1_T2_V3_WITH_PRIOR_ACTUAL_PP_OCR_AND_STAGE07_REOBSERVATION_REPLAY",
        "event_detection_metrics": "NOT_EVALUATED"})
    write("execution_cost_report.json", {"total_seconds": time.perf_counter()-started,
          "peak_process_working_set_bytes": memory_peak(), "new_local_calls": calls,
          "existing_ocr": "REUSED_PRIOR_ACTUAL_CPU_INFERENCE", "new_ocr_calls": 0,
          "cuda": "NO_GPU_REQUESTED"})
    print("Stage 08", len(prior), len(prior_events), len(consolidated), dict(statuses),
          "local", len(observations8), "calls", calls, flush=True)


if __name__ == "__main__":
    main()
