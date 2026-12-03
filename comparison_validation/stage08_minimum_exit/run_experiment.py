"""One bounded Stage 08 minimum-exit validation on the frozen PDF pair."""

import collections
import hashlib
import json
import sys
import time
from pathlib import Path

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
from comparison_validation.stage08_change_verification.run_experiment import comparable
from floorplan_change.change_verification import integrity_check
from floorplan_change.cooperative_observation import bounds, context_measurement, spatial_overlap
from floorplan_change.minimum_exit import (
    assess_physical, classify_blockers, review_regions, suppressed_hypothesis,
)

OUT = Path(__file__).resolve().parent
PRIOR = ROOT / "comparison_validation" / "stage07_evidence_fusion"
TASK07 = ROOT / "comparison_validation" / "stage08_supplement_2" / "task08-7" / "change_events.json"
PRIOR_DECISIONS = TASK07.parent / "decision_trace.json"
GT = ROOT / "comparison_validation" / "stage06_native_pdf" / "gt_event_visual_review.json"


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(items):
    groups = collections.defaultdict(list)
    for item in items:
        if item["comparison_geometry"]["status"] == "UNAVAILABLE":
            continue
        algorithm, obs = item["source_algorithm"], item["observations"]
        if algorithm == "R":
            category = "RASTER_RETAINED"
        elif algorithm == "R_SUPPRESSED":
            category = "RASTER_SUPPRESSED"
        elif algorithm == "T1" and str(obs.get("text_relation", "")).startswith("UNMATCHED_"):
            category = "OCR_UNMATCHED"
        elif algorithm == "T1" and obs.get("correspondence"):
            category = "OCR_CORRESPONDENCE_UNCERTAIN"
        else:
            continue
        groups[category].append(item["evidence_id"])
    chosen, skipped = [], []
    for category, ids in sorted(groups.items()):
        for index, identifier in enumerate(sorted(ids)):
            row = {"source_evidence_id": identifier, "category": category,
                   "priority": "CATEGORY_THEN_EVIDENCE_ID; NO_GT"}
            (chosen if index < 3 else skipped).append(row if index < 3 else
                                                        {**row, "status": "NOT_PROCESSED_BUDGET"})
    return chosen, skipped


def crop_image(image, box, path):
    x1, y1, x2, y2 = box
    if x1 >= x2 or y1 >= y2:
        raise ValueError(f"Empty crop: {path}")
    Image.fromarray(image[y1:y2, x1:x2, ::-1].copy()).save(OUT / path)


def observe(row, item, ref, target, alignment, related):
    box = item["comparison_geometry"]["bbox"]
    x1, y1, x2, y2 = bounds(box, target.width, target.height, 4)
    cx1, cy1, cx2, cy2 = bounds(box, target.width, target.height, 24)
    reference_box = bounds(projected_box([cx1, cy1, cx2, cy2], alignment.target_to_reference),
                           ref.width, ref.height)
    prefix = f"sample_{row['index']:02d}"
    ref_name, target_name, aligned_name = prefix + "_reference.png", prefix + "_target.png", prefix + "_aligned.png"
    mask_name = prefix + "_masks.npz"
    crop_image(ref.image, reference_box, ref_name)
    crop_image(target.image, [cx1, cy1, cx2, cy2], target_name)
    crop_image(alignment.aligned_reference, [cx1, cy1, cx2, cy2], aligned_name)
    coverage = alignment.comparable_mask[y1:y2, x1:x2]
    masks = {}
    if coverage.size and coverage.all():
        masks = local_visual_masks(alignment.aligned_reference[y1:y2, x1:x2],
                                   target.image[y1:y2, x1:x2], coverage)
    arrays = {"comparable": coverage}
    for key, (added, removed) in masks.items():
        arrays[key + "_added"] = added
        arrays[key + "_removed"] = removed
    np.savez_compressed(OUT / mask_name, **arrays)
    if masks:
        added, removed = masks["T2_A"]
        visual = np.full((*added.shape, 3), 255, dtype=np.uint8)
        visual[added] = [255, 0, 0]
        visual[removed] = [0, 0, 255]
        visual[added & removed] = [180, 0, 180]
        difference = Image.fromarray(visual)
    else:
        difference = Image.new("RGB", (max(1, x2-x1), max(1, y2-y1)), "white")
    panels = [Image.open(OUT / name).copy() for name in (ref_name, target_name, aligned_name)] + [difference]
    widths = [max(panel.width, 200) for panel in panels]
    sheet = Image.new("RGB", (sum(widths) + 40, max(p.height for p in panels) + 100), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:\\Windows\\Fonts\\malgun.ttf", 15)
    display_status = "REVIEW" if masks else "NOT_COMPARABLE"
    draw.text((8, 4), f"#{row['index']:02d} {row['category']} / {display_status} / 원본 배율",
              font=font, fill="black")
    draw.text((8, 26), "점선/투영 문맥은 객체 관측이 아님. T2-A: 빨강 추가, 파랑 제거; 잔차는 확정 아님",
              font=font, fill="black")
    x = 5
    labels = ("Reference 원본", "Target 원본", "정합 Reference",
              "T2-A 비교 범위" if masks else "비교 불가 / T2 미실행")
    for label, panel, width in zip(labels,
                                   panels, widths):
        draw.text((x, 50), label, font=font, fill="black")
        sheet.paste(panel, (x, 75))
        x += width + 10
    sheet.save(OUT / (prefix + "_comparison.png"))
    counts = {key: {"added": int(a.sum()), "removed": int(b.sum())}
              for key, (a, b) in masks.items()}
    physical = {
        **row, "status": "COMPLETED" if masks else "NOT_COMPARABLE",
        "reference_crop": ref_name, "reference_crop_geometry": "PROJECTED_CONTEXT_NOT_OBJECT",
        "reference_context_bbox_native": reference_box, "target_crop": target_name,
        "target_context_bbox_native": [cx1, cy1, cx2, cy2],
        "aligned_reference_crop": aligned_name, "comparison_mask": mask_name,
        "mask_bbox_comparison": [x1, y1, x2, y2], "change_bbox_comparison": box,
        "reference_geometry": item["reference_geometry"], "target_geometry": item["target_geometry"],
        "source_observation_ids": item["source_observation_ids"], "lineage": item["lineage"],
        "counts": counts, "residual_pixels": sum(v["added"] + v["removed"] for v in counts.values()),
        "context": context_measurement(alignment.aligned_reference, target.image,
                                       alignment.comparable_mask, box),
        "method": "EXISTING_STAGE06_T2_A_B_C_AND_STAGE08_CONTEXT",
        "recognition_status": "NOT_REQUIRED", "prior_recognition_not_ground_truth": related,
        "limitation": "SAME_INPUT_RESIDUALS_NOT_INDEPENDENT_PROOF; NO_LOCAL_ALIGNMENT",
    }
    return physical, assess_physical(item, physical)


def render(ref, target, events, by_id, filename, title, suppressed=()):
    images = [Image.fromarray(frame.image[:, :, ::-1].copy()) for frame in (ref, target)]
    for event in events:
        for identifier in event["source_evidence_ids"]:
            item = by_id[identifier]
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
    for item in suppressed:
        for image, role in zip(images, ("reference", "target")):
            geo = item[role + "_geometry"]
            if geo["status"] != "UNAVAILABLE":
                ImageDraw.Draw(image).rectangle(geo["bbox"], outline="magenta", width=2)
    canvas = Image.new("RGB", (images[0].width + images[1].width,
                               max(im.height for im in images) + 60), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:\\Windows\\Fonts\\malgun.ttf", 17)
    draw.text((8, 3), title, font=font, fill="black")
    legend = "파랑 Reference / 빨강 Target / 점선 투영 / 상자는 객체 형상이 아님"
    if suppressed:
        legend += " / 자홍: 억제 근거 (미승격, Reference 투영)"
    draw.text((8, 29), legend, font=font, fill="black")
    canvas.paste(images[0], (0, 60))
    canvas.paste(images[1], (images[0].width, 60))
    canvas.save(OUT / filename)


def case_sheet(case, nearby, by_id, panels, raw_count, retained_count):
    marked = [panel.copy() for panel in panels]
    for event in nearby:
        for eid in event["source_evidence_ids"]:
            item = by_id[eid]
            for image, role, window, color in zip(
                    marked, ("reference", "target"),
                    (case["reference_review_window"], case["target_review_window"]), ("blue", "red")):
                geo = item[role + "_geometry"]
                if geo["status"] == "UNAVAILABLE" or not spatial_overlap(window, geo["bbox"]):
                    continue
                x1, y1, x2, y2 = geo["bbox"]
                box = [x1-window[0], y1-window[1], x2-window[0], y2-window[1]]
                draw = ImageDraw.Draw(image)
                if geo["status"] == "PROJECTED":
                    for x in range(int(box[0]), int(box[2]), 6):
                        draw.line((x, box[1], min(x + 3, box[2]), box[1]), fill=color)
                        draw.line((x, box[3], min(x + 3, box[2]), box[3]), fill=color)
                    for y in range(int(box[1]), int(box[3]), 6):
                        draw.line((box[0], y, box[0], min(y + 3, box[3])), fill=color)
                        draw.line((box[2], y, box[2], min(y + 3, box[3])), fill=color)
                else:
                    draw.rectangle(box, outline=color, width=1)
    width = max(1000, panels[0].width + panels[1].width + 30)
    panel_height = max(p.height for p in panels)
    canvas = Image.new("RGB", (width, 2 * panel_height + 145), "white")
    d = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:\\Windows\\Fonts\\malgun.ttf", 16)
    d.text((8, 5), f"#{case['gt_number']:02d} 기존 근사 창 / 자동 판단 이후 사후 검토",
           font=font, fill="black")
    d.text((8, 30), f"창 중첩 후보 {len(nearby)}개 / Raw {raw_count}px / Retained {retained_count}px",
           font=font, fill="black")
    d.text((8, 52), "원본 Reference / Target (확대 없음, 창 중첩은 사건 적중 아님)",
           font=font, fill="black")
    d.text((8, 98 + panel_height), "REVIEW 후보 / 파랑 Reference / 빨강 Target / 점선 투영",
           font=font, fill="black")
    for i, image in enumerate(panels):
        x = 8 if i == 0 else 18 + panels[0].width
        canvas.paste(image, (x, 78))
        canvas.paste(marked[i], (x, 125 + panel_height))
    canvas.save(OUT / f"case_{case['gt_number']:02d}.png")


def post_review(ref, target, events, by_id, live, raster):
    cases = read(GT)["cases"]
    results = []
    ref_image = Image.fromarray(ref.image[:, :, ::-1].copy())
    target_image = Image.fromarray(target.image[:, :, ::-1].copy())
    for case in cases:
        box = case["target_review_window"]
        nearby = [event for event in events if any(
            by_id[eid]["comparison_geometry"]["status"] != "UNAVAILABLE" and
            spatial_overlap(box, by_id[eid]["comparison_geometry"]["bbox"])
            for eid in event["source_evidence_ids"])]
        x1, y1, x2, y2 = box
        raw_count = int((live["raw_added"][y1:y2, x1:x2] | live["raw_removed"][y1:y2, x1:x2]).sum())
        retained_count = int(np.count_nonzero(raster["added_mask"][y1:y2, x1:x2] |
                                              raster["removed_mask"][y1:y2, x1:x2]))
        suppressed = [i["evidence_id"] for i in by_id.values()
                      if i["source_algorithm"] == "R_SUPPRESSED" and
                      spatial_overlap(box, i["comparison_geometry"]["bbox"])]
        results.append({"gt_number": case["gt_number"], "target_window": box,
                        "event_ids_with_window_overlap": [e["event_id"] for e in nearby],
                        "raster_raw_pixels_in_window": raw_count,
                        "raster_retained_pixels_in_window": retained_count,
                        "suppressed_bbox_overlap_ids": suppressed,
                        "target_review_window_fraction_in_requested_roi":
                            case["target_review_window_fraction_in_requested_roi"],
                        "actual_event_match": "NOT_EVALUATED",
                        "limitation": "APPROXIMATE_WINDOW_OVERLAP_IS_NOT_EVENT_MATCH"})
        panels = []
        for image, window in ((ref_image, case["reference_review_window"]), (target_image, box)):
            panels.append(image.crop(tuple(window)))
        case_sheet(case, nearby, by_id, panels, raw_count, retained_count)
    return results


def main():
    if (OUT / "execution_started.json").exists():
        raise RuntimeError("The single actual-PDF validation was already started; do not rerun it.")
    started = time.perf_counter()
    save("execution_started.json", {"status": "STARTED", "actual_pdf_validation_limit": 1})
    frozen = [PRIOR / "unified_evidence.json", PRIOR / "change_events.json", TASK07,
              PRIOR / "ppocrv5_live_observations.json", PRIOR / "ppocrv6_live_observations.json",
              PRIOR_DECISIONS]
    before_hashes = {str(p.relative_to(ROOT)): sha(p) for p in frozen}
    ref, target, raster, cfg, _, baseline = validate_inputs()
    alignment = raster["alignment_result"]
    evidence = read(frozen[0])["evidence"]
    original_events = read(frozen[1])["events"]
    events = read(TASK07)["events"]
    observations = []
    for path in frozen[3:5]:
        observations.extend(read(path)["observations"])
    live = run_from_frames(ref, target, cfg, observations,
                           native_pdf_paths=(REFERENCE_PATH, TARGET_PATH), raster_result=raster)
    native_ids = {word["observation_id"] for role in ("REFERENCE", "TARGET")
                  for word in live["native_report"]["words"][role]["words"]}
    by_id = integrity_check(evidence, original_events, reference=ref, target=target,
                            transform_id=alignment.reference_to_target.transform_id,
                            inverse_transform_id=alignment.target_to_reference.transform_id,
                            native_observation_ids=native_ids)
    live_by_id = {item["evidence_id"]: item for item in live["fused"]["evidence"]}
    prior_base = {item["evidence_id"] for item in evidence if item["source_algorithm"] != "PP_REOBSERVATION"}
    if set(live_by_id) != prior_base or any(live_by_id[eid] != by_id[eid] for eid in prior_base):
        raise RuntimeError("Live PDF-derived evidence differs from the frozen Stage 07 evidence.")
    originals = {event["event_id"]: event for event in original_events}
    if set(originals) != {event["event_id"] for event in events}:
        raise RuntimeError("Existing event IDs differ from Stage 07.")
    for event in events:
        old = originals[event["event_id"]]
        if any(old[key] != event[key] for key in ("source_evidence_ids", "reference_geometry", "target_geometry")):
            raise RuntimeError(f"Existing event lineage or geometry changed: {event['event_id']}")
    chosen, skipped = select(evidence)
    if len(chosen) > 12:
        raise RuntimeError("Observation budget exceeded.")
    prior_decisions = collections.defaultdict(list)
    for event in events:
        for decision in event.get("cooperative_decisions", []):
            prior_decisions[decision["source_evidence_id"]].append(decision)
    for item in evidence:
        if item["source_algorithm"] == "PP_REOBSERVATION":
            prior_decisions[item["source_observation_ids"][0]].append({
                "evidence_id": item["evidence_id"], "observations": item["observations"]})
    task05_decisions = collections.defaultdict(list)
    for decision in read(PRIOR_DECISIONS)["decisions"]:
        task05_decisions[decision["source_evidence_id"]].append(decision)
        prior_decisions[decision["source_evidence_id"]].append({"task08_5_7_decision": decision})
    traces, assessments, promotions = [], {}, []
    for index, row in enumerate(chosen, 1):
        row["index"] = index
        item = by_id[row["source_evidence_id"]]
        physical, assessment = observe(row, item, ref, target, alignment, prior_decisions[item["evidence_id"]])
        traces.append({**physical, "assessment": assessment})
        assessments[item["evidence_id"]] = assessment
        if item["source_algorithm"] == "R_SUPPRESSED":
            hypothesis = suppressed_hypothesis(item, assessment)
            if hypothesis:
                promotions.append(hypothesis)
    selected_ids = set(assessments)
    coverage = {item["evidence_id"]: comparable(item, alignment.comparable_mask) for item in evidence}
    blockers = classify_blockers(events, by_id, selected_ids, coverage, task05_decisions)
    regions = review_regions(events, by_id, assessments)
    raster_boxes = [item["comparison_geometry"]["bbox"] for item in evidence if item["source_algorithm"] == "R"]
    for region in regions:
        boxes = [g["bbox"] for g in region["comparison_geometries"] if g["bbox"] is not None]
        region["raster_relation"] = ("POSSIBLE_OVERLAP_NOT_EVENT_IDENTITY" if any(
            spatial_overlap(box, rb) for box in boxes for rb in raster_boxes)
            else "NO_BBOX_OVERLAP_NOT_PROVEN_INCREMENTAL_CHANGE")
    suppressed_review = [{"source_evidence_id": t["source_evidence_id"],
                          "status": t["assessment"]["status"],
                          "comparison_geometry": by_id[t["source_evidence_id"]]["comparison_geometry"],
                          "event_id": None, "interpretation": "REVIEW_EVIDENCE_NOT_PROMOTED_EVENT"}
                         for t in traces if t["category"] == "RASTER_SUPPRESSED"]
    after_hashes = {str(p.relative_to(ROOT)): sha(p) for p in frozen}
    if before_hashes != after_hashes:
        raise RuntimeError("Read-only source evidence changed during execution.")
    event_for = {eid: event["event_id"] for event in events for eid in event["source_evidence_ids"]}
    preservation = {
        "baseline": baseline, "frozen_sha256_before": before_hashes, "frozen_sha256_after": after_hashes,
        "reference_frame_id": ref.frame_id, "target_frame_id": target.frame_id,
        "reference_to_target_transform_id": alignment.reference_to_target.transform_id,
        "inverse_transform_id": alignment.target_to_reference.transform_id,
        "original_evidence_count": len(evidence), "live_regenerated_evidence_count": len(live_by_id),
        "prior_reobservation_replayed": len(evidence) - len(live_by_id),
        "original_event_count": len(events), "review_region_count": len(regions),
        "new_confirmed_suppressed_events": promotions,
        "evidence_audit": [{"evidence_id": item["evidence_id"],
                            "original_event_id": event_for.get(item["evidence_id"]),
                            "preserved_as": "EVENT_REGION" if item["evidence_id"] in event_for else
                                            "READ_ONLY_NON_EVENT_EVIDENCE"}
                           for item in evidence],
        "native_and_source_geometry_identical_to_stage07": True,
        "existing_model_weight_and_full_config_identity": "NOT_VERIFIABLE_FROM_PRIOR_RUN",
    }
    save("review_blockers.json", blockers)
    save("physical_verification_trace.json", {
        "selection": chosen, "not_selected": skipped, "traces": traces, "new_ocr_calls": 0,
        "prior_ocr": "REPLAY_STAGE07_ACTUAL_OBSERVATIONS; EXACT_PRIOR_WEIGHT_HASH_NOT_AVAILABLE",
        "automatic_physical_confirmation": "NOT_IMPLEMENTED",
        "visual_confirmation_branch": "CALLABLE_WITH_TRACEABLE_REVIEW; NOT_EXECUTED_ON_ACTUAL_INPUT"})
    save("review_regions.json", {"regions": regions, "suppressed_review_evidence": suppressed_review,
                                 "identity": "ONE_REGION_PER_ORIGINAL_EVENT; NO_SPATIAL_MERGE"})
    save("preservation_report.json", preservation)
    render(ref, target, [e for e in events if by_id[e["source_evidence_ids"][0]]["source_algorithm"] == "R"],
           by_id, "raster_baseline.png", "기존 Raster retained / 확정 사건 아님")
    render(ref, target, [e for e in events if assessments.get(e["source_evidence_ids"][0], {}).get("status") == "CONFIRMED"],
           by_id, "confirmed.png", "CONFIRMED 물리 검증 / 실제 자동 확정 없음")
    status_by_event = {region["event_ids"][0]: region["display_status"] for region in regions}
    review_events = [e for e in events if status_by_event[e["event_id"]] in ("CONFIRMED", "REVIEW")]
    incomparable_events = [e for e in events if any(
        assessments.get(i, {}).get("status") == "NOT_COMPARABLE" for i in e["source_evidence_ids"])]
    suppressed_items = [by_id[t["source_evidence_id"]] for t in traces
                        if t["category"] == "RASTER_SUPPRESSED"]
    render(ref, target, review_events, by_id, "confirmed_and_review.png",
           "CONFIRMED + REVIEW / 실제 변경 확정 아님", suppressed_items)
    render(ref, target, incomparable_events, by_id, "not_comparable.png",
           "국소 Crop NOT_COMPARABLE / 기존 Raster REVIEW는 보존")
    selected_events = [e for e in review_events if any(i in selected_ids for i in e["source_evidence_ids"])]
    render(ref, target, selected_events, by_id, "selected_review.png", "선정된 REVIEW 후보", suppressed_items)

    # GT is first accessed only after automatic outputs and selections are persisted.
    cases = post_review(ref, target, events, by_id, live, raster)
    save("posthoc_gt_review.json", {"cases": cases, "metrics": "NOT_EVALUATED",
                                     "note": "#4/#8 uncertain; #12 partial ROI"})
    physical_executed = any(t["status"] == "COMPLETED" for t in traces)
    review_output_available = bool(regions) and len(regions) == len(events)
    decision = "GO_WITH_LIMITATIONS" if physical_executed and review_output_available else "BLOCKED"
    reasons = (["OCR_INDEPENDENT_PHYSICAL_PATH_EXECUTED", "REVIEW_REGIONS_AND_CROPS_PROVIDED",
                "AUTOMATIC_PHYSICAL_CONFIRMATION_NOT_IMPLEMENTED", "IDENTITY_AND_EVENT_MERGING_NOT_VERIFIED"]
               if decision == "GO_WITH_LIMITATIONS" else
               ["PHYSICAL_PATH_OR_REVIEW_OUTPUT_NOT_AVAILABLE"])
    assessment = {
        "decision": decision,
        "stage08_status": "PARTIAL",
        "reasons": reasons,
        "actual_confirmed_count": sum(t["assessment"]["status"] == "CONFIRMED" for t in traces),
        "representative_physical_checks": len(traces),
        "actual_assessment_counts": dict(collections.Counter(t["assessment"]["status"] for t in traces)),
        "review_regions": len(regions), "new_suppressed_hypotheses": len(promotions),
        "metrics": "NOT_EVALUATED", "stage09_requires_user_approval": True,
        "new_ocr_calls": 0, "local_comparison_calls": sum(t["status"] == "COMPLETED" for t in traces),
        "runtime_seconds": time.perf_counter() - started, "peak_process_working_set_bytes": memory_peak(),
    }
    save("exit_assessment.json", assessment)
    save("execution_started.json", {"status": "COMPLETED", "actual_pdf_validation_limit": 1})
    print(json.dumps(assessment, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
