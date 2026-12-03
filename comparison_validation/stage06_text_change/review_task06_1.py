"""Post-hoc case review and drawing sheets; never used to generate candidates."""

import collections
import hashlib
import json
import sys
import textwrap
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_geometry.stage06_geometry_probe import REFERENCE_PATH, TARGET_PATH
from comparison_validation.stage06_ocr.task05_3_probe import overlap_metrics
from comparison_validation.stage06_text_change.run_experiment import PRIOR, read, validate_inputs, write
from comparison_validation.stage06_text_change.text_change import (
    associate_repeated_views, local_visual_masks, observation_coverage, project_observations,
)
from floorplan_change.difference import difference_masks
from floorplan_change.ui.pdf_loader import load_frame

HERE = Path(__file__).resolve().parent
OUT = HERE / "task06-1"
FONT = Path(r"C:\Windows\Fonts\malgun.ttf")


def project_box(box, matrix):
    x1, y1, x2, y2 = box
    points = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]], dtype=float)
    transformed = points @ np.asarray(matrix).T
    transformed = transformed[:, :2] / transformed[:, 2, None]
    return [float(transformed[:, 0].min()), float(transformed[:, 1].min()),
            float(transformed[:, 0].max()), float(transformed[:, 1].max())]


def mark(image, box, color, label, projected=False):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    h, w = image.shape[:2]
    x1, x2 = max(0, min(w - 1, x1)), max(0, min(w - 1, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(0, min(h - 1, y2))
    if projected:
        for x in range(x1, x2 + 1, 6):
            cv2.line(image, (x, y1), (min(x + 3, x2), y1), color, 1)
            cv2.line(image, (x, y2), (min(x + 3, x2), y2), color, 1)
        for y in range(y1, y2 + 1, 6):
            cv2.line(image, (x1, y), (x1, min(y + 3, y2)), color, 1)
            cv2.line(image, (x2, y), (x2, min(y + 3, y2)), color, 1)
    else:
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
    cv2.putText(image, label + ("?" if projected else ""), (x1, max(9, y1 - 2)),
                cv2.FONT_HERSHEY_SIMPLEX, .27, color, 1, cv2.LINE_AA)


def paired_overlay(ref, tgt, candidates, objects, inverse, filename):
    left, right = ref.image.copy(), tgt.image.copy()
    for candidate in candidates:
        rid, tid = candidate.get("reference_object_id"), candidate.get("target_object_id")
        if "glm_crop_pair" in candidate:
            data = candidate["glm_crop_pair"]
            refbox, tgtbox = data["reference_native_crop_bbox"], data["target_native_crop_bbox"]
            rprojected, tprojected = True, True
        else:
            refbox = objects[rid]["native_bbox"] if rid else project_box(objects[tid]["comparison_bbox"], inverse)
            tgtbox = objects[tid]["native_bbox"] if tid else objects[rid]["comparison_bbox"]
            rprojected, tprojected = not bool(rid), not bool(tid)
        mark(left, refbox, (255, 0, 0), candidate["candidate_id"], rprojected)
        mark(right, tgtbox, (0, 0, 255), candidate["candidate_id"], tprojected)
    header = np.full((62, left.shape[1] + right.shape[1], 3), 255, np.uint8)
    cv2.putText(header, "REFERENCE: BLUE | solid=detector, dashed?=projected/crop", (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (100, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(header, "TARGET: RED | same ID is candidate, not confirmed change", (left.shape[1] + 12, 24),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 130), 1, cv2.LINE_AA)
    cv2.putText(header, "Automatic candidates only; repeated/overlapping IDs and false positives are preserved",
                (12, 49), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1, cv2.LINE_AA)
    image = np.vstack([header, np.hstack([left, right])])
    if not cv2.imwrite(str(OUT / filename), image):
        raise OSError("Cannot write paired overlay")


def picture_with_notes(case, lines):
    path = HERE / "diagnostics" / f"case_{case['gt_number']:02d}_diagnostic.png"
    image = Image.open(path).convert("RGB")
    canvas = Image.new("RGB", (image.width + 1050, max(image.height, 1020)), "white")
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(str(FONT), 18)
    bold = ImageFont.truetype(str(FONT), 22)
    y = 12
    for index, line in enumerate(lines):
        wrapped = textwrap.wrap(line, width=76, break_long_words=True, replace_whitespace=False) or [""]
        for part in wrapped:
            if y + 26 > canvas.height:
                raise ValueError(f"Case {case['gt_number']} notes exceed sheet height")
            draw.text((image.width + 15, y), part, font=bold if index == 0 else font, fill=(0, 0, 0))
            y += 25
        y += 5
    return canvas


def audit_repeated_inputs(frozen):
    old = []
    for file in ("cross_recognition_evidence.json", "cross_korean_recognition.json"):
        old.extend(read(PRIOR / file)["samples"])
    def key(sample):
        digest = hashlib.sha256(Path(sample["crop_path"]).read_bytes()).hexdigest()
        return (sample["frame_id"], tuple(sample["native_crop_bbox_xyxy_edge"]), digest)
    known = collections.defaultdict(list)
    for sample in old:
        known[key(sample)].append(sample["sample_id"])
    return [{"new_sample_id": sample["sample_id"], "previous_sample_ids": known[key(sample)]}
            for sample in frozen["samples"] if key(sample) in known]


def reproduce_case_two():
    _, target, raster, cfg, prior, baseline = validate_inputs()
    alignment = raster["alignment_result"]
    groups = project_observations(associate_repeated_views(prior["original_observations"]),
                                  alignment.reference_to_target, alignment.comparable_mask)
    coverage = observation_coverage(groups, target.image.shape[:2], alignment.comparable_mask)
    visual = local_visual_masks(alignment.aligned_reference, target.image, coverage)
    added, removed = difference_masks(alignment.aligned_reference, target.image,
                                      alignment.comparable_mask, cfg)
    raw = added | removed
    kept = (raster["added_mask"] | raster["removed_mask"]) > 0
    bounds = read(HERE / "private_case_review.json")["case_two_comparison_bbox_xyxy_edge"]
    if (len(bounds) != 4 or any(type(v) is not int for v in bounds)
            or not 0 <= bounds[0] < bounds[2] <= raw.shape[1]
            or not 0 <= bounds[1] < bounds[3] <= raw.shape[0]):
        raise ValueError("Private case review window must be a valid native pixel bbox.")
    x1, y1, x2, y2 = bounds
    selection = np.s_[y1:y2, x1:x2]
    metrics = {"comparison_bbox_xyxy_edge": bounds,
               "raster_raw": int(np.count_nonzero(raw[selection])),
               "raster_retained": int(np.count_nonzero(kept[selection])),
               "raster_raw_not_retained": int(np.count_nonzero((raw & ~kept)[selection])),
               "t2_added_removed": {name: [int(np.count_nonzero(a[selection])),
                                            int(np.count_nonzero(r[selection]))]
                                    for name, (a, r) in visual.items()},
               "baseline_actual": baseline,
               "method": "Recomputed from frozen pipeline, original comparable detector-polygon coverage, and post-hoc review bbox; not a new detector input."}
    if (metrics["raster_raw"], metrics["raster_retained"], metrics["raster_raw_not_retained"]) != (11, 0, 11):
        raise RuntimeError(f"Case #2 Raster diagnosis did not reproduce: {metrics}")
    if metrics["t2_added_removed"] != {"T2_A": [16, 6], "T2_B": [22, 29], "T2_C": [0, 1]}:
        raise RuntimeError(f"Case #2 actual T2 mask diagnosis did not reproduce: {metrics}")
    return metrics


def main():
    objects_list = read(OUT / "logical_text_objects.json")["objects"]
    objects = {o["object_id"]: o for o in objects_list}
    corr = read(OUT / "refined_text_correspondence.json")
    text = read(OUT / "text_change_candidates.json")["candidates"]
    symbols = read(OUT / "symbol_change_candidates.json")["candidates"]
    moves = read(OUT / "text_movement_candidates.json")["candidates"]
    union = read(OUT / "text_change_union_evidence.json")["candidates"]
    frozen = read(OUT / "local_reobservation_evidence.json")
    glm = read(OUT / "local_glm_recognition.json")
    diagnostics = read(HERE / "diagnostics" / "diagnostic_evidence.json")
    case_two = reproduce_case_two()
    inverse = corr["target_to_reference"]["matrix_pixel_edge"]
    ref = load_frame(REFERENCE_PATH, "REFERENCE", page=4, zoom=2.)
    tgt = load_frame(TARGET_PATH, "TARGET", page=4, zoom=2.)
    paired_overlay(ref, tgt, text, objects, inverse, "automatic_candidates_paired.png")
    # Movement candidates have a separate overlay to make their two actual positions visible.
    left, right = ref.image.copy(), tgt.image.copy()
    for item in moves:
        mark(left, objects[item["reference_object_id"]]["native_bbox"], (255, 0, 0), item["candidate_id"])
        mark(right, objects[item["target_object_id"]]["native_bbox"], (0, 0, 255), item["candidate_id"])
    cv2.putText(left, "REFERENCE: BLUE | movement hypotheses", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 0, 0), 1)
    cv2.putText(right, "TARGET: RED | REVIEW, not confirmed movement", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 255), 1)
    if not cv2.imwrite(str(OUT / "automatic_movement_paired.png"), np.hstack([left, right])):
        raise OSError("Cannot write movement overlay")
    old_t2 = read(HERE / "t2_local_visual_evidence.json")["candidates"]
    left, right = ref.image.copy(), tgt.image.copy()
    for item in old_t2:
        mark(left, project_box(item["comparison_bbox"], inverse), (255, 0, 0), item["candidate_id"], True)
        mark(right, item["comparison_bbox"], (0, 0, 255), item["candidate_id"], True)
    cv2.putText(left, "REFERENCE: T2 bounds projected; REVIEW", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 0, 0), 1)
    cv2.putText(right, "TARGET: original T2 residual candidate bounds", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 255), 1)
    if not cv2.imwrite(str(OUT / "automatic_visual_t2_paired.png"), np.hstack([left, right])):
        raise OSError("Cannot write T2 overlay")

    specific = {
        1: "TEXT-00068: 두 엔진 1,220→1,240, 동일 공간 ONE_TO_ONE 가설. 사후 원본 확인; 확정 사건 아님.",
        2: "TEXT-00017: 두 엔진 1,600→1,580, ONE_TO_ONE 가설. 숫자 bbox raw 11 / retained 0 / suppressed 11.",
        3: "MOVE-00001 / 00003: 1,390·1,585 공통 이동 방향, 주변 문자 동반. 반복값과 객체 정체는 REVIEW.",
        4: "팬트리와 1,585는 TYPE_CONFLICT로 분리. 위치 주변 재관찰은 있으나 명칭의 전체 도면 부재나 출입구 사건은 미확정.",
        5: "TEXT-00256 / SYMBOL-00024: Target 독립 숫자 미관측. 투영 Crop에서 V5/V6 2→1, 실제 원본과 부합. 단순 상세 판독이며 Raster에도 획 존재.",
        6: "숫자 2는 독립 관측됐으나 이번 제한 표본은 이 숫자의 반대편을 재관찰하지 않음. T2 및 Raster 획 보존, 미해결.",
        8: "Target 원본 2,460, V6 2.460; GT 설명 2,480과 불일치. 분할·대응 미해결, 두 숫자 근거는 모두 보존.",
        9: "TEXT-00098 숫자 1→2, TEXT-00096 문자 $D/SD→FSD; OCR 대안 충돌이 있어 완성 코드 확정 금지.",
        10: "TEXT-00097: V6 1.030→930, V5 오인식 포함. 수치 구분자 대안을 보존하며 REVIEW.",
        11: "TEXT-00069: V6 2.580→2.680, 다른 오인식도 보존. 구분자와 물리적 단위는 확정하지 않음.",
    }
    cases = []
    sheet_images = {}
    for case in diagnostics["cases"]:
        number = case["gt_number"]
        ids = {x["id"] for x in case["observations"]}
        hits = [x for x in text if set(x["source_observation_ids"]) & ids]
        local = [x for x in hits if x.get("paired_crop_relations")]
        move_leads = [x["candidate_id"] for x in moves
                      if overlap_metrics(x["comparison_bbox"], case["target_review_window"])[0] > 0]
        symbol_leads = [s["candidate_id"] for s in symbols if s["text_candidate_id"] in {x["candidate_id"] for x in hits}]
        records = []
        for candidate in local:
            for pair in candidate["paired_crop_relations"]:
                records.append({"candidate_id": candidate["candidate_id"], **pair})
        case_entry = {
            "gt_number": number, "review_only": True, "target_review_window": case["target_review_window"],
            "reference_review_window": case["reference_review_window"],
            "review_window_is_not_candidate_box": True,
            "candidate_ids_sharing_observations": [x["candidate_id"] for x in hits],
            "movement_window_leads_not_event_matches": move_leads,
            "symbol_candidate_ids_sharing_observations": symbol_leads,
            "original_observations": case["observations"], "paired_crop_readings": records,
            "t2_candidate_ids_in_review_window": case["t2_candidate_ids"],
            "t2_method_pixels_in_review_window": case["t2_method_pixels"],
            "raster_raw_pixels_in_review_window": case["raster_raw_pixels"],
            "raster_retained_pixels_in_review_window": case["raster_retained_pixels"],
            "raster_raw_not_retained_pixels_in_review_window": case["raster_raw_not_retained_pixels"],
            "raster_regions_overlapping_window": case["raster_regions_overlapping_window"],
            "suppressed_bboxes_overlapping_window": case["suppressed_bboxes_overlapping_window"],
            "case_interpretation": specific[number],
            "event_incremental_metric": "NOT_EVALUATED",
            "limitations": "Review-window overlap or shared observation is not an event match; ROI contains unrelated ink."}
        cases.append(case_entry)
        notes = [f"#{number} 사후 검토 — 후보가 아닌 대략적인 GT 검토 창", specific[number],
                 "자동 Text 후보: " + ", ".join(x["candidate_id"] for x in hits),
                 "심볼 후보: " + (", ".join(symbol_leads) or "없음 / 미확인"),
                 "재관찰: " + (f"{len(records)}개 엔진별 Crop 쌍; 전체 결과는 JSON" if records else "선정되지 않음"),
                 "T2 A/B/C, Raster raw/retained/suppressed는 왼쪽 그림과 JSON 참고.",
                 f"Raster 창 픽셀 raw={case['raster_raw_pixels']} retained={case['raster_retained_pixels']} raw-not-retained={case['raster_raw_not_retained_pixels']}",
                 "주의: 창에는 주변 변화가 섞이며 후보 ID 중첩은 사건 검출 성공이 아님."]
        for rec in records[:4]:
            notes.append(f"{rec['candidate_id']} {rec['recognizer_id']}: {rec['source_raw_text']} → {rec['opposite_raw_text']} ({rec['relation']})")
        image = picture_with_notes(case, notes)
        image.save(OUT / f"case_{number:02d}_comparison.png")
        sheet_images[number] = image
    write(OUT / "gt_event_visual_review.json", {
        "status": "POST_GENERATION_VISUAL_REVIEW_PARTIAL_NOT_GT_BINDING",
        "candidate_selection_and_inference_used_gt": False,
        "cases": cases, "case_two_exact_bbox_reproduction": case_two,
        "metrics": "TP/FP/FN, precision/recall/F1 and event-level incremental detection NOT_EVALUATED"})
    # A compact review guide includes both successful rereading and a failure.
    samples = [1, 3, 5, 6]
    thumb_width = 1400
    rows = []
    for number in samples:
        image = sheet_images[number]
        height = round(image.height * thumb_width / image.width)
        rows.append(image.resize((thumb_width, height), Image.Resampling.LANCZOS))
    sheet = Image.new("RGB", (thumb_width, sum(x.height for x in rows)), "white")
    y = 0
    for image in rows:
        sheet.paste(image, (0, y))
        y += image.height
    sheet.save(OUT / "incremental_contribution_sheet.png")

    duplicates = audit_repeated_inputs(frozen)
    earlier = read(HERE / "text_correspondence_evidence.json")
    c0 = collections.Counter(x["status"] for x in earlier["links"])
    c1 = collections.Counter(x["status"] for x in corr["links"])
    costs = read(OUT / "execution_cost_report.json")
    costs["unnecessarily_repeated_previous_paddle_crops"] = duplicates
    costs["unnecessarily_repeated_previous_paddle_calls"] = len(duplicates) * 2
    costs["repeat_explanation"] = "Five exact frame/bbox/image matches to existing Task 05-3 cross crops were not identified before inference; their two recognizers were unnecessarily repeated. Both results are preserved."
    write(OUT / "execution_cost_report.json", costs)
    report = {
        "status": "PARTIAL_VISUAL_REVIEW_NOT_EVENT_METRICS",
        "c0": {"objects": len(earlier["groups"]), "link_status_counts": dict(c0),
               "description": "Original Task 06 anchors, before cross-engine logical deduplication."},
        "c1": {"objects": len(objects_list), "link_status_counts": dict(c1),
               "type_conflicts": len(corr["type_conflicts"]),
               "observation_ids_preserved": sum(len(x["member_observation_ids"]) for x in objects_list),
               "verified_examples": ["TEXT-00068", "TEXT-00017"],
               "limitation": "High-IoU mutual unique grouping is still a hypothesis and many relationships remain ambiguous."},
        "c2": {"selection_count": len(frozen["selection"]), "unique_input_crops": len(frozen["samples"]),
               "paddle_calls": sum(x["call_count"] for x in costs["paddle"].values()),
               "visually_supported_detail_reading": ["TEXT-00256: original 2 and opposite crop 1; V5 and V6"],
               "previously_identical_crops_repeated": duplicates,
               "limitation": "Opposite crop output is not an independent detected character or confirmed absence."},
        "c3": {"glm_local_calls": glm["call_count"],
               "generation_status_counts": dict(collections.Counter(r["generation_status"] for r in glm["results"])),
               "prior_crop_pair_candidates": sum("glm_crop_pair" in c for c in text),
               "valid_incremental_events": "NOT_EVALUATED",
               "limitation": "Formatted empty outputs and hallucinated/repeated text remain review-only; one truncated result."},
        "c4": {"p5_p6": "Previously observed component crops and recognition results retained; synthetic P6 has no native character coordinate.",
               "new_valid_event": "NOT_EVALUATED"},
        "c5": {"movement_candidates": len(moves), "symbol_candidates": len(symbols),
               "reviewed_movement": ["MOVE-00001", "MOVE-00003"],
               "limitation": "Movement and partial symbols remain REVIEW; repeated numbers do not establish identity."},
        "c6": {"union_relation_counts": dict(collections.Counter(x["relation"] for x in union)),
               "original_t2_candidates": len(old_t2),
               "limitation": "Shared observation is only evidence linkage, not confirmed same event."},
        "event_level_raster_increment": "NOT_EVALUATED",
        "known_unresolved": ["Review-only type compatibility still allows some Latin versus numeric overlaps.",
                             "Not all one-sided and partial cases were selected for local re-observation.",
                             "T2 has original detector polygon coverage only and can include alignment/render residuals.",
                             "Candidates and formatted GLM outputs can contain false positives; nonempty is not accuracy."]}
    write(OUT / "incremental_contribution_report.json", report)
    print(json.dumps({"case_count": len(cases), "c0": report["c0"], "c1": report["c1"],
                      "c5": report["c5"], "c6": report["c6"], "duplicate_crops": len(duplicates)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
