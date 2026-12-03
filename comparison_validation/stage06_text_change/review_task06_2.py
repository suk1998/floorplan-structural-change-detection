"""Post-hoc existing-case review and separately labelled Raster comparison."""

import collections
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_text_change.review_task06_1 import picture_with_notes, reproduce_case_two
from comparison_validation.stage06_text_change.run_experiment import read, write

HERE = Path(__file__).resolve().parent
OUT = HERE / "task06-2"


def main():
    cases = read(HERE / "diagnostics" / "diagnostic_evidence.json")["cases"]
    exact_case_two = reproduce_case_two()
    candidates = read(OUT / "text_change_candidates.json")["candidates"]
    decisions = read(OUT / "local_reobservation_evidence.json")["decisions"]
    symbols = read(OUT / "symbol_change_candidates.json")["candidates"]
    moves = read(OUT / "text_movement_candidates.json")["candidates"]
    case_notes = {
        1: "TC062-00107: 1,220→1,240. 일대일 공간 가설과 원본이 부합. 아직 REVIEW.",
        2: "TC062-00025: 1,600→1,580. 정확한 숫자 bbox에서 Raster raw 11 / retained 0 / suppressed 11; 사건 단위 증분은 미확정.",
        3: "MOVE-00001/00003: 1,390과 1,585의 공통 이동 방향 후보. 반복 숫자 및 정체는 미확정.",
        4: "TC062-00032: 팬트리와 1,585는 유형 차이 검토 가설이지 확정 값 변경이 아님. 각 객체 보존; 명칭·출입구 사건 미확정.",
        5: "TC062-00331 등: 전후 입력 Crop에서 V5/V6가 2→1을 출력하고 원본과 부합. Target 신규 문자 bbox가 아님.",
        6: "TC062-00330/00348: 전후 입력 Crop에서 V5/V6가 2→1을 출력하고 원본과 부합. 전체 표본 재관찰로 보완, 신규 문자 bbox가 아님.",
        8: "Target 원본 2,460, 이전 기록 2,480과 불일치. 분할/병합 및 문자 유형 대응 미확정.",
        9: "TC062-00144: 1→2, TC062-00142: $D/SD→FSD 판독 대안. 전체 심볼 귀속과 판독 충돌 미확정.",
        10: "TC062-00143: 1.030→930 등 판독 대안과 수치 구분자 불확실성을 보존.",
        11: "TC062-00108: 2.580→2.680 등 판독 대안과 수치 구분자 불확실성을 보존.",
    }
    results = []
    images = {}
    for case in cases:
        num = case["gt_number"]
        ids = {x["id"] for x in case["observations"]}
        hits = [c for c in candidates if ids.intersection(c["source_observation_ids"])]
        object_ids = {c[k] for c in hits for k in ("reference_object_id", "target_object_id") if c.get(k)}
        selected = [d for d in decisions if d["object_id"] in object_ids]
        pair_readings = []
        for c in hits:
            for key in ("crop_pair_comparisons", "reference_projected_crop_comparisons", "target_projected_crop_comparisons"):
                pair_readings.extend([{"candidate_id": c["candidate_id"], **r} for r in c.get(key, [])])
        record = {"gt_number": num, "review_only": True, "review_window_is_not_candidate_box": True,
                  "target_review_window": case["target_review_window"],
                  "reference_review_window": case["reference_review_window"],
                  "original_observations": case["observations"],
                  "candidate_ids_sharing_observations": [c["candidate_id"] for c in hits],
                  "symbol_candidate_ids_sharing_objects": [s["candidate_id"] for s in symbols if set(s["object_ids"]) & object_ids],
                  "reobservation_decisions": selected, "paired_crop_readings": pair_readings,
                  "t2_candidate_ids_in_review_window": case["t2_candidate_ids"],
                  "t2_method_pixels_in_review_window": case["t2_method_pixels"],
                  "raster_raw_pixels_in_review_window": case["raster_raw_pixels"],
                  "raster_retained_pixels_in_review_window": case["raster_retained_pixels"],
                  "raster_raw_not_retained_pixels_in_review_window": case["raster_raw_not_retained_pixels"],
                  "raster_regions_overlapping_window": case["raster_regions_overlapping_window"],
                  "suppressed_bboxes_overlapping_window": case["suppressed_bboxes_overlapping_window"],
                  "interpretation": case_notes[num],
                  "incremental_event_result": "NOT_EVALUATED",
                  "limitation": "Review-window overlap or shared observation does not by itself establish an event match."}
        results.append(record)
        notes = [f"#{num} 사후 검토 — 대략적인 GT 검토 창", case_notes[num],
                 "자동 후보: " + ", ".join(x["candidate_id"] for x in hits),
                 f"Raster 창 raw={case['raster_raw_pixels']} retained={case['raster_retained_pixels']} raw-not-retained={case['raster_raw_not_retained_pixels']}",
                 "T2 A/B/C와 실제 mask, Raster raw/retained/suppressed는 왼쪽 그림 참고.",
                 f"재관찰 객체 {len(selected)}개. Crop 쌍 판독 {len(pair_readings)}건; 전체 결과는 JSON 참고.",
                 "창의 픽셀과 후보 중첩은 사건 검출 성공이나 증분 Recall이 아님."]
        # Show the most relevant short numeric rereadings first; no additional inference.
        pair_readings.sort(key=lambda r: (not (r["source_raw_text"].strip() in ("1", "2") and
                                               r["opposite_raw_text"].strip() in ("1", "2")),
                                          r["candidate_id"], r["recognizer_id"]))
        for r in pair_readings[:4]:
            notes.append(f"{r['candidate_id']} {r['recognizer_id']}: {r['source_raw_text'][:65]} → {r['opposite_raw_text'][:65]} ({r['status']})")
        image = picture_with_notes(case, notes)
        image.save(OUT / f"case_{num:02d}_comparison.png")
        images[num] = image
    write(OUT / "gt_event_visual_review.json", {
        "status": "POST_GENERATION_PARTIAL_VISUAL_REVIEW_NOT_GT_BINDING",
        "gt_used_in_frozen_selection_or_ocr_prompts": False,
        "case_two_exact_bbox_reproduction": exact_case_two,
        "cases": results, "event_precision_recall_f1": "NOT_EVALUATED"})
    # Explicitly preserve alternative separate-object hypotheses without promoting either as a change.
    typed = [c for c in candidates if c["correspondence_status"] == "TYPE_MISMATCH_POSSIBLY_DISTINCT_REVIEW"]
    separation = [{"source_candidate_id": c["candidate_id"], "reference_object_id": c["reference_object_id"],
                   "target_object_id": c["target_object_id"],
                   "alternative_hypotheses": ["SAME_OBJECT_WITH_TYPE_CHANGE_OR_OCR_ERROR",
                                              "DISTINCT_REFERENCE_AND_TARGET_OBJECTS"],
                   "status": "REVIEW_NO_OBJECT_OR_OBSERVATION_REMOVED"} for c in typed]
    write(OUT / "type_conflict_alternative_hypotheses.json", {
        "status": "POST_REVIEW_AUDIT_OF_ALREADY_FROZEN_LINKS", "hypotheses": separation,
        "limitation": "Alternative separate add/delete events are not independently implemented or confirmed."})
    write(OUT / "raster_text_incremental_report.json", {
        "status": "EVENT_LEVEL_NOT_EVALUATED",
        "footprint_comparison": "raster_text_footprint_*.png: retained Raster pixels versus OCR candidate bbox area; not event comparisons.",
        "case_two_exact_bbox_reproduction": exact_case_two,
        "case_outcomes": [{"gt_number": c["gt_number"], "interpretation": c["interpretation"],
                           "raster_raw_window": c["raster_raw_pixels_in_review_window"],
                           "raster_retained_window": c["raster_retained_pixels_in_review_window"],
                           "raster_raw_not_retained_window": c["raster_raw_not_retained_pixels_in_review_window"],
                           "t2_method_pixels_window": c["t2_method_pixels_in_review_window"],
                           "event_incremental_result": "NOT_EVALUATED"} for c in results],
        "limitations": "Spatial window pixels and large region bounding boxes do not prove an event was found or missed."})
    cost = read(OUT / "execution_cost_report.json")
    glm = read(OUT / "glm_recognition.json")
    cost["glm"]["inference_seconds"] = sum(r["runtime_seconds"] for r in glm["results"]
                                           if r["execution_status"] == "COMPLETED")
    first_crop = min((OUT / "local_crops").glob("*.png"), key=lambda p: p.stat().st_mtime)
    cost["total_elapsed_seconds"] = time.time() - first_crop.stat().st_mtime
    cost["elapsed_method"] = "Wall time from earliest frozen crop write through post-hoc report generation; includes waiting and excludes initial baseline verification before first crop."
    write(OUT / "execution_cost_report.json", cost)
    # Retain failure as well as examples of verified crop reading; SAME classification remains unresolved.
    rows = []
    for number in (1, 3, 4, 5, 6, 8):
        image = images[number]
        rows.append(image.resize((1400, round(image.height * 1400 / image.width)), Image.Resampling.LANCZOS))
    sheet = Image.new("RGB", (1400, sum(row.height for row in rows)), "white")
    y = 0
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height
    sheet.save(OUT / "sameness_and_change_review_sheet.png")
    statuses = collections.Counter(d.get("processing_status", d["selection_status"]) for d in decisions)
    print("post-review cases", len(results), "type-conflict alternatives", len(separation),
          "statuses", dict(statuses), "movement", len(moves))


if __name__ == "__main__":
    main()
