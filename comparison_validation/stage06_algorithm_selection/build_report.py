"""Reproduce the Stage 06 selection report from frozen experiment evidence."""

import ast
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_text_change.run_experiment import validate_inputs
from floorplan_change.coordinates import transform_mask, transform_points

OUT = Path(__file__).resolve().parent
CV = ROOT / "comparison_validation"
TEXT = CV / "stage06_text_change"
NATIVE = CV / "stage06_native_pdf"
GEOMETRY = CV / "stage06_geometry"
LSD = CV / "stage06_lsd"
OCR = CV / "stage06_ocr"
IDS = ["R", "L", "G0", "G1", "T1", "T2-A", "T2-B", "T2-C", "V1", "V2", "V3", "P-OCR"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def relative(path):
    return str(path.relative_to(ROOT)).replace("\\", "/")


def inventory():
    # Costs are historic single measurements, with their original scopes retained.
    rows = [
        ("R", "CORE", 114, "Raster pixels and connected regions", "2.032 s; combined pipeline", "All rendered images; verified comparable mask", "Small strokes may be suppressed."),
        ("L", "RESEARCH_ONLY", 606, "LSD segments and split/merge associations", "3.444 s", "Independent line evidence on aligned images", "530/606 candidates involve split/merge or ambiguous matching; no validated incremental event."),
        ("G0", "RESEARCH_ONLY", 4675, "Otsu binary added/removed regions", "0.755 s", "Requested ROI, independent coverage", "Threshold and alignment residuals; event contribution unverified."),
        ("G1", "RESEARCH_ONLY", 2161, "Contour shape property comparisons", "0.965 s", "Requested ROI, nearest-centroid hypotheses", "1,857 split/merge/topology hypotheses; event contribution unverified."),
        ("T1", "CONDITIONAL", 423, "PP-OCR text observations and correspondence hypotheses", "Existing OCR and reobservation costs below", "Detected text and limited opposite-frame crop reobservation", "Recognition and identity ambiguous; not currently in production."),
        ("T2-A", "RESEARCH_ONLY", 629, "Local intensity residual", "Not measured separately", "Comparable mask intersected with existing detector polygons", "OCR-dependent coverage and registration/antialiasing residuals."),
        ("T2-B", "RESEARCH_ONLY", 629, "Local binary residual", "Not measured separately", "Same shared 629 T2 candidate records", "Binary strokes are not attributed to an event."),
        ("T2-C", "RESEARCH_ONLY", 629, "Local contour residual", "Not measured separately", "Same shared 629 T2 candidate records", "Contours can change without a real event."),
        ("V1", "RESEARCH_ONLY", 1621, "Native PDF vector support residual", "Native experiment 17.76 s total", "Extractable PDF vector primitives; target comparison space", "Visibility, clipping, primitive splitting and text outlines remain unresolved."),
        ("V2", "RESEARCH_ONLY", 0, "PDF representation-equivalence investigation", "Not measured separately", "PDF native representations", "Independent change-candidate generation NOT_IMPLEMENTED."),
        ("V3", "CONDITIONAL", 421, "Native word / existing OCR conflict hypotheses", "Native text linking 0.029 s, extraction included elsewhere", "Native text where actually extractable", "Target has zero native words; bbox overlap does not establish text identity."),
        ("P-OCR", "RESEARCH_ONLY", None, "PyMuPDF/Tesseract full-page words, not change candidates", "1.90 / 2.04 s, separate full pages", "PDF page and separately installed local Tesseract", "Different coverage than ROI PP-OCR; event contribution NOT_EVALUATED."),
    ]
    return [{"id": a, "selection_proposal": b, "candidate_count": c, "unit_and_method": d,
             "cost": e, "input_and_coverage": f, "limitation": g,
             "production_integrated": a == "R"} for a, b, c, d, e, f, g in rows]


def case_matrix():
    native = read(NATIVE / "gt_event_visual_review.json")
    text = read(TEXT / "task06-2" / "gt_event_visual_review.json")
    text_cases = {c["gt_number"]: c for c in text["cases"]}
    statuses = {
        1: {"R": "PARTIAL_CHANGE_EVIDENCE", "T1": "PARTIAL_CHANGE_EVIDENCE",
            "T2-A": "PARTIAL_CHANGE_EVIDENCE", "T2-B": "PARTIAL_CHANGE_EVIDENCE",
            "T2-C": "PARTIAL_CHANGE_EVIDENCE", "V3": "RECOGNITION_ONLY"},
        2: {"R": "AMBIGUOUS", "T1": "PARTIAL_CHANGE_EVIDENCE", "T2-A": "AMBIGUOUS",
            "T2-B": "AMBIGUOUS", "T2-C": "AMBIGUOUS", "V3": "RECOGNITION_ONLY"},
        3: {"T1": "AMBIGUOUS"},
        4: {"T1": "AMBIGUOUS"},
        5: {"R": "PARTIAL_CHANGE_EVIDENCE", "T1": "RECOGNITION_ONLY",
            "T2-A": "PARTIAL_CHANGE_EVIDENCE", "T2-B": "PARTIAL_CHANGE_EVIDENCE",
            "T2-C": "PARTIAL_CHANGE_EVIDENCE", "V1": "REPRESENTATION_DIFFERENCE"},
        6: {"R": "PARTIAL_CHANGE_EVIDENCE", "T1": "RECOGNITION_ONLY",
            "T2-A": "PARTIAL_CHANGE_EVIDENCE", "T2-B": "PARTIAL_CHANGE_EVIDENCE",
            "T2-C": "PARTIAL_CHANGE_EVIDENCE", "V1": "REPRESENTATION_DIFFERENCE"},
        8: {"T1": "AMBIGUOUS"},
        9: {"R": "PARTIAL_CHANGE_EVIDENCE", "T1": "PARTIAL_CHANGE_EVIDENCE",
            "T2-A": "PARTIAL_CHANGE_EVIDENCE", "T2-B": "PARTIAL_CHANGE_EVIDENCE",
            "T2-C": "PARTIAL_CHANGE_EVIDENCE"},
        10: {"T1": "PARTIAL_CHANGE_EVIDENCE"},
        11: {"T1": "PARTIAL_CHANGE_EVIDENCE"},
    }
    notes = {
        1: "V5/V6 1,220→1,240; one-to-one is a review hypothesis; native text supplies Reference only.",
        2: "V5/V6 1,600→1,580; bbox raw 11 / retained 0; T2 residual attribution and event increment unverified.",
        3: "1,390 and 1,585 movement hypotheses; repeated-number identity is unresolved.",
        4: "팬트리 and 1,585 may be different objects; Target name and entrance change unresolved.",
        5: "Reference 2 and opposite crop 1; crop recognition is not a new Target detector bbox.",
        6: "Reference 2 and opposite crop 1; crop recognition is not a new Target detector bbox.",
        7: "Use original workbook wording below; prior documents describe a different doorway location; event binding unverified.",
        8: "Target reading 2,460 versus conflicting existing 2,480 annotation; correspondence unresolved.",
        9: "1→2 and SD/FSD recognition alternatives; association of components to one symbol unverified.",
        10: "V6 1.030→930 alongside conflicting alternatives; correspondence is a hypothesis.",
        11: "V6 2.580→2.680 alongside conflicting alternatives; correspondence is a hypothesis.",
        12: "Approximately 42% of the review window is in Target ROI, not 42% of the window object.",
    }
    cases = []
    for c in native["cases"]:
        number = c["gt_number"]
        statuses_by_id = {key: statuses.get(number, {}).get(key, "NOT_EVALUATED") for key in IDS}
        statuses_by_id["V2"] = "NOT_SUPPORTED"
        previous = text_cases.get(number, {})
        cases.append({
            "number": number, "original_gt_workbook_fields": c["workbook_fields"],
            "target_review_window": c["target_review_window"],
            "reference_review_window": c["reference_review_window"],
            "target_review_window_fraction_in_requested_roi": c["target_review_window_fraction_in_requested_roi"],
            "statuses": statuses_by_id, "review_note": notes.get(number, "NOT_EVALUATED"),
            "text_candidate_ids_sharing_observations": previous.get("candidate_ids_sharing_observations", []),
            "v1_candidates_in_review_window_not_event_matches": c["v1_candidates_in_target_window"],
            "v3_candidates_in_review_window_not_event_matches": c["v3_candidates_in_target_window"],
            "original_text_observations_in_review_window": previous.get("original_observations", []),
            "prior_text_review_details": {k: previous[k] for k in (
                "interpretation", "paired_crop_readings", "t2_candidate_ids_in_review_window",
                "t2_method_pixels_in_review_window", "raster_raw_pixels_in_review_window",
                "raster_retained_pixels_in_review_window", "raster_raw_not_retained_pixels_in_review_window",
                "limitation") if k in previous},
            "source_text_review": relative(TEXT / "task06-2" / "gt_event_visual_review.json"),
            "source_native_review": relative(NATIVE / "gt_event_visual_review.json"),
            "case_image": f"case_{number:02d}_comparison.png",
        })
    return {"status": "POST_HOC_PARTIAL_NOT_EVENT_SCORING", "algorithms": IDS, "cases": cases,
            "limitation": "Review windows are approximate; overlap alone is not a change or an event match.",
            "metrics": {key: "NOT_EVALUATED" for key in
                        ["precision", "recall", "f1", "incremental_tp", "incremental_recall", "false_positive_rate"]}}


def production_imports():
    files = [ROOT / "main.py", ROOT / "app.py"]
    for directory in (ROOT / "floorplan_change", ROOT / "backend"):
        files.extend(sorted(directory.rglob("*.py")))
    matches = []
    for file in files:
        tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
        for node in ast.walk(tree):
            modules = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                       else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for module in modules:
                if module.split(".")[0] in {"paddle", "paddleocr", "torch", "transformers", "easyocr", "surya"}:
                    matches.append({"file": relative(file), "line": node.lineno, "module": module})
    return matches


def font(size):
    return ImageFont.truetype(str(Path("C:\\Windows\\Fonts\\malgun.ttf")), size)


def render_matrix(matrix):
    labels = {"NOT_EVALUATED": "미평가", "NOT_SUPPORTED": "미지원", "AMBIGUOUS": "모호",
              "PARTIAL_CHANGE_EVIDENCE": "부분 근거", "RECOGNITION_ONLY": "판독만",
              "REPRESENTATION_DIFFERENCE": "표현 차이"}
    width, height = 2200, 1000
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title, normal = font(27), font(16)
    draw.text((20, 15), "12개 사례 × 알고리즘: 사후 근거 상태 (사건 성공 판정 아님)", fill="black", font=title)
    x0, col, row = 335, 152, 60
    for i, key in enumerate(IDS):
        draw.text((x0 + col * i + 5, 65), key, fill="black", font=normal)
    for i, case in enumerate(matrix["cases"]):
        y = 95 + i * row
        fields = case["original_gt_workbook_fields"]
        draw.text((15, y + 9), f"#{case['number']:02d} {fields.get('C', '')[:12]}", fill="black", font=normal)
        for j, key in enumerate(IDS):
            status = case["statuses"][key]
            color = {"PARTIAL_CHANGE_EVIDENCE": "#fff0bb", "RECOGNITION_ONLY": "#d9eaff",
                     "AMBIGUOUS": "#ffd9d9", "REPRESENTATION_DIFFERENCE": "#eadfff",
                     "NOT_SUPPORTED": "#dddddd"}.get(status, "#f7f7f7")
            draw.rectangle((x0 + j * col, y, x0 + (j + 1) * col - 2, y + row - 3), fill=color, outline="#999999")
            draw.text((x0 + j * col + 6, y + 12), labels.get(status, status), fill="black", font=normal)
    draw.text((15, 830), "미평가는 미탐지 아님. 판독만은 사건 검출 아님. V2는 독립 후보 미구현.", fill="black", font=font(19))
    draw.text((15, 870), "근사 검토 창/bbox 중첩은 사건 적중 근거가 아니며 모든 성능 지표는 미평가.", fill="black", font=font(19))
    image.save(OUT / "algorithm_comparison_matrix.png")


def render_summary(rows):
    image = Image.new("RGB", (1900, 100 + 72 * len(rows)), "white")
    draw = ImageDraw.Draw(image)
    title, normal = font(26), font(17)
    draw.text((15, 10), "알고리즘 선정 제안: 운영 통합 승인 전", fill="black", font=title)
    draw.text((20, 50), "알고리즘       제안                  후보 수          측정 범위 및 비용", fill="black", font=normal)
    for i, item in enumerate(rows):
        y = 85 + 72 * i
        draw.rectangle((10, y, 1885, y + 67), fill="#f3f6fa" if i % 2 == 0 else "white")
        count = "N/A" if item["candidate_count"] is None else str(item["candidate_count"])
        draw.text((20, y + 4), f"{item['id']:<12} {item['selection_proposal']:<21} {count:<12} {item['cost']}", fill="black", font=normal)
        draw.text((20, y + 32), item["limitation"], fill="#333333", font=normal)
    image.save(OUT / "algorithm_selection_summary.png")


def render_cases(matrix):
    for case in matrix["cases"]:
        number = case["number"]
        sources = [TEXT / "task06-2" / f"case_{number:02d}_comparison.png",
                   NATIVE / f"case_{number:02d}_comparison.png"]
        panels = [(path, Image.open(path).convert("RGB")) for path in sources if path.exists()]
        if not panels:
            raise FileNotFoundError(f"No existing case image for {number}")
        w = max(im.width for _, im in panels)
        canvas = Image.new("RGB", (w, 110 + sum(im.height + 35 for _, im in panels)), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 5), f"사례 #{number:02d} | 기존 자동 결과의 사후 검토 — 사건 적중 확정 아님", font=font(22), fill="black")
        draw.text((10, 40), case["review_note"], font=font(15), fill="black")
        y = 85
        for path, im in panels:
            draw.text((10, y), relative(path), font=font(14), fill="black")
            y += 25
            canvas.paste(im, (0, y))
            y += im.height + 10
        canvas.save(OUT / case["case_image"])


def render_footprints():
    names = ("raster_only", "native_only", "common", "union")
    panels = []
    for name in names:
        image = Image.open(NATIVE / f"raster_native_footprint_{name}.png").convert("RGB")
        image.thumbnail((1000, 800))
        panels.append(image)
    w, h = max(im.width for im in panels), max(im.height for im in panels)
    canvas = Image.new("RGB", (2 * w, 90 + 2 * (h + 32)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 10), "Raster / V1 footprint 비교 — 픽셀 표현 비교이며 실제 사건 비교가 아님", font=font(24), fill="black")
    for i, (name, image) in enumerate(zip(names, panels)):
        x, y = (i % 2) * w, 65 + (i // 2) * (h + 32)
        draw.text((x + 5, y), name, font=font(18), fill="black")
        canvas.paste(image, (x, y + 28))
    canvas.save(OUT / "raster_native_footprint_comparison.png")


def render_paired_overlays(reference, target, result):
    alignment = result["alignment_result"]

    def canvases():
        return (Image.fromarray(reference.image[:, :, ::-1].copy()),
                Image.fromarray(target.image[:, :, ::-1].copy()))

    def projected(points):
        return [(float(x - .5), float(y - .5)) for x, y in
                transform_points(np.asarray(points, dtype=float), alignment.target_to_reference)]

    def target_points(points):
        return [(float(x - .5), float(y - .5)) for x, y in points]

    def box_points(box):
        x1, y1, x2, y2 = box
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]]

    def save(name, ref, tgt, explanation):
        canvas = Image.new("RGB", (ref.width + tgt.width, max(ref.height, tgt.height) + 60), "white")
        d = ImageDraw.Draw(canvas)
        d.text((10, 5), explanation, font=font(18), fill="black")
        d.text((10, 30), "REFERENCE: blue", font=font(17), fill="blue")
        d.text((ref.width + 10, 30), "TARGET: red", font=font(17), fill="red")
        canvas.paste(ref, (0, 60))
        canvas.paste(tgt, (ref.width, 60))
        canvas.save(OUT / f"overlay_{name}_paired.png")

    ref, tgt = canvases()
    removed_ref = transform_mask(
        np.asarray(result["removed_mask"], dtype=bool), alignment.target_to_reference,
        source=target.native_coordinate, destination=reference.native_coordinate)
    ref_array = np.array(ref)
    tgt_array = np.array(tgt)
    ref_array[removed_ref] = (0, 0, 255)
    tgt_array[np.asarray(result["added_mask"], dtype=bool)] = (255, 0, 0)
    save("raster", Image.fromarray(ref_array), Image.fromarray(tgt_array),
         "R: retained removed pixels projected to Reference; retained added pixels in Target. Not event matches.")

    ref, tgt = canvases()
    rd, td = ImageDraw.Draw(ref), ImageDraw.Draw(tgt)
    lsd = read(LSD / "lsd_evidence.json")["report"]["candidate_evidence"]
    for candidate in lsd:
        for geometry in candidate["geometry_target_native"]:
            points = geometry["points_target_edge"]
            if geometry["role"] == "REFERENCE_PROJECTED":
                rd.line(projected(points), fill="blue", width=1)
            elif geometry["role"] == "TARGET_OBSERVED":
                td.line(target_points(points), fill="red", width=1)
    save("lsd", ref, tgt, "L: candidate source segments; Reference restored from projected evidence. REVIEW, not confirmed changes.")

    ref, tgt = canvases()
    rd, td = ImageDraw.Draw(ref), ImageDraw.Draw(tgt)
    geometry = read(GEOMETRY / "geometry_evidence.json")["report"]["geometry_candidates"]
    for candidate in geometry:
        for ring in candidate["outer_rings_target_edge"]:
            closed = ring + [ring[0]]
            if candidate["relation_hypothesis"] == "REMOVED_GEOMETRY_REGION":
                rd.line(projected(closed), fill="blue", width=1)
            elif candidate["relation_hypothesis"] == "ADDED_GEOMETRY_REGION":
                td.line(target_points(closed), fill="red", width=1)
    save("g0", ref, tgt, "G0: binary residual contours; Reference contours projected from comparison space. REVIEW.")

    ref, tgt = canvases()
    rd, td = ImageDraw.Draw(ref), ImageDraw.Draw(tgt)
    for candidate in read(GEOMETRY / "shape_comparison" / "geometry_shape_evidence.json")["candidates"]:
        rd.line(projected(box_points(candidate["reference_bbox_xyxy_target_edge"])), fill="blue", width=1)
        td.line(target_points(box_points(candidate["target_bbox_xyxy_edge"])), fill="red", width=1)
    save("g1", ref, tgt, "G1: paired candidate bounding boxes, not changed pixels. Reference restored from projected boxes. REVIEW.")


def main():
    reference, target, result, _, prior, baseline = validate_inputs()
    rows = inventory()
    matrix = case_matrix()
    counts = {
        "R": baseline["change_regions"],
        "L": len(read(LSD / "lsd_evidence.json")["report"]["candidate_evidence"]),
        "G0": len(read(GEOMETRY / "geometry_evidence.json")["report"]["geometry_candidates"]),
        "G1": len(read(GEOMETRY / "shape_comparison" / "geometry_shape_evidence.json")["candidates"]),
        "T1": len(read(TEXT / "task06-2" / "text_change_candidates.json")["candidates"]),
        "T2": len(read(TEXT / "t2_local_visual_evidence.json")["candidates"]),
        "V1": len(read(NATIVE / "v1_geometry_change_evidence.json")["candidates"]),
        "V2": len(read(NATIVE / "v2_representation_change_evidence.json")["candidates"]),
        "V3": len(read(NATIVE / "v3_text_complementary_evidence.json")["candidates"]),
    }
    expected = {"R": 114, "L": 606, "G0": 4675, "G1": 2161,
                "T1": 423, "T2": 629, "V1": 1621, "V2": 0, "V3": 421}
    if counts != expected:
        raise RuntimeError(f"Evidence candidate counts changed: {counts}")
    dependencies = production_imports()
    if dependencies:
        raise RuntimeError(f"Unexpected production model imports: {dependencies}")
    overlay_files = {
        "R_paired": relative(OUT / "overlay_raster_paired.png"),
        "L_paired": relative(OUT / "overlay_lsd_paired.png"),
        "G0_paired": relative(OUT / "overlay_g0_paired.png"),
        "G1_paired": relative(OUT / "overlay_g1_paired.png"),
        "R_L_target_candidates": relative(LSD / "raster_lsd_overlap.png"),
        "L_reference_observations": relative(LSD / "reference_lsd_observations.png"),
        "L_target_candidates": relative(LSD / "lsd_change_candidates.png"),
        "G0_target_candidates": relative(GEOMETRY / "geometry_change_candidates.png"),
        "G1_target_candidates": relative(GEOMETRY / "shape_comparison" / "g1_shape_change_candidates.png"),
        "T1_task06_2_paired_candidates": relative(TEXT / "task06-2" / "automatic_ocr_paired.png"),
        "T2_task06_2_paired_candidates": relative(TEXT / "task06-2" / "automatic_visual_paired.png"),
        "V1_paired_candidates": relative(NATIVE / "automatic_v1_paired.png"),
        "V3_paired_candidates": relative(NATIVE / "automatic_v3_paired.png"),
    }
    render_paired_overlays(reference, target, result)
    if any(not (ROOT / p).is_file() for p in overlay_files.values()):
        raise FileNotFoundError("An overlay listed by the selection report is missing")
    selection = {"status": "PROPOSAL_NOT_OPERATIONAL_INTEGRATION", "algorithms": rows,
                 "additional_components": {
                     "PP-OCRv5": "CONDITIONAL", "PP-OCRv6": "CONDITIONAL",
                     "cross_recognition": "RESEARCH_ONLY", "broad_local_reobservation": "RESEARCH_ONLY",
                     "P5_P6_symbol_preprocessing": "RESEARCH_ONLY", "local_high_resolution_pdf": "RESEARCH_ONLY",
                     "native_text_extraction": "CONDITIONAL", "pdf_rendering": "EXISTING_REQUIRED_INPUT_FUNCTION"},
                 "reason": "Conditional proposals require further evidence and user approval before integration; complementary event benefit is unverified."}
    audit = {"production_static_import_scan": dependencies, "scope": ["main.py", "app.py", "floorplan_change", "backend"],
             "limitations": "Static AST imports do not prove absence of all dynamic loading; existing CPU pipeline was executed.",
             "operational_requirements": relative(ROOT / "requirements.txt"),
             "ppocr_research_requirements": relative(ROOT / "requirements-ppocr-research-cpu.txt"),
             "existing_ppocr": "Separate experimental code, not an integrated production path.",
             "optional_roi_ocr": "Separate pytesseract/Tesseract API; not PP-OCR and not default pipeline.",
             "pipeline_baseline": baseline,
             "cuda_visible_devices_for_this_report_run": os.environ.get("CUDA_VISIBLE_DEVICES", "UNSET"),
             "cached_ppocr_cpu_smoke": {"input": "comparison_validation/stage06_text_change/task06-2/local_crops/R062-00001.png",
                 "paddle": "3.3.1 CPU, is_compiled_with_cuda=False", "paddleocr": "3.7.0",
                 "models": ["korean_PP-OCRv5_mobile_rec", "PP-OCRv6_medium_rec"],
                 "execution_status": "COMPLETED_IN_PRIOR_VALIDATION",
                 "scope": "One recognizer crop each in the existing environment; not rerun by this report builder, detector validation, or accuracy assessment."}}
    excluded = {"selection": "EXCLUDED", "models": ["GLM-OCR", "PaddleOCR-VL", "GOT-OCR 2.0", "DeepSeek-OCR", "other generative OCR/VLM"],
                "production_imports_found": dependencies, "reason": "Not connected to existing production pipeline; no verified incremental event and GPU/generative deployment costs.",
                "research_artifacts": "Preserved unchanged; not re-executed."}
    costs = {"measurement_warning": "Historic single runs have differing workloads; not directly comparable benchmarks.",
             "geometry": read(GEOMETRY / "shape_comparison" / "geometry_shape_report.json")["raster"],
             "per_algorithm": {r["id"]: r["cost"] for r in rows},
             "native_experiment": read(NATIVE / "execution_cost_report.json"),
             "local_reobservation": read(TEXT / "task06-2" / "execution_cost_report.json"),
             "ppv5_initial": "3.07 s load + 435.94 s observations including rotations and local crops",
             "ppv6_full_roi_and_tiles": "68.70 s Reference + 69.99 s Target, CPU",
             "independent_raster_only_cost": "NOT_SEPARATELY_MEASURED"}
    complement = {
        "status": "QUALITATIVE_ONLY", "raster": "#2 OCR bbox raw 11, retained 0; event attribution remains unresolved.",
        "L": "Additional event versus Raster NOT_EVALUATED; split/merge ambiguity widespread.",
        "G0": "Potential independent region evidence; incremental event NOT_EVALUATED.",
        "G1": "Additional shape attributes observed; validated added event beyond G0 NOT_EVALUATED.",
        "T1": "#1/#2 paired readings and #5/#6 crop readings; event-level extra discovery NOT_EVALUATED.",
        "T2": "#2 local residuals exist but detection is limited to detector polygon and cause is ambiguous.",
        "V1": "Support residuals include unchanged WD/930; additional event NOT_EVALUATED.",
        "V3": "Reference native text reinforces #1/#2 OCR; no demonstrated new event; Target native words zero.",
        "P-OCR": "Full-page versus PP ROI mismatch; additional valid information NOT_EVALUATED.",
        "native_footprints": read(NATIVE / "raster_native_incremental_report.json"),
        "visualizations": overlay_files,
        "footprint_images": {name: relative(NATIVE / f"raster_native_footprint_{name}.png")
                             for name in ("raster_only", "native_only", "common", "union")},
        "metric_status": "NOT_EVALUATED"}
    write("algorithm_inventory.json", {"algorithms": rows, "overlay_files": overlay_files})
    write("algorithm_comparison_report.json", {"verified_candidate_counts": counts, "raster_baseline": baseline,
          "frame_ids": [reference.frame_id, target.frame_id], "transform_id": result["alignment_result"].reference_to_target.transform_id,
          "roi_mask_sha256": prior["roi_mask_sha256"], "case_matrix": "event_evidence_matrix.json",
          "task06_status": "PARTIAL", "task07_status": "PARTIAL", "generalization": "NOT_EVALUATED"})
    write("event_evidence_matrix.json", matrix)
    write("complementarity_analysis.json", complement)
    write("algorithm_execution_cost_report.json", costs)
    write("algorithm_selection_proposal.json", selection)
    write("runtime_dependency_audit.json", audit)
    write("excluded_models_report.json", excluded)
    render_matrix(matrix)
    render_summary(rows)
    render_cases(matrix)
    render_footprints()
    print("Task 08 report generated; baseline:", baseline)


if __name__ == "__main__":
    main()
