"""Fixed-library held-out observations; reference transcriptions are post-hoc only."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np
import pymupdf

from backend.geometry.space_grounding_geometry import vector_observations
from comparison_validation.circular_code_symbols.evaluate_library import METRICS, _format_score, _range
from floorplan_change.circular_symbol_library import DEFAULT_LIBRARY, match_circular_symbols
from floorplan_change.circular_symbol_observation import frame_crops
from floorplan_change.coordinates import transform_points
from floorplan_change.ui.pdf_loader import load_frame_bytes


DRAWINGS = (("84a-target", "TARGET", 4), ("84b-reference", "REFERENCE", 5),
            ("84b-target", "TARGET", 5), ("84c-reference", "REFERENCE", 6),
            ("84c-target", "TARGET", 6))


def _json(path: Path, data: Any) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)


def _image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot save image: {path}")


def _gallery(items: list[tuple[np.ndarray, list[str]]], path: Path) -> None:
    if not items:
        return
    image = np.full((((len(items)+4)//5)*260, 5*260, 3), 255, np.uint8)
    for index, (crop, lines) in enumerate(items):
        x, y = index % 5*260, index // 5*260
        scale = min(140/crop.shape[1], 125/crop.shape[0])
        preview = cv2.resize(crop, (round(crop.shape[1]*scale), round(crop.shape[0]*scale)),
                             interpolation=cv2.INTER_NEAREST)
        image[y+28:y+28+preview.shape[0], x+55:x+55+preview.shape[1]] = preview
        for line_index, line in enumerate(lines):
            position = (x+5, y+17 if line_index == 0 else y+151+line_index*17)
            cv2.putText(image, line, position, cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 1)
    _image(path, image)


def observe(reference: Path, target: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    library_hash = hashlib.sha256(DEFAULT_LIBRARY.read_bytes()).hexdigest()
    for name, role, page_number in DRAWINGS:
        pdf = reference if role == "REFERENCE" else target
        frame = load_frame_bytes(pdf.read_bytes(), pdf.name, role, page_number, 2)
        if frame.pdf_metadata is None:
            raise ValueError("This evaluation requires PDF coordinates.")
        with pymupdf.open(pdf) as document:
            page = document[page_number-1]
            vector = vector_observations(page, frame.pdf_metadata.page_to_native.matrix)
            words = page.get_text("words")
        circles = []
        for symbol in vector["symbols"]:
            identifier = frame.frame_id + ":" + symbol["id"]
            circles.append({
                "id": identifier, "type": "Symbol", "status": "PROPOSED",
                "frame_id": frame.frame_id, "coordinate_id": frame.native_coordinate.coordinate_id,
                "bbox_native": symbol["bbox"], "center_native": symbol["center"],
                "evidence_ids": [identifier], "ocr_observation_ids": [], "code_candidates": [],
                "reason_codes": ["CIRCLE_AND_CODE_DO_NOT_IDENTIFY_PHYSICAL_OPENING"],
            })
        inventory = {
            "version": "existing_circle_inventory/1",
            **{key: frame.metadata()[key] for key in
               ("source_sha256", "page_index", "render_scale", "frame_id", "role")},
            "coordinate_id": frame.native_coordinate.coordinate_id,
            "source_method": "UNCHANGED_VECTOR_OBSERVATIONS_FOUR_BEZIER_CIRCLE_DETECTOR",
            "circles": circles,
        }
        folder = output / name
        folder.mkdir()
        (folder / "crops").mkdir()
        _json(folder / "inventory.json", inventory)
        # Match before reading any native text or constructing reference proposals.
        result = match_circular_symbols(frame, inventory)
        if result["shares_library_source_pdf_page"]:
            raise ValueError("Held-out evaluation cannot use the library source page.")
        _json(folder / "matches.json", result)
        proposals, panels = [], []
        overlay = frame.image.copy()
        for index, match in enumerate(result["matches"], 1):
            circle = match["source_observation"]
            geometry, crops = frame_crops(frame, circle)
            path_index = int(circle["id"].split(":pdf_path:")[1].split(":")[0])
            for kind, crop in crops.items():
                _image(folder / "crops" / f"{path_index}-{kind}.png", crop)
            native = {"upper": [], "lower": []}
            for word in words:
                point = transform_points([[(word[0]+word[2])/2, (word[1]+word[3])/2]],
                                         frame.pdf_metadata.page_to_native)[0]
                x1, y1, x2, y2 = geometry["bbox_native"]
                if x1 <= point[0] <= x2 and y1 <= point[1] <= y2:
                    half = "upper" if point[1] < geometry["split_y_native"] else "lower"
                    native[half].append({"text": word[4], "bbox_pdf_page": list(word[:4])})
            upper = " ".join(w["text"] for w in native["upper"])
            lower = " ".join(w["text"] for w in native["lower"])
            proposals.append({
                "observation_id": circle["id"], "path_index": path_index, "review_group": "UNREVIEWED",
                "expected_type": None, "expected_number": None, "native_pdf_words": native,
                "native_code_hint": lower+"/"+upper if re.fullmatch("[A-Z]+", lower)
                    and re.fullmatch("[0-9]+", upper) else None,
            })
            panels.append((crops["original"], [
                f"{index} path:{path_index}", f"PDF upper: {upper}", f"PDF lower: {lower}",
                f"Components: {match['independent_top1_components_code']}",
                f"Code: {match['top1_code_candidate']} ties:{len(match['top_score_tied_codes'])}",
            ]))
            cx, cy = geometry["center_native"]
            cv2.circle(overlay, (round(cx), round(cy)), round(geometry["radius_native_px"])+3, (0, 0, 220), 1)
            cv2.putText(overlay, str(index), (round(cx)+5, round(cy)-7),
                        cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 220), 1)
        _json(folder / "review_proposals.json", proposals)
        _gallery(panels, folder / "all_crops.png")
        _image(folder / "locations.png", overlay)
        print(name, len(circles), "circles;", sum(p["native_code_hint"] is not None for p in proposals),
              "native code hints", flush=True)
    if hashlib.sha256(DEFAULT_LIBRARY.read_bytes()).hexdigest() != library_hash:
        raise ValueError("Circular library changed during the experiment.")


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    codes = [r for r in rows if r["review_group"] == "CODE"]
    noncodes = [r for r in rows if r["review_group"] != "CODE"]
    distributions = {}
    for metric in METRICS:
        a = _range([r[metric] for r in codes if r[metric] is not None])
        b = _range([r[metric] for r in noncodes if r[metric] is not None])
        overlap = None
        if a["count"] and b["count"]:
            left, right = max(a["min"], b["min"]), min(a["max"], b["max"])
            overlap = [left, right] if left <= right else None
        distributions[metric] = {"codes": a, "noncodes": b, "range_overlap": overlap}
    return {
        "observations": len(rows), "reviewed_codes": len(codes), "reviewed_noncodes": len(noncodes),
        "type_top1_correct": sum(r["expected_type_rank"] == 1 for r in codes),
        "number_top1_correct": sum(r["expected_number_rank"] == 1 for r in codes),
        "code_first_correct": sum(r["expected_code_rank"] == 1 for r in codes),
        "code_unique_top1_correct": sum(r["expected_code_rank"] == 1 and r["code_ties"] == 1 for r in codes),
        "component_pair_correct": sum(r["expected_type_rank"] == 1 and r["expected_number_rank"] == 1
                                      for r in codes),
        "code_first_wrong": sum(r["expected_code_rank"] != 1 for r in codes),
        "code_correct_first_but_tied": sum(r["expected_code_rank"] == 1 and r["code_ties"] > 1 for r in codes),
        "code_truth_in_top_tie": sum(r["truth_in_top_tie"] for r in codes),
        "code_observations_with_ties": sum(r["code_ties"] > 1 for r in codes),
        "noncode_observations_with_ties": sum(r["code_ties"] > 1 for r in noncodes),
        "no_complete_pair": sum(r["candidate_status"] == "NO_COMPLETE_COMPONENT_PAIR" for r in rows),
        "distributions": distributions,
    }


def _review_by_path(labels: dict[str, Any], observed_paths: set[int]) -> dict[int, dict[str, Any]]:
    annotations = [
        {"path_index": path, "review_group": "CODE", "expected_type": family, "expected_number": number}
        for path, family, number in labels["codes"]
    ]
    for key, group in (("other_annotation_path_indices", "OTHER_ANNOTATION"),
                       ("no_visible_code_path_indices", "NO_VISIBLE_CODE")):
        annotations.extend({"path_index": path, "review_group": group,
                            "expected_type": None, "expected_number": None} for path in labels[key])
    by_path = {r["path_index"]: r for r in annotations}
    if len(by_path) != len(annotations) or set(by_path) != observed_paths:
        raise ValueError("Visual review coverage must be exact and unique.")
    return by_path


def _distributions(rows: list[dict[str, Any]], path: Path) -> None:
    image = np.full((len(METRICS)*170, 1200, 3), 255, np.uint8)
    for metric_index, metric in enumerate(METRICS):
        y = metric_index*170
        cv2.putText(image, metric, (8, y+20), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
        for label, group, baseline, color in (
                ("Codes", [r for r in rows if r["review_group"] == "CODE"], y+60, (210, 80, 0)),
                ("Noncodes", [r for r in rows if r["review_group"] != "CODE"], y+115, (0, 50, 210))):
            cv2.putText(image, label, (8, baseline), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
            cv2.line(image, (220, baseline), (1170, baseline), (220, 220, 220), 1)
            for i, record in enumerate(group):
                if record[metric] is not None:
                    cv2.circle(image, (220+round(record[metric]*950), baseline+(i % 7-3)*3), 2, color, -1)
        for tick in range(6):
            cv2.putText(image, f"{tick/5:.1f}", (210+190*tick, y+158),
                        cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 1)
    _image(path, image)


def _comparison(folder: Path, match: dict[str, Any], truth: dict[str, Any], kind: str,
                samples: dict[str, Any], output: Path) -> dict[str, Any]:
    ranked = match[kind+"_matching"]["value_rankings"]
    winner = ranked[0] if ranked else None
    correct = next((r for r in ranked if r["value"] == truth["expected_"+kind]), None)
    half = "upper" if kind == "number" else "lower"
    original = cv2.imread(str(folder / "crops" / f"{truth['path_index']}-original.png"))
    query = cv2.imread(str(folder / "crops" / f"{truth['path_index']}-{half}.png"))
    if original is None or query is None:
        raise ValueError("Comparison crop missing.")
    image = np.full((240, 1100, 3), 255, np.uint8)
    images = [("Query original", original), ("Query half", query),
              ("Query 64x32", cv2.resize(query, (64, 32), interpolation=cv2.INTER_NEAREST))]
    for label, entry in (("Top1", winner), ("Truth", correct)):
        if entry is not None:
            gray = np.array(samples[entry["sample_id"]]["frame_gray"], dtype=np.uint8)
            images.append((f"{label} {entry['value']} {entry['score']:.4f}",
                           cv2.cvtColor(cv2.resize(gray, (64, 32), interpolation=cv2.INTER_NEAREST),
                                        cv2.COLOR_GRAY2BGR)))
    for column, (label, crop) in enumerate(images):
        scale = min(185/crop.shape[1], 120/crop.shape[0])
        preview = cv2.resize(crop, (round(crop.shape[1]*scale), round(crop.shape[0]*scale)),
                             interpolation=cv2.INTER_NEAREST)
        image[55:55+preview.shape[0], column*220+10:column*220+10+preview.shape[1]] = preview
        cv2.putText(image, label, (column*220+5, 25), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1)
    cv2.putText(image, f"{folder.name} path:{truth['path_index']} {kind} original arcs unchanged",
                (10, 220), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
    _image(output, image)
    return {"drawing": folder.name, "path_index": truth["path_index"], "component": kind,
            "expected_value": truth["expected_"+kind], "top1": winner,
            "correct_value_candidate": correct, "comparison_file": output.name,
            "arc_causality": "NOT_TESTED_NO_ABLATION"}


def evaluate(output: Path, review_path: Path) -> None:
    review = json.loads(review_path.read_text(encoding="utf-8"))
    reviews = review["drawings"]
    if set(reviews) != {d[0] for d in DRAWINGS}:
        raise ValueError("Review must cover exactly the five requested drawings.")
    rows, summaries, failures, comparisons = [], {}, [], []
    samples = {s["sample_id"]: s for s in json.loads(
        DEFAULT_LIBRARY.read_text(encoding="utf-8"))["samples"]}
    evaluation = output / "evaluation"
    evaluation.mkdir(exist_ok=False)
    (evaluation / "comparisons").mkdir()
    for name, _, _ in DRAWINGS:
        folder = output / name
        result = json.loads((folder / "matches.json").read_text(encoding="utf-8"))
        labels = reviews[name]
        observed_paths = {int(m["symbol_observation_id"].split(":pdf_path:")[1].split(":")[0])
                          for m in result["matches"]}
        by_path = _review_by_path(labels, observed_paths)
        local, panels = [], []
        for index, match in enumerate(result["matches"], 1):
            truth = by_path[int(match["symbol_observation_id"].split(":pdf_path:")[1].split(":")[0])]
            group = truth["review_group"]
            if group not in ("CODE", "NO_VISIBLE_CODE", "OTHER_ANNOTATION"):
                raise ValueError("Every observation requires a reviewed group.")
            if group == "CODE":
                if (not isinstance(truth["expected_type"], str) or
                        re.fullmatch("[A-Z]+", truth["expected_type"]) is None or
                        not isinstance(truth["expected_number"], str) or
                        re.fullmatch("[0-9]+", truth["expected_number"]) is None):
                    raise ValueError("Code references require independent type and number strings.")
            elif truth["expected_type"] is not None or truth["expected_number"] is not None:
                raise ValueError("Noncodes cannot carry code reference labels.")
            code = truth["expected_type"]+"/"+truth["expected_number"] if group == "CODE" else None
            row = {
                "drawing": name, "ordinal": index, "observation_id": match["symbol_observation_id"],
                "path_index": truth["path_index"], "review_group": group,
                "expected_type": truth["expected_type"], "expected_number": truth["expected_number"],
                "expected_code": code, "top1_code": match["top1_code_candidate"],
                "independent_components_code": match["independent_top1_components_code"],
                "code_similarity": match["ranked_code_candidates"][0]["score"]
                    if match["ranked_code_candidates"] else None,
                "code_margin": match["code_matching_margin"],
                "expected_code_rank": next((c["rank"] for c in match["ranked_code_candidates"]
                                           if c["code"] == code), None),
                "truth_in_top_tie": code in match["top_score_tied_codes"] if code else False,
                "code_ties": len(match["top_score_tied_codes"]),
                "top_tied_codes": ";".join(match["top_score_tied_codes"]),
                "candidate_status": match["status"],
                "center_x_native": match["geometry"]["center_native"][0],
                "center_y_native": match["geometry"]["center_native"][1],
                "radius_native_px": match["geometry"]["radius_native_px"],
                "center_x_pdf": match["geometry"]["pdf_page"]["center"][0],
                "center_y_pdf": match["geometry"]["pdf_page"]["center"][1],
            }
            for kind in ("type", "number"):
                component = match[kind+"_matching"]
                ranked = component["value_rankings"]
                row["top1_"+kind] = ranked[0]["value"] if ranked else None
                row[kind+"_similarity"] = ranked[0]["score"] if ranked else None
                row[kind+"_margin"] = component["margin"]
                row["expected_"+kind+"_rank"] = next(
                    (c["rank"] for c in ranked if c["value"] == truth["expected_"+kind]), None)
            row["identification_failure"] = group == "CODE" and (
                row["expected_type_rank"] != 1 or row["expected_number_rank"] != 1 or
                row["expected_code_rank"] != 1 or row["code_ties"] != 1)
            crop = cv2.imread(str(folder / "crops" / f"{truth['path_index']}-original.png"))
            if crop is None:
                raise ValueError("Original crop missing.")
            lines = [f"{name} path:{truth['path_index']}", f"Truth: {code or group}",
                     f"Type: {row['top1_type']} ({_format_score(row['type_similarity'])})",
                     f"Number: {row['top1_number']} ({_format_score(row['number_similarity'])})",
                     f"Code: {row['top1_code']} ties:{row['code_ties']}",
                     f"GT rank: {row['expected_code_rank']} margin:{_format_score(row['code_margin'])}"]
            panels.append((crop, lines))
            if row["identification_failure"]:
                failures.append((crop, lines))
                for kind in ("type", "number"):
                    if row["expected_"+kind+"_rank"] != 1:
                        comparisons.append(_comparison(
                            folder, match, truth, kind, samples, evaluation / "comparisons" /
                            f"{name}-{truth['path_index']}-{kind}.png"))
            local.append(row)
        _gallery(panels, evaluation / f"{name}-results.png")
        _distributions(local, evaluation / f"{name}-distributions.png")
        rows.extend(local)
        summaries[name] = _summary(local)
    _json(evaluation / "summary.json", {
        "scope": "FIVE_HELD_OUT_DRAWINGS_FIXED_LIBRARY_NO_THRESHOLD",
        "review_sha256": hashlib.sha256(review_path.read_bytes()).hexdigest(),
        "review_basis": review["review_basis"],
        "drawings": summaries, "pooled": _summary(rows),
        "limitations": ["Detected circles only; no exhaustive missed-symbol ground truth.",
                        "Same project, source page held out; not cross-project generalization.",
                        "Noncode rankings are not presence classifications; ties are not unique identifications.",
                        "Arc causality is not tested: no arc removal or internal-only feature experiment."],
    })
    with (evaluation / "observations.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _gallery(failures, evaluation / "failure_crops.png")
    _json(evaluation / "component_failures.json", comparisons)
    _distributions(rows, evaluation / "score_distributions.png")
    print(json.dumps({name: {k: v for k, v in summary.items() if k != "distributions"}
                      for name, summary in summaries.items()}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    observe_parser = sub.add_parser("observe")
    observe_parser.add_argument("reference_pdf", type=Path)
    observe_parser.add_argument("target_pdf", type=Path)
    observe_parser.add_argument("output", type=Path)
    evaluate_parser = sub.add_parser("evaluate")
    evaluate_parser.add_argument("output", type=Path)
    evaluate_parser.add_argument("review", type=Path)
    args = parser.parse_args()
    if args.command == "observe":
        observe(args.reference_pdf, args.target_pdf, args.output)
    else:
        evaluate(args.output, args.review)


if __name__ == "__main__":
    main()
