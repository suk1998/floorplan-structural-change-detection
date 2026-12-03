"""Post-hoc source-sample diagnostics; visual labels are never inputs to matching."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


DIRECTORY = Path(__file__).resolve().parent
METRICS = ("type_similarity", "number_similarity", "code_similarity",
           "type_margin", "number_margin", "code_margin")


def _range(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "max": None, "median": None}
    return {"count": len(values), "min": min(values), "max": max(values),
            "median": float(np.median(values))}


def _format_score(value: float | None) -> str:
    return "none" if value is None else f"{value:.4f}"


def evaluate(result_path: Path, output: Path) -> dict[str, Any]:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    observations_path = DIRECTORY / "84a_reference" / "observations.json"
    observations = json.loads(observations_path.read_text(encoding="utf-8"))
    reviewed = {o["symbol_observation_id"]: o for o in observations["observations"]}
    if (result["frame"]["frame_id"] != observations["frame"]["frame_id"] or
            len(result["matches"]) != len(reviewed) or
            {m["symbol_observation_id"] for m in result["matches"]} != set(reviewed)):
        raise ValueError("This source-sample evaluation requires the original 44 reviewed observations.")
    rows = []
    for match in result["matches"]:
        observation = reviewed[match["symbol_observation_id"]]
        annotation = observation["visual_review"] if observation["reviewed_code"] else None
        types = match["type_matching"]["value_rankings"]
        numbers = match["number_matching"]["value_rankings"]
        codes = match["ranked_code_candidates"]
        if bool(annotation) != match["exact_library_source_observation"]:
            raise ValueError("Evaluation labels disagree with library source membership.")
        expected_type = annotation["lower_type"] if annotation else None
        expected_number = annotation["upper_number"] if annotation else None
        expected_code = observation["reviewed_code"]
        rows.append({
            "observation_id": match["symbol_observation_id"],
            "path_index": observation["source_path_index"],
            "review_group": "LIBRARY_SOURCE_CODE" if annotation else observation["visual_kind"],
            "expected_type": expected_type, "expected_number": expected_number, "expected_code": expected_code,
            "top1_type": types[0]["value"] if types else None,
            "top1_number": numbers[0]["value"] if numbers else None,
            "top1_code": match["top1_code_candidate"],
            "independent_components_code": match["independent_top1_components_code"],
            "type_similarity": types[0]["score"] if types else None,
            "number_similarity": numbers[0]["score"] if numbers else None,
            "code_similarity": codes[0]["score"] if codes else None,
            "type_margin": match["type_matching"]["margin"],
            "number_margin": match["number_matching"]["margin"],
            "code_margin": match["code_matching_margin"],
            "expected_type_rank": next((c["rank"] for c in types if c["value"] == expected_type), None),
            "expected_number_rank": next((c["rank"] for c in numbers if c["value"] == expected_number), None),
            "expected_code_rank": next((c["rank"] for c in codes if c["code"] == expected_code), None),
            "top_tied_code_count": len(match["top_score_tied_codes"]),
            "top_tied_codes": ";".join(match["top_score_tied_codes"]),
            "catalog_absent_candidate_count": sum(c["catalog_entry_iri"] is None for c in codes),
            "candidate_status": match["status"],
        })
    source = [r for r in rows if r["review_group"] == "LIBRARY_SOURCE_CODE"]
    noncode = [r for r in rows if r["review_group"] != "LIBRARY_SOURCE_CODE"]
    distributions = {}
    for metric in METRICS:
        a = _range([r[metric] for r in source if r[metric] is not None])
        b = _range([r[metric] for r in noncode if r[metric] is not None])
        overlap = None
        if a["count"] and b["count"]:
            left, right = max(a["min"], b["min"]), min(a["max"], b["max"])
            overlap = [left, right] if left <= right else None
        distributions[metric] = {"library_source_codes": a, "reviewed_noncodes": b,
                                 "observed_range_overlap": overlap}
    summary = {
        "status": "RESUBSTITUTION_ON_LIBRARY_SOURCE_NOT_INDEPENDENT_ACCURACY",
        "source_matches": str(result_path), "observation_count": len(rows),
        "review_groups": dict(Counter(r["review_group"] for r in rows)),
        "source_code_count": len(source),
        "source_type_top1_correct": sum(r["expected_type_rank"] == 1 for r in source),
        "source_number_top1_correct": sum(r["expected_number_rank"] == 1 for r in source),
        "source_code_top1_correct": sum(r["expected_code_rank"] == 1 for r in source),
        "ranked_observations": sum(r["candidate_status"] == "RANKED_UNCLASSIFIED" for r in rows),
        "observations_without_complete_pair": sum(r["code_similarity"] is None for r in rows),
        "noncode_top_score_ties": sum(r["top_tied_code_count"] > 1 for r in noncode),
        "observations_with_different_independent_and_combined_top1":
            [r["path_index"] for r in rows if r["top1_code"] != r["independent_components_code"]],
        "catalog_absent_candidate_count": sum(r["catalog_absent_candidate_count"] for r in rows),
        "distributions": distributions,
        "limitations": [
            "All 18 reviewed code observations supplied the library samples.",
            "Matching receives neither evaluation labels nor Native PDF text.",
            "The 26 noncode observations still contain visible circular strokes.",
            "No acceptance threshold, code presence decision or independent accuracy evaluation.",
            "Code score uses min(type, number); tied codes are preserved, lexical ordering is not evidence.",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    with (output / "evaluation.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    image = np.full((len(METRICS)*160, 1150, 3), 255, np.uint8)
    for row_index, metric in enumerate(METRICS):
        y = row_index*160
        cv2.putText(image, metric, (12, y+20), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1)
        for group_name, group, baseline, color in (
                ("Library source codes", source, y+55, (210, 80, 0)),
                ("Reviewed noncodes", noncode, y+105, (0, 50, 210))):
            cv2.putText(image, group_name, (12, baseline), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
            cv2.line(image, (250, baseline), (1120, baseline), (220, 220, 220), 1)
            for index, record in enumerate(group):
                if record[metric] is not None:
                    cv2.circle(image, (250+round(870*record[metric]), baseline+(index % 5-2)*4),
                               3, color, -1)
        for tick in range(6):
            x = 250+round(870*tick/5)
            cv2.putText(image, f"{tick/5:.1f}", (x-10, y+143),
                        cv2.FONT_HERSHEY_SIMPLEX, .4, (60, 60, 60), 1)
    if not cv2.imwrite(str(output / "score_distributions.png"), image):
        raise OSError("Could not save circular score distributions.")
    gallery = np.full((((len(rows)+5)//6)*240, 6*225, 3), 255, np.uint8)
    for index, record in enumerate(rows):
        x, y = index % 6*225, index // 6*240
        observation = reviewed[record["observation_id"]]
        crop = cv2.imread(str(observations_path.parent / observation["crop_files"]["original"]))
        if crop is None:
            raise ValueError(f"Original crop is missing: {record['observation_id']}")
        preview = cv2.resize(crop, (105, 105), interpolation=cv2.INTER_NEAREST)
        gallery[y+28:y+133, x+55:x+160] = preview
        lines = [
            f"path:{record['path_index']}  seed:{record['expected_code'] or '-'}",
            f"Type: {record['top1_type']} {_format_score(record['type_similarity'])}",
            f"Number: {record['top1_number']} {_format_score(record['number_similarity'])}",
            f"Code: {record['top1_code']} {_format_score(record['code_similarity'])}",
            f"Code margin: {_format_score(record['code_margin'])} ties:{record['top_tied_code_count']}",
        ]
        for line_index, text in enumerate(lines):
            line_y = y+17 if line_index == 0 else y+137+line_index*18
            cv2.putText(gallery, text, (x+5, line_y), cv2.FONT_HERSHEY_SIMPLEX,
                        .4, (0, 0, 0), 1)
    if not cv2.imwrite(str(output / "matching_contact_sheet.png"), gallery):
        raise OSError("Could not save circular matching gallery.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matches", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = evaluate(args.matches, args.output)
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in ("distributions", "limitations")}, indent=2))


if __name__ == "__main__":
    main()
