"""Generate six review-only circular maps using existing observations and matchers."""

import argparse
from collections import Counter
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf

from comparison_validation.circular_code_symbols.evaluate_drawings import (
    DRAWINGS, _image, _json, _review_by_path,
)
from comparison_validation.circular_code_symbols.experiment_frame_exclusion import (
    METHOD, RULE_PATH, _ink, _page_paths, combine, frame_masks, rank_component,
)
from floorplan_change.circular_symbol_library import DEFAULT_LIBRARY, _digest
from floorplan_change.circular_symbol_map import build_circular_symbol_map
from floorplan_change.circular_symbol_observation import frame_crops
from floorplan_change.ui.pdf_loader import load_frame_bytes


DIRECTORY = Path(__file__).resolve().parent


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_excluded(pdf: Path, frame: Any, baseline: dict[str, Any],
                     library: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rule = _read(RULE_PATH)
    if pymupdf.TOOLS.show_aa_level() != rule["antialiasing"]:
        raise ValueError("Renderer settings differ from the unchanged frame-exclusion rule.")
    if _sha(RULE_PATH) != _read(DIRECTORY / "frame_exclusion_v1" / "summary.json")["rule_sha256"]:
        raise ValueError("The fixed frame-exclusion rule has changed.")
    if frame.frame_id != library["source_frame"]["frame_id"]:
        raise ValueError("Source matching requires the original library drawing frame.")
    originals = {m["symbol_observation_id"]: m for m in baseline["matches"]}
    prepared = []
    for sample in library["samples"]:
        observed = sample["source"]
        _, crops = frame_crops(frame, originals[observed["symbol_observation_id"]]["source_observation"])
        half = observed["half"]
        np.testing.assert_array_equal(np.array(sample["frame_gray"], np.uint8),
                                      cv2.cvtColor(crops[half], cv2.COLOR_BGR2GRAY))
        index = int(observed["symbol_observation_id"].split(":pdf_path:")[1].split(":")[0])
        mask_path = DIRECTORY / "frame_exclusion_v1" / "library_masks" / f"{index}-{half}_64x32-valid.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (32, 64) or not np.isin(mask, [0, 255]).all():
            raise ValueError(f"Missing or invalid fixed library mask: {mask_path}")
        prepared.append({**sample, "image": _ink(crops[half]), "valid": mask == 255})
    paths, segments = _page_paths(pdf, frame.page_index)
    results, provenance = [], []
    for original in baseline["matches"]:
        geometry, crops = frame_crops(frame, original["source_observation"])
        if json.loads(json.dumps(geometry)) != original["geometry"]:
            raise ValueError("The original circular geometry has changed.")
        masks, meta = frame_masks(frame, original["source_observation"], paths, segments, rule)
        for sample in prepared:
            if sample["source"]["symbol_observation_id"] == original["symbol_observation_id"]:
                np.testing.assert_array_equal(masks[sample["source"]["half"]+"_64x32"], sample["valid"])
        types, _ = rank_component(_ink(crops["lower"]), masks["lower_64x32"], prepared, "TYPE")
        numbers, _ = rank_component(_ink(crops["upper"]), masks["upper_64x32"], prepared, "NUMBER")
        results.append(combine(original, types, numbers))
        provenance.append({"symbol_observation_id": original["symbol_observation_id"], **meta})
    result = {
        **deepcopy(baseline), "method": METHOD, "baseline_method": baseline["method"],
        "representation": "INVERTED_GRAYSCALE_WITH_PDF_FRAME_VALIDITY_MASK",
        "component_scoring": "EXPERIMENTAL_COMMON_SUPPORT_UNCENTERED_NCC_PAD_3",
        "experiment_rule_sha256": _sha(RULE_PATH), "matches": results,
    }
    return result, provenance


def evaluate_map(symbol_map: dict[str, Any], reviews: dict[str, dict[str, Any]]) -> dict[str, Any]:
    symbols = symbol_map["symbols"]
    ids = [s["symbol_observation_id"] for s in symbols]
    if len(set(ids)) != len(ids) or set(ids) != set(reviews):
        raise ValueError("Visual review must cover every map observation exactly once.")
    counts: Counter[str] = Counter()
    failures = []
    for symbol in symbols:
        truth = reviews[symbol["symbol_observation_id"]]
        if truth["review_group"] not in ("CODE", "OTHER_ANNOTATION", "NO_VISIBLE_CODE"):
            raise ValueError("Every observation requires a known visual review group.")
        is_code = truth["review_group"] == "CODE"
        eligible = symbol["status"] == "REVIEW_CANDIDATE"
        counts["observations"] += 1
        counts["reviewed_codes" if is_code else "reviewed_noncodes"] += 1
        counts["true_positive" if is_code and eligible else "false_negative" if is_code else
               "false_positive" if eligible else "true_negative"] += 1
        counts["presence_"+symbol["status"].lower()] += 1
        counts["primary_"+symbol["identification"]["primary"]["status"].lower()] += 1
        if not is_code:
            continue
        primary, secondary = (symbol["identification"][k] for k in ("primary", "secondary"))
        expected = truth["expected_type"]+"/"+truth["expected_number"]
        for name, identification in (("primary", primary), ("secondary", secondary)):
            for kind in ("type", "number"):
                counts[name+"_"+kind+"_correct"] += identification[kind]["value"] == truth["expected_"+kind]
            counts[name+"_code_correct_all_reviewed_codes"] += identification["code"] == expected
            counts[name+"_code_correct_review_candidates"] += eligible and identification["code"] == expected
        counts["primary_code_unresolved"] += primary["code"] is None
        counts["type_agree_on_codes"] += symbol["agreement"]["type"] == "AGREE"
        counts["number_agree_on_codes"] += symbol["agreement"]["number"] == "AGREE"
        if primary["code"] != expected:
            failures.append({
                "symbol_observation_id": symbol["symbol_observation_id"], "expected_code": expected,
                "primary_code": primary["code"], "secondary_code": secondary["code"],
                "presence_status": symbol["status"], "primary_status": primary["status"],
            })
    keys = ("observations", "reviewed_codes", "reviewed_noncodes", "true_positive", "false_positive",
            "false_negative", "true_negative", "presence_review_candidate", "presence_below_threshold",
            "presence_no_candidate", "primary_code_unresolved", "type_agree_on_codes", "number_agree_on_codes")
    for key in keys:
        counts[key] += 0
    for method in ("primary", "secondary"):
        for suffix in ("type_correct", "number_correct", "code_correct_all_reviewed_codes",
                       "code_correct_review_candidates"):
            counts[method+"_"+suffix] += 0
    tp, fp, fn = (counts[k] for k in ("true_positive", "false_positive", "false_negative"))
    return {
        "counts": dict(counts),
        "presence_precision": tp/(tp+fp) if tp+fp else None,
        "presence_recall_on_detected_observations": tp/(tp+fn) if tp+fn else None,
        "primary_code_accuracy_all_reviewed_codes":
            counts["primary_code_correct_all_reviewed_codes"]/counts["reviewed_codes"]
            if counts["reviewed_codes"] else None,
        "identification_failures": failures,
        "scope": "DETECTED_REVIEWED_OBSERVATIONS_ONLY_NOT_DETECTOR_RECALL",
    }


def _reviews(name: str, symbol_map: dict[str, Any]) -> dict[str, dict[str, Any]]:
    ids = {int(s["symbol_observation_id"].split(":pdf_path:")[1].split(":")[0]):
           s["symbol_observation_id"] for s in symbol_map["symbols"]}
    if name == "84a-reference":
        source = _read(DIRECTORY / "84a_reference_visual_review.json")
        if source["source_frame_id"] != symbol_map["frame"]["frame_id"]:
            raise ValueError("Source visual review belongs to another frame.")
        labels = {
            "codes": [[s["path_index"], s["lower_type"], s["upper_number"]]
                      for s in source["opening_code_samples"]],
            "other_annotation_path_indices": [s["path_index"] for s in source["other_circular_annotations"]],
            "no_visible_code_path_indices": source["no_visible_code_path_indices"],
        }
    else:
        labels = _read(DIRECTORY / "five_drawings_visual_review.json")["drawings"][name]
    return {ids[path]: truth for path, truth in _review_by_path(labels, set(ids)).items()}


def _csv_row(name: str, symbol: dict[str, Any], truth: dict[str, Any]) -> dict[str, Any]:
    primary, secondary = (symbol["identification"][k] for k in ("primary", "secondary"))
    location = symbol["location"]
    row = {
        "drawing": name, "symbol_id": symbol["symbol_id"],
        "observation_id": symbol["symbol_observation_id"], "presence_status": symbol["status"],
        "full_frame_code_similarity": symbol["presence"]["full_frame_code_similarity"],
        "code_candidate": symbol["code_candidate"], "primary_code": primary["code"],
        "secondary_code": secondary["code"], "primary_status": primary["status"],
        "secondary_status": secondary["status"], "type_agreement": symbol["agreement"]["type"],
        "number_agreement": symbol["agreement"]["number"],
        "center_x_native": location["center_native"][0], "center_y_native": location["center_native"][1],
        "radius_native_px": location["radius_native_px"],
        "center_x_pdf_page": location["pdf_page"]["center"][0],
        "center_y_pdf_page": location["pdf_page"]["center"][1],
        "radius_pdf_page_points": location["pdf_page"]["radius_points"],
        "review_group": truth["review_group"],
        "expected_code": truth["expected_type"]+"/"+truth["expected_number"]
            if truth["review_group"] == "CODE" else None,
    }
    for method, match in symbol["matching_observations"].items():
        candidates = match["ranked_code_candidates"]
        row[method+"_min_first"] = match["top1_code_candidate"]
        row[method+"_min_similarity"] = candidates[0]["score"] if candidates else None
        row[method+"_min_margin"] = match["code_matching_margin"]
        row[method+"_min_tied_codes"] = ";".join(match["top_score_tied_codes"])
    return row


def run(reference: Path, target: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Existing output is not overwritten: {output}")
    prior = _read(DIRECTORY / "frame_exclusion_v1" / "verification.json")
    protected = {Path(p): h for p, h in prior["protected_sha256"].items()}
    protected.update({DIRECTORY / "frame_exclusion_v1" / p: h
                      for p, h in prior["result_sha256"].items()})
    for p in DIRECTORY.rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts:
            protected.setdefault(p, _sha(p))
    for p, expected in protected.items():
        if _sha(p) != expected:
            raise ValueError(f"Previously verified input has changed: {p}")
    library = _read(DEFAULT_LIBRARY)
    pdfs = {_sha(p): p for p in (reference, target)}
    specifications = (("84a-reference", "REFERENCE", 4),) + DRAWINGS
    output.mkdir(parents=True, exist_ok=False)
    maps = {}
    for name, role, page in specifications:
        full_path = (DIRECTORY / "library_v1_84a_reference" / "matches.json"
                     if name == "84a-reference" else DIRECTORY / "five_drawings_v1" / name / "matches.json")
        full = _read(full_path)
        if full["library_digest"] != _digest(library):
            raise ValueError("Saved matching results and current library differ.")
        pdf = pdfs[full["frame"]["source_sha256"]]
        frame = load_frame_bytes(pdf.read_bytes(), pdf.name, role, page, 2)
        if json.loads(json.dumps(frame.metadata())) != full["frame"]:
            raise ValueError("Source PDF and saved matching frame differ.")
        folder = output / name
        folder.mkdir()
        excluded_path = DIRECTORY / "frame_exclusion_v1" / name / "matches.json"
        if name == "84a-reference":
            excluded, meta = _source_excluded(pdf, frame, full, library)
            excluded_path = folder / "frame_excluded_matches.json"
            _json(excluded_path, excluded)
            _json(folder / "mask_provenance.json", meta)
        else:
            excluded = _read(excluded_path)
        result = build_circular_symbol_map(full, excluded)
        result["input_provenance"] = {
            "full_frame": {"path": str(full_path), "sha256": _sha(full_path)},
            "frame_excluded": {"path": str(excluded_path), "sha256": _sha(excluded_path)},
            "library_sha256": _sha(DEFAULT_LIBRARY),
            "evaluation_scope": "LIBRARY_SOURCE_RESUBSTITUTION" if name == "84a-reference" else
                                "OTHER_DRAWING_SAME_PROJECT_NOT_CROSS_PROJECT_VALIDATION",
        }
        _json(folder / "circular_symbol_map.json", result)
        maps[name] = result
        overlay = frame.image.copy()
        for ordinal, symbol in enumerate(result["symbols"], 1):
            cx, cy = symbol["location"]["center_native"]
            color = ((0, 150, 0) if symbol["status"] == "REVIEW_CANDIDATE" else
                     (0, 150, 230) if symbol["status"] == "NO_CANDIDATE" else (150, 150, 150))
            cv2.circle(overlay, (round(cx), round(cy)),
                       round(symbol["location"]["radius_native_px"])+3, color, 1)
            label = str(ordinal) + (" "+symbol["code_candidate"] if symbol["code_candidate"] else "")
            cv2.putText(overlay, label, (round(cx)+5, round(cy)-7),
                        cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
        _image(folder / "locations.png", overlay)
        print(name, len(result["symbols"]), "observations", flush=True)
    evaluations, rows, all_reviews = {}, [], {}
    for name, result in maps.items():
        reviews = _reviews(name, result)
        all_reviews.update(reviews)
        evaluations[name] = evaluate_map(result, reviews)
        _json(output / name / "evaluation.json", evaluations[name])
        rows.extend(_csv_row(name, symbol, reviews[symbol["symbol_observation_id"]])
                    for symbol in result["symbols"])
    held_out_symbols = [s for name, result in maps.items() if name != "84a-reference" for s in result["symbols"]]
    held_out_reviews = {s["symbol_observation_id"]: all_reviews[s["symbol_observation_id"]] for s in held_out_symbols}
    summary = {
        "status": "EXPERIMENTAL_REVIEW_ONLY", "threshold": maps["84a-reference"]["threshold"],
        "drawings": evaluations,
        "library_source": evaluations["84a-reference"],
        "other_five_drawings": evaluate_map({"symbols": held_out_symbols}, held_out_reviews),
        "limitations": [
            "Provisional threshold derived from current samples, not independent presence validation.",
            "Source drawing is resubstitution; other drawings are from the same project.",
            "Presence errors are evaluated only among detected reviewed observations, not missed circles.",
            "Primary independent component labels are not confirmed codes or physical openings.",
            "No new ontology or architectural-object association is generated.",
        ],
    }
    _json(output / "summary.json", summary)
    with (output / "observations.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    ids = [s["symbol_id"] for result in maps.values() for s in result["symbols"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Circular map symbol IDs must be globally unique.")
    for p, expected in protected.items():
        if _sha(p) != expected:
            raise ValueError(f"Protected input changed during map generation: {p}")
    _json(output / "verification.json", {
        "status": "VERIFIED", "preserved_existing_assets": len({p.resolve() for p in protected}),
        "protected_sha256": {str(p): h for p, h in protected.items()},
        "map_observations": len(ids), "unique_symbol_ids": len(set(ids)),
        "saved_pairs_reused": 5, "source_masked_match_uses_unchanged_rule_sha256": _sha(RULE_PATH),
        "result_sha256": {str(p.relative_to(output)): _sha(p) for p in output.rglob("*") if p.is_file()},
    })
    print(json.dumps({name: result["counts"] for name, result in evaluations.items()}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_pdf", type=Path)
    parser.add_argument("target_pdf", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.reference_pdf, args.target_pdf, args.output)


if __name__ == "__main__":
    main()
