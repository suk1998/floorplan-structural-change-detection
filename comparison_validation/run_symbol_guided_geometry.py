"""Reproduce the two independent 84A local vector feasibility experiments."""

import argparse
from collections import Counter
from copy import deepcopy
import csv
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf

from floorplan_change.symbol_guided_geometry import RULE, analyze_anchor, analyze_drawing
from floorplan_change.ui.pdf_loader import load_frame_bytes


ROOT = Path(__file__).resolve().parents[1]
UNIFIED = ROOT / "comparison_validation" / "unified_symbol_map_v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, data: Any) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)


def _image(path: Path, image: np.ndarray) -> None:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise OSError(f"Cannot encode experiment visualization: {path}")
    with path.open("xb") as file:
        file.write(encoded.tobytes())


def _dashed_circle(image: np.ndarray, center: tuple[int, int], radius: int) -> None:
    for start in range(0, 360, 12):
        cv2.ellipse(image, center, (radius, radius), 0, start, start+6, (150, 150, 150), 1)


def anchor_panels(image: np.ndarray, result: dict[str, Any],
                  vectors: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    anchor = result["anchor"]
    cx, cy = anchor["geometry"]["native"]["center"]
    r = anchor["geometry"]["native"]["radius"]
    left, top = max(0, math.floor(cx-9*r)), max(0, math.floor(cy-9*r))
    right, bottom = min(image.shape[1], math.ceil(cx+9*r)), min(image.shape[0], math.ceil(cy+9*r))
    original = image[top:bottom, left:right].copy()
    panels = []
    for range_result in result["ranges"]:
        overlay = original.copy()
        ids = {i for c in range_result["candidates"] for i in c["source_vector_ids"]}
        for pid in sorted(ids):
            p = vectors["primitives"][pid]
            polylines = [p["display_polyline_native"]] if p["kind"] == "c" else p["segments_native"]
            for points in polylines:
                local = np.rint(np.asarray(points)-[left, top]).astype(np.int32)
                cv2.polylines(overlay, [local], False, (0, 140, 255), 1)
        for multiplier in RULE["radius_multipliers"]:
            _dashed_circle(overlay, (round(cx-left), round(cy-top)), round(multiplier*r))
        cv2.circle(overlay, (round(cx-left), round(cy-top)), round(r), (0, 160, 0), 2)
        cv2.drawMarker(overlay, (round(cx-left), round(cy-top)), (0, 160, 0), cv2.MARKER_CROSS, 7, 1)
        panels.append(overlay)
    width, height = original.shape[1]*2, original.shape[0]*2
    header = np.full((60, width*4, 3), 255, np.uint8)
    for i, label in enumerate(["ORIGINAL PDF", *[f"{m}r candidates" for m in (2, 4, 8)]]):
        cv2.putText(header, label, (i*width+10, 48), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 1)
    cv2.putText(header, anchor["visualization_marker"]+" "+str(anchor["candidate"])+" - NOT GROUNDED",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 1)
    strip = np.hstack([cv2.resize(p, (width, height), interpolation=cv2.INTER_NEAREST)
                       for p in [original, *panels]])
    full = np.vstack([header, strip])
    review_pair = np.hstack([original, panels[-1]])
    review_pair = cv2.resize(review_pair, (800, 400), interpolation=cv2.INTER_NEAREST)
    tile = np.full((445, 800, 3), 255, np.uint8)
    tile[45:] = review_pair
    cv2.putText(tile, anchor["visualization_marker"]+" "+str(anchor["candidate"])+"  original | 8r candidates",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 1)
    return full, tile


def run(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Existing output is not overwritten: {output}")
    protected_paths = set()
    for folder in (ROOT / "ontology", ROOT / "floorplan_change", ROOT / "backend" / "geometry",
                   UNIFIED, ROOT / "source_drawings",
                   ROOT / "comparison_validation" / "circular_code_symbols",
                   ROOT / "comparison_validation" / "boxed_label_symbol_matching"):
        protected_paths.update(p.resolve() for p in folder.rglob("*")
                               if p.is_file() and "__pycache__" not in p.parts)
    protected = {p: _sha(p) for p in protected_paths}
    pdfs = {_sha(p): p for p in (ROOT / "source_drawings").glob("*.pdf")}
    output.mkdir(parents=True, exist_ok=False)
    _write(output / "rule.json", RULE)
    rows, drawings, all_ids = [], {}, set()
    for name in ("84a-reference", "84a-target"):
        source = UNIFIED / name / "unified_symbol_map.json"
        u = json.loads(source.read_text(encoding="utf-8"))
        meta = u["frame"]
        expected_role = "REFERENCE" if name.endswith("reference") else "TARGET"
        if meta["role"] != expected_role or meta["page_index"] != 3:
            raise ValueError(f"Requested independent 84A drawing does not match: {name}")
        pdf = pdfs[meta["source_sha256"]]
        data = pdf.read_bytes()
        frame = load_frame_bytes(data, pdf.name, meta["role"], meta["page_index"]+1, meta["render_scale"])
        with pymupdf.open(stream=data, filetype="pdf") as document:
            result = analyze_drawing(u, frame, document[meta["page_index"]])
        if len(result["anchors"]) != 18:
            raise ValueError("Each 84A drawing must preserve exactly 18 circular review anchors.")
        folder = output / name
        folder.mkdir()
        tiles = []
        counts: Counter[str] = Counter()
        for item in result["anchors"]:
            anchor = item["anchor"]
            oid = anchor["observation_id"]
            if oid in all_ids:
                raise ValueError("Anchors from independent drawings have been mixed.")
            all_ids.add(oid)
            changed = deepcopy(anchor)
            changed["candidate"] = "COUNTERFACTUAL/999"
            changed["ontology_candidate"] = None
            alternative = analyze_anchor(changed, result["vectors"])
            if alternative["ranges"] != item["ranges"]:
                raise ValueError("Code recognition is incorrectly filtering geometric possibilities.")
            item["code_counterfactual_geometry_invariant"] = True
            print(name, anchor["visualization_marker"], "geometry and counterfactual verified", flush=True)
            full, tile = anchor_panels(frame.image, item, result["vectors"])
            marker = anchor["visualization_marker"]
            _image(folder / f"{marker}.png", full)
            tiles.append(tile)
            for r in item["ranges"]:
                counts[f"{r['radius_multiplier']}r_{r['candidate_status']}"] += 1
                rows.append({
                    "drawing": name, "marker": marker, "observation_id": oid,
                    "symbol_id": anchor["symbol_id"], "frame_id": anchor["frame_id"],
                    "code_candidate": anchor["candidate"], "radius_multiplier": r["radius_multiplier"],
                    "elements": len(r["element_ids"]), "line_primitives": r["element_kind_counts"]["l"],
                    "curve_primitives": r["element_kind_counts"]["c"],
                    "quad_primitives": r["element_kind_counts"]["qu"]+r["element_kind_counts"]["re"],
                    "annotation_or_nonstroked_elements": r["annotation_or_nonstroked_elements"],
                    "parallel_pairs": len(r["parallel_pairs"]), "contacts": len(r["contacts"]),
                    "curve_line_contacts": len(r["curve_line_contacts"]),
                    "connected_line_groups": len(r["connected_line_groups"]),
                    "candidate_status": r["candidate_status"], "candidates": len(r["candidates"]),
                    "door_arc_candidates": sum(c["motif"] == "ARC_AND_RADIAL_LEAF" for c in r["candidates"]),
                    "parallel_bundle_candidates": sum(c["motif"] == "PARALLEL_TRACK_OR_GRILLE_BUNDLE" for c in r["candidates"]),
                    "rectangular_frame_candidates": sum(c["motif"] == "RECTANGULAR_FRAME" for c in r["candidates"]),
                    "geometry_ids_json": json.dumps([c["geometry_id"] for c in r["candidates"]]),
                    "visual_review": "PENDING_INDEPENDENT_VISUAL_REVIEW",
                })
        for offset in range(0, len(tiles), 4):
            selected = tiles[offset:offset+4]
            sheet = np.full((890, 1600, 3), 255, np.uint8)
            for i, tile in enumerate(selected):
                y, x = (i//2)*445, (i % 2)*800
                sheet[y:y+445, x:x+800] = tile
            _image(folder / f"review-sheet-{offset//4+1}.png", sheet)
        result["input_provenance"] = {"unified_map": str(source.relative_to(ROOT)), "sha256": _sha(source),
                                      "pdf_sha256": _sha(pdf), "rule_sha256": _sha(output / "rule.json")}
        _write(folder / "geometry_parsing.json", result)
        drawings[name] = {"anchors": 18, "local_vector_primitives": len(result["vectors"]["primitives"]),
                          "source_paths_preserved": len(result["vectors"]["source_paths"]),
                          "range_counts": dict(counts)}
        print(name, drawings[name], flush=True)
    if len(all_ids) != 36:
        raise ValueError("The experiment must retain exactly 36 original anchors.")
    with (output / "range_summary.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _write(output / "summary.json", {"drawings": drawings, "anchors": 36,
                                    "range_evaluations": len(rows), "visual_review": "PENDING",
                                    "status": "NOT_GROUNDED_NOT_CHANGE_DETECTION"})
    for p, h in protected.items():
        if _sha(p) != h:
            raise ValueError(f"Protected input changed: {p}")
    _write(output / "verification.json", {
        "status": "COMPUTED_VISUAL_REVIEW_PENDING", "anchors": len(all_ids),
        "code_counterfactual_geometry_invariant_anchors": 36,
        "protected_existing_file_count": len(protected),
        "protected_sha256": {str(p): h for p, h in protected.items()},
        "result_sha256": {str(p.relative_to(output)): _sha(p) for p in output.rglob("*") if p.is_file()},
    })


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--visual-review", type=Path,
                        help="Finalize existing results using a source-hash-bound manual review.")
    args = parser.parse_args()
    if args.visual_review is None:
        run(args.output)
    else:
        finalize_visual_review(args.output, args.visual_review)


def finalize_visual_review(output: Path, review_path: Path) -> None:
    review = json.loads(review_path.read_text(encoding="utf-8"))
    verification = json.loads((output / "verification.json").read_text(encoding="utf-8"))
    if verification["status"] not in {
        "COMPUTED_VISUAL_REVIEW_PENDING", "VERIFIED_WITH_MANUAL_8R_SUPPORT_REVIEW_NOT_GROUNDING",
    }:
        raise ValueError("Unrecognized experiment verification state.")
    for path, digest in verification["protected_sha256"].items():
        if _sha(Path(path)) != digest:
            raise ValueError(f"Protected input changed: {path}")
    for path, digest in verification["result_sha256"].items():
        if _sha(output / path) != digest:
            raise ValueError(f"Computed result changed before manual review: {path}")
    if (_sha(output / "rule.json") != review["rule_sha256"] or
            _sha(ROOT / "floorplan_change" / "symbol_guided_geometry.py") != review["geometry_module_sha256"]):
        raise ValueError("Manual review applies to a different geometry rule or implementation.")
    rows = []
    for name in ("84a-reference", "84a-target"):
        r = review["drawings"][name]
        source = UNIFIED / name / "unified_symbol_map.json"
        geometry = output / name / "geometry_parsing.json"
        if _sha(source) != r["unified_sha256"] or _sha(geometry) != r["geometry_result_sha256"]:
            raise ValueError(f"Manual review does not match the computed drawing: {name}")
        result = json.loads(geometry.read_text(encoding="utf-8"))
        if (len(result["anchors"]) != 18 or
                {a["anchor"]["visualization_marker"] for a in result["anchors"]} != set(r["anchors"])):
            raise ValueError("Manual review must cover exactly the original 18 anchors.")
        if r["reviewed_contact_sheets"] != [1, 2, 3, 4, 5]:
            raise ValueError("Manual review must cover all five contact sheets per drawing.")
        expected_sheets = {f"review-sheet-{i}.png" for i in range(1, 6)}
        if set(r["reviewed_contact_sheets_sha256"]) != expected_sheets:
            raise ValueError("Manual review must bind all five contact sheet hashes.")
        for sheet in r["reviewed_contact_sheets"]:
            path = output / name / f"review-sheet-{sheet}.png"
            if not path.is_file():
                raise ValueError("A visually reviewed contact sheet is missing.")
            if _sha(path) != r["reviewed_contact_sheets_sha256"][path.name]:
                raise ValueError("Manual review applies to a changed contact sheet.")
        for item in result["anchors"]:
            a = item["anchor"]
            marker = a["visualization_marker"]
            note = r["anchors"][marker]
            row = {
                "drawing": name, "marker": marker, "observation_id": a["observation_id"],
                "symbol_id": a["symbol_id"], "code_candidate": a["candidate"],
                "reviewed_range": "8r", "support": note["support"],
                "some_target_like_support_visible": review["some_target_like_support_visible_in_all_36_8r_panels"],
                "full_actual_object_membership": review["full_actual_object_membership"],
                "anchor_object_association": review["anchor_to_actual_object_association"],
                "notes_ko": note["notes_ko"],
            }
            for scope in item["ranges"]:
                key = str(scope["radius_multiplier"])+"r"
                row[key+"_elements"] = len(scope["element_ids"])
                row[key+"_candidates"] = len(scope["candidates"])
            rows.append(row)
    if len(rows) != 36:
        raise ValueError("Manual review must contain 36 anchors.")
    range_path = output / "range_summary.csv"
    with range_path.open(encoding="utf-8-sig", newline="") as file:
        ranges = list(csv.DictReader(file))
    expected = {(r["drawing"], r["observation_id"], str(m)) for r in rows for m in (2, 4, 8)}
    if (len(ranges) != 108 or
            {(r["drawing"], r["observation_id"], r["radius_multiplier"]) for r in ranges} != expected):
        raise ValueError("Range CSV must cover all 108 original anchor/range evaluations.")
    for r in ranges:
        r["visual_review"] = ("MANUAL_8R_PARTIAL_SUPPORT_NOT_OBJECT_GROUND_TRUTH"
                              if r["radius_multiplier"] == "8" else
                              "NOT_INDIVIDUALLY_VISUALLY_ADJUDICATED")
    (output / "visual_review.json").write_text(
        json.dumps(review, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    with (output / "anchor_review.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with range_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(ranges[0]))
        writer.writeheader()
        writer.writerows(ranges)
    summary_path = output / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["visual_review"] = "COMPLETE_8R_PARTIAL_SUPPORT_ONLY_NOT_OBJECT_GROUND_TRUTH"
    summary["visual_reviewed_anchors"] = len(rows)
    summary["full_actual_object_membership"] = "NOT_ESTABLISHED"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    verification["status"] = "VERIFIED_WITH_MANUAL_8R_SUPPORT_REVIEW_NOT_GROUNDING"
    verification["visual_reviewed_anchors"] = len(rows)
    verification["visual_review_scope"] = review["scope"]
    verification["result_sha256"] = {
        str(p.relative_to(output)): _sha(p) for p in output.rglob("*")
        if p.is_file() and p.name != "verification.json"}
    (output / "verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
