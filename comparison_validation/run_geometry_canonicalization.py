"""Canonicalize unchanged saved vector observations, independently per drawing."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from comparison_validation.run_symbol_guided_geometry import _image, _sha, _write
from floorplan_change.geometry_canonicalization import RULE, canonicalize


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "comparison_validation" / "symbol_guided_geometric_parsing_v1"


def panels(data: dict[str, Any], models: list[dict[str, Any]], ids: list[str],
           center: list[float], radius: float, title: str) -> np.ndarray:
    left, top = np.floor(np.asarray(center)-9*radius).astype(int)
    right, bottom = np.ceil(np.asarray(center)+9*radius).astype(int)
    original = np.full((bottom-top, right-left, 3), 255, np.uint8)
    primitives = data["vectors"]["primitives"]
    def draw(canvas: np.ndarray, points: Any, color: tuple[int, int, int], closed: bool = False) -> None:
        local = np.rint(np.asarray(points)-[left, top]).astype(np.int32)
        cv2.polylines(canvas, [local], closed, color, 1, cv2.LINE_AA)
    for pid in ids:
        p = primitives[pid]
        pieces = [p["display_polyline_native"]] if p["kind"] == "c" else p["segments_native"]
        for points in pieces:
            draw(original, points, (155, 155, 155))
    overlay = original.copy()
    colors = {"LINE": (255, 80, 0), "CIRCULAR_ARC": (0, 140, 255), "RECTANGLE": (180, 0, 180)}
    for kind in ("LINE", "CIRCULAR_ARC", "RECTANGLE"):
        for model in models:
            if model["geometry_type"] != kind:
                continue
            p = model["native"]["parameters"]
            if kind == "LINE":
                points = [p["start"], p["end"]]
            elif kind == "RECTANGLE":
                points = p["corners"]
            else:
                angles = np.radians(np.linspace(p["start_angle_degrees"],
                                                 p["start_angle_degrees"]+p["signed_sweep_degrees"], 129))
                points = np.asarray(p["center"])+p["radius"]*np.c_[np.cos(angles), np.sin(angles)]
            draw(overlay, points, colors[kind], kind == "RECTANGLE")
    zoom = max(2., 800/(2*original.shape[1]))
    pair = cv2.resize(np.hstack([original, overlay]), None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    header = np.full((54, pair.shape[1], 3), 255, np.uint8)
    cv2.putText(header, title+" - MATHEMATICAL HYPOTHESES ONLY", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 0, 0), 1)
    cv2.putText(header, "GRAY SOURCE | BLUE LINE / ORANGE ARC / PURPLE RECTANGLE", (8, 43),
                cv2.FONT_HERSHEY_SIMPLEX, .43, (0, 0, 0), 1)
    return np.vstack([header, pair])


def run(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Existing output is not overwritten: {output}")
    prior = json.loads((SOURCE / "verification.json").read_text(encoding="utf-8"))
    protected, historical_code_changes = {}, {}
    for path, digest in prior["protected_sha256"].items():
        current = _sha(Path(path))
        if current != digest:
            if Path(path).suffix != ".py":
                raise ValueError(f"Historical protected data changed before this run: {path}")
            historical_code_changes[str(Path(path).relative_to(ROOT))] = {
                "historical_sha256": digest, "run_start_sha256": current}
        protected[path] = current
    protected.update({str(p.resolve()): _sha(p) for p in SOURCE.rglob("*") if p.is_file()})
    original_results = ROOT / "comparison_validation" / "geometry_canonicalization_v1"
    protected.update({str(p.resolve()): _sha(p) for p in original_results.rglob("*") if p.is_file()})
    protected.update({str(p.resolve()): _sha(p) for p in (ROOT / "floorplan_change" / "ui").rglob("*.py")})
    protected[str(ROOT / "app.py")] = _sha(ROOT / "app.py")
    for name in ("run_symbol_guided_geometry.py", "symbol_guided_geometry_visual_review.json"):
        p = ROOT / "comparison_validation" / name
        protected[str(p)] = _sha(p)
    for path, digest in protected.items():
        if _sha(Path(path)) != digest:
            raise ValueError(f"Existing protected source changed: {path}")
    output.mkdir()
    _write(output / "rule.json", RULE)
    summary, rows, anchors_seen = {}, [], set()
    with (original_results / "range_summary.csv").open(encoding="utf-8-sig", newline="") as file:
        old_scopes = {(row["drawing"], row["observation_id"], int(row["radius_multiplier"])): row
                      for row in csv.DictReader(file)}
    original_summary = json.loads((original_results / "summary.json").read_text(encoding="utf-8"))
    for name in ("84a-reference", "84a-target"):
        source = SOURCE / name / "geometry_parsing.json"
        data = json.loads(source.read_text(encoding="utf-8"))
        print(name, "canonicalizing", len(data["vectors"]["primitives"]), "original primitives", flush=True)
        result = canonicalize(data["vectors"])
        folder = output / name
        folder.mkdir()
        models = result["geometries"]
        by_id = {g["canonical_geometry_id"]: g for g in models}
        if len(by_id) != len(models):
            raise ValueError("Duplicate canonical IDs.")
        pid_index = result["source_primitive_to_canonical_ids"]
        result["input_provenance"] = {"path": str(source.relative_to(ROOT)), "sha256": _sha(source),
                                      "rule_sha256": _sha(output / "rule.json")}
        scopes = []
        tiles = []
        for item in data["anchors"]:
            anchor = item["anchor"]
            oid = anchor["observation_id"]
            if oid in anchors_seen:
                raise ValueError("Independent drawings contain mixed anchor observations.")
            anchors_seen.add(oid)
            for scope in item["ranges"]:
                pids = set(scope["element_ids"])
                touching = {gid for pid in pids for gid in pid_index[pid]}
                complete = sorted(gid for gid in touching if set(by_id[gid]["source_primitive_ids"]) <= pids)
                partial = sorted(touching-set(complete))
                selected = [by_id[gid] for gid in complete]
                counts = Counter(g["geometry_type"] for g in selected)
                record = {"observation_id": oid, "marker": anchor["visualization_marker"],
                          "radius_multiplier": scope["radius_multiplier"],
                          "original_element_ids": scope["element_ids"],
                          "complete_support_canonical_ids": complete,
                          "partial_support_canonical_ids": partial}
                scopes.append(record)
                rows.append({"drawing": name, "marker": anchor["visualization_marker"],
                             "observation_id": oid, "radius_multiplier": scope["radius_multiplier"],
                             "original_primitives": len(pids),
                             "canonical_lines": counts["LINE"], "canonical_arcs": counts["CIRCULAR_ARC"],
                             "bezier_arcs": sum(g["method"].startswith("CUBIC_") for g in selected),
                             "polyline_arcs": sum(g["method"] == "CONNECTED_POLYLINE_CIRCLE_FIT" for g in selected),
                             "merged_lines": sum(g["geometry_type"] == "LINE" and len(g["source_edge_ids"]) > 1 for g in selected),
                             "rectangles": counts["RECTANGLE"], "partial_support_models": len(partial),
                             "unresolved_primitives": sum(not pid_index[pid] for pid in pids),
                             "multiple_hypothesis_primitives": sum(len(pid_index[pid]) > 1 for pid in pids),
                             "max_arc_radial_rms_native": max(
                                 (g["native"]["errors"]["radial_rms"] for g in selected
                                  if g["geometry_type"] == "CIRCULAR_ARC"), default=None)})
                previous = old_scopes[(name, oid, scope["radius_multiplier"])]
                for field in ("canonical_lines", "canonical_arcs", "polyline_arcs", "merged_lines", "rectangles"):
                    rows[-1]["prior_"+field] = int(previous[field])
                if scope["radius_multiplier"] == 8:
                    image = panels(data, selected, scope["element_ids"],
                                   anchor["geometry"]["native"]["center"],
                                   anchor["geometry"]["native"]["radius"], name+" "+anchor["visualization_marker"])
                    _image(folder / (anchor["visualization_marker"]+".png"), image)
                    tile = cv2.resize(image, (800, 440), interpolation=cv2.INTER_AREA)
                    tiles.append(tile)
        for offset in range(0, len(tiles), 4):
            sheet = np.full((880, 1600, 3), 255, np.uint8)
            for i, tile in enumerate(tiles[offset:offset+4]):
                y, x = i//2*440, i % 2*800
                sheet[y:y+440, x:x+800] = tile
            _image(folder / f"review-sheet-{offset//4+1}.png", sheet)
        result["scopes"] = scopes
        old_arcs = [p for p in data["vectors"]["primitives"].values() if p["kind"] == "c"]
        counts = Counter(g["geometry_type"] for g in models)
        def distribution(field: str) -> dict[str, Any]:
            values = [g["native"]["errors"][field] for g in models if field in g["native"]["errors"]]
            return {"count": len(values), "max": max(values) if values else None,
                    "median": float(np.median(values)) if values else None}
        stats = {
            "original_primitives": len(data["vectors"]["primitives"]),
            "original_cubic_count": len(old_arcs),
            "original_legacy_arc_hypotheses": sum(
                65 <= p["arc_fit"]["angle_degrees"] <= 115 and p["arc_fit"]["radius"] > 0 and
                p["arc_fit"]["radial_rms_px"] <= .035*p["arc_fit"]["radius"] for p in old_arcs),
            "canonical_type_counts": dict(counts),
            "canonical_cubic_arcs": sum(g["method"].startswith("CUBIC_") for g in models),
            "additional_polyline_arcs": sum(g["method"] == "CONNECTED_POLYLINE_CIRCLE_FIT" for g in models),
            "merged_line_models": sum(g["geometry_type"] == "LINE" and len(g["source_edge_ids"]) > 1 for g in models),
            "unresolved_primitives": len(result["unresolved_primitive_ids"]),
            "multiple_hypothesis_primitives": len(result["multiple_hypothesis_primitive_ids"]),
            "unresolved_attempt_reasons": dict(Counter(reason for a in result["unresolved_hypothesis_attempts"]
                                                       for reason in a["fit"]["reasons"])),
            "error_distributions_native_px": {field: distribution(field) for field in
                ("max_original_support_deviation", "radial_rms", "max_radial_deviation", "max_corner_deviation")},
            "topology_contacts": len(result["topology"]["straight_edge_contacts"]),
            "original_canonical_summary": original_summary["drawings"][name],
            "radial_rms_definition": RULE["circle_objective"],
            "historical_radial_rms_definition": "UNWEIGHTED_VERTICES_AND_MIDPOINTS_OR_129_UNIFORM_T_SAMPLES",
        }
        stats["errors_by_geometry_type"] = {}
        for kind in ("LINE", "CIRCULAR_ARC", "RECTANGLE"):
            selected = [g for g in models if g["geometry_type"] == kind]
            fields = sorted({key for g in selected for key in g["native"]["errors"]})
            stats["errors_by_geometry_type"][kind] = {
                key: {"max": float(max(np.max(g["native"]["errors"][key]) for g in selected if key in g["native"]["errors"])),
                      "median": float(np.median([g["native"]["errors"][key] for g in selected if key in g["native"]["errors"]]))}
                for key in fields}
        failure_examples = []
        seen_reasons = set()
        for attempt in result["unresolved_hypothesis_attempts"]:
            reasons = set(attempt["fit"]["reasons"])-seen_reasons
            if not reasons:
                continue
            seen_reasons.update(reasons)
            points = np.asarray(attempt["native"]["original_points"])
            center = (points.min(axis=0)+points.max(axis=0))/2
            radius = max(float(np.ptp(points, axis=0).max()/14), 1.)
            number = len(failure_examples)+1
            _image(folder / f"unresolved-example-{number}.png", panels(
                data, [], attempt["source_primitive_ids"], center.tolist(), radius,
                "UNRESOLVED: "+", ".join(sorted(reasons))))
            failure_examples.append({"file": f"unresolved-example-{number}.png",
                                     "canonical_geometry_id": attempt["canonical_geometry_id"],
                                     "source_primitive_ids": attempt["source_primitive_ids"],
                                     "reasons": attempt["fit"]["reasons"], "fit": attempt["fit"]})
        _write(folder / "unresolved_examples.json", failure_examples)
        for i, g in enumerate((g for g in models if g["method"] == "CONNECTED_POLYLINE_CIRCLE_FIT"), 1):
            points = np.asarray(g["source_points_native"])
            center = (points.min(axis=0)+points.max(axis=0))/2
            radius = float(np.ptp(points, axis=0).max()/14)
            _image(folder / f"polyline-arc-{i}.png", panels(
                data, [g], g["source_primitive_ids"], center.tolist(), radius, f"POLYLINE ARC {i}"))
        for i, g in enumerate((g for g in models if g["geometry_type"] == "RECTANGLE"
                               and len(g["source_points_native"]) > 5), 1):
            points = np.asarray(g["source_points_native"])
            center = (points.min(axis=0)+points.max(axis=0))/2
            radius = max(float(np.ptp(points, axis=0).max()/14), 1.)
            _image(folder / f"subdivided-rectangle-{i}.png", panels(
                data, [g], g["source_primitive_ids"], center.tolist(), radius,
                f"SUBDIVIDED RECTANGLE {i} - NOT AN OBJECT"))
        if name == "84a-target":
            # Diagnostic of the requested case, never a canonicalization condition.
            ids = {pid for pid, p in data["vectors"]["primitives"].items() if p["path_index"] == 17525}
            requested = [g for g in models if g["geometry_type"] == "CIRCULAR_ARC" and set(g["source_primitive_ids"]) == ids]
            _write(folder / "requested_path_diagnostic.json", {
                "path_index": 17525, "original_primitive_ids": sorted(ids),
                "arc_hypotheses": requested, "detector_uses_path_index": False})
            all_points = np.asarray([point for pid in ids for segment in data["vectors"]["primitives"][pid]["segments_native"]
                                     for point in segment])
            center = (all_points.min(axis=0)+all_points.max(axis=0))/2
            radius = float(np.ptp(all_points, axis=0).max()/14)
            relevant = [g for g in models if set(g["source_primitive_ids"]) <= ids]
            image = panels(data, relevant, sorted(ids), center.tolist(), radius, "C4 ORIGINAL 13 SEGMENTS")
            header = np.full((32, image.shape[1], 3), 255, np.uint8)
            if requested:
                errors = requested[0]["native"]["errors"]
                label = (f"RMS={errors['radial_rms']:.6f} px  MAX={errors['max_radial_deviation']:.6f} px  "
                         f"NRMS={errors['normalized_rms']:.6g}")
            else:
                label = "NO ACCEPTED ARC HYPOTHESIS"
            cv2.putText(header, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
            _image(folder / "requested-path-17525.png", np.vstack([header, image]))
            stats["requested_path_arc_hypotheses"] = len(requested)
        summary[name] = stats
        _write(folder / "canonical_geometry.json", result)
        print(name, json.dumps(stats), flush=True)
    if len(anchors_seen) != 36 or len(rows) != 108:
        raise ValueError("Expected 36 independent anchors and 108 unchanged scopes.")
    with (output / "range_summary.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _write(output / "summary.json", {"drawings": summary, "anchors": 36, "scopes": 108,
                                    "status": "MATHEMATICAL_HYPOTHESES_NOT_OBJECTS"})
    for path, digest in protected.items():
        if _sha(Path(path)) != digest:
            raise ValueError(f"Existing source changed: {path}")
    _write(output / "verification.json", {
        "status": "COMPUTED_VISUAL_REVIEW_PENDING", "protected_file_count": len(protected),
        "preexisting_historical_code_changes": historical_code_changes,
        "implementation_sha256": {str(p): _sha(p) for p in (
            ROOT / "floorplan_change" / "geometry_canonicalization.py", Path(__file__).resolve())},
        "protected_sha256": protected,
        "result_sha256": {str(p.relative_to(output)): _sha(p) for p in output.rglob("*") if p.is_file()},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
