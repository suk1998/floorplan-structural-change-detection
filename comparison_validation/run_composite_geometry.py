"""Reproduce code-independent composite analysis of the two unchanged 84A inputs."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf

from backend.geometry.space_grounding_geometry import transform_points
from comparison_validation.run_symbol_guided_geometry import _image, _sha, _write
from floorplan_change.composite_geometry import (
    RULE, CompositeAnalysis, geometry_bbox, geometry_points, leaf_view, support_groups,
)
from floorplan_change.symbol_guided_geometry import _id, bounds
from ontology.vocabulary import BASE_ELEMENT_CODES


ROOT = Path(__file__).resolve().parents[1]
CANONICAL = ROOT / "comparison_validation" / "geometry_canonicalization_v1_1_verified"
SOURCE = ROOT / "comparison_validation" / "symbol_guided_geometric_parsing_v1"
COLORS = {"LINE": (255, 80, 0), "CIRCULAR_ARC": (0, 140, 255), "RECTANGLE": (180, 0, 180)}


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def semantic_observation(pattern: dict[str, Any], anchor: dict[str, Any]) -> dict[str, Any]:
    candidate = anchor["candidate"]
    vocabulary = {entry[0]: entry for entry in BASE_ELEMENT_CODES}
    entry = vocabulary.get(candidate)
    category = entry[1] if entry else None
    radial = pattern["pattern_hypothesis"] == "RADIAL_ARC_LEAF"
    return {
        "code_candidate": candidate,
        "glossary_category_if_registered": category,
        "glossary_label_if_registered": entry[2] if entry else None,
        "status": "BROAD_DOOR_CATEGORY_COMPATIBLE_NOT_CONFIRMED" if radial and category in ("Door", "FireDoor")
        else "BROAD_CATEGORY_TENSION_NOT_REJECTION" if radial and category in ("Window", "Grille")
        else "GEOMETRY_NONDISCRIMINATIVE_OR_CODE_UNREGISTERED",
        "operation_mode_from_code": None,
        "sd_means_sliding_door": False,
        "catalog_used_as_geometric_validation": False,
        "removes_or_ranks_candidate": False,
    }


def node_record(model: dict[str, Any], alias: str) -> dict[str, Any]:
    p = model["native"]["parameters"]
    points = geometry_points(model)
    return {
        "canonical_geometry_id": model["canonical_geometry_id"], "visual_alias": alias,
        "frame_id": model["frame_id"], "geometry_type": model["geometry_type"],
        "center_native": p.get("center", points.mean(axis=0).tolist()),
        "endpoints_or_closed_corners_native": points.tolist(),
        "length_native": p.get("length"), "radius_native": p.get("radius"),
        "orientation_degrees": p.get("orientation_degrees"),
        "signed_sweep_degrees": p.get("signed_sweep_degrees"),
        "bounding_geometry_native": {"bbox": geometry_bbox(model),
                                     "shape": model["geometry_type"], "parameters": p},
        "native_fitting_error": model["native"]["errors"],
        "pdf_page": model["pdf_page"], "source_primitive_ids": model["source_primitive_ids"],
        "source_path_ids": model["source_path_ids"], "source_edge_ids": model["source_edge_ids"],
        "source_context_flags": model["source_context_flags"],
        "canonical_method": model["method"], "grounded_object_id": None,
    }


def _draw_model(canvas, model, origin, scale=1., thickness=1):
    p = model["native"]["parameters"]
    points = geometry_points(model)
    if model["geometry_type"] == "CIRCULAR_ARC":
        angles = np.radians(np.linspace(p["start_angle_degrees"],
                                        p["start_angle_degrees"]+p["signed_sweep_degrees"], 97))
        points = np.asarray(p["center"])+p["radius"]*np.c_[np.cos(angles), np.sin(angles)]
    local = np.rint((points-origin)*scale).astype(np.int32)
    cv2.polylines(canvas, [local], model["geometry_type"] == "RECTANGLE",
                  COLORS[model["geometry_type"]], thickness, cv2.LINE_AA)


def _crop(image, box, padding=8):
    x1, y1 = np.maximum(0, np.floor(np.asarray(box[:2])-padding).astype(int))
    x2, y2 = np.minimum(image.shape[1::-1], np.ceil(np.asarray(box[2:])+padding).astype(int))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("A requested pattern crop lies outside the original PDF raster.")
    return image[y1:y2, x1:x2].copy(), np.array([x1, y1])


def pattern_image(image, pattern, models, aliases):
    members = pattern["constituent_canonical_geometry_ids"]
    canvas, origin = _crop(image, pattern["native"]["bbox"], padding=12)
    target_scale = min(3., 700/max(canvas.shape[:2]))
    canvas = cv2.resize(canvas, None, fx=target_scale, fy=target_scale, interpolation=cv2.INTER_NEAREST)
    for gid in members:
        _draw_model(canvas, models[gid], origin, target_scale)
    if pattern["pattern_hypothesis"] == "RADIAL_ARC_LEAF":
        leaf = models[pattern["roles"]["leaf"][0]]
        view = leaf_view(leaf, pattern["leaf_boundary_side_index"])
        points = np.rint((geometry_points(view)-origin)*target_scale).astype(np.int32)
        cv2.polylines(canvas, [points], False, COLORS["LINE"], 2, cv2.LINE_AA)
    for role in ("arc", "leaf", "frame"):
        for gid in pattern["roles"].get(role, []):
            point = (geometry_points(models[gid]).mean(axis=0)-origin)*target_scale
            cv2.putText(canvas, aliases[gid], tuple(np.rint(point).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, .34, COLORS[models[gid]["geometry_type"]], 1, cv2.LINE_AA)
    if pattern["pattern_hypothesis"] == "RADIAL_ARC_LEAF":
        feature = pattern["normalized_feature_vector"]
        center = models[pattern["roles"]["arc"][0]]["native"]["parameters"]["center"]
        for endpoint in ("leaf_pivot_endpoint_native", "leaf_other_endpoint_native"):
            point = feature[endpoint]
            cv2.line(canvas, tuple(np.rint((np.asarray(center)-origin)*target_scale).astype(int)),
                     tuple(np.rint((np.asarray(point)-origin)*target_scale).astype(int)), (110, 110, 110), 1)
    width = max(canvas.shape[1], 700)
    full = np.full((canvas.shape[0]+70, width, 3), 255, np.uint8)
    full[70:, :canvas.shape[1]] = canvas
    labels = [pattern["visual_alias"]+" "+pattern["pattern_hypothesis"]+" - NOT GROUNDED",
              "COMPONENTS "+", ".join(aliases[gid] for gid in members[:12])+
              (" ... SEE JSON" if len(members) > 12 else ""),
              "BLUE LINE | ORANGE ARC | PURPLE FRAME | GRAY RELATION IS NOT PHYSICAL CONNECTION"]
    for i, label in enumerate(labels):
        cv2.putText(full, label, (5, 17+i*21), cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 0, 0), 1)
    return full


def overview(image, item, canonical, patterns, models, primitives):
    anchor = item["anchor"]
    center = np.asarray(anchor["geometry"]["native"]["center"])
    radius = anchor["geometry"]["native"]["radius"]
    canvas, origin = _crop(image, [*(center-9*radius), *(center+9*radius)], padding=0)
    panels = [canvas.copy() for _ in range(4)]
    scope = next(s for s in canonical["scopes"] if s["observation_id"] == anchor["observation_id"]
                 and s["radius_multiplier"] == 8)
    for gid in scope["complete_support_canonical_ids"]:
        _draw_model(panels[1], models[gid], origin)
    legacy_support = {pid for candidate in item["ranges"][-1]["candidates"] for pid in candidate["source_vector_ids"]}
    for pid in sorted(legacy_support):
        primitive = primitives[pid]
        pieces = [primitive["display_polyline_native"]] if primitive["kind"] == "c" else primitive["segments_native"]
        color = COLORS["CIRCULAR_ARC" if primitive["kind"] == "c" else
                       "RECTANGLE" if primitive["kind"] in ("re", "qu") else "LINE"]
        for piece in pieces:
            points = np.rint(np.asarray(piece)-origin).astype(np.int32)
            cv2.polylines(panels[2], [points], False, color, 1)
    selected = [p for p in patterns if 8 in p["range_memberships"]]
    ids = {gid for p in selected for gid in p["constituent_canonical_geometry_ids"]}
    for gid in sorted(ids):
        _draw_model(panels[3], models[gid], origin)
    for panel in panels:
        cv2.circle(panel, tuple(np.rint(center-origin).astype(int)), round(radius), (0, 160, 0), 1)
        for multiplier in (2, 4, 8):
            for start in range(0, 360, 12):
                cv2.ellipse(panel, tuple(np.rint(center-origin).astype(int)),
                            (round(multiplier*radius), round(multiplier*radius)), 0, start, start+6, (160, 160, 160), 1)
    strip = np.hstack([cv2.resize(p, (520, 520), interpolation=cv2.INTER_NEAREST) for p in panels])
    full = np.full((590, 2080, 3), 255, np.uint8)
    full[70:] = strip
    for i, title in enumerate(("ORIGINAL PDF", "CANONICAL MODELS", "LEGACY MOTIFS", "COMPOSITE REFERENCES")):
        cv2.putText(full, title, (i*520+8, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1)
    cv2.putText(full, anchor["visualization_marker"]+" "+str(anchor["candidate"])+
                f" | 8r patterns {len(selected)} | EACH PATTERN HAS A SEPARATE IMAGE | NOT OBJECTS",
                (8, 54), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1)
    return full


def run(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Existing output is never overwritten: {output}")
    prior = load(CANONICAL / "verification.json")
    protected = {str(Path(p)): digest for p, digest in prior["protected_sha256"].items()}
    for p, digest in protected.items():
        if _sha(Path(p)) != digest:
            raise ValueError(f"A protected input changed before composite analysis: {p}")
    protected.update({str(p.resolve()): _sha(p) for p in CANONICAL.rglob("*") if p.is_file()})
    for p in (ROOT / "floorplan_change" / "geometry_canonicalization.py",
              ROOT / "comparison_validation" / "run_geometry_canonicalization.py",
              ROOT / "comparison_validation" / "audit_geometry_canonicalization.py"):
        protected[str(p)] = _sha(p)
    implementation = {str(p.relative_to(ROOT)): _sha(p) for p in (
        ROOT / "floorplan_change" / "composite_geometry.py", Path(__file__),
        ROOT / "tests" / "test_composite_geometry.py")}
    pdfs = {_sha(p): p for p in (ROOT / "source_drawings").glob("*.pdf")}
    output.mkdir(parents=True)
    _write(output / "rule.json", RULE)
    _write(output / "run_start.json", {"protected_sha256": protected, "implementation_sha256": implementation})
    rows, summaries, anchor_ids = [], {}, set()
    for name in ("84a-reference", "84a-target"):
        canonical_path = CANONICAL / name / "canonical_geometry.json"
        parsing_path = SOURCE / name / "geometry_parsing.json"
        canonical, data = load(canonical_path), load(parsing_path)
        if canonical["frame"] != data["frame"] or canonical["frame"]["page_index"] != 3:
            raise ValueError("Saved canonical and original coordinate metadata disagree.")
        if canonical["input_provenance"]["sha256"] != _sha(parsing_path):
            raise ValueError("Canonical models do not refer to these original vector observations.")
        with pymupdf.open(pdfs[canonical["frame"]["source_sha256"]]) as document:
            page = document[canonical["frame"]["page_index"]]
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(canonical["frame"]["render_scale"],
                                                        canonical["frame"]["render_scale"]), alpha=False)
            image = np.frombuffer(pixmap.samples, np.uint8).reshape(pixmap.height, pixmap.width, pixmap.n)
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.shape[:2] != (canonical["frame"]["height"], canonical["frame"]["width"]):
            raise ValueError("The original PDF raster no longer matches the saved Native frame.")
        folder = output / name
        folder.mkdir()
        (folder / "patterns").mkdir()
        engine = CompositeAnalysis(canonical)
        aliases = {gid: f"G{i:05}" for i, gid in enumerate(engine.models, 1)}
        all_patterns, scopes, anchor_records, tiles = [], [], [], []
        node_counts = Counter(g["geometry_type"] for g in engine.models.values())
        print(name, "models", dict(node_counts), flush=True)
        for item in data["anchors"]:
            anchor = item["anchor"]
            oid, marker = anchor["observation_id"], anchor["visualization_marker"]
            if oid in anchor_ids or anchor["frame_id"] != canonical["frame"]["frame_id"]:
                raise ValueError("Anchors from independent drawings have been mixed.")
            anchor_ids.add(oid)
            radius = anchor["geometry"]["native"]["radius"]
            registry: dict[str, dict[str, Any]] = {}
            for old_scope in item["ranges"]:
                multiplier = old_scope["radius_multiplier"]
                scope = next(s for s in canonical["scopes"] if s["observation_id"] == oid
                             and s["radius_multiplier"] == multiplier)
                if scope["original_element_ids"] != old_scope["element_ids"]:
                    raise ValueError("Original search membership changed.")
                result = engine.analyze_scope(scope, radius)
                ids = []
                raw_count = len(result["patterns"])
                for pattern in result.pop("patterns"):
                    gids = pattern["constituent_canonical_geometry_ids"]
                    structural = _id(anchor["frame_id"]+":structure:",
                                     [RULE["version"], pattern["pattern_hypothesis"], gids, pattern["roles"],
                                      pattern["leaf_boundary_side_index"]])
                    pid = _id(oid+":composite:", structural)
                    ids.append(pid)
                    if pid in registry:
                        if registry[pid]["roles"] != pattern["roles"]:
                            raise ValueError("Equal constituent sets have different role assignments; preserve both explicitly.")
                        registry[pid]["range_memberships"].append(multiplier)
                        continue
                    members = [engine.models[gid] for gid in gids]
                    box = bounds([q for gid in gids for q in
                                  (engine.index.boxes[gid][:2], engine.index.boxes[gid][2:])])
                    center = ((np.asarray(box[:2])+box[2:])/2).tolist()
                    pdf_polygon = transform_points(
                        [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]],
                        canonical["frame"]["pdf_metadata"]["native_to_page"]["matrix"])
                    pattern.update({
                        "composite_pattern_id": pid, "structural_pattern_id": structural,
                        "frame_id": anchor["frame_id"], "anchor_observation_id": oid,
                        "range_memberships": [multiplier], "visual_alias": f"{marker}-P{len(registry)+1:04}",
                        "source_primitive_ids": sorted({x for g in members for x in g["source_primitive_ids"]}),
                        "source_path_ids": sorted({x for g in members for x in g["source_path_ids"]}),
                        "native": {"unit": "PIXEL", "bbox": box, "center": center},
                        "pdf_page": {"unit": "POINT", "bounding_polygon": pdf_polygon},
                        "recognition_candidate_reference": {"anchor_observation_id": oid,
                                                            "candidate": deepcopy(anchor["candidate"]),
                                                            "ontology_candidate": deepcopy(anchor["ontology_candidate"])},
                        "semantic_compatibility_observation": semantic_observation(pattern, anchor),
                        "shared_support_information": "SEE_ANCHOR_SUPPORT_GROUPS_AND_RELATIONSHIP_RECORDS",
                        "individual_image": "patterns/"+f"{marker}-P{len(registry)+1:04}.png",
                    })
                    registry[pid] = pattern
                unique = sorted(set(ids))
                selected = [registry[pid] for pid in unique]
                support = support_groups(selected)
                used = {pid for p in selected for pid in p["source_primitive_ids"]}
                legacy_ids = {pid for c in old_scope["candidates"] for pid in c["source_vector_ids"]}
                old_arcs = [pid for c in old_scope["candidates"] if c["motif"] == "ARC_AND_RADIAL_LEAF"
                            for pid in c["source_vector_ids"] if data["vectors"]["primitives"][pid]["kind"] == "c"]
                result.update({"anchor_observation_id": oid, "marker": marker, "radius_multiplier": multiplier,
                               "composite_pattern_ids": unique, "shared_support": support,
                               "legacy_primitive_ids_without_new_pattern": sorted(legacy_ids-used),
                               "all_original_primitives_retained_in_authoritative_input": True})
                scopes.append(result)
                counts = Counter(p["pattern_hypothesis"] for p in selected)
                rows.append({
                    "drawing": name, "marker": marker, "observation_id": oid, "radius_multiplier": multiplier,
                    "original_primitives": len(old_scope["element_ids"]),
                    "canonical_complete_models": len(scope["complete_support_canonical_ids"]),
                    "canonical_partial_support_models": len(scope["partial_support_canonical_ids"]),
                    "context_excluded_models_retained": len(result["context_excluded_from_combinations_ids"]),
                    "legacy_motifs": len(old_scope["candidates"]), "legacy_arc_references": len(old_arcs),
                    "legacy_unique_arc_primitives": len(set(old_arcs)),
                    "composite_patterns": len(unique), "exact_same_scope_duplicates_collapsed": raw_count-len(unique),
                    "radial_arc_leaf": counts["RADIAL_ARC_LEAF"], "arc_only_partial": counts["ARC_ONLY_PARTIAL"],
                    "parallel_assemblies": counts["PARALLEL_ASSEMBLY"], "rectangular_enclosures": counts["RECTANGULAR_ENCLOSURE"],
                    "partial_or_unresolved_patterns": sum(p["support_status"] == "PARTIAL" for p in selected),
                    "same_source_different_models_pairs": support["different_models_same_primitive_support_pair_count"],
                    "partially_shared_support_pairs": support["partially_shared_primitive_support_pair_count"],
                    "independent_pairs": support["independent_pair_count"],
                    "legacy_support_pids_without_new_pattern": len(legacy_ids-used),
                    "no_pattern": not unique, "multiple_patterns": len(unique) > 1,
                    "source_support_preserved": True,
                })
            patterns = list(registry.values())
            for p in patterns:
                _image(folder / p["individual_image"], pattern_image(image, p, engine.models, aliases))
            panel = overview(image, item, canonical, patterns, engine.models, data["vectors"]["primitives"])
            _image(folder / f"{marker}.png", panel)
            tiles.append(cv2.resize(panel, (1040, 295), interpolation=cv2.INTER_AREA))
            anchor_records.append({"anchor": deepcopy(anchor),
                                   "anchor_source_symbol": deepcopy(item["anchor_source_symbol"]),
                                   "composite_pattern_ids": sorted(registry),
                                   "shared_support": support_groups(patterns),
                                   "code_context_use": "POST_GENERATION_ONLY_NO_GEOMETRIC_FILTER",
                                   "grounded_object_id": None})
            all_patterns.extend(patterns)
            print(name, marker, "unique patterns", len(patterns), "cached relations", len(engine.relations), flush=True)
        for offset in range(0, len(tiles), 4):
            canvas = np.full((1180, 1040, 3), 255, np.uint8)
            for i, tile in enumerate(tiles[offset:offset+4]):
                canvas[i*295:(i+1)*295] = tile
            _image(folder / f"review-sheet-{offset//4+1}.png", canvas)
        structures: dict[str, list[str]] = defaultdict(list)
        for p in all_patterns:
            structures[p["structural_pattern_id"]].append(p["composite_pattern_id"])
        summary = {
            "anchors": len(anchor_records), "ranges": len(scopes), "original_primitives": len(data["vectors"]["primitives"]),
            "canonical_node_counts": dict(node_counts), "materialized_local_relationships": len(engine.relations),
            "pattern_observations_unique_within_anchor": len(all_patterns),
            "structural_patterns_ignoring_anchor": len(structures),
            "cross_anchor_references_factored": len(all_patterns)-len(structures),
            "pattern_counts": dict(Counter(p["pattern_hypothesis"] for p in all_patterns)),
            "unresolved_canonical_primitive_ids_retained": len(canonical["unresolved_primitive_ids"]),
            "range_status_counts": dict(Counter("NONE" if not s["composite_pattern_ids"] else
                                              "MULTIPLE" if len(s["composite_pattern_ids"]) > 1 else "ONE" for s in scopes)),
        }
        result = {
            "version": RULE["version"], "status": "GEOMETRIC_RELATIONSHIP_OBSERVATIONS_NOT_OBJECT_GRAPH",
            "frame": canonical["frame"], "rule": RULE,
            "input_provenance": {"canonical_path": str(canonical_path.relative_to(ROOT)),
                                 "canonical_sha256": _sha(canonical_path),
                                 "original_vector_path": str(parsing_path.relative_to(ROOT)),
                                 "original_vector_sha256": _sha(parsing_path)},
            "nodes": [node_record(g, aliases[gid]) for gid, g in engine.models.items()],
            "relationships": list(engine.relations.values()), "composite_patterns": all_patterns,
            "anchors": anchor_records, "scopes": scopes,
            "structural_pattern_to_anchor_pattern_ids": dict(structures),
            "unresolved_canonical_primitive_ids": canonical["unresolved_primitive_ids"],
            "source_topology_reference": {"input": "canonical_path", "pointer": "/topology",
                                          "source_edges": len(canonical["topology"]["source_edges"]),
                                          "source_contacts": len(canonical["topology"]["straight_edge_contacts"]),
                                          "not_deleted_or_replaced": True},
            "summary": summary, "grounded_object_id": None,
        }
        _write(folder / "composite_geometry.json", result)
        _write(folder / "summary.json", summary)
        summaries[name] = summary
        del engine, canonical, data, result
    if len(anchor_ids) != 36 or len(rows) != 108:
        raise ValueError("The fixed experiment must preserve 36 anchors and 108 scopes.")
    with (output / "range_summary.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _write(output / "summary.json", {"drawings": summaries, "anchors": 36, "ranges": 108})
    for path, digest in protected.items():
        if _sha(Path(path)) != digest:
            raise ValueError(f"A protected file changed during this experiment: {path}")
    _write(output / "verification.json", {
        "status": "NUMERICAL_AND_VISUAL_AUDIT_PENDING", "protected_file_count": len(protected),
        "protected_sha256": protected, "implementation_sha256": implementation,
        "result_sha256": {str(p.relative_to(output)): _sha(p) for p in output.rglob("*") if p.is_file()},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "comparison_validation" / "composite_geometric_pattern_analysis_v1")
    run(parser.parse_args().output.resolve())
