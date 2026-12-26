"""Read only the original PDF and the allowed Unified Map projection."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import time

import numpy as np
import psutil
import pymupdf

from backend.geometry.space_grounding_geometry import fit_arc, transform_points
from floorplan_change.ui.pdf_loader import load_frame


ROOT = Path(__file__).resolve().parents[2]
RULES = {
    "version": "independent-whole-roi-tile-structure/1",
    "tile_size_to_label_height": [.5, 1.], "phases": [[0., 0.], [.5, .5]],
    "orientation_degrees": 0., "benchmark_repetitions": 3,
    "symbol_extent_margin_to_max_span": .1,
    "minimum_relation_line_to_label_height": .35,
    "minimum_wall_overlap_to_label_height": 1.2,
    "parallel_angle_tolerance_degrees": 5.,
    "minimum_parallel_overlap_ratio": .55,
    "wall_width_to_label_height": [.08, 1.1],
    "endpoint_tolerance_to_label_height": .08,
    "minimum_wall_witness_tiles": 2,
    "arc_radius_to_label_height": [.8, 8.],
    "arc_sweep_degrees": [45., 135.], "arc_fit_error_to_radius": .035,
    "leaf_length_to_radius": [.85, 1.15],
    "portal_side_offset_to_radius": .3,
    "filled_strip_length_to_label_height": 1.5,
    "filled_strip_min_aspect": 3., "curve_sampling_points": 33,
    "space_policy": "All observed labels attach to containing tiles; no label-name distance cutoff or room ontology.",
    "neighbor_policy": "Positive-length shared edge; original source replay verifies contacts.",
    "empty_evidence_policy": "No observed barrier is not physical free-space confirmation.",
    "boundary_policy": "Analysis ROI border is not an observed exterior wall.",
    "wall_policy": "Paired original rails with original cap and local tile continuity; role conflicts retained.",
    "models": {"strict": "Block supported and unresolved strips and all visible stroke crossings.",
               "permissive": "Block cap-supported strips; ignore unresolved stroke roles, retain conditional openings."},
    "physical_roles_confirmed": False, "eps": 1e-7,
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def extract(page, frame):
    matrix = frame["pdf_metadata"]["page_to_native"]["matrix"]
    scale = frame["render_scale"]
    paths, lines, curves, quads = [], [], [], []
    for pi, path in enumerate(page.get_drawings()):
        stroke = path["type"] in ("s", "fs") and path.get("color") is not None and (path.get("width") or 0) > 0 and path.get("stroke_opacity", 1) != 0
        bbox = transform_points([[path["rect"].x0, path["rect"].y0], [path["rect"].x1, path["rect"].y1]], matrix)
        paths.append({"path_index": pi, "paint": path["type"], "visible_stroke": bool(stroke),
                      "stroke_width": float(path.get("width") or 0)*scale,
                      "has_fill": path.get("fill") is not None, "bbox": [*bbox[0], *bbox[1]],
                      "item_count": len(path["items"]), "closed": bool(path.get("closePath"))})
        for ii, item in enumerate(path["items"]):
            prefix = f"{frame['frame_id']}:pdf_path:{pi}:item:{ii}"
            kind = item[0]
            if kind == "l":
                points = transform_points([list(item[1]), list(item[2])], matrix)
                lines.append({"source_id": prefix+":edge:0", "path": pi, "item": ii, "edge": 0, "points": points})
            elif kind in ("qu", "re"):
                shape = item[1]
                corners = [shape.ul, shape.ur, shape.lr, shape.ll] if kind == "qu" else [shape.tl, shape.tr, shape.br, shape.bl]
                points = transform_points([list(p) for p in corners], matrix)
                ids = []
                for ei in range(4):
                    ids.append(len(lines))
                    lines.append({"source_id": prefix+f":edge:{ei}", "path": pi, "item": ii, "edge": ei,
                                  "points": [points[ei], points[(ei+1)%4]]})
                quads.append({"source_id": prefix, "path": pi, "points": points+[points[0]], "line_indices": ids,
                              "single_filled_item": bool(len(path["items"]) == 1 and path.get("fill") is not None)})
            elif kind == "c":
                control = transform_points([list(p) for p in item[1:]], matrix)
                fit = fit_arc(control)
                curves.append({"source_id": prefix, "path": pi, "item": ii, "controls": control, **fit})
    return paths, lines, curves, quads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    allowed = ROOT / "comparison_validation/full_roi_tile_structure_v1"
    if not out.is_relative_to(allowed) or out == allowed or out.exists():
        raise ValueError("Use a new independent experiment directory.")
    start = time.perf_counter()
    unified_path = ROOT / "comparison_validation/unified_symbol_map_v1/84b-target/unified_symbol_map.json"
    unified = read(unified_path)
    frame = unified["frame"]
    source = next(p for p in (ROOT/"source_drawings").glob("*.pdf") if sha(p) == frame["source_sha256"])
    whitelist = [unified_path, source]
    symbols = []
    for index, obs in enumerate(unified["observations"]):
        if obs["frame_id"] != frame["frame_id"]:
            raise ValueError("Cross-frame symbol.")
        # No ontology fields, saved object associations, or relation propositions
        # enter this projection. Candidate text is used only in review output.
        symbols.append({k: obs[k] for k in ("observation_id", "kind", "candidate", "review_candidate", "status", "visualization_marker")} |
                       {"geometry": obs["geometry"]["native"], "source_pointer": f"/observations/{index}"})
    h = median(s["geometry"]["height"] for s in symbols if s["kind"] == "SPACE_NAME" and s["review_candidate"])
    boxes = np.asarray([s["geometry"]["bbox"] for s in symbols if s["review_candidate"]])
    low, high = boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)
    margin = RULES["symbol_extent_margin_to_max_span"] * max(high-low)
    symbol_roi = [max(0, float(low[0]-margin)), max(0, float(low[1]-margin)),
                  min(frame["width"], float(high[0]+margin)), min(frame["height"], float(high[1]+margin))]
    live = load_frame(source, frame["role"], page=frame["page_index"]+1, zoom=frame["render_scale"])
    if json.dumps(live.metadata(), sort_keys=True) != json.dumps(frame, sort_keys=True):
        raise ValueError("Original PDF does not reproduce the Unified Map frame.")
    with pymupdf.open(source) as document:
        paths, lines, curves, quads = extract(document[frame["page_index"]], frame)
    out.mkdir(parents=True)
    import cv2
    cv2.imwrite(str(out / "original.png"), live.image)
    dump(out/"raw_observations.json", {"frame": frame, "paths": paths, "lines": lines, "curves": curves,
         "quads": quads, "symbols": symbols, "label_height": h,
         "roi_options": {"symbols": symbol_roi, "page": [0.,0.,frame["width"],frame["height"]]},
         "source_pdf": str(source), "source_unified_map": str(unified_path),
         "scope": "Fresh PDF extraction; no prior circulation, selected boundary or space-relation files loaded."})
    code = [Path(__file__), ROOT/"backend/geometry/space_grounding_geometry.py", ROOT/"floorplan_change/ui/pdf_loader.py",
            ROOT/"research_tools/hex_tile_experiment/model.py"]
    dump(out/"preparation_manifest.json", {"inputs": [{"path": str(p), "sha256": sha(p)} for p in whitelist],
         "reused_code": [{"path": str(p), "sha256": sha(p)} for p in code], "rules": RULES,
         "input_allowlist": list(map(str, whitelist)), "prior_inference_results_loaded": False,
         "ontology_fields_projected": False, "counts": {"paths": len(paths), "line_edges": len(lines), "cubic_curves": len(curves),
         "quad_items": len(quads), "symbols": len(symbols), "visible_stroke_paths": sum(p["visible_stroke"] for p in paths)},
         "preparation_seconds": time.perf_counter()-start, "peak_working_set_bytes": getattr(psutil.Process().memory_info(), "peak_wset", psutil.Process().memory_info().rss),
         "frame": frame, "roi_selection_pending": True, "user_review": "PENDING"})
    print(json.dumps({"counts": read(out/"preparation_manifest.json")["counts"], "label_height": h, "roi_options": {"symbols": symbol_roi,"page":[0,0,frame['width'],frame['height']]}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
