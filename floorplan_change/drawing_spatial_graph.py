"""Build a source-local, evidence-traceable spatial graph from PDF observations."""

import hashlib
import math
from collections import defaultdict

import cv2
import numpy as np
import pymupdf

from backend.geometry.space_grounding_geometry import (
    Settings, barrier_masks, component_is_closed, component_polygon, group_walls,
    merge_lines, opening_observations, pair_boundaries, raster_observations,
    vector_observations,
)
from floorplan_change.boxed_label_observation import recognize_label_frames
from floorplan_change.coordinates import transform_points
from floorplan_change.semantic_interpretation import (
    SCHEMA_IRI, _boxed_space_label_candidates, load_ontology,
)
from floorplan_change.text_observation import compose_stacked_code_candidates
from ontology.vocabulary import BASE_ELEMENT_CODES, resolve_space_term


def _sample_component(components, point):
    x, y = np.rint(point).astype(int)
    if 0 <= y < components.shape[0] and 0 <= x < components.shape[1]:
        return int(components[y, x])
    return None


def graph_from_geometry(frame, labels, walls, openings, barriers, text_height):
    """Relate uniquely labelled enclosed components through candidate wall geometry."""
    if not math.isfinite(text_height) or text_height <= 0:
        raise ValueError("Text height must be finite and positive.")
    components = barriers["components"]
    if components.shape != frame.image.shape[:2]:
        raise ValueError("Component mask must use the native drawing dimensions.")
    if any(label["frame_id"] != frame.frame_id or label["frame_role"] != frame.role or
           label["coordinate_id"] != frame.native_coordinate.coordinate_id for label in labels):
        raise ValueError("Label observations must use the graph's native drawing frame.")

    nodes, edges = [], []
    labels_by_component = defaultdict(list)
    for label in labels:
        box = label["text_bbox"] or label["label_frame_bbox"]
        center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        component = _sample_component(components, center)
        labels_by_component[component].append(label)

    component_spaces = {}
    settings = Settings()
    for component, group in labels_by_component.items():
        closed = (component is not None and component > 0 and
                  component_is_closed(barriers["component_stats"][component], components.shape,
                                      text_height ** 2 * settings.min_closed_area_text_height_sq))
        # Multiple distinct labels sharing a component do not establish separate room boundaries.
        unique = len(group) == 1
        polygon = component_polygon(component, barriers) if closed and unique else None
        component_id = f"{frame.frame_id}:free-component:{component}" if component else None
        for label in group:
            node_id = f"{frame.frame_id}:space:{label['label_frame_observation_id']}:{label['canonical_label']}"
            evidence_ids = list(label["source_observation_ids"]) + [label["label_frame_observation_id"]]
            node = {
                "id": node_id, "type": "Space", "label": label["canonical_label"],
                "status": "PROPOSED", "frame_id": frame.frame_id,
                "coordinate_id": frame.native_coordinate.coordinate_id,
                "label_bbox_native": label["text_bbox"], "label_frame_bbox_native": label["label_frame_bbox"],
                "label_frame_observation_id": label["label_frame_observation_id"],
                "polygon_native": polygon, "component_observation_id": component_id,
                "evidence_ids": evidence_ids + ([component_id] if polygon else []),
                "reason_codes": (["CONDITIONAL_COMPONENT_NOT_VERIFIED_ROOM"] if polygon else
                                 ["MULTIPLE_LABELS_SHARE_COMPONENT"] if not unique else
                                 ["COMPONENT_NOT_ENCLOSED_OR_UNAVAILABLE"]),
            }
            nodes.append(node)
            if polygon:
                component_spaces[component] = node_id

    space_evidence = {node["id"]: node["evidence_ids"] for node in nodes}

    def edge(kind, source, target, evidence, **extra):
        edges.append({
            "id": f"{frame.frame_id}:relation:{len(edges):05d}", "type": kind,
            "ontology_relation_contract": kind,
            "source": source, "target": target, "status": "PROPOSED",
            "frame_id": frame.frame_id, "coordinate_id": frame.native_coordinate.coordinate_id,
            "evidence_ids": evidence, **extra,
        })

    def sides(axis, normal, start, end, thickness):
        center = np.array([(start + end) / 2, normal] if axis == "H"
                          else [normal, (start + end) / 2], dtype=float)
        normal_vector = np.array([0., 1.] if axis == "H" else [1., 0.])
        points = [center - normal_vector * (thickness / 2 + 5),
                  center + normal_vector * (thickness / 2 + 5)]
        return points, [component_spaces.get(_sample_component(components, point)) for point in points]

    for wall in walls:
        wall_id = wall["id"]
        pieces = wall.get("physical_pieces", wall["pieces"])
        nodes.append({
            "id": wall_id, "type": "Wall", "status": "PROPOSED",
            "frame_id": frame.frame_id, "coordinate_id": frame.native_coordinate.coordinate_id,
            "polygons_native": [piece["polygon"] for piece in pieces],
            "evidence_ids": [piece["observation_id"] for piece in wall["pieces"]],
            "source_line_ids": sorted({identifier for piece in wall["pieces"]
                                       for identifier in piece["boundary_ids"]}),
            "reason_codes": ["PARALLEL_BAND_NOT_VERIFIED_WALL"],
        })
        for piece in pieces:
            points, spaces = sides(wall["axis"], piece["normal"], piece["start"], piece["end"],
                                   piece["thickness_px"])
            evidence = [piece["observation_id"]]
            directions = ("SOUTH", "NORTH") if wall["axis"] == "H" else ("EAST", "WEST")
            for space, point, direction in zip(spaces, points, directions):
                if space:
                    edge("BoundaryAssociation", space, wall_id, evidence + space_evidence[space],
                         side=direction, side_sample_native=point.tolist())
            if all(spaces) and spaces[0] != spaces[1]:
                edge("Adjacency", spaces[0], spaces[1],
                     evidence + space_evidence[spaces[0]] + space_evidence[spaces[1]],
                     via=wall_id, side_samples_native=[point.tolist() for point in points])

    for opening in openings:
        opening_id = opening["id"]
        nodes.append({
            "id": opening_id, "type": opening["kind"], "status": "PROPOSED",
            "frame_id": frame.frame_id, "coordinate_id": frame.native_coordinate.coordinate_id,
            "polygon_native": opening["polygon"], "segment_native": opening["logical_segment"],
            "evidence_ids": [opening_id] + ([opening["arc"]["arc_id"]] if opening["arc"] else []),
            "reason_codes": ["OPENING_PATTERN_NOT_VERIFIED"],
        })
        for wall_id in opening["host_wall_ids"]:
            edge("Hosting", wall_id, opening_id, [opening_id])
        if (opening["kind"] != "Door" or not opening["eligible_logical_boundary"]
                or not opening["arc"]):
            continue
        points, spaces = sides(opening["axis"], opening["normal"], opening["start"], opening["end"],
                               opening["host_thickness_px"])
        if all(spaces) and spaces[0] != spaces[1]:
            edge("Connection", spaces[0], spaces[1],
                 [opening_id, opening["arc"]["arc_id"]] +
                 space_evidence[spaces[0]] + space_evidence[spaces[1]],
                 via=opening_id, side_samples_native=[point.tolist() for point in points],
                 side_directions=(["SOUTH", "NORTH"] if opening["axis"] == "H" else ["EAST", "WEST"]))
    return {
        "version": "drawing_spatial_graph/1", "role": frame.role, "frame_id": frame.frame_id,
        "coordinate_id": frame.native_coordinate.coordinate_id,
        "coordinate_convention": "IMAGE_NATIVE_X_RIGHT_Y_DOWN",
        "ontology_schema_iri": SCHEMA_IRI,
        "source_sha256": frame.source_sha256, "page_index": frame.page_index,
        "status": "PROPOSED_NOT_ARCHITECTURAL_VERIFICATION",
        "coverage": "UNKNOWN", "nodes": nodes, "edges": edges,
    }


def add_symbol_observations(graph, frame, symbols, segments, observations, components):
    """Keep circle, text, spatial containment and line endpoint hypotheses separate."""
    if (graph["frame_id"] != frame.frame_id or
            graph["coordinate_id"] != frame.native_coordinate.coordinate_id or
            components.shape != frame.image.shape[:2]):
        raise ValueError("Symbol geometry must use the graph's native drawing frame.")
    if any(obs["frame_id"] != frame.frame_id or obs["frame_role"] != frame.role or
           obs["coordinate_id"] != frame.native_coordinate.coordinate_id for obs in observations):
        raise ValueError("Symbol OCR observations must belong to this drawing frame.")
    codes = {entry[0] for entry in BASE_ELEMENT_CODES}
    space_by_component = {
        int(node["component_observation_id"].rsplit(":", 1)[1]): node
        for node in graph["nodes"] if node["type"] == "Space" and node["polygon_native"]
    }
    openings = [node for node in graph["nodes"] if node["type"] in ("Opening", "Door", "Window")]
    points = np.asarray([segment["points"] for segment in segments], dtype=float).reshape(-1, 2, 2)
    if len(points):
        long_enough = np.linalg.norm(points[:, 0] - points[:, 1], axis=1) >= 4
    used_observations = set()
    for symbol in symbols:
        symbol_id = frame.frame_id + ":" + symbol["id"]
        box = symbol["bbox"]
        own = []
        for observation in observations:
            x1, y1, x2, y2 = observation["native_bbox_xyxy_edge"]
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
            if box[0] <= x <= box[2] and box[1] <= y <= box[3]:
                own.append(observation)
                used_observations.add(observation["observation_id"])
        code_candidates = []
        groups = defaultdict(list)
        for obs in own:
            text = "".join(obs["raw_text"].split()).upper()
            if text in codes:
                code_candidates.append({"code": text, "source_observation_ids": [obs["observation_id"]]})
            groups[(obs.get("engine_id"), obs.get("source_view_id"))].append({
                **obs, "normalized_text": text, "bbox_native_xyxy_edge": obs["native_bbox_xyxy_edge"],
            })
        for group in groups.values():
            for candidate in compose_stacked_code_candidates(group):
                if candidate["normalized_text"] in codes:
                    code_candidates.append({
                        "code": candidate["normalized_text"],
                        "source_observation_ids": candidate["source_observation_ids"],
                    })
        graph["nodes"].append({
            "id": symbol_id, "type": "Symbol", "status": "PROPOSED",
            "frame_id": frame.frame_id, "coordinate_id": frame.native_coordinate.coordinate_id,
            "bbox_native": box, "center_native": symbol["center"],
            "evidence_ids": [symbol_id], "ocr_observation_ids": [obs["observation_id"] for obs in own],
            "code_candidates": code_candidates,
            "reason_codes": ["CIRCLE_AND_CODE_DO_NOT_IDENTIFY_PHYSICAL_OPENING"],
        })
        component = _sample_component(components, symbol["center"])
        space = space_by_component.get(component)
        if space:
            graph["edges"].append({
                "id": f"{frame.frame_id}:symbol-region:{len(graph['edges']):05d}",
                "type": "SYMBOL_IN_PROPOSED_SPACE_REGION", "source": symbol_id, "target": space["id"],
                "frame_id": frame.frame_id, "coordinate_id": frame.native_coordinate.coordinate_id,
                "status": "PROPOSED", "evidence_ids": [symbol_id] + space["evidence_ids"],
                "reason_codes": ["COMPONENT_MEMBERSHIP_NOT_PHYSICAL_ELEMENT_ASSOCIATION"],
            })
        if not len(points):
            continue
        center = np.asarray(symbol["center"])
        radius = ((box[2] - box[0]) + (box[3] - box[1])) / 4
        tolerance = max(2., radius * .1)
        distances = np.linalg.norm(points - center, axis=2)
        candidates = defaultdict(list)
        for side in (0, 1):
            hits = np.flatnonzero(long_enough & (np.abs(distances[:, side] - radius) <= tolerance) &
                                  (distances[:, 1 - side] > radius + tolerance))
            for opening in openings:
                polygon = np.asarray(opening["polygon_native"], dtype=float)
                bounds = [polygon[:, 0].min(), polygon[:, 1].min(),
                          polygon[:, 0].max(), polygon[:, 1].max()]
                for index in hits:
                    x, y = points[index, 1 - side]
                    if bounds[0] - 2 <= x <= bounds[2] + 2 and bounds[1] - 2 <= y <= bounds[3] + 2:
                        segment_id = segments[index]["id"]
                        candidates[opening["id"]].append({
                            "observation_id": segment_id, "points_native": points[index].tolist(),
                        })
        for opening_id, lines in candidates.items():
            unique_lines = {item["observation_id"]: item for item in lines}
            graph["edges"].append({
                "id": f"{frame.frame_id}:line-candidate:{len(graph['edges']):05d}",
                "type": "SYMBOL_OPENING_LINE_CANDIDATE", "source": symbol_id, "target": opening_id,
                "frame_id": frame.frame_id, "coordinate_id": frame.native_coordinate.coordinate_id,
                "status": "PROPOSED", "evidence_ids": [symbol_id, opening_id] + sorted(unique_lines),
                "segment_observations": list(unique_lines.values()),
                "reason_codes": ["SEGMENT_ENDPOINTS_NEAR_CIRCLE_AND_OPENING_NOT_VERIFIED_LEADER"],
            })
    graph["symbol_text_observations"] = [
        observation for observation in observations if observation["observation_id"] in used_observations
    ]


def build_pdf_spatial_graph(frame, pdf_bytes, observations, *, label_recognizer=None):
    """Extract native PDF geometry and create an independent, conditional graph."""
    if frame.source_type != "PDF" or frame.pdf_metadata is None:
        raise ValueError("Spatial graph extraction requires a PDF frame.")
    if hashlib.sha256(pdf_bytes).hexdigest() != frame.source_sha256:
        raise ValueError("PDF bytes do not match the drawing frame.")
    for obs in observations:
        if (obs["frame_id"] != frame.frame_id or obs["frame_role"] != frame.role or
                obs["coordinate_id"] != frame.native_coordinate.coordinate_id):
            raise ValueError("OCR observations must belong to this drawing frame.")
    ontology = load_ontology()
    if not ontology.available:
        raise ValueError("Spatial graph requires the ontology: " + str(ontology.inventory.get("error")))
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        if not 0 <= frame.page_index < len(document):
            raise ValueError("PDF page index is outside the source document.")
        page = document[frame.page_index]
        vector = vector_observations(page, frame.pdf_metadata.page_to_native.matrix)
        native_labels = []
        for index, word in enumerate(page.get_text("words")):
            x1, y1, x2, y2, text, *_ = word
            if not resolve_space_term(text):
                continue
            polygon = transform_points([[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                                       frame.pdf_metadata.page_to_native)
            xs, ys = polygon[:, 0], polygon[:, 1]
            native_labels.append({
                "observation_id": f"{frame.frame_id}:native-word:{index}",
                "frame_id": frame.frame_id, "frame_role": frame.role,
                "coordinate_id": frame.native_coordinate.coordinate_id, "raw_text": text,
                "native_polygon": polygon.tolist(),
                "native_bbox_xyxy_edge": [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())],
            })
    for collection in ("segments", "arcs", "rectangles"):
        for item in vector[collection]:
            item["id"] = frame.frame_id + ":" + item["id"]
    label_frames = [
        {"frame_id": frame.frame_id, "frame_role": frame.role,
         "coordinate_id": frame.native_coordinate.coordinate_id,
         "label_frame_observation_id": item["id"], "bbox": item["bbox"],
         "source_path_id": item["path_id"]}
        for item in vector["rectangles"]
    ]
    label_sources = list(observations) + native_labels
    index = {"raw": {obs["observation_id"]: ("OBS:" + obs["observation_id"], obs)
                     for obs in label_sources}}
    if len(index["raw"]) != len(label_sources):
        raise ValueError("OCR observation identifiers must be unique.")
    labels = _boxed_space_label_candidates(index, ontology, {frame.role: label_frames})
    readings = (recognize_label_frames(frame, label_frames, label_recognizer)
                if label_recognizer is not None else [])
    frame_by_id = {item["label_frame_observation_id"]: item for item in label_frames}
    for reading in readings:
        canonical = reading["canonical_space_candidate"]
        if not canonical:
            continue
        frame_id = reading["label_frame_observation_id"]
        match = next((label for label in labels if label["label_frame_observation_id"] == frame_id
                      and label["canonical_label"] == canonical), None)
        if match:
            match["source_observation_ids"] = sorted(set(
                match["source_observation_ids"] + [reading["observation_id"]]))
        else:
            labels.append({
                "frame_role": frame.role, "frame_id": frame.frame_id,
                "coordinate_id": frame.native_coordinate.coordinate_id,
                "canonical_label": canonical, "label_frame_observation_id": frame_id,
                "label_frame_bbox": list(frame_by_id[frame_id]["bbox"]), "text_bbox": None,
                "source_observation_ids": [reading["observation_id"]],
                "source_evidence_ids": [],
            })
    heights = [obs["native_bbox_xyxy_edge"][3] - obs["native_bbox_xyxy_edge"][1]
               for obs in observations]
    text_height = float(np.median(heights)) if heights else max(8., frame.height / 100.)
    if not math.isfinite(text_height) or text_height <= 0:
        raise ValueError("OCR observations have invalid text height.")
    settings = Settings()
    gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
    raster = raster_observations(gray, [obs["native_polygon"] for obs in observations],
                                 text_height, settings)
    lines, _ = merge_lines(vector["segments"], raster, text_height, settings)
    for line in lines:
        line["id"] = frame.frame_id + ":" + line["id"]
    pairs, _ = pair_boundaries(lines, raster, text_height, settings)
    walls = group_walls(pairs, frame.frame_id, text_height)
    openings, _ = opening_observations(walls, lines, vector["arcs"], raster,
                                       text_height, settings, frame.frame_id)
    barriers = barrier_masks(walls, openings, raster["ink"].shape)
    graph = graph_from_geometry(frame, labels, walls, openings, barriers, text_height)
    add_symbol_observations(graph, frame, vector["symbols"], vector["segments"],
                            observations, barriers["components"])
    for label_frame in label_frames:
        graph["nodes"].append({
            "id": label_frame["label_frame_observation_id"], "type": "LabelFrameObservation",
            "status": "PROPOSED", "frame_id": frame.frame_id,
            "coordinate_id": frame.native_coordinate.coordinate_id,
            "bbox_native": label_frame["bbox"],
            "evidence_ids": [label_frame["label_frame_observation_id"]],
            "reason_codes": ["RECTANGLE_NOT_CONFIRMED_SPACE_LABEL_OR_BOUNDARY"],
        })
    for node in list(graph["nodes"]):
        if node["type"] != "Space":
            continue
        graph["edges"].append({
            "id": f"{frame.frame_id}:label-candidate:{len(graph['edges']):05d}",
            "type": "BOXED_LABEL_SPACE_CANDIDATE",
            "source": node["label_frame_observation_id"], "target": node["id"],
            "status": "PROPOSED", "frame_id": frame.frame_id,
            "coordinate_id": frame.native_coordinate.coordinate_id,
            "evidence_ids": node["evidence_ids"],
        })
    graph["observation_summary"] = {
        "ocr_count": len(observations), "native_space_word_count": len(native_labels),
        "label_frame_count": len(label_frames), "local_label_reading_count": len(readings),
        "boxed_space_label_count": len(labels),
        "pdf_line_count": len(lines), "wall_candidate_count": len(walls),
        "opening_candidate_count": len(openings), "text_height_native_px": text_height,
        "symbol_candidate_count": len(vector["symbols"]),
    }
    graph["geometry_observations"] = {
        "lines": lines,
        "parallel_pairs": [piece for wall in walls for piece in wall["pieces"]],
        "openings": openings,
        "component_derivation": {
            "method": "physical wall candidate bands plus eligible logical opening separators",
            "connectivity": 4,
            "wall_pair_observation_ids": [piece["observation_id"] for wall in walls
                                          for piece in wall["pieces"]],
            "logical_opening_observation_ids": [opening["id"] for opening in openings
                                                if opening["eligible_logical_boundary"]],
        },
    }
    graph["native_space_word_observations"] = native_labels
    used_ids = {identifier for label in labels for identifier in label["source_observation_ids"]}
    graph["boxed_label_observations"] = {
        "labels": [obs for obs in label_sources if obs["observation_id"] in used_ids],
        "frames": label_frames,
        "crop_readings": readings,
    }
    return graph


def main():
    import argparse
    import json
    from pathlib import Path

    from floorplan_change.ui.pdf_loader import load_frame_bytes

    parser = argparse.ArgumentParser(description="Build a proposed spatial graph for one PDF drawing frame.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("observations", type=Path, help="Saved PP-OCR observations JSON")
    parser.add_argument("output", type=Path)
    parser.add_argument("--role", choices=("REFERENCE", "TARGET"), required=True)
    parser.add_argument("--page", type=int, default=1, help="One-based PDF page number")
    parser.add_argument("--zoom", type=float, default=2.0)
    parser.add_argument("--recognize-labels", action="store_true",
                        help="Re-read frame interiors with the installed local Korean recognizer")
    args = parser.parse_args()
    pdf_bytes = args.pdf.read_bytes()
    frame = load_frame_bytes(pdf_bytes, args.pdf.name, args.role, args.page, args.zoom)
    observations = json.loads(args.observations.read_text(encoding="utf-8"))["observations"]
    own = [obs for obs in observations if obs["frame_role"] == frame.role]
    if args.recognize_labels:
        from floorplan_change.boxed_label_observation import local_korean_recognizer
        recognizer = local_korean_recognizer()
    else:
        recognizer = None
    graph = build_pdf_spatial_graph(frame, pdf_bytes, own, label_recognizer=recognizer)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(graph, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"Saved {len(graph['nodes'])} nodes and {len(graph['edges'])} proposed edges to {args.output}")


if __name__ == "__main__":
    main()
