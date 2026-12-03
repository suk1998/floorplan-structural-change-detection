"""Lossless, single-drawing index of existing ontology-linked symbol maps."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from floorplan_change.contracts import CoordinateFrame, CoordinateTransform
from floorplan_change.coordinates import transform_bbox, transform_points


VERSION = "unified_symbol_map/1"
GEOMETRY_ATOL = 1e-6
COLORS_BGR = {"SPACE_NAME": (255, 0, 0), "CIRCULAR_CODE": (0, 160, 0)}


def _equal_geometry(actual: Any, expected: Any, context: str) -> None:
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.allclose(
            a, b, rtol=0, atol=GEOMETRY_ATOL):
        raise ValueError(f"Inconsistent geometry: {context}")


def _owned(record: dict[str, Any], frame: dict[str, Any]) -> None:
    if (record["frame_id"] != frame["frame_id"] or
            record["coordinate_id"] != frame["native_coordinate_id"] or
            ("frame_role" in record and record["frame_role"] != frame["role"])):
        raise ValueError("Observation belongs to a different drawing or coordinate frame.")


def _index(records: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    result = {}
    for record in records:
        value = record[key]
        if not isinstance(value, str) or not value or value in result:
            raise ValueError(f"Missing or duplicate identifier: {key}")
        result[value] = record
    return result


def _transform(frame: dict[str, Any]) -> CoordinateTransform:
    pdf = frame["pdf_metadata"]
    coordinates = {c["coordinate_id"]: CoordinateFrame(**c) for c in pdf["coordinate_frames"]}
    if len(coordinates) != len(pdf["coordinate_frames"]):
        raise ValueError("Duplicate coordinate frame identifiers.")
    if any(c.frame_id != frame["frame_id"] for c in coordinates.values()):
        raise ValueError("Coordinate frames belong to another drawing.")
    transforms = {}
    for name in ("pdf_user_to_page", "page_to_native", "native_to_page"):
        t = pdf[name]
        if t["source_frame_id"] != frame["frame_id"] or t["destination_frame_id"] != frame["frame_id"]:
            raise ValueError("Coordinate transform belongs to another drawing.")
        transforms[name] = CoordinateTransform(
            t["transform_id"], coordinates[t["source_coordinate_id"]],
            coordinates[t["destination_coordinate_id"]], t["matrix"], t["method"], t["status"])
    forward, inverse = transforms["page_to_native"], transforms["native_to_page"]
    user = transforms["pdf_user_to_page"]
    if (forward.source != inverse.destination or forward.destination != inverse.source or
            user.destination != forward.source or user.source.space_type != "PDF_USER" or
            inverse.source.coordinate_id != frame["native_coordinate_id"] or
            inverse.source.space_type != "NATIVE" or inverse.source.unit != "PIXEL" or
            inverse.source.convention != "PIXEL_EDGE" or
            inverse.destination.space_type != "PDF_PAGE" or inverse.destination.unit != "POINT" or
            [inverse.source.width, inverse.source.height] != [frame["width"], frame["height"]]):
        raise ValueError("Native/PDF coordinate frames or transform endpoints disagree.")
    if not np.allclose(inverse.matrix @ forward.matrix, np.eye(3), rtol=0, atol=1e-9):
        raise ValueError("Native/PDF transforms are not inverse matrices.")
    return inverse


def _geometry(bbox: Any, frame: dict[str, Any], transform: CoordinateTransform,
              location: dict[str, Any] | None = None, *, circular: bool = False) -> dict[str, Any]:
    projected = transform_bbox(bbox, transform)
    x1, y1, x2, y2 = bbox
    if not (0 <= x1 < x2 <= frame["width"] and 0 <= y1 < y2 <= frame["height"]):
        raise ValueError("Observed symbol frame is outside its drawing.")
    center = [(x1+x2)/2, (y1+y2)/2]
    polygon = np.asarray(projected.polygon)
    page_center = transform_points([center], transform)[0].tolist()
    native_radius = page_radius = None
    if location is not None:
        _owned(location, frame)
        _equal_geometry(location["bbox_native"], bbox, "stored native bounding frame")
        _equal_geometry(location["center_native"], center, "stored native center")
        center = deepcopy(location["center_native"])
        page_center = transform_points([center], transform)[0].tolist()
        page = location["pdf_page"] if circular else location
        coordinate_key = "coordinate_id" if circular else "pdf_page_coordinate_id"
        polygon_key = "frame_polygon" if circular else "pdf_page_polygon"
        if (page[coordinate_key] != transform.destination.coordinate_id or
                page["native_to_page_transform_id"] != transform.transform_id):
            raise ValueError("Stored PDF location references a different coordinate transform.")
        _equal_geometry(page[polygon_key], polygon, "stored PDF frame polygon")
        polygon = np.asarray(page[polygon_key], dtype=float)
        if circular:
            native_radius, page_radius = location["radius_native_px"], page["radius_points"]
            half_extents = [(x2-x1)/2, (y2-y1)/2]
            lengths = [float(np.linalg.norm(polygon[1]-polygon[0])/2),
                       float(np.linalg.norm(polygon[3]-polygon[0])/2)]
            _equal_geometry(location["half_extents_native_px"], half_extents, "circle half extents")
            _equal_geometry(native_radius, sum(half_extents)/2, "existing approximate circle radius")
            _equal_geometry(page["center"], page_center, "stored PDF center")
            page_center = deepcopy(page["center"])
            _equal_geometry(page["half_extent_lengths_points"], lengths, "PDF half extents")
            _equal_geometry(page_radius, sum(lengths)/2, "existing PDF approximate radius")
    return {
        "shape": "APPROXIMATE_CIRCULAR_FRAME" if circular else "RECTANGULAR_LABEL_FRAME",
        "native": {
            "coordinate_id": transform.source.coordinate_id, "unit": "PIXEL",
            "bbox": deepcopy(bbox), "center": center, "width": x2-x1, "height": y2-y1,
            "radius": native_radius,
        },
        "pdf_page": {
            "coordinate_id": transform.destination.coordinate_id, "unit": "POINT",
            "center": page_center, "frame_polygon": polygon.tolist(),
            "width": float(np.linalg.norm(polygon[1]-polygon[0])),
            "height": float(np.linalg.norm(polygon[3]-polygon[0])), "radius": page_radius,
        },
        "property_basis": {
            "center": "EXISTING_CENTER_VERIFIED" if location is not None else "BBOX_MIDPOINT",
            "width_height": "NATIVE_BBOX_SPANS_AND_TRANSFORMED_PDF_EDGE_LENGTHS",
            "radius": location["radius_basis"] if circular and location is not None else "NOT_APPLICABLE",
            "physical_object_dimensions": False,
        },
    }


def build_unified_symbol_map(spatial: dict[str, Any], circular: dict[str, Any]) -> dict[str, Any]:
    """Preserve both complete source documents and index every original observation."""
    space = spatial["spatial_symbol_map"]
    if (spatial["version"] != "space_symbol_library/2" or
            space["version"] != "spatial_symbol_map/1" or circular["version"] != "circular_symbol_map/1"):
        raise ValueError("Unsupported source symbol map version.")
    frame = space["frame"]
    if frame != circular["frame"]:
        raise ValueError("Source maps disagree on frame identity, metadata or coordinate transforms.")
    if spatial["frame_id"] != frame["frame_id"] or spatial["frame_role"] != frame["role"]:
        raise ValueError("Spatial map root belongs to a different drawing.")
    for key in ("schema_iri", "schema_version", "schema_sha256", "vocabulary_sha256"):
        if space["ontology_provenance"][key] != circular["ontology_provenance"][key]:
            raise ValueError(f"Source ontology provenance disagrees on {key}.")
    transform = _transform(frame)
    matches = _index(spatial["matches"], "label_frame_observation_id")
    symbols = _index(space["symbols"], "label_frame_observation_id")
    unresolved = _index(space["unresolved_observations"], "label_frame_observation_id")
    eligible = {oid for oid, m in matches.items() if m["status"] == "REVIEW_CANDIDATE"}
    if set(symbols) != eligible or set(unresolved) != set(matches)-eligible:
        raise ValueError("Spatial symbols and unresolved observations do not partition all matches.")
    symbol_indices = {s["label_frame_observation_id"]: i for i, s in enumerate(space["symbols"])}
    observations = []
    for i, (oid, match) in enumerate(matches.items()):
        _owned(match, frame)
        source = match["source_observation"]
        _owned(source, frame)
        if source["label_frame_observation_id"] != oid or source["bbox"] != match["label_frame_bbox_native"]:
            raise ValueError("Spatial source evidence disagrees with its observation.")
        symbol = symbols.get(oid)
        if symbol is None and unresolved[oid] != match:
            raise ValueError("Unresolved spatial observation was changed or lost.")
        if symbol is not None and (
                symbol["status"] != match["status"] or symbol["label"] != match["canonical_space_candidate"] or
                symbol["similarity"] != match["best_score"] or
                symbol["matching_margin"] != match["margin_to_next_label"]):
            raise ValueError("Spatial symbol disagrees with its recognition observation.")
        observations.append({
            "frame_id": frame["frame_id"],
            "observation_id": oid, "symbol_id": symbol["symbol_id"] if symbol is not None else None,
            "kind": "SPACE_NAME", "status": match["status"], "review_candidate": oid in eligible,
            "candidate": match["canonical_space_candidate"],
            "ontology_candidate": deepcopy(symbol["ontology_candidate"]) if symbol is not None else None,
            "geometry": _geometry(match["label_frame_bbox_native"], frame, transform,
                                  symbol["location"] if symbol is not None else None),
            "visualization_marker": f"S{i+1}" if symbol is not None else None,
            "source": {"map": "spatial", "observation_pointer": f"/matches/{i}",
                       "symbol_pointer": f"/spatial_symbol_map/symbols/{symbol_indices[oid]}"
                       if symbol is not None else None},
        })
    _index(circular["symbols"], "symbol_observation_id")
    for i, symbol in enumerate(circular["symbols"]):
        oid, source = symbol["symbol_observation_id"], symbol["source_observation"]
        _owned(source, frame)
        if source["id"] != oid:
            raise ValueError("Circular source evidence disagrees with its observation ID.")
        location = symbol["location"]
        _equal_geometry(location["bbox_native"], source["bbox_native"], "circular source bbox")
        _equal_geometry(location["center_native"], source["center_native"], "circular source center")
        for match in symbol["matching_observations"].values():
            _owned(match, frame)
            if (match["symbol_observation_id"] != oid or match["source_observation"] != source or
                    any(location[k] != v for k, v in match["geometry"].items())):
                raise ValueError("Circular matching evidence disagrees with its stored observation.")
        if symbol["presence"]["status"] != symbol["status"]:
            raise ValueError("Circular presence and symbol statuses disagree.")
        review = symbol["status"] == "REVIEW_CANDIDATE"
        observations.append({
            "frame_id": frame["frame_id"],
            "observation_id": oid, "symbol_id": symbol["symbol_id"], "kind": "CIRCULAR_CODE",
            "status": symbol["status"], "review_candidate": review, "candidate": symbol["code_candidate"],
            "ontology_candidate": deepcopy(symbol["ontology_candidate"]),
            "geometry": _geometry(location["bbox_native"], frame, transform, location, circular=True),
            "visualization_marker": f"C{i+1}" if review else None,
            "source": {"map": "circular", "observation_pointer": f"/symbols/{i}",
                       "symbol_pointer": f"/symbols/{i}"},
        })
    _index(observations, "observation_id")
    _index([o for o in observations if o["symbol_id"] is not None], "symbol_id")
    counts = {
        "observations": len(observations), "space_observations": len(matches),
        "circular_observations": len(circular["symbols"]),
        "space_review_candidates": len(symbols),
        "circular_review_candidates": sum(o["review_candidate"] for o in observations
                                         if o["kind"] == "CIRCULAR_CODE"),
        "other_observations": sum(not o["review_candidate"] for o in observations),
    }
    return {
        "version": VERSION, "status": "EXPERIMENTAL_REVIEW_ONLY", "frame": deepcopy(frame),
        "scope": "ONE_DRAWING_OBSERVATIONS_NOT_PHYSICAL_OBJECTS_OR_RELATION_PROPOSITIONS",
        "catalog_link_is_recognition_confirmation": False,
        "geometry_validation_absolute_tolerance": GEOMETRY_ATOL,
        "counts": counts, "observations": observations,
        "source_maps": {"spatial": deepcopy(spatial), "circular": deepcopy(circular)},
        "source_content_sha256": {
            name: hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True,
                                            separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            for name, data in (("spatial", spatial), ("circular", circular))
        },
    }


def draw_review_candidates(image: np.ndarray, symbol_map: dict[str, Any]) -> np.ndarray:
    """Draw only existing review candidates without changing the source image."""
    frame = symbol_map["frame"]
    if image.shape != (frame["height"], frame["width"], 3) or image.dtype != np.uint8:
        raise ValueError("Overlay requires the original native BGR uint8 drawing image.")
    overlay = image.copy()
    for observation in symbol_map["observations"]:
        if not observation["review_candidate"]:
            continue
        color = COLORS_BGR[observation["kind"]]
        geometry = observation["geometry"]["native"]
        x1, y1, x2, y2 = (round(v) for v in geometry["bbox"])
        if observation["kind"] == "SPACE_NAME":
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        else:
            cx, cy = (round(v) for v in geometry["center"])
            cv2.circle(overlay, (cx, cy), round(geometry["radius"]), color, 2)
        cv2.putText(overlay, observation["visualization_marker"], (x1, max(12, y1-4)),
                    cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
    for y, kind, text in ((22, "SPACE_NAME", "BLUE: space-name review candidate (S)"),
                           (44, "CIRCULAR_CODE", "GREEN: circular-code review candidate (C)")):
        cv2.putText(overlay, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .5, COLORS_BGR[kind], 1)
    return overlay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spatial", type=Path)
    parser.add_argument("circular", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Existing output is not overwritten: {args.output}")
    result = build_unified_symbol_map(
        json.loads(args.spatial.read_text(encoding="utf-8")),
        json.loads(args.circular.read_text(encoding="utf-8")))
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
