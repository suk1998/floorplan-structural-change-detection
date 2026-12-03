"""Export frame-based circle crops for observation, without recognition or matching."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf
from rdflib import RDF

from floorplan_change.circular_symbol_observation import frame_crops
from floorplan_change.semantic_interpretation import load_ontology
from floorplan_change.ui.pdf_loader import load_frame_bytes


DIRECTORY = Path(__file__).resolve().parent


def _write_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save crop image: {path}")


def _gallery(items: list[tuple[str, list[np.ndarray]]], path: Path, headings: list[str]) -> None:
    columns = len(headings)
    image = np.full((len(items)*155+30, columns*175+200, 3), 255, np.uint8)
    for column, heading in enumerate(headings):
        cv2.putText(image, heading, (205+175*column, 20), cv2.FONT_HERSHEY_SIMPLEX, .43, (0, 0, 0), 1)
    for row, (label, crops) in enumerate(items):
        y = 30+155*row
        cv2.putText(image, label, (5, y+28), cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 0, 0), 1)
        for column, crop in enumerate(crops):
            height, width = crop.shape[:2]
            scale = min(150/width, 120/height)
            preview = cv2.resize(crop, (round(width*scale), round(height*scale)),
                                 interpolation=cv2.INTER_NEAREST)
            x = 200+175*column
            image[y:y+preview.shape[0], x:x+preview.shape[1]] = preview
    _write_image(path, image)


def _contact_sheet(items: list[tuple[str, list[np.ndarray]]], path: Path) -> None:
    image = np.full((math.ceil(len(items)/6)*170, 6*200, 3), 255, np.uint8)
    for index, (label, crops) in enumerate(items):
        x, y = index % 6*200, index // 6*170
        crop = crops[0]
        height, width = crop.shape[:2]
        scale = min(140/width, 130/height)
        preview = cv2.resize(crop, (round(width*scale), round(height*scale)),
                             interpolation=cv2.INTER_NEAREST)
        cv2.putText(image, label.split(" ", 2)[0]+" "+label.split(" ", 2)[1],
                    (x+3, y+17), cv2.FONT_HERSHEY_SIMPLEX, .43, (0, 0, 0), 1)
        image[y+28:y+28+preview.shape[0], x+20:x+20+preview.shape[1]] = preview
    _write_image(path, image)


def observe(pdf: Path, output: Path) -> dict[str, Any]:
    inventory_path = DIRECTORY / "84a_reference_circle_inventory.json"
    review_path = DIRECTORY / "84a_reference_visual_review.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    review = json.loads(review_path.read_text(encoding="utf-8"))
    frame = load_frame_bytes(pdf.read_bytes(), pdf.name, "REFERENCE",
                             inventory["page_index"]+1, inventory["render_scale"])
    if (frame.frame_id != inventory["frame_id"] or
            frame.source_sha256 != inventory["source_sha256"] or
            frame.frame_id != review["source_frame_id"]):
        raise ValueError("Inventory, visual review and PDF must identify the same source frame.")
    circles = inventory["circles"]
    if len({c["id"] for c in circles}) != len(circles):
        raise ValueError("Existing circle observation IDs must be unique.")
    codes = {r["path_index"]: r for r in review["opening_code_samples"]}
    others = {r["path_index"]: r for r in review["other_circular_annotations"]}
    blank = set(review["no_visible_code_path_indices"])
    reviewed = list(codes)+list(others)+list(review["no_visible_code_path_indices"])
    indices = [int(c["id"].split(":pdf_path:")[1].split(":")[0]) for c in circles]
    if len(reviewed) != len(set(reviewed)) or set(reviewed) != set(indices):
        raise ValueError("Visual review must cover every existing circle exactly once.")
    ontology = load_ontology()
    if not ontology.available:
        raise ValueError(f"Opening catalog unavailable: {ontology.inventory}")
    graph, ns = ontology.graph, ontology.namespace
    catalog = []
    for entry in graph.subjects(RDF.type, ns.CatalogEntry):
        if graph.value(entry, ns.inCatalog) != ns.InitialOpeningGlossary:
            continue
        catalog.append({
            "entry_iri": str(entry), "code": str(graph.value(entry, ns.typeCode)),
            "family": str(graph.value(graph.value(entry, ns.entryFamily), ns.codeFamily)),
            "number": str(graph.value(entry, ns.entryTypeNumber)),
            "definition": json.loads(str(graph.value(entry, ns.catalogDefinitionJSON))),
            "definition_status": str(graph.value(entry, ns.definitionStatus)),
        })
    catalog.sort(key=lambda c: c["code"])
    catalog_by_code = {c["code"]: c for c in catalog}
    observations, rows, all_crops, split_crops = [], [], [], []
    representative_crops = {}
    overlay = frame.image.copy()
    with pymupdf.open(pdf) as document:
        words = document[frame.page_index].get_text("words")
    output.mkdir(parents=True, exist_ok=False)
    (output / "crops").mkdir()
    for number, (circle, index) in enumerate(zip(circles, indices), 1):
        geometry, crops = frame_crops(frame, circle)
        code_review = codes.get(index)
        kind = ("OPENING_CODE_VISUALLY_OBSERVED" if code_review else
                "OTHER_CIRCULAR_ANNOTATION" if index in others else "NO_VISIBLE_CODE")
        code = code_review["lower_type"]+"/"+code_review["upper_number"] if code_review else None
        entry = catalog_by_code.get(code)
        if code is not None and entry is None:
            raise ValueError(f"Reviewed code is not in the existing initial glossary: {code}")
        page_box = geometry["pdf_page"]["frame_polygon"]
        xs, ys = zip(*page_box)
        native_words = [
            {"text": w[4], "bbox_pdf_page": list(w[:4])} for w in words
            if min(xs) <= (w[0]+w[2])/2 <= max(xs) and min(ys) <= (w[1]+w[3])/2 <= max(ys)
        ]
        files = {}
        for name, crop in crops.items():
            if name != "original" and not code_review:
                continue
            relative = f"crops/path-{index}-{name}.png"
            _write_image(output / relative, crop)
            files[name] = relative
        observations.append({
            "symbol_observation_id": circle["id"], "source_path_index": index,
            "frame_id": frame.frame_id, "coordinate_id": frame.native_coordinate.coordinate_id,
            "status": "OBSERVATION_ONLY", "geometry": geometry, "visual_kind": kind,
            "visual_review": code_review or others.get(index),
            "native_pdf_words": native_words,
            "reviewed_code": code,
            "existing_catalog_entry_iri": entry["entry_iri"] if entry else None,
            "catalog_association_scope": "LEXICAL_LOOKUP_ONLY_NOT_PHYSICAL_OPENING",
            "grounded_opening_id": None, "crop_files": files,
        })
        cx, cy = geometry["center_native"]
        rows.append({
            "observation_id": circle["id"], "path_index": index, "visual_kind": kind,
            "center_x_native": cx, "center_y_native": cy,
            "radius_native_px": geometry["radius_native_px"],
            "center_x_pdf_page": geometry["pdf_page"]["center"][0],
            "center_y_pdf_page": geometry["pdf_page"]["center"][1],
            "radius_pdf_page_points": geometry["pdf_page"]["radius_points"],
            "upper_number": code_review["upper_number"] if code_review else None,
            "lower_type": code_review["lower_type"] if code_review else None,
            "reviewed_code": code, "catalog_entry_iri": entry["entry_iri"] if entry else None,
        })
        label = f"{number:02d} path:{index}" + (f" {code}" if code else "")
        all_crops.append((label, [crops["original"]]))
        if code_review:
            split_crops.append((label, list(crops.values())))
            representative_crops[index] = (label, list(crops.values()))
        color = (0, 0, 220) if code_review else (160, 90, 0)
        cv2.circle(overlay, (round(cx), round(cy)), round(geometry["radius_native_px"])+3, color, 1)
        cv2.putText(overlay, str(number), (round(cx)+5, round(cy)-7),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
    result = {
        "version": "circular_code_observations/1", "status": "OBSERVATION_ONLY_NOT_A_LIBRARY",
        "frame": frame.metadata(),
        "source_inventory_sha256": hashlib.sha256(inventory_path.read_bytes()).hexdigest(),
        "visual_review_sha256": hashlib.sha256(review_path.read_bytes()).hexdigest(),
        "schema_iri": ontology.inventory["schema_id"],
        "schema_version": ontology.inventory["schema_version"],
        "schema_sha256": ontology.inventory["schema_sha256"],
        "catalog_iri": str(ns.InitialOpeningGlossary),
        "catalog_origin": str(graph.value(ns.InitialOpeningGlossary, ns.catalogOrigin)),
        "catalog_scope": str(graph.value(ns.InitialOpeningGlossary, ns.catalogScope)),
        "normalization": {
            "method": "GEOMETRIC_HALF_FRAME_TO_FIXED_SIZE", "size_wh": [64, 32],
            "interpolation": "INTER_NEAREST", "ink_tight_crop": False,
            "input": "ORIGINAL_BGR_RENDERED_PIXELS_WITH_ARCS_DIVIDER_AND_OVERLAPS_RETAINED",
            "thresholding_or_masking": False, "matching_or_classification": False,
        },
        "summary": {
            "existing_circle_observations": len(circles), "reviewed_opening_codes": len(codes),
            "other_circular_annotations": len(others), "no_visible_code": len(blank),
            "code_counts": dict(sorted(Counter(o["reviewed_code"] for o in observations
                                               if o["reviewed_code"]).items())),
        },
        "existing_catalog": catalog, "observations": observations,
    }
    (output / "observations.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    with (output / "circle_coordinates.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _contact_sheet(all_crops, output / "all_circle_crops.png")
    _gallery(split_crops, output / "opening_code_crops.png",
             ["Original", "Upper number", "Lower type", "Upper 64x32", "Lower 64x32"])
    _gallery([representative_crops[i] for i in review["family_representative_path_indices"]],
             output / "family_samples.png",
             ["Original", "Upper number", "Lower type", "Upper 64x32", "Lower 64x32"])
    _write_image(output / "circle_locations.png", overlay)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = observe(args.pdf, args.output)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
