"""Independent component matching for circular code observations, without a decision threshold."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np
from rdflib import RDF

from floorplan_change.circular_symbol_observation import frame_crops
from floorplan_change.contracts import DrawingFrame
from floorplan_change.semantic_interpretation import load_ontology
from floorplan_change.space_symbol_library import _score
from floorplan_change.public_symbol_library import VERSION as PUBLIC_VERSION, prepare_public_library
from floorplan_change.ui.pdf_loader import load_frame_bytes


VERSION = "circular_symbol_library/1"
METHOD = "GEOMETRIC_HALF_FRAME_TRANSLATION_COSINE_V1"
_PRIVATE_LIBRARY = Path(__file__).resolve().parents[1] / "ontology" / "circular_symbol_library.json"
DEFAULT_LIBRARY = (_PRIVATE_LIBRARY if _PRIVATE_LIBRARY.exists() else
                   _PRIVATE_LIBRARY.parent / "public" / _PRIVATE_LIBRARY.name)


def _digest(data: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _check_inventory(frame: DrawingFrame, inventory: dict[str, Any]) -> dict[str, dict[str, Any]]:
    expected = {
        "frame_id": frame.frame_id, "coordinate_id": frame.native_coordinate.coordinate_id,
        "source_sha256": frame.source_sha256, "role": frame.role,
        "page_index": frame.page_index, "render_scale": frame.render_scale,
    }
    if any(inventory[key] != value for key, value in expected.items()):
        raise ValueError("Circle inventory and image must belong to the same drawing frame.")
    circles = {circle["id"]: circle for circle in inventory["circles"]}
    if len(circles) != len(inventory["circles"]):
        raise ValueError("Circle observation IDs must be unique.")
    return circles


def build_library(frame: DrawingFrame, inventory: dict[str, Any],
                  review: dict[str, Any]) -> dict[str, Any]:
    circles = _check_inventory(frame, inventory)
    if review["source_frame_id"] != frame.frame_id:
        raise ValueError("Visual review must identify the source drawing frame.")
    samples, seen = [], set()
    for annotation in review["opening_code_samples"]:
        observation_id = f"{frame.frame_id}:pdf_path:{annotation['path_index']}:closed_curve"
        if observation_id in seen or observation_id not in circles:
            raise ValueError("Reviewed circle IDs must be unique and present in the inventory.")
        seen.add(observation_id)
        family, number = annotation["lower_type"], annotation["upper_number"]
        if (not isinstance(family, str) or re.fullmatch(r"[A-Z]+", family) is None or
                not isinstance(number, str) or re.fullmatch(r"[0-9]+", number) is None):
            raise ValueError("Reviewed components require an uppercase type and a numeric string.")
        circle = circles[observation_id]
        geometry, crops = frame_crops(frame, circle)
        for kind, value, half in (("TYPE", family, "lower"), ("NUMBER", number, "upper")):
            gray = cv2.cvtColor(crops[half], cv2.COLOR_BGR2GRAY)
            if not np.any(gray < 255):
                raise ValueError("A reviewed circular component contains no visible ink.")
            samples.append({
                "sample_id": observation_id + ":" + kind.lower(),
                "kind": kind, "value": value, "frame_gray": gray.tolist(),
                "source": {
                    "symbol_observation_id": observation_id, "geometry": geometry,
                    "half": half, "reviewed_type": family, "reviewed_number": number,
                    "reviewed_code": family + "/" + number,
                },
            })
    if not samples:
        raise ValueError("A circular library requires reviewed code samples.")
    return {
        "version": VERSION, "method": METHOD,
        "representation": "INVERTED_GRAYSCALE_NO_BINARIZATION_OR_MASKING",
        "normalization": {"size_wh": [64, 32], "interpolation": "INTER_NEAREST",
                          "basis": "GEOMETRIC_HALF_FRAME_NOT_INK_BOUNDS"},
        "source_frame": frame.metadata(),
        "source_inventory_digest": _digest(inventory), "source_review_digest": _digest(review),
        "samples": samples,
    }


def load_library(path: Path = DEFAULT_LIBRARY) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") == PUBLIC_VERSION:
        return data, prepare_public_library(data, "CIRCULAR")
    if (data["version"] != VERSION or data["method"] != METHOD or
            data["representation"] != "INVERTED_GRAYSCALE_NO_BINARIZATION_OR_MASKING" or
            data["normalization"] != {"size_wh": [64, 32], "interpolation": "INTER_NEAREST",
                                      "basis": "GEOMETRIC_HALF_FRAME_NOT_INK_BOUNDS"}):
        raise ValueError("Unsupported circular library version, representation or normalization.")
    prepared, ids = [], set()
    for sample in data["samples"]:
        identifier, kind, value = sample["sample_id"], sample["kind"], sample["value"]
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError("Circular sample IDs must be nonempty and unique.")
        ids.add(identifier)
        if (kind not in ("TYPE", "NUMBER") or not isinstance(value, str) or
                re.fullmatch(r"[A-Z]+" if kind == "TYPE" else r"[0-9]+", value) is None):
            raise ValueError("Invalid circular component kind or value.")
        rows = sample["frame_gray"]
        if (not isinstance(rows, list) or not rows or not isinstance(rows[0], list) or not rows[0] or
                any(not isinstance(row, list) or len(row) != len(rows[0]) or
                    any(type(v) is not int or not 0 <= v <= 255 for v in row) for row in rows)):
            raise ValueError("Invalid circular component grayscale pixels.")
        gray = np.array(rows, dtype=np.uint8)
        half = "lower" if kind == "TYPE" else "upper"
        source = sample["source"]
        bounds = source["geometry"][half + "_bbox_native"]
        if (source["half"] != half or
                gray.shape != (bounds[3]-bounds[1], bounds[2]-bounds[0])):
            raise ValueError("Circular component pixels disagree with their source frame.")
        image = (255-gray).astype(np.float32)/255.
        if not image.any():
            raise ValueError("A circular library component contains no visible ink.")
        prepared.append({**sample, "image": image})
    if {s["kind"] for s in prepared} != {"TYPE", "NUMBER"}:
        raise ValueError("A circular library requires both type and number samples.")
    return data, prepared


def _component_ranking(crop: np.ndarray, samples: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    query = (255-cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)).astype(np.float32)/255.
    ranked_samples = []
    for sample in samples:
        if sample["kind"] != kind:
            continue
        score = _score(query, sample["image"], kind)
        if score is not None:
            ranked_samples.append({"sample_id": sample["sample_id"], "value": sample["value"], "score": score})
    ranked_samples.sort(key=lambda s: (-s["score"], s["sample_id"]))
    best = {}
    for rank, sample in enumerate(ranked_samples, 1):
        sample["rank"] = rank
        if sample["value"] not in best:
            best[sample["value"]] = {
                "value": sample["value"], "score": sample["score"], "sample_id": sample["sample_id"],
            }
    ranked_values = sorted(best.values(), key=lambda s: (-s["score"], s["value"]))
    for rank, value in enumerate(ranked_values, 1):
        value["rank"] = rank
    return {
        "sample_rankings": ranked_samples, "value_rankings": ranked_values,
        "margin": ranked_values[0]["score"]-ranked_values[1]["score"] if len(ranked_values) > 1 else None,
    }


def match_circular_symbols(frame: DrawingFrame, inventory: dict[str, Any],
                           library_path: Path = DEFAULT_LIBRARY) -> dict[str, Any]:
    circles = _check_inventory(frame, inventory)
    data, samples = load_library(library_path)
    ontology = load_ontology()
    if not ontology.available:
        raise ValueError(f"Opening catalog unavailable: {ontology.inventory}")
    graph, ns = ontology.graph, ontology.namespace
    catalog = {str(graph.value(entry, ns.typeCode)): str(entry)
               for entry in graph.subjects(RDF.type, ns.CatalogEntry)
               if graph.value(entry, ns.inCatalog) == ns.InitialOpeningGlossary}
    public = data["version"] == PUBLIC_VERSION
    source_ids = None if public else {s["source"]["symbol_observation_id"] for s in samples}
    matches = []
    for observation_id, circle in circles.items():
        geometry, crops = frame_crops(frame, circle)
        types = _component_ranking(crops["lower"], samples, "TYPE")
        numbers = _component_ranking(crops["upper"], samples, "NUMBER")
        candidates = []
        for family in types["value_rankings"]:
            for number in numbers["value_rankings"]:
                code = family["value"] + "/" + number["value"]
                candidates.append({
                    "code": code, "score": min(family["score"], number["score"]),
                    "type": deepcopy(family), "number": deepcopy(number),
                    "catalog_entry_iri": catalog.get(code),
                    "catalog_status": ("IN_EXISTING_INITIAL_GLOSSARY" if code in catalog else
                                       "NOT_IN_EXISTING_INITIAL_GLOSSARY"),
                })
        candidates.sort(key=lambda c: (-c["score"], c["code"]))
        for rank, candidate in enumerate(candidates, 1):
            candidate["rank"] = rank
        best = candidates[0] if candidates else None
        matches.append({
            "symbol_observation_id": observation_id,
            "frame_id": frame.frame_id, "coordinate_id": frame.native_coordinate.coordinate_id,
            "source_observation": deepcopy(circle), "geometry": geometry,
            "status": "RANKED_UNCLASSIFIED" if best else "NO_COMPLETE_COMPONENT_PAIR",
            "reason_codes": (["NO_PRESENCE_OR_ACCEPTANCE_THRESHOLD"] if best else
                             [name for name, result in (("NO_VISIBLE_INK_LOWER", types),
                                                       ("NO_VISIBLE_INK_UPPER", numbers))
                              if not result["value_rankings"]]),
            "type_matching": types, "number_matching": numbers,
            "ranked_code_candidates": candidates,
            "top1_code_candidate": best["code"] if best else None,
            "top_score_tied_codes": [c["code"] for c in candidates if best and c["score"] == best["score"]],
            "independent_top1_components_code": (
                types["value_rankings"][0]["value"]+"/"+numbers["value_rankings"][0]["value"]
                if best else None),
            "code_matching_margin": candidates[0]["score"]-candidates[1]["score"]
                if len(candidates) > 1 else None,
            "exact_library_source_observation": observation_id in source_ids if source_ids is not None else None,
            "grounded_opening_id": None,
        })
    return {
        "version": VERSION, "method": METHOD, "status": "RANKED_OBSERVATIONS_WITHOUT_THRESHOLD",
        "threshold": None, "code_presence_classification": "NOT_PERFORMED",
        "normalization": data["normalization"],
        "representation": (data["representation"] if not public else
                           "NORMALIZED_INVERTED_GRAYSCALE_REDACTED_PROVENANCE"),
        "component_scoring": "EXISTING_SPACE_LIBRARY_SCORE_TM_CCORR_NORMED_PAD_3",
        "code_score": "MIN_TYPE_AND_NUMBER", "tie_order": "SCORE_DESC_THEN_LEXICAL_VALUE_ASC",
        "library_digest": _digest(data), "frame": frame.metadata(),
        "shares_library_source_pdf_page": (
            frame.source_sha256 == data["source_frame"]["source_sha256"] and
            frame.page_index == data["source_frame"]["page_index"]) if not public else None,
        "independent_recognition_accuracy": "NOT_EVALUATED",
        "catalog_provenance": {
            "schema_iri": ontology.inventory["schema_id"],
            "schema_version": ontology.inventory["schema_version"],
            "schema_sha256": ontology.inventory["schema_sha256"],
            "catalog_iri": str(ns.InitialOpeningGlossary),
            "catalog_scope": str(graph.value(ns.InitialOpeningGlossary, ns.catalogScope)),
        },
        "matches": matches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "match"):
        sub = subparsers.add_parser(name)
        sub.add_argument("pdf", type=Path)
        sub.add_argument("inventory", type=Path)
        sub.add_argument("output", type=Path)
        sub.add_argument("--role", choices=("REFERENCE", "TARGET"), required=True)
        sub.add_argument("--page", type=int, default=1)
        sub.add_argument("--zoom", type=float, default=2.)
        if name == "build":
            sub.add_argument("--review", type=Path, required=True)
        else:
            sub.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    args = parser.parse_args()
    frame = load_frame_bytes(args.pdf.read_bytes(), args.pdf.name, args.role, args.page, args.zoom)
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    if args.command == "build":
        result = build_library(frame, inventory, json.loads(args.review.read_text(encoding="utf-8")))
    else:
        result = match_circular_symbols(frame, inventory, args.library)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"Saved circular {args.command} result to {args.output}")


if __name__ == "__main__":
    main()
