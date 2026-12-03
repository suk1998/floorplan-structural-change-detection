"""Independent visual library and provisional spatial map for boxed space names."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np

from floorplan_change.boxed_label_matching import _check_graph
from floorplan_change.boxed_label_observation import label_frame_interior
from floorplan_change.coordinates import transform_bbox
from floorplan_change.public_symbol_library import VERSION as PUBLIC_VERSION, prepare_public_library
from floorplan_change.space_symbol_ontology import enrich_symbol_map
from floorplan_change.ui.pdf_loader import load_frame_bytes
from ontology.vocabulary import normalize_label


VERSION = "space_symbol_library/2"
METHOD = "BINARY_FRAME_COMPONENT_TRANSLATION_COSINE_V2"
MIN_SIMILARITY = 0.556
_PRIVATE_LIBRARY = Path(__file__).resolve().parent.parent / "ontology" / "space_symbol_library.json"
DEFAULT_LIBRARY = (_PRIVATE_LIBRARY if _PRIVATE_LIBRARY.exists() else
                   _PRIVATE_LIBRARY.parent / "public" / _PRIVATE_LIBRARY.name)


def _ink(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = gray < 180
    if min(mask.shape) > 2:
        mask[[0, -1], :] = False
        mask[:, [0, -1]] = False
    return mask


def _tight(mask):
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return None
    return mask[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def _encode(mask, *, tight=True):
    trimmed = _tight(mask)
    if trimmed is None:
        raise ValueError("A library component contains no visible ink.")
    if tight:
        mask = trimmed
    return ["".join("1" if pixel else "0" for pixel in row) for row in mask]


def _decode(rows):
    if (not isinstance(rows, list) or not rows or
            not all(isinstance(row, str) and len(row) == len(rows[0]) and
                    row and set(row) <= {"0", "1"} for row in rows)):
        raise ValueError("Invalid library component mask.")
    mask = np.array([[pixel == "1" for pixel in row] for row in rows], dtype=bool)
    if _tight(mask) is None:
        raise ValueError("A library component contains no visible ink.")
    return mask


def build_library(frame, graph, annotations):
    """Create reusable component samples from explicitly reviewed annotations."""
    boxes = _check_graph(frame, graph)
    if annotations["frame_id"] != frame.frame_id:
        raise ValueError("Annotations must identify the source drawing frame.")
    samples = []
    seen = set()
    for annotation in annotations["samples"]:
        box_id = annotation["label_frame_observation_id"]
        if box_id in seen or box_id not in boxes:
            raise ValueError("Annotation box IDs must be unique and present in the graph.")
        seen.add(box_id)
        if not isinstance(annotation["label"], str):
            raise ValueError("A reviewed label must be a string.")
        label = normalize_label(annotation["label"])
        match = re.fullmatch(r"(.+?)([0-9]+)?", label)
        if not match:
            raise ValueError("A reviewed label must contain a space type.")
        space_type, identifier = match.groups()
        crop, bbox = label_frame_interior(frame, boxes[box_id])
        mask = _ink(crop)
        split = annotation.get("identifier_start_x_native")
        if identifier is not None:
            if not isinstance(split, int) or not bbox[0] < split < bbox[2]:
                raise ValueError("Numbered labels require a reviewed native split coordinate.")
            split_offset = split - bbox[0]
            type_mask, identifier_mask = mask[:, :split_offset], mask[:, split_offset:]
        else:
            if split is not None:
                raise ValueError("An unnumbered label cannot have an identifier split.")
            type_mask, identifier_mask = mask, None
        source = {
            "source_sha256": frame.source_sha256, "page_index": frame.page_index,
            "frame_id": frame.frame_id, "label_frame_observation_id": box_id,
            "input_bbox_native": bbox, "identifier_start_x_native": split,
            "reviewed_label": label,
        }
        samples.append({
            "sample_id": f"{box_id}:space-type", "kind": "SPACE_TYPE",
            "value": space_type, "numbered": identifier is not None,
            "mask": _encode(type_mask), "frame_mask": _encode(type_mask, tight=False),
            "source": source,
        })
        if identifier_mask is not None:
            samples.append({
                "sample_id": f"{box_id}:identifier", "kind": "IDENTIFIER",
                "value": identifier, "mask": _encode(identifier_mask),
                "frame_mask": _encode(identifier_mask, tight=False), "source": source,
            })
    if not samples:
        raise ValueError("A library must contain reviewed samples.")
    return {"version": VERSION, "method": METHOD, "samples": samples}


def load_library(path=DEFAULT_LIBRARY):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") == PUBLIC_VERSION:
        return data, prepare_public_library(data, "SPACE")
    if data["version"] != VERSION or data["method"] != METHOD:
        raise ValueError("Unsupported space symbol library version or method; "
                         "rebuild the library from its reviewed source frames.")
    samples = data["samples"]
    if not isinstance(samples, list) or not samples:
        raise ValueError("A library must contain samples.")
    ids = set()
    prepared = []
    for sample in samples:
        identifier = sample["sample_id"]
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError("Library sample IDs must be nonempty and unique.")
        ids.add(identifier)
        if sample["kind"] not in ("SPACE_TYPE", "IDENTIFIER") or not sample["value"]:
            raise ValueError("Invalid library component kind or value.")
        if sample["kind"] == "SPACE_TYPE" and not isinstance(sample["numbered"], bool):
            raise ValueError("Space type samples must specify whether they are numbered.")
        if sample["kind"] == "IDENTIFIER" and not re.fullmatch(r"[0-9]+", sample["value"]):
            raise ValueError("Identifier samples must be numeric.")
        tight = _decode(sample["mask"])
        if "frame_mask" not in sample:
            raise ValueError("Library component is missing its frame mask; rebuild from the reviewed source.")
        image = _decode(sample["frame_mask"])
        if not np.array_equal(_tight(image), tight):
            raise ValueError("Library frame mask does not match the stored component mask.")
        prepared.append({**sample, "image": image})
    if not any(item["kind"] == "SPACE_TYPE" for item in prepared):
        raise ValueError("A library requires space type samples.")
    if (any(item["kind"] == "SPACE_TYPE" and item["numbered"] for item in prepared)
            and not any(item["kind"] == "IDENTIFIER" for item in prepared)):
        raise ValueError("Numbered space types require identifier samples.")
    return data, prepared


def extend_library(base, additions):
    """Combine reviewed samples while preserving their source evidence."""
    if base["version"] != VERSION or additions["version"] != VERSION:
        raise ValueError("Extend only original reviewed libraries, not redacted public templates.")
    existing_ids = {sample["sample_id"] for sample in base["samples"]}
    if any(sample["sample_id"] in existing_ids for sample in additions["samples"]):
        raise ValueError("A sample from the same observation already exists in the library.")
    return {**base, "samples": base["samples"] + additions["samples"]}


def _score(query, template, kind):
    if not query.any():
        return None
    query = cv2.resize(query.astype(np.float32), (64, 32), interpolation=cv2.INTER_NEAREST)
    template = cv2.resize(template.astype(np.float32), (64, 32), interpolation=cv2.INTER_NEAREST)
    padded = cv2.copyMakeBorder(query, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=0)
    correlation = float(cv2.matchTemplate(padded, template, cv2.TM_CCORR_NORMED).max())
    return max(0., min(1., correlation))


def _best_components(mask, samples, kind, numbered=None):
    best = {}
    for sample in samples:
        if sample["kind"] != kind or (numbered is not None and sample["numbered"] != numbered):
            continue
        score = _score(mask, sample["image"], kind)
        if score is None:
            continue
        item = {"value": sample["value"], "score": score, "sample_id": sample["sample_id"]}
        previous = best.get(item["value"])
        if previous is None or score > previous["score"]:
            best[item["value"]] = item
    return list(best.values())


def match_space_symbols(frame, graph, library_path=DEFAULT_LIBRARY):
    """Rank independently observed boxes without consulting OCR or another drawing."""
    boxes = _check_graph(frame, graph)
    data, samples = load_library(library_path)
    digest = hashlib.sha256(json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    results, symbols, unresolved = [], [], []
    for box_id, box in boxes.items():
        crop, bbox = label_frame_interior(frame, box)
        mask = _ink(crop)
        candidates = {}

        def add(space, number, split):
            label = space["value"] + (number["value"] if number else "")
            score = min(space["score"], number["score"]) if number else space["score"]
            candidate = {"label": label, "score": score, "space_type": space,
                         "identifier": number, "identifier_start_x_native": split}
            if label not in candidates or score > candidates[label]["score"]:
                candidates[label] = candidate

        for space in _best_components(mask, samples, "SPACE_TYPE", numbered=False):
            add(space, None, None)
        occupied = np.flatnonzero(mask.any(axis=0))
        for left, right in zip(occupied, occupied[1:]):
            if right - left <= 1:
                continue
            split = int(right)
            types = _best_components(mask[:, :split], samples, "SPACE_TYPE", numbered=True)
            numbers = _best_components(mask[:, split:], samples, "IDENTIFIER")
            for space in types:
                for number in numbers:
                    add(space, number, bbox[0] + split)
        ranked = sorted(candidates.values(), key=lambda item: (-item["score"], item["label"]))
        best = ranked[0] if ranked else None
        margin = best["score"] - ranked[1]["score"] if len(ranked) > 1 else None
        eligible = best is not None and best["score"] >= MIN_SIMILARITY
        reason = ("PROVISIONAL_THRESHOLD_REVIEW_REQUIRED" if eligible else
                  "LOW_SIMILARITY" if ranked else
                  "NO_COMPATIBLE_COMPONENT_SPLIT" if mask.any() else "NO_VISIBLE_INK")
        result = {
            "frame_id": frame.frame_id, "frame_role": frame.role,
            "coordinate_id": frame.native_coordinate.coordinate_id,
            "label_frame_observation_id": box_id, "label_frame_bbox_native": box["bbox"],
            "matching_input_bbox_native": bbox, "source_observation": box,
            "status": "REVIEW_CANDIDATE" if eligible else "UNRESOLVED",
            "canonical_space_candidate": best["label"] if eligible else None,
            "best_score": best["score"] if best else None, "margin_to_next_label": margin,
            "reason_codes": [reason],
            "ranked_candidates": ranked,
        }
        results.append(result)
        if not eligible:
            unresolved.append(result)
            continue
        symbol_id = hashlib.sha256(
            (frame.frame_id + ":" + box_id).encode("utf-8")
        ).hexdigest()[:20]
        x1, y1, x2, y2 = box["bbox"]
        location = {
            "frame_id": frame.frame_id, "coordinate_id": frame.native_coordinate.coordinate_id,
            "bbox_native": box["bbox"], "center_native": [(x1+x2)/2, (y1+y2)/2],
            "location_type": "OBSERVED_LABEL_FRAME",
        }
        if frame.pdf_metadata is not None:
            transform = frame.pdf_metadata.native_to_page
            page_box = transform_bbox(box["bbox"], transform, source=frame.native_coordinate)
            location["pdf_page_coordinate_id"] = transform.destination.coordinate_id
            location["pdf_page_polygon"] = page_box.polygon
            location["native_to_page_transform_id"] = transform.transform_id
        symbols.append({
            "symbol_id": "space-symbol:" + symbol_id,
            "label_frame_observation_id": box_id,
            "label": best["label"], "space_type": best["space_type"]["value"],
            "identifier": best["identifier"]["value"] if best["identifier"] else None,
            "similarity": best["score"], "matching_margin": margin,
            "status": "REVIEW_CANDIDATE", "location": location,
        })
    result = {"version": VERSION, "method": METHOD, "status": "EXPERIMENTAL_REVIEW_ONLY",
            "threshold": {"top1_similarity_min": MIN_SIMILARITY,
                          "status": "PROVISIONAL_EMPIRICAL_NOT_INDEPENDENTLY_CALIBRATED",
                          "matching_margin_required": False},
            "library_sha256": digest, "frame_id": frame.frame_id,
            "frame_role": frame.role, "matches": results,
            "spatial_symbol_map": {
                "version": "spatial_symbol_map/1", "status": "EXPERIMENTAL_REVIEW_ONLY",
                "frame": frame.metadata(), "symbols": symbols, "unresolved_observations": unresolved,
            }}
    return enrich_symbol_map(result)


def main():
    parser = argparse.ArgumentParser(description="Build or query an independent space symbol library.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "match"):
        sub = subparsers.add_parser(name)
        sub.add_argument("pdf", type=Path)
        sub.add_argument("graph", type=Path)
        sub.add_argument("output", type=Path)
        sub.add_argument("--role", choices=("REFERENCE", "TARGET"), required=True)
        sub.add_argument("--page", type=int, default=1)
        sub.add_argument("--zoom", type=float, default=2.0)
        if name == "build":
            sub.add_argument("--annotations", type=Path, required=True)
            sub.add_argument("--base-library", type=Path,
                             help="Append reviewed samples to this library in a new output file")
        else:
            sub.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    args = parser.parse_args()
    frame = load_frame_bytes(args.pdf.read_bytes(), args.pdf.name, args.role, args.page, args.zoom)
    graph = json.loads(args.graph.read_text(encoding="utf-8"))
    if args.command == "build":
        annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
        result = build_library(frame, graph, annotations)
        if args.base_library:
            base, _ = load_library(args.base_library)
            result = extend_library(base, result)
    else:
        result = match_space_symbols(frame, graph, args.library)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"Saved {args.command} result to {args.output}")


if __name__ == "__main__":
    main()
