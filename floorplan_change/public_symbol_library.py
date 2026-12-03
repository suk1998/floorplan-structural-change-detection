"""Coordinate-free, normalized distribution of the reviewed symbol templates."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np


VERSION = "public_symbol_library/1"
NORMALIZATION = {
    "size_wh": [64, 32], "interpolation": "INTER_NEAREST",
    "basis": "EXISTING_COMPONENT_FRAME_NOT_NEW_INK_CROP",
}
PROVENANCE = "SOURCE_COORDINATES_CROPS_AND_OBSERVATION_IDS_NOT_DISTRIBUTED"


def prepare_public_library(data: dict[str, Any], family: str) -> list[dict[str, Any]]:
    if family not in ("SPACE", "CIRCULAR"):
        raise ValueError("Unsupported public symbol family.")
    expected = {"version", "family", "normalization", "source_library_sha256",
                "source_method", "provenance_status", "samples"}
    if family == "CIRCULAR":
        expected.add("mask_rule_sha256")
    if (set(data) != expected or data["version"] != VERSION or data["family"] != family
            or data["normalization"] != NORMALIZATION or data["provenance_status"] != PROVENANCE):
        raise ValueError("Invalid public library schema or normalization.")
    for key in ("source_library_sha256", "mask_rule_sha256"):
        if key in data and re.fullmatch(r"[0-9a-f]{64}", data[key]) is None:
            raise ValueError("Public library provenance requires SHA-256 digests.")
    if not isinstance(data["source_method"], str) or not data["source_method"]:
        raise ValueError("Public library requires its original matching method.")
    if not isinstance(data["samples"], list) or not data["samples"]:
        raise ValueError("Public library requires normalized samples.")
    prepared, seen = [], set()
    for sample in data["samples"]:
        keys = {"sample_id", "kind", "value", "ink_u8"}
        keys.add("numbered" if family == "SPACE" else "valid_mask")
        if set(sample) != keys:
            raise ValueError("Public samples cannot contain source geometry or extra metadata.")
        identifier, kind, value = (sample[k] for k in ("sample_id", "kind", "value"))
        prefix = "public-" + family.lower() + ":"
        if (not isinstance(identifier, str) or not identifier.startswith(prefix)
                or not identifier[len(prefix):].isdigit() or identifier in seen):
            raise ValueError("Public sample IDs must be unique coordinate-free identifiers.")
        seen.add(identifier)
        kinds = ("SPACE_TYPE", "IDENTIFIER") if family == "SPACE" else ("TYPE", "NUMBER")
        if kind not in kinds or not isinstance(value, str) or not value:
            raise ValueError("Invalid public component kind or value.")
        if kind in ("IDENTIFIER", "NUMBER") and re.fullmatch(r"[0-9]+", value) is None:
            raise ValueError("Numeric components require numeric strings.")
        if family == "CIRCULAR" and kind == "TYPE" and re.fullmatch(r"[A-Z]+", value) is None:
            raise ValueError("Circular types require uppercase alphabetic values.")
        pixels = sample["ink_u8"]
        if (not isinstance(pixels, list) or len(pixels) != 32
                or any(not isinstance(row, list) or len(row) != 64
                       or any(type(v) is not int or not 0 <= v <= 255 for v in row)
                       for row in pixels)):
            raise ValueError("Public ink requires a 64x32 uint8 array.")
        ink = np.array(pixels, dtype=np.uint8)
        if not ink.any():
            raise ValueError("A public template requires visible ink.")
        result = {**sample, "image": ink.astype(np.float32)/255.}
        if family == "SPACE":
            if (not isinstance(sample["numbered"], bool)
                    or not np.isin(ink, [0, 255]).all()):
                raise ValueError("Public space templates require binary ink and a numbered flag.")
        else:
            rows = sample["valid_mask"]
            if (not isinstance(rows, list) or len(rows) != 32
                    or any(not isinstance(row, str) or len(row) != 64
                           or set(row) - {"0", "1"} for row in rows)):
                raise ValueError("Public validity masks require 64x32 binary rows.")
            result["valid"] = np.array([[v == "1" for v in row] for row in rows], dtype=bool)
        prepared.append(result)
    if family == "CIRCULAR" and {s["kind"] for s in prepared} != {"TYPE", "NUMBER"}:
        raise ValueError("A public circular library requires both component kinds.")
    if family == "SPACE" and (
            not any(s["kind"] == "SPACE_TYPE" for s in prepared)
            or (any(s["kind"] == "SPACE_TYPE" and s["numbered"] for s in prepared)
                and not any(s["kind"] == "IDENTIFIER" for s in prepared))):
        raise ValueError("Public space templates are missing required component kinds.")
    return prepared


def normalize_for_publication(data: dict[str, Any], prepared: list[dict[str, Any]],
                              family: str, source_sha256: str,
                              masks: dict[str, np.ndarray] | None = None,
                              mask_rule_sha256: str | None = None) -> dict[str, Any]:
    result = {
        "version": VERSION, "family": family, "normalization": NORMALIZATION.copy(),
        "source_library_sha256": source_sha256, "source_method": data["method"],
        "provenance_status": PROVENANCE, "samples": [],
    }
    if family == "CIRCULAR":
        if masks is None or mask_rule_sha256 is None:
            raise ValueError("Circular publication requires the original fixed-rule template masks.")
        result["mask_rule_sha256"] = mask_rule_sha256
    order = {sample_id: index for index, sample_id in
             enumerate(sorted(s["sample_id"] for s in prepared))}
    for sample in prepared:
        image = cv2.resize(sample["image"].astype(np.float32), (64, 32),
                           interpolation=cv2.INTER_NEAREST)
        pixels = np.rint(image*255).astype(np.uint8)
        if not np.array_equal(image, pixels.astype(np.float32)/255.):
            raise ValueError("Publication would change normalized template intensities.")
        entry = {
            "sample_id": f"public-{family.lower()}:{order[sample['sample_id']]:04d}",
            "kind": sample["kind"], "value": sample["value"], "ink_u8": pixels.tolist(),
        }
        if family == "SPACE":
            entry["numbered"] = sample.get("numbered", False)
        else:
            valid = masks[sample["sample_id"]]
            if valid.shape != (32, 64) or valid.dtype != bool:
                raise ValueError("Publication requires unchanged normalized Boolean masks.")
            entry["valid_mask"] = ["".join("1" if v else "0" for v in row) for row in valid]
        result["samples"].append(entry)
    prepare_public_library(result, family)
    return result


def main() -> None:
    from comparison_validation.circular_code_symbols.experiment_frame_exclusion import (
        RULE_PATH, _page_paths, frame_masks,
    )
    from floorplan_change.circular_symbol_library import load_library as load_circular
    from floorplan_change.circular_symbol_observation import frame_crops
    from floorplan_change.space_symbol_library import load_library as load_space
    from floorplan_change.ui.pdf_loader import load_frame_bytes

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--space-library", required=True, type=Path)
    parser.add_argument("--circular-library", required=True, type=Path)
    parser.add_argument("--source-pdf", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    space, space_samples = load_space(args.space_library)
    circular, circular_samples = load_circular(args.circular_library)
    source = circular["source_frame"]
    pdf = args.source_pdf.read_bytes()
    if hashlib.sha256(pdf).hexdigest() != source["source_sha256"]:
        raise ValueError("Publication source PDF does not match the reviewed circular library.")
    frame = load_frame_bytes(pdf, args.source_pdf.name, source["role"],
                             source["page_index"]+1, source["render_scale"])
    if json.loads(json.dumps(frame.metadata())) != source:
        raise ValueError("Publication source frame metadata changed.")
    rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    import pymupdf
    if pymupdf.TOOLS.show_aa_level() != rule["antialiasing"]:
        raise ValueError("Renderer settings differ from the original mask rule.")
    paths, segments = _page_paths(args.source_pdf, frame.page_index)
    masks, cached = {}, {}
    for sample in circular_samples:
        observed = sample["source"]
        identifier = observed["symbol_observation_id"]
        circle = {"id": identifier, "frame_id": frame.frame_id,
                  "coordinate_id": frame.native_coordinate.coordinate_id,
                  "bbox_native": observed["geometry"]["bbox_native"],
                  "center_native": observed["geometry"]["center_native"]}
        geometry, crops = frame_crops(frame, circle)
        if json.loads(json.dumps(geometry)) != observed["geometry"]:
            raise ValueError("Reviewed circular geometry changed.")
        half = observed["half"]
        if not np.array_equal(cv2.cvtColor(crops[half], cv2.COLOR_BGR2GRAY),
                              np.array(sample["frame_gray"], dtype=np.uint8)):
            raise ValueError("Reviewed circular template pixels changed.")
        if identifier not in cached:
            cached[identifier] = frame_masks(frame, circle, paths, segments, rule)[0]
        masks[sample["sample_id"]] = cached[identifier][half+"_64x32"]
    documents = {
        "space_symbol_library.json": normalize_for_publication(
            space, space_samples, "SPACE", hashlib.sha256(args.space_library.read_bytes()).hexdigest()),
        "circular_symbol_library.json": normalize_for_publication(
            circular, circular_samples, "CIRCULAR",
            hashlib.sha256(args.circular_library.read_bytes()).hexdigest(),
            masks, hashlib.sha256(RULE_PATH.read_bytes()).hexdigest()),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for name, document in documents.items():
        with (args.output / name).open("x", encoding="utf-8") as file:
            json.dump(document, file, ensure_ascii=False, indent=2, allow_nan=False)
    print("Exported normalized public libraries; original libraries and PDF unchanged.")


if __name__ == "__main__":
    main()
