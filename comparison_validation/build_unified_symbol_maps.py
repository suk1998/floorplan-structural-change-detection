"""Export and visualize six independent unified maps from saved linked maps."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from floorplan_change.unified_symbol_map import build_unified_symbol_map, draw_review_candidates
from floorplan_change.ui.pdf_loader import load_frame_bytes


ROOT = Path(__file__).resolve().parents[1]
SPATIAL = ROOT / "comparison_validation" / "boxed_label_symbol_matching" / "spatial_symbol_map"
CIRCULAR = ROOT / "comparison_validation" / "circular_code_symbols" / "circular_symbol_ontology_v1"
DRAWINGS = tuple(f"84{letter}-{role}" for letter in "abc" for role in ("reference", "target"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, data: Any) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)


def _resolve(document: dict[str, Any], pointer: str) -> Any:
    value: Any = document
    for key in pointer.strip("/").split("/"):
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def verify_preservation(unified: dict[str, Any], spatial: dict[str, Any],
                        circular: dict[str, Any]) -> None:
    if unified["source_maps"] != {"spatial": spatial, "circular": circular}:
        raise ValueError("Unified map changed an original source document.")
    expected = {(kind, oid) for kind, ids in (
        ("SPACE_NAME", [m["label_frame_observation_id"] for m in spatial["matches"]]),
        ("CIRCULAR_CODE", [s["symbol_observation_id"] for s in circular["symbols"]]))
        for oid in ids}
    actual = {(o["kind"], o["observation_id"]) for o in unified["observations"]}
    if actual != expected or len(actual) != len(unified["observations"]):
        raise ValueError("Unified map lost or duplicated observations.")
    for o in unified["observations"]:
        if o["frame_id"] != unified["frame"]["frame_id"]:
            raise ValueError("Unified observation belongs to another drawing.")
        source = unified["source_maps"][o["source"]["map"]]
        original = _resolve(source, o["source"]["observation_pointer"])
        id_key = "label_frame_observation_id" if o["kind"] == "SPACE_NAME" else "symbol_observation_id"
        if original[id_key] != o["observation_id"]:
            raise ValueError("Unified observation pointer resolves to a different observation.")
        pointer = o["source"]["symbol_pointer"]
        symbol = _resolve(source, pointer) if pointer is not None else None
        if (o["symbol_id"] != (symbol["symbol_id"] if symbol is not None else None) or
                o["ontology_candidate"] != (symbol["ontology_candidate"] if symbol is not None else None)):
            raise ValueError("Unified index changed original identity or ontology references.")


def run(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Existing output is not overwritten: {output}")
    protected_paths = set()
    for folder in (ROOT / "ontology", ROOT / "floorplan_change", SPATIAL.parent, CIRCULAR.parent,
                   ROOT / "source_drawings"):
        protected_paths.update(p.resolve() for p in folder.rglob("*")
                               if p.is_file() and "__pycache__" not in p.parts)
    protected = {p: _sha(p) for p in protected_paths}
    pdf_paths = sorted((ROOT / "source_drawings").glob("*.pdf"))
    pdfs = {_sha(p): p for p in pdf_paths}
    maps = {}
    for name in DRAWINGS:
        paths = {"spatial": SPATIAL / f"{name}.json",
                 "circular": CIRCULAR / name / "circular_symbol_map.json"}
        inputs = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in paths.items()}
        unified = build_unified_symbol_map(inputs["spatial"], inputs["circular"])
        expected_role = "REFERENCE" if name.endswith("-reference") else "TARGET"
        expected_page = {"84a": 3, "84b": 4, "84c": 5}[name.split("-")[0]]
        if unified["frame"]["role"] != expected_role or unified["frame"]["page_index"] != expected_page:
            raise ValueError(f"Input drawing does not match requested role/page: {name}")
        verify_preservation(unified, inputs["spatial"], inputs["circular"])
        unified["input_provenance"] = {
            k: {"path": str(p.relative_to(ROOT)), "sha256": _sha(p)} for k, p in paths.items()}
        unified["drawing"] = name
        maps[name] = unified
    if len({m["frame"]["frame_id"] for m in maps.values()}) != 6:
        raise ValueError("The six exports must use six distinct drawing frames.")
    ids = [o["observation_id"] for m in maps.values() for o in m["observations"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Observations from separate drawings have been mixed.")
    totals: Counter[str] = Counter()
    for m in maps.values():
        totals.update(m["counts"])
    required = {"observations": 530, "space_observations": 266, "circular_observations": 264,
                "space_review_candidates": 83, "circular_review_candidates": 108,
                "other_observations": 339}
    if dict(totals) != required:
        raise ValueError(f"Unified maps do not preserve the required observation counts: {dict(totals)}")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for name, unified in maps.items():
        metadata = unified["frame"]
        pdf = pdfs[metadata["source_sha256"]]
        frame = load_frame_bytes(pdf.read_bytes(), pdf.name, metadata["role"],
                                 metadata["page_index"]+1, metadata["render_scale"])
        if json.loads(json.dumps(frame.metadata())) != metadata:
            raise ValueError(f"Rendered source drawing metadata changed: {name}")
        overlay = draw_review_candidates(frame.image, unified)
        success, encoded = cv2.imencode(".png", overlay)
        if not success:
            raise OSError(f"Cannot encode unified map visualization: {name}")
        folder = output / name
        folder.mkdir()
        _write(folder / "unified_symbol_map.json", unified)
        persisted = json.loads((folder / "unified_symbol_map.json").read_text(encoding="utf-8"))
        if persisted != unified:
            raise ValueError(f"Saved unified map differs from its in-memory document: {name}")
        verify_preservation(persisted, unified["source_maps"]["spatial"], unified["source_maps"]["circular"])
        with (folder / "locations.png").open("xb") as file:
            file.write(encoded.tobytes())
        decoded = cv2.imdecode(np.frombuffer((folder / "locations.png").read_bytes(), np.uint8),
                               cv2.IMREAD_COLOR)
        if decoded is None or not np.array_equal(decoded, overlay):
            raise ValueError(f"Saved visualization differs from the native overlay: {name}")
        for o in unified["observations"]:
            n, p = (o["geometry"][k] for k in ("native", "pdf_page"))
            rows.append({
                "drawing": name, "frame_id": metadata["frame_id"], "kind": o["kind"],
                "observation_id": o["observation_id"], "symbol_id": o["symbol_id"],
                "status": o["status"], "review_candidate": o["review_candidate"],
                "candidate": o["candidate"], "visualization_marker": o["visualization_marker"],
                "ontology_candidate_json": json.dumps(o["ontology_candidate"], ensure_ascii=False),
                "native_coordinate_id": n["coordinate_id"],
                "center_x_native": n["center"][0], "center_y_native": n["center"][1],
                "width_native_px": n["width"], "height_native_px": n["height"],
                "radius_native_px": n["radius"], "pdf_page_coordinate_id": p["coordinate_id"],
                "center_x_pdf_page": p["center"][0], "center_y_pdf_page": p["center"][1],
                "width_pdf_page_points": p["width"], "height_pdf_page_points": p["height"],
                "radius_pdf_page_points": p["radius"],
                "source_map": o["source"]["map"],
                "source_observation_pointer": o["source"]["observation_pointer"],
                "source_symbol_pointer": o["source"]["symbol_pointer"],
            })
        print(name, unified["counts"], flush=True)
    _write(output / "summary.json", {
        "status": "REVIEW_ONLY_NOT_RECOGNITION_CONFIRMATION_OR_GROUNDING",
        "drawings": {name: m["counts"] for name, m in maps.items()}, "total": dict(totals),
        "visualization": {"space_names": "BLUE", "circular_codes": "GREEN",
                          "scope": "EXISTING_REVIEW_CANDIDATES_ONLY"},
    })
    with (output / "observations.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for p, digest in protected.items():
        if _sha(p) != digest:
            raise ValueError(f"Protected input changed: {p}")
    _write(output / "verification.json", {
        "status": "VERIFIED_LOSSLESS_SINGLE_DRAWING_MAPS", "maps": len(maps),
        "observations": len(rows), "all_original_documents_equal": True,
        "distinct_frame_ids": [m["frame"]["frame_id"] for m in maps.values()],
        "source_pointers_and_ontology_links_verified": True,
        "protected_existing_file_count": len(protected),
        "protected_sha256": {str(p): h for p, h in protected.items()},
        "result_sha256": {str(p.relative_to(output)): _sha(p) for p in output.rglob("*") if p.is_file()},
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
