"""Enrich saved circular maps without modifying recognition or ontology inputs."""

import argparse
from collections import Counter
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from floorplan_change.circular_symbol_ontology import enrich_circular_symbol_map
from floorplan_change.semantic_interpretation import load_ontology


DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[1]
SOURCE = DIRECTORY / "circular_symbol_map_v1"


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, data: Any) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Existing output is not overwritten: {output}")
    protected_paths = set()
    for folder in (ROOT / "ontology", ROOT / "floorplan_change", DIRECTORY,
                   ROOT / "comparison_validation" / "boxed_label_symbol_matching" / "spatial_symbol_map"):
        protected_paths.update(p.resolve() for p in folder.rglob("*")
                               if p.is_file() and "__pycache__" not in p.parts)
    protected = {p: _sha(p) for p in protected_paths}
    ontology = load_ontology()
    if not ontology.available:
        raise ValueError(f"Cannot link circular maps: ontology unavailable: {ontology.inventory}")
    triples_before = set(ontology.graph)
    source_summary = _read(SOURCE / "summary.json")
    if len(source_summary["drawings"]) != 6 or "84a-reference" not in source_summary["drawings"]:
        raise ValueError("This export requires all six existing circular maps, including the library source.")
    output.mkdir(parents=True, exist_ok=False)
    drawings, rows = {}, []
    for name in source_summary["drawings"]:
        source_path = SOURCE / name / "circular_symbol_map.json"
        original = _read(source_path)
        linked = enrich_circular_symbol_map(original, ontology)
        without_links = deepcopy(linked)
        without_links.pop("ontology_provenance")
        for symbol in without_links["symbols"]:
            symbol.pop("ontology_candidate")
        if without_links != original:
            raise ValueError("Ontology enrichment changed an original map field.")
        folder = output / name
        folder.mkdir()
        _write(folder / "circular_symbol_map.json", linked)
        counts: Counter[str] = Counter()
        for symbol in linked["symbols"]:
            candidate = symbol["ontology_candidate"]
            state = candidate["status"] if candidate is not None else "NOT_ELIGIBLE"
            counts[state] += 1
            counts["observations"] += 1
            counts["review_candidates"] += symbol["status"] == "REVIEW_CANDIDATE"
            location = symbol["location"]
            rows.append({
                "drawing": name, "symbol_id": symbol["symbol_id"],
                "symbol_observation_id": symbol["symbol_observation_id"],
                "presence_status": symbol["status"], "code_candidate": symbol["code_candidate"],
                "mapping_status": state,
                "type_code": candidate["type_code"] if candidate is not None else None,
                "type_number": candidate["type_number"] if candidate is not None else None,
                "code_family_iri": candidate["code_family_iri"] if candidate is not None else None,
                "catalog_entry_iri": candidate["catalog_entry_iri"] if candidate is not None else None,
                "center_x_native": location["center_native"][0],
                "center_y_native": location["center_native"][1],
                "radius_native_px": location["radius_native_px"],
                "center_x_pdf_page": location["pdf_page"]["center"][0],
                "center_y_pdf_page": location["pdf_page"]["center"][1],
                "radius_pdf_page_points": location["pdf_page"]["radius_points"],
                "grounded_opening_id": symbol["grounded_opening_id"],
            })
        for state in ("CATALOG_REVIEW_CANDIDATE", "NOT_IN_EXISTING_CATALOG",
                      "UNRESOLVED_COMPONENTS", "NOT_ELIGIBLE"):
            counts[state] += 0
        drawings[name] = dict(counts)
        print(name, dict(counts), flush=True)
    total: Counter[str] = Counter()
    other: Counter[str] = Counter()
    for name, counts in drawings.items():
        total.update(counts)
        if name != "84a-reference":
            other.update(counts)
    if total["observations"] != 264 or total["review_candidates"] != 108:
        raise ValueError("The six saved maps must preserve 264 observations and 108 review candidates.")
    _write(output / "summary.json", {
        "status": "LEXICAL_CANDIDATES_NOT_RECOGNITION_VALIDATION_OR_GROUNDING",
        "drawings": drawings, "total": dict(total),
        "library_source": drawings["84a-reference"], "other_five_drawings": dict(other),
        "source_maps": str(SOURCE),
        "existing_code_family_iris": ontology.inventory["code_families"],
        "existing_catalog_codes": ontology.inventory["catalog_entry_codes"],
        "ontology_provenance": linked["ontology_provenance"],
    })
    with (output / "observations.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for path, digest in protected.items():
        if _sha(path) != digest:
            raise ValueError(f"Protected input changed: {path}")
    if set(ontology.graph) != triples_before:
        raise ValueError("Candidate linking changed the ontology graph.")
    _write(output / "verification.json", {
        "status": "VERIFIED_ADDITIVE_FIELDS_ONLY", "maps": len(drawings),
        "preserved_observations": len(rows),
        "protected_existing_file_count": len(protected),
        "protected_sha256": {str(p): h for p, h in protected.items()},
        "ontology_triples_unchanged": len(triples_before),
        "result_sha256": {str(p.relative_to(output)): _sha(p) for p in output.rglob("*") if p.is_file()},
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
