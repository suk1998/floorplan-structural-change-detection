"""Lexical catalog candidates for circular maps, never recognition or grounding."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from rdflib import Literal, RDF, URIRef

from floorplan_change.semantic_interpretation import Ontology, SCHEMA_IRI, load_ontology


MAPPING_VERSION = "circular_symbol_ontology/1"


def _catalog(ontology: Ontology) -> tuple[dict[str, str], dict[str, str]]:
    if not ontology.available:
        raise ValueError(f"Cannot link circular symbols: ontology unavailable: {ontology.inventory}")
    if ontology.inventory["schema_id"] != SCHEMA_IRI or str(ontology.namespace) != SCHEMA_IRI:
        raise ValueError("Circular symbol links require the exact schema namespace.")
    if ontology.vocabulary is None:
        raise ValueError("Circular symbol links require the existing opening vocabulary.")
    graph, ns = ontology.graph, ontology.namespace

    def one(subject: Any, predicate: Any) -> Any:
        values = list(graph.objects(subject, predicate))
        if len(values) != 1:
            raise ValueError(f"Catalog definitions require exactly one {predicate}: {subject}")
        return values[0]

    def local(uri: Any) -> None:
        if not isinstance(uri, URIRef) or not str(uri).startswith(SCHEMA_IRI):
            raise ValueError(f"Catalog reference is outside the schema namespace: {uri}")

    vocabulary_codes = [row[0] for row in ontology.vocabulary.BASE_ELEMENT_CODES]
    if len(set(vocabulary_codes)) != len(vocabulary_codes):
        raise ValueError("The opening vocabulary contains duplicate codes.")
    expected_families = {code.split("/")[0] for code in vocabulary_codes}
    families = {}
    for uri in graph.subjects(RDF.type, ns.CodeFamilyConcept):
        local(uri)
        code = one(uri, ns.codeFamily)
        if not isinstance(code, Literal) or str(code) in families:
            raise ValueError(f"Invalid or duplicate code family: {code}")
        families[str(code)] = str(uri)
    if set(families) != expected_families:
        raise ValueError("Existing code families disagree with the opening vocabulary.")
    if (ns.InitialOpeningGlossary, RDF.type, ns.Catalog) not in graph:
        raise ValueError("The existing initial opening catalog is missing.")
    entries = {}
    for uri in graph.subjects(RDF.type, ns.CatalogEntry):
        if ns.InitialOpeningGlossary not in graph.objects(uri, ns.inCatalog):
            continue
        local(uri)
        if one(uri, ns.inCatalog) != ns.InitialOpeningGlossary:
            raise ValueError(f"Catalog entry has an inconsistent scope: {uri}")
        code = one(uri, ns.typeCode)
        if not isinstance(code, Literal) or str(code) in entries or str(code) not in vocabulary_codes:
            raise ValueError(f"Invalid, duplicate or unsupported catalog code: {code}")
        family, number = str(code).split("/")
        family_uri, number_value = one(uri, ns.entryFamily), one(uri, ns.entryTypeNumber)
        local(family_uri)
        if (str(family_uri) != families[family] or not isinstance(number_value, Literal) or
                str(number_value) != number):
            raise ValueError(f"Catalog components disagree with the opening vocabulary: {code}")
        entries[str(code)] = str(uri)
    if set(entries) != set(vocabulary_codes):
        raise ValueError("Existing catalog entries disagree with the opening vocabulary.")
    return families, entries


def _value(component: dict[str, Any], kind: str) -> str | None:
    status, value = component["status"], component["value"]
    if status not in ("UNIQUE_TOP1", "TIED_TOP1", "NO_CANDIDATE"):
        raise ValueError("Unsupported circular component status.")
    if status != "UNIQUE_TOP1":
        if value is not None:
            raise ValueError("Unresolved components cannot select a value.")
        return None
    pattern = r"[A-Z]+" if kind == "type" else r"[0-9]+"
    if not isinstance(value, str) or re.fullmatch(pattern, value) is None:
        raise ValueError("Circular components require an uppercase type and a numeric string.")
    return value


def enrich_circular_symbol_map(result: dict[str, Any],
                               ontology: Ontology | None = None) -> dict[str, Any]:
    """Add primary review-candidate links while preserving every existing field."""
    ontology = load_ontology() if ontology is None else ontology
    families, entries = _catalog(ontology)
    if result["version"] != "circular_symbol_map/1":
        raise ValueError("Candidate mapping requires Circular Symbol Map v1.")
    enriched = deepcopy(result)
    for symbol in enriched["symbols"]:
        if symbol["grounded_opening_id"] is not None:
            raise ValueError("Candidate enrichment cannot overwrite a grounded Opening link.")
        status = symbol["status"]
        if status not in ("REVIEW_CANDIDATE", "BELOW_THRESHOLD", "NO_CANDIDATE"):
            raise ValueError("Unsupported circular presence status.")
        symbol["ontology_candidate"] = None
        if status != "REVIEW_CANDIDATE":
            if symbol["code_candidate"] is not None:
                raise ValueError("An ineligible observation cannot select a code candidate.")
            continue
        primary = symbol["identification"]["primary"]
        family, number = (_value(primary[k], k) for k in ("type", "number"))
        code = family+"/"+number if family is not None and number is not None else None
        expected_status = ("UNIQUE_COMPONENT_TOP1_COMBINATION" if code is not None else
                           "NO_COMPLETE_COMPONENT_PAIR" if any(
                               primary[k]["status"] == "NO_CANDIDATE" for k in ("type", "number"))
                           else "AMBIGUOUS_COMPONENT_TOP1")
        if (primary["code"] != code or symbol["code_candidate"] != code or
                primary["status"] != expected_status):
            raise ValueError("Circular code candidate disagrees with its primary components.")
        entry = entries.get(code) if code is not None else None
        symbol["ontology_candidate"] = {
            "status": ("UNRESOLVED_COMPONENTS" if code is None else
                       "CATALOG_REVIEW_CANDIDATE" if entry is not None else "NOT_IN_EXISTING_CATALOG"),
            "type_code": family, "type_number": number, "code": code,
            "code_family_iri": families.get(family) if family is not None else None,
            "catalog_entry_iri": entry,
        }
    vocabulary = ontology.vocabulary
    if vocabulary is None:
        raise ValueError("Opening vocabulary is unavailable.")
    enriched["ontology_provenance"] = {
        "mapping_version": MAPPING_VERSION,
        "schema_iri": SCHEMA_IRI,
        "schema_version": ontology.inventory["schema_version"],
        "schema_sha256": ontology.inventory["schema_sha256"],
        "vocabulary_sha256": ontology.inventory["vocabulary_sha256"],
        "opening_vocabulary_digest": hashlib.sha256(json.dumps(
            vocabulary.BASE_ELEMENT_CODES, ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")).hexdigest(),
        "catalog_iri": str(ontology.namespace.InitialOpeningGlossary),
        "catalog_scope": str(ontology.graph.value(
            ontology.namespace.InitialOpeningGlossary, ontology.namespace.catalogScope)),
        "candidate_scope": "PRIMARY_REVIEW_CANDIDATES_ONLY",
        "recognition_validation": "NOT_PERFORMED",
        "physical_grounding": "NOT_PERFORMED",
    }
    return enriched


def main() -> None:
    parser = argparse.ArgumentParser(description="Add catalog candidates without rematching or grounding.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = enrich_circular_symbol_map(json.loads(args.input.read_text(encoding="utf-8")))
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"Saved ontology-linked circular symbol map to {args.output}")


if __name__ == "__main__":
    main()
