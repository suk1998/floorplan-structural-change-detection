"""Candidate-only ontology links for independently recognized space symbols."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
from typing import Any

from rdflib import RDF, URIRef

from floorplan_change.semantic_interpretation import Ontology, SCHEMA_IRI, load_ontology


MAPPING_VERSION = "space_symbol_ontology/1"


def enrich_symbol_map(result: dict[str, Any], ontology: Ontology | None = None) -> dict[str, Any]:
    """Return an enriched copy without changing observations or asserting a Space."""
    ontology = load_ontology() if ontology is None else ontology
    if not ontology.available:
        raise ValueError(f"Cannot link space symbols: ontology unavailable: {ontology.inventory}")
    if (ontology.inventory["schema_id"] != SCHEMA_IRI or
            str(ontology.namespace) != SCHEMA_IRI):
        raise ValueError("Space symbol links require the exact schema namespace.")
    if ontology.vocabulary is None:
        raise ValueError("Space symbol links require the existing space vocabulary.")
    graph, ns, vocabulary = ontology.graph, ontology.namespace, ontology.vocabulary
    terms: dict[str, str] = {}
    for uri in graph.subjects(RDF.type, ns.SpaceTerm):
        if not isinstance(uri, URIRef) or not str(uri).startswith(SCHEMA_IRI):
            raise ValueError(f"SpaceTerm is outside the schema namespace: {uri}")
        labels = list(graph.objects(uri, ns.canonicalLabel))
        if len(labels) != 1:
            raise ValueError(f"SpaceTerm requires one canonical label: {uri}")
        label = vocabulary.normalize_label(str(labels[0]))
        if label in terms:
            raise ValueError(f"Duplicate canonical SpaceTerm label: {label}")
        terms[label] = str(uri)

    types: dict[str, tuple[str, str | None]] = {}
    for label, type_name, ordinal, qualifier in vocabulary.BASE_SPACE_TERMS:
        label = vocabulary.normalize_label(label)
        if label not in terms:
            raise ValueError(f"Vocabulary SpaceTerm is missing from the schema: {label}")
        type_uri = ns["SpaceType_" + type_name]
        if (type_uri, RDF.type, ns.SpaceType) not in graph:
            raise ValueError(f"Vocabulary SpaceType is missing from the schema: {type_uri}")
        suffix = str(ordinal) if ordinal is not None else ""
        if suffix and not label.endswith(suffix):
            raise ValueError(f"Vocabulary ordinal disagrees with its label: {label}")
        type_label = label[:-len(suffix)] if suffix else label
        definition = (str(type_uri), qualifier)
        if type_label in types and types[type_label] != definition:
            raise ValueError(f"Conflicting vocabulary space type: {type_label}")
        types[type_label] = definition

    enriched = deepcopy(result)
    symbol_map = enriched["spatial_symbol_map"]
    for symbol in symbol_map["symbols"]:
        space_type = vocabulary.normalize_label(symbol["space_type"])
        identifier = symbol["identifier"]
        if identifier is not None and (
                not isinstance(identifier, str) or re.fullmatch(r"[0-9]+", identifier) is None):
            raise ValueError("A space symbol identifier must be a numeric string or null.")
        label = vocabulary.normalize_label(symbol["label"])
        if label != space_type + (identifier if identifier is not None else ""):
            raise ValueError(f"Space symbol label disagrees with its components: {symbol['symbol_id']}")
        if space_type not in types:
            raise ValueError(f"Space symbol type is not in the existing vocabulary: {space_type}")
        if symbol.get("grounded_space_id") is not None:
            raise ValueError("Candidate enrichment cannot overwrite a grounded Space link.")
        type_uri, qualifier = types[space_type]
        symbol["ontology_candidate"] = {
            "space_type_iri": type_uri,
            "space_term_iri": terms.get(label),
            "qualifier": qualifier,
        }
        symbol["grounded_space_id"] = None
    symbol_map["ontology_provenance"] = {
        "mapping_version": MAPPING_VERSION,
        "schema_iri": SCHEMA_IRI,
        "schema_version": ontology.inventory["schema_version"],
        "schema_sha256": ontology.inventory["schema_sha256"],
        "vocabulary_sha256": ontology.inventory["vocabulary_sha256"],
        "vocabulary_digest": ontology.inventory["vocabulary_digest"],
    }
    return enriched


def main() -> None:
    parser = argparse.ArgumentParser(description="Add candidate ontology links without rematching symbols.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = enrich_symbol_map(json.loads(args.input.read_text(encoding="utf-8")))
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"Saved ontology-linked symbol map to {args.output}")


if __name__ == "__main__":
    main()
