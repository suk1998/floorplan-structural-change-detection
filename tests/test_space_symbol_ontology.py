from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import unittest

from rdflib import Literal, Namespace, RDF

from floorplan_change.semantic_interpretation import SCHEMA_IRI, SCHEMA_PATH, load_ontology
from floorplan_change.space_symbol_ontology import enrich_symbol_map
from floorplan_change.space_symbol_library import DEFAULT_LIBRARY
from ontology.vocabulary import BASE_SPACE_TERMS


ROOT = Path(__file__).resolve().parents[1]


def observation(label, space_type, identifier=None):
    return {
        "symbol_id": "symbol:" + label, "label": label,
        "space_type": space_type, "identifier": identifier,
        "label_frame_observation_id": "box:" + label,
        "status": "REVIEW_CANDIDATE", "similarity": .7, "matching_margin": .01,
        "location": {"bbox_native": [1., 2., 30., 10.], "coordinate_id": "frame:native"},
    }


def without_links(result):
    result = deepcopy(result)
    symbol_map = result["spatial_symbol_map"]
    symbol_map.pop("ontology_provenance", None)
    for symbol in symbol_map["symbols"]:
        symbol.pop("ontology_candidate", None)
        symbol.pop("grounded_space_id", None)
    return result


class SpaceSymbolOntologyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ontology = load_ontology()
        if not cls.ontology.available:
            raise AssertionError(cls.ontology.inventory)

    def result(self, symbols):
        return {
            "matches": [{"status": "UNRESOLVED", "ranked_candidates": [], "raw": "preserved"}],
            "spatial_symbol_map": {
                "frame": {"frame_id": "frame"},
                "symbols": symbols,
                "unresolved_observations": [
                    {"reason_codes": ["NO_VISIBLE_INK"], "ranked_candidates": []},
                    {"reason_codes": ["LOW_SIMILARITY"], "best_score": .55,
                     "ranked_candidates": [{"label": "거실", "score": .55}]},
                ],
            },
        }

    def test_existing_library_types_and_all_terms_keep_numbers_and_bathroom_roles(self):
        symbols = []
        for label, _, ordinal, _ in BASE_SPACE_TERMS:
            identifier = str(ordinal) if ordinal is not None else None
            space_type = label[:-len(identifier)] if identifier is not None else label
            symbols.append(observation(label, space_type, identifier))
        source = self.result(symbols)
        before = deepcopy(source)
        enriched = enrich_symbol_map(source, self.ontology)
        self.assertEqual(source, before)
        self.assertEqual(without_links(enriched), before)
        library = json.loads(DEFAULT_LIBRARY.read_text(encoding="utf-8"))
        library_types = {s["value"] for s in library["samples"] if s["kind"] == "SPACE_TYPE"}
        self.assertEqual({s["space_type"] for s in symbols}, library_types)
        self.assertEqual(len(library_types), 12)
        linked = enriched["spatial_symbol_map"]["symbols"]
        self.assertEqual(len({s["ontology_candidate"]["space_type_iri"] for s in linked}), 11)
        self.assertEqual(len({s["ontology_candidate"]["space_term_iri"] for s in linked}), 14)
        graph, ns = self.ontology.graph, self.ontology.namespace
        for symbol, (_, type_name, ordinal, qualifier) in zip(linked, BASE_SPACE_TERMS):
            candidate = symbol["ontology_candidate"]
            self.assertEqual(candidate["space_type_iri"], str(ns["SpaceType_" + type_name]))
            self.assertIn((ns["SpaceType_" + type_name], RDF.type, ns.SpaceType), graph)
            term_uri = next(uri for uri in graph.subjects(RDF.type, ns.SpaceTerm)
                            if str(graph.value(uri, ns.canonicalLabel)) == symbol["label"])
            self.assertEqual(candidate["space_term_iri"], str(term_uri))
            self.assertEqual(candidate["qualifier"], qualifier)
            self.assertEqual(symbol["identifier"], str(ordinal) if ordinal is not None else None)
            self.assertIsNone(symbol["grounded_space_id"])
        provenance = enriched["spatial_symbol_map"]["ontology_provenance"]
        self.assertEqual(provenance["schema_iri"], SCHEMA_IRI)
        self.assertEqual(provenance["schema_sha256"], hashlib.sha256(SCHEMA_PATH.read_bytes()).hexdigest())
        self.assertEqual(enrich_symbol_map(enriched, self.ontology), enriched)

    def test_unregistered_combinations_do_not_invent_terms_or_drop_identifiers(self):
        source = self.result([observation("발코니2", "발코니", "2"),
                              observation("침실01", "침실", "01")])
        enriched = enrich_symbol_map(source, self.ontology)
        for symbol in enriched["spatial_symbol_map"]["symbols"]:
            self.assertIsNone(symbol["ontology_candidate"]["space_term_iri"])
            self.assertIsNone(symbol["grounded_space_id"])
        self.assertEqual(enriched["spatial_symbol_map"]["symbols"][0]["ontology_candidate"]["space_type_iri"],
                         SCHEMA_IRI + "SpaceType_Balcony")
        self.assertEqual(without_links(enriched), source)

    def test_missing_schema_or_foreign_namespace_cannot_supply_links(self):
        source = self.result([observation("침실1", "침실", "1")])
        with self.assertRaisesRegex(ValueError, "ontology unavailable"):
            enrich_symbol_map(source, replace(self.ontology, available=False))
        foreign = Namespace("https://example.org/fpue/ontology#")
        with self.assertRaisesRegex(ValueError, "exact schema namespace"):
            enrich_symbol_map(source, replace(self.ontology, namespace=foreign))
        graph = deepcopy(self.ontology.graph)
        ns = self.ontology.namespace
        graph.remove((ns.SpaceType_Bedroom, RDF.type, ns.SpaceType))
        graph.add((foreign.SpaceType_Bedroom, RDF.type, foreign.SpaceType))
        with self.assertRaisesRegex(ValueError, "SpaceType is missing"):
            enrich_symbol_map(source, replace(self.ontology, graph=graph))
        graph = deepcopy(self.ontology.graph)
        graph.add((foreign.SpaceTerm_Bedroom1, RDF.type, ns.SpaceTerm))
        graph.add((foreign.SpaceTerm_Bedroom1, ns.canonicalLabel, Literal("침실1")))
        with self.assertRaisesRegex(ValueError, "outside the schema namespace"):
            enrich_symbol_map(source, replace(self.ontology, graph=graph))

    def test_inconsistent_components_and_existing_grounding_are_explicit_errors(self):
        for changes, error in (({"identifier": 1}, "numeric string"),
                               ({"identifier": "2"}, "disagrees"),
                               ({"grounded_space_id": "space:verified"}, "grounded Space"),
                               ({"space_type": "미등록", "label": "미등록1"}, "existing vocabulary")):
            with self.subTest(changes=changes):
                source = self.result([{**observation("침실1", "침실", "1"), **changes}])
                with self.assertRaisesRegex(ValueError, error):
                    enrich_symbol_map(source, self.ontology)

    def test_six_saved_maps_preserve_all_observations_coordinates_and_recognition(self):
        directory = ROOT / "comparison_validation" / "boxed_label_symbol_matching" / "spatial_symbol_map"
        if not any(directory.glob("84*.json")):
            self.skipTest("Private per-observation spatial maps are not distributed.")
        for name in ("84a-reference", "84a-target", "84b-reference", "84b-target",
                     "84c-reference", "84c-target"):
            with self.subTest(drawing=name):
                stored = json.loads((directory / (name + ".json")).read_text(encoding="utf-8"))
                source = without_links(stored)
                before = deepcopy(source)
                enriched = enrich_symbol_map(source, self.ontology)
                self.assertEqual(source, before)
                self.assertEqual(without_links(enriched), before)
                self.assertEqual(enriched, stored)
                self.assertEqual(enriched["matches"], stored["matches"])
                self.assertEqual(enriched["spatial_symbol_map"]["unresolved_observations"],
                                 stored["spatial_symbol_map"]["unresolved_observations"])


if __name__ == "__main__":
    unittest.main()
