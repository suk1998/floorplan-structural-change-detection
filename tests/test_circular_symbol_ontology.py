from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import unittest

from rdflib import Literal, Namespace, RDF

from floorplan_change.circular_symbol_ontology import enrich_circular_symbol_map
from floorplan_change.semantic_interpretation import SCHEMA_IRI, SCHEMA_PATH, load_ontology
from ontology.vocabulary import BASE_ELEMENT_CODES


ROOT = Path(__file__).resolve().parents[1]


def symbol(code, status="REVIEW_CANDIDATE"):
    family, number = code.split("/")
    return {
        "symbol_id": "circle:"+code, "status": status, "grounded_opening_id": None,
        "code_candidate": code if status == "REVIEW_CANDIDATE" else None,
        "identification": {
            "primary": {
                "status": "UNIQUE_COMPONENT_TOP1_COMBINATION", "code": code,
                "type": {"status": "UNIQUE_TOP1", "value": family},
                "number": {"status": "UNIQUE_TOP1", "value": number},
            },
            "secondary": {"code": "WD/1"},
        },
        "location": {"center_native": [10., 20.], "radius_native_px": 5.,
                     "pdf_page": {"center": [5., 10.], "radius_points": 2.5}},
        "matching_observations": {"raw": "preserved"},
    }


def symbol_map(symbols):
    return {"version": "circular_symbol_map/1", "symbols": symbols, "frame": {"frame_id": "frame"}}


def without_links(result):
    result = deepcopy(result)
    result.pop("ontology_provenance", None)
    for item in result["symbols"]:
        item.pop("ontology_candidate", None)
    return result


class CircularSymbolOntologyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ontology = load_ontology()
        if not cls.ontology.available:
            raise AssertionError(cls.ontology.inventory)

    def test_existing_seven_families_and_fourteen_codes_use_actual_catalog_iris(self):
        source = symbol_map([symbol(code) for code, *_ in BASE_ELEMENT_CODES])
        before, triples = deepcopy(source), set(self.ontology.graph)
        linked = enrich_circular_symbol_map(source, self.ontology)
        self.assertEqual(source, before)
        self.assertEqual(without_links(linked), before)
        self.assertEqual(set(self.ontology.graph), triples)
        families = set()
        ns, graph = self.ontology.namespace, self.ontology.graph
        for item, (code, *_) in zip(linked["symbols"], BASE_ELEMENT_CODES):
            candidate = item["ontology_candidate"]
            families.add(candidate["code_family_iri"])
            uri = next(uri for uri in graph.subjects(RDF.type, ns.CatalogEntry)
                       if str(graph.value(uri, ns.typeCode)) == code)
            self.assertEqual(candidate["catalog_entry_iri"], str(uri))
            self.assertEqual(candidate["type_code"]+"/"+candidate["type_number"], code)
            self.assertEqual(candidate["status"], "CATALOG_REVIEW_CANDIDATE")
            self.assertIsNone(item["grounded_opening_id"])
        self.assertEqual(len(families), 7)
        provenance = linked["ontology_provenance"]
        self.assertEqual(provenance["schema_iri"], SCHEMA_IRI)
        self.assertEqual(provenance["schema_sha256"], hashlib.sha256(SCHEMA_PATH.read_bytes()).hexdigest())
        self.assertEqual(provenance["vocabulary_sha256"],
                         hashlib.sha256((ROOT / "ontology" / "vocabulary.py").read_bytes()).hexdigest())
        self.assertEqual(enrich_circular_symbol_map(linked, self.ontology), linked)

    def test_unregistered_codes_keep_original_components_and_leading_zero_numbers(self):
        source = symbol_map([symbol(code) for code in ("FSD/2", "SD/3", "WD/5", "WD/01", "ZZ/1")])
        linked = enrich_circular_symbol_map(source, self.ontology)
        for item in linked["symbols"]:
            candidate = item["ontology_candidate"]
            self.assertIsNone(candidate["catalog_entry_iri"])
            self.assertEqual(candidate["status"], "NOT_IN_EXISTING_CATALOG")
            self.assertEqual(candidate["type_code"]+"/"+candidate["type_number"], item["code_candidate"])
        self.assertIsNotNone(linked["symbols"][3]["ontology_candidate"]["code_family_iri"])
        self.assertIsNone(linked["symbols"][4]["ontology_candidate"]["code_family_iri"])
        self.assertEqual(without_links(linked), source)

    def test_ineligible_missing_and_tied_primary_candidates_never_use_secondary(self):
        items = [symbol("WD/1", "BELOW_THRESHOLD"), symbol("WD/1", "NO_CANDIDATE")]
        for status, component in (("TIED_TOP1", "type"), ("NO_CANDIDATE", "number")):
            item = symbol("WD/1")
            item["code_candidate"] = item["identification"]["primary"]["code"] = None
            primary = item["identification"]["primary"]
            primary["status"] = ("AMBIGUOUS_COMPONENT_TOP1" if status == "TIED_TOP1" else
                                 "NO_COMPLETE_COMPONENT_PAIR")
            primary[component] = {"status": status, "value": None}
            items.append(item)
        source = symbol_map(items)
        linked = enrich_circular_symbol_map(source, self.ontology)
        for item in linked["symbols"][:2]:
            self.assertIsNone(item["ontology_candidate"])
        for item in linked["symbols"][2:]:
            self.assertEqual(item["ontology_candidate"]["status"], "UNRESOLVED_COMPONENTS")
            self.assertIsNone(item["ontology_candidate"]["catalog_entry_iri"])
            self.assertIsNone(item["ontology_candidate"]["code"])
        self.assertEqual(without_links(linked), source)

    def test_unavailable_foreign_missing_and_conflicting_catalogs_are_explicit_errors(self):
        source = symbol_map([symbol("WD/1")])
        with self.assertRaisesRegex(ValueError, "ontology unavailable"):
            enrich_circular_symbol_map(source, replace(self.ontology, available=False))
        foreign = Namespace("https://example.org/fpue/ontology#")
        with self.assertRaisesRegex(ValueError, "exact schema namespace"):
            enrich_circular_symbol_map(source, replace(self.ontology, namespace=foreign))
        ns = self.ontology.namespace
        for scenario in ("foreign_entry", "foreign_family", "missing_entry", "wrong_number", "duplicate_code"):
            graph = deepcopy(self.ontology.graph)
            if scenario == "foreign_entry":
                graph.add((foreign.CatalogEntry_WD_1, RDF.type, ns.CatalogEntry))
                graph.add((foreign.CatalogEntry_WD_1, ns.inCatalog, ns.InitialOpeningGlossary))
            elif scenario == "foreign_family":
                graph.add((foreign.CodeFamily_WD, RDF.type, ns.CodeFamilyConcept))
                graph.add((foreign.CodeFamily_WD, ns.codeFamily, Literal("WD")))
            elif scenario == "missing_entry":
                graph.remove((ns.CatalogEntry_WD_1, RDF.type, ns.CatalogEntry))
            elif scenario == "wrong_number":
                graph.set((ns.CatalogEntry_WD_1, ns.entryTypeNumber, Literal("01")))
            else:
                for predicate, value in list(graph.predicate_objects(ns.CatalogEntry_WD_1)):
                    graph.add((ns.DuplicateEntry, predicate, value))
            with self.subTest(scenario=scenario), self.assertRaises(ValueError):
                enrich_circular_symbol_map(source, replace(self.ontology, graph=graph))

    def test_inconsistent_components_and_existing_grounding_are_not_silently_replaced(self):
        for scenario in ("number_type", "wrong_code", "grounded", "below_grounded"):
            item = symbol("WD/1", "BELOW_THRESHOLD" if scenario == "below_grounded" else "REVIEW_CANDIDATE")
            if scenario == "number_type":
                item["identification"]["primary"]["number"]["value"] = 1
            elif scenario == "wrong_code":
                item["code_candidate"] = "WD/2"
            else:
                item["grounded_opening_id"] = "opening:existing"
            with self.subTest(scenario=scenario), self.assertRaises(ValueError):
                enrich_circular_symbol_map(symbol_map([item]), self.ontology)

    def test_catalog_membership_does_not_correct_or_validate_recognition(self):
        source = symbol_map([{**symbol("FSD/1"), "visual_ground_truth": "FSD/2"}])
        linked = enrich_circular_symbol_map(source, self.ontology)
        self.assertEqual(linked["symbols"][0]["ontology_candidate"]["catalog_entry_iri"],
                         SCHEMA_IRI+"CatalogEntry_FSD_1")
        self.assertEqual(linked["ontology_provenance"]["recognition_validation"], "NOT_PERFORMED")
        self.assertEqual(without_links(linked), source)

    def test_six_saved_maps_preserve_all_264_records_and_link_only_108_review_candidates(self):
        folder = ROOT / "comparison_validation" / "circular_code_symbols" / "circular_symbol_map_v1"
        if not folder.exists():
            self.skipTest("Private per-observation circular maps are not distributed.")
        codes = {code for code, *_ in BASE_ELEMENT_CODES}
        total, review_count = 0, 0
        for path in folder.glob("*\\circular_symbol_map.json"):
            original = json.loads(path.read_text(encoding="utf-8"))
            before = deepcopy(original)
            linked = enrich_circular_symbol_map(original, self.ontology)
            self.assertEqual(original, before)
            self.assertEqual(without_links(linked), original)
            for item in linked["symbols"]:
                total += 1
                candidate = item["ontology_candidate"]
                if item["status"] != "REVIEW_CANDIDATE":
                    self.assertIsNone(candidate)
                    continue
                review_count += 1
                self.assertEqual(candidate["code"], item["code_candidate"])
                self.assertEqual(candidate["catalog_entry_iri"] is not None, item["code_candidate"] in codes)
        self.assertEqual((total, review_count), (264, 108))


if __name__ == "__main__":
    unittest.main()
