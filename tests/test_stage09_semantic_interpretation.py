import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from floorplan_change.semantic_interpretation import (
    build_index, interpret_event, interpret_events, load_ontology, run_relation_rule,
)
from ontology.vocabulary import BASE_ELEMENT_CODES


def fixture(before="침실2", after=None, *, identity="UNVERIFIED", status="REVIEW"):
    items = []
    ids = []
    for role, value in (("REFERENCE", before), ("TARGET", after)):
        if value is None:
            continue
        oid, eid = "obs-" + role, "raw-" + role
        ids.append(oid)
        raw = {"observation_id": oid, "engine_id": "ppocrv5", "frame_role": role,
               "frame_id": role, "coordinate_id": role + ":native",
               "native_bbox_xyxy_edge": [1, 1, 5, 5], "raw_text": value}
        items.append({"evidence_id": eid, "source_algorithm": "ppocrv5",
                      "reference_frame_id": "REFERENCE", "target_frame_id": "TARGET",
                      "source_observation_ids": [oid], "observations": {"raw_observation": raw}})
    source = {"evidence_id": "text", "source_algorithm": "T1",
              "reference_frame_id": "REFERENCE", "target_frame_id": "TARGET",
              "source_observation_ids": ids,
              "observations": {"before": before, "after": after}}
    items.append(source)
    event = {"event_id": "event", "source_evidence_ids": ["text"], "verification_status": status,
             "correspondence_status": identity, "reference_geometry": [{"bbox": [1, 1, 5, 5]}],
             "target_geometry": [{"bbox": [1, 1, 5, 5]}]}
    return event, items


class SemanticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ontology = load_ontology()
        if not cls.ontology.available:
            raise RuntimeError(cls.ontology.inventory)

    def test_schema_parsed_and_real_rules_called_but_not_invented(self):
        self.assertEqual(self.ontology.inventory["schema_version"], "0.5.1-opening-catalog-and-boxed-labels")
        self.assertFalse(self.ontology.inventory["rule_schema_iri_match"])
        event, evidence = fixture()
        originals = copy.deepcopy((event, evidence))
        record = interpret_events([event], evidence, self.ontology)[0]
        self.assertEqual((event, evidence), originals)
        self.assertEqual(record["ontology_status"], "PARTIAL")
        self.assertIsNone(record["room_name"])
        self.assertEqual(record["rule_trace"][0]["signature"], "VALID")
        self.assertEqual(record["rule_trace"][0]["status"], "DEFERRED")
        self.assertTrue(record["ontology_bindings"][-1]["term_uri"].startswith(self.ontology.inventory["schema_id"]))
        self.assertEqual(record["original_verification_status"], "REVIEW")

    def test_actual_relation_requires_own_frame_and_supporting_evidence(self):
        event, evidence = fixture()
        relation = {"kind": "LabelAssociation", "status": "OBSERVED", "frame_id": "REFERENCE",
                    "target_frame_id": "REFERENCE", "target_geometry_status": "OBSERVED",
                    "source_observation_id": "obs-REFERENCE", "target_observation_id": "space-1",
                    "method": "INTERIOR_SEED", "support_evidence_ids": ["relation"]}
        evidence.append({"evidence_id": "relation", "source_algorithm": "spatial",
                         "reference_frame_id": "REFERENCE", "target_frame_id": "TARGET",
                         "reference_geometry": {"status": "OBSERVED"},
                         "source_observation_ids": ["obs-REFERENCE", "space-1"],
                         "observations": {"observed_relation": relation}})
        record = interpret_event(event, build_index(evidence), self.ontology,
                                 relation_observations=(relation,))
        self.assertEqual(record["rule_trace"][0]["status"], "APPLIED")
        self.assertEqual(record["semantic_relations"][0]["relation_observation"], relation)
        self.assertIn("relation", record["source_evidence_ids"])
        self.assertIsNone(record["room_name"])
        self.assertEqual(interpret_events([event], evidence, self.ontology,
                                          relation_observations=(relation,))[0], record)
        source = {"observation_id": "obs-REFERENCE", "evidence_id": "raw-REFERENCE", "frame_id": "REFERENCE"}
        missing = run_relation_rule(self.ontology, "LabelAssociation", "TextRegion", "Space", source)
        self.assertEqual(missing["status"], "DEFERRED")
        invalid = run_relation_rule(self.ontology, "LabelAssociation", "Wall", "Door", source)
        self.assertEqual((invalid["signature"], invalid["status"]), ("INVALID", "CONFLICT"))
        with self.assertRaises(ValueError):
            interpret_event(event, build_index(evidence), self.ontology,
                            relation_observations=({**relation, "support_evidence_ids": ["unknown"]},))

    def test_unknown_codes_and_nontext_remain_observations_not_physical_types(self):
        event, evidence = fixture("ZZ/9", "..........")
        result = interpret_events([event], evidence, self.ontology)[0]
        self.assertEqual(result["ontology_status"], "UNMAPPED")
        self.assertIsNone(result["element_type"])
        self.assertEqual(result["semantic_change_type"], "UNKNOWN_CHANGE")
        self.assertIn("NON_TEXT_PATTERN_SUSPECTED", result["reason_codes"])
        self.assertEqual(result["after_semantic_state"]["observations"][0]["raw_text"], "..........")
        self.assertNotIn("..........", result["description_ko"])

    def test_glossary_is_a_candidate_not_an_actual_door_or_material(self):
        event, evidence = fixture("WD/2", "WD/1")
        result = interpret_events([event], evidence, self.ontology)[0]
        candidates = [b for b in result["ontology_bindings"] if b.get("kind") == "INITIAL_GLOSSARY_CODE_CANDIDATE"]
        self.assertEqual(len(candidates), 2)
        wood_door = next(candidate for candidate in candidates if candidate["code"] == "WD/1")
        self.assertTrue(wood_door["catalog_entry_uri"].endswith("CatalogEntry_WD_1"))
        self.assertEqual(wood_door["catalog_origin"], "USER_INITIAL_GLOSSARY")
        self.assertEqual(wood_door["type_number"], "1")
        self.assertEqual(wood_door["candidate_class_uri"], self.ontology.inventory["schema_id"] + "Door")
        designation = wood_door["type_designation_hypothesis"]
        self.assertEqual(designation["class_uri"],
                         self.ontology.inventory["schema_id"] + "TypeDesignationHypothesis")
        self.assertEqual(designation["observed_family"], "WD")
        self.assertEqual(designation["observed_type_number"], "1")
        self.assertEqual(designation["reading_state"], "COMPLETE")
        self.assertEqual(designation["designation_entry_uri"], wood_door["catalog_entry_uri"])
        self.assertIsNone(result["element_type"])
        self.assertEqual(result["semantic_change_type"], "UNKNOWN_CHANGE")
        self.assertIn("동일 대상 여부는 미검증", result["description_ko"])

    def test_direct_code_readings_join_event_geometry_without_becoming_a_confirmed_change(self):
        event, evidence = fixture("WD/2", "WD/1")
        event["reference_geometry"] = [{
            "frame_id": "REFERENCE", "status": "OBSERVED", "bbox": [1, 1, 5, 5],
        }]
        event["target_geometry"] = [{
            "frame_id": "TARGET", "status": "OBSERVED", "bbox": [1, 1, 5, 5],
        }]

        result = interpret_events([event], evidence, self.ontology)[0]

        self.assertEqual(result["before_value"], "WD/2")
        self.assertEqual(result["after_value"], "WD/1")
        self.assertEqual(result["semantic_change_type"], "UNKNOWN_CHANGE")
        self.assertIn("DIRECT_CODE_CANDIDATE_CONNECTED_TO_EVENT", result["reason_codes"])
        self.assertNotIn("SPATIALLY_COMPOSED_CODE_CANDIDATE", result["reason_codes"])

    def test_exact_codes_are_catalog_entries_in_the_ontology(self):
        from rdflib.namespace import RDFS

        codes = set(self.ontology.inventory["catalog_entry_codes"])
        self.assertEqual(codes, {row[0] for row in BASE_ELEMENT_CODES})
        graph, ns = self.ontology.graph, self.ontology.namespace
        wood_door = next(subject for subject, value in graph.subject_objects(ns.typeCode)
                         if str(value) == "WD/1")
        self.assertEqual(str(graph.value(wood_door, ns.entryTypeNumber)), "1")
        self.assertEqual(graph.value(wood_door, ns.entryFamily), ns.CodeFamily_WD)
        self.assertEqual(graph.value(wood_door, ns.inCatalog), ns.InitialOpeningGlossary)
        self.assertEqual(graph.value(ns.readingState, RDFS.domain), ns.TypeDesignationHypothesis)

    def test_code_interpretation_uses_ttl_entry_not_python_code_list(self):
        event, evidence = fixture(" wd / 1 ")
        with patch.object(self.ontology.vocabulary, "BASE_ELEMENT_CODES", ()):
            result = interpret_events([event], evidence, self.ontology)[0]
        candidate = next(binding for binding in result["ontology_bindings"]
                         if binding.get("kind") == "INITIAL_GLOSSARY_CODE_CANDIDATE")
        self.assertEqual(candidate["code"], "WD/1")
        self.assertTrue(candidate["catalog_entry_uri"].endswith("CatalogEntry_WD_1"))

    def test_boxed_space_label_is_not_a_room_boundary(self):
        from rdflib.namespace import RDFS

        graph, ns = self.ontology.graph, self.ontology.namespace
        self.assertIn((ns.BoxedSpaceLabelObservation, RDFS.subClassOf, ns.ObservationGroup), graph)
        self.assertIn((ns.LabelFrameObservation, RDFS.subClassOf, ns.PrimitiveObservation), graph)
        self.assertEqual(graph.value(ns.boxedLabelTextRegion, RDFS.range), ns.TextRegion)
        self.assertEqual(graph.value(ns.boxedLabelFrameObservation, RDFS.range), ns.LabelFrameObservation)
        self.assertEqual(graph.value(ns.boxedLabelTextRegion, RDFS.subPropertyOf), ns.memberObservation)
        self.assertEqual(graph.value(ns.boxedLabelFrameObservation, RDFS.subPropertyOf), ns.memberObservation)
        self.assertEqual(graph.value(ns.candidateSpaceTerm, RDFS.range), ns.SpaceTerm)
        comment = str(graph.value(ns.BoxedSpaceLabelObservation, RDFS.comment))
        self.assertIn("not a room boundary", comment)

    def test_split_code_candidates_connect_to_boxed_space_labels_without_claiming_change(self):
        event, evidence = fixture("2", "1")
        event["reference_geometry"] = [{
            "frame_id": "REFERENCE", "status": "OBSERVED", "bbox": [180, 112, 190, 122],
        }]
        event["target_geometry"] = [{
            "frame_id": "TARGET", "status": "OBSERVED", "bbox": [380, 112, 390, 122],
        }]
        for item in evidence:
            if item["evidence_id"] == "raw-REFERENCE":
                item["observations"]["raw_observation"]["native_bbox_xyxy_edge"] = [180, 112, 190, 122]
                item["observations"]["raw_observation"]["source_view_id"] = "full-roi"
            elif item["evidence_id"] == "raw-TARGET":
                item["observations"]["raw_observation"]["native_bbox_xyxy_edge"] = [380, 112, 390, 122]
                item["observations"]["raw_observation"]["source_view_id"] = "full-roi"

        def add_raw(role, observation_id, evidence_id, text, bbox):
            raw = {
                "observation_id": observation_id, "engine_id": "ppocrv5",
                "frame_role": role, "frame_id": role, "coordinate_id": role + ":native",
                "native_bbox_xyxy_edge": bbox, "raw_text": text, "source_view_id": "full-roi",
            }
            evidence.append({
                "evidence_id": evidence_id, "source_algorithm": "ppocrv5",
                "reference_frame_id": "REFERENCE", "target_frame_id": "TARGET",
                "source_observation_ids": [observation_id],
                "observations": {"raw_observation": raw},
            })

        add_raw("REFERENCE", "family-reference", "raw-family-reference", "WD", [180, 100, 190, 110])
        add_raw("TARGET", "family-target", "raw-family-target", "WD", [380, 100, 390, 110])
        add_raw("REFERENCE", "room-reference", "raw-room-reference", "침실3", [104, 103, 156, 121])
        add_raw("TARGET", "room-target", "raw-room-target", "침실3", [304, 103, 356, 121])
        label_frames = {
            "REFERENCE": [{
                "frame_role": "REFERENCE", "frame_id": "REFERENCE",
                "label_frame_observation_id": "reference-label-box", "bbox": [100, 100, 160, 124],
            }],
            "TARGET": [{
                "frame_role": "TARGET", "frame_id": "TARGET",
                "label_frame_observation_id": "target-label-box", "bbox": [300, 100, 360, 124],
            }],
        }

        record = interpret_events(
            [event], evidence, self.ontology, label_frames_by_role=label_frames,
        )[0]

        self.assertEqual(record["room_name"], "침실3")
        self.assertEqual(record["room_name_status"], "UNIQUE_NEAREST_BOXED_LABEL_CANDIDATE")
        self.assertEqual((record["before_value"], record["after_value"]), ("WD/2", "WD/1"))
        self.assertEqual(record["semantic_change_type"], "UNKNOWN_CHANGE")
        self.assertIn("침실3 인근의 문 코드 후보", record["description_ko"])
        self.assertIn("코드 변경 해석은 미확정입니다", record["description_ko"])
        self.assertEqual(record["composed_symbol_candidate"]["status"], "PAIRED_CANDIDATES")
        self.assertTrue(record["composed_symbol_candidate"]["code_reading_difference_candidate"])
        self.assertIn("raw-family-reference", record["source_evidence_ids"])
        self.assertIn("raw-room-reference", record["source_evidence_ids"])
        self.assertTrue(any(
            binding.get("mapping_status") == "PROXIMITY_TO_BOXED_LABEL_CANDIDATE_NOT_SPACE_MEMBERSHIP"
            for binding in record["ontology_bindings"]
        ))
        event["correspondence_status"] = "VERIFIED_SAME_OBJECT"
        supported_identity = interpret_events(
            [event], evidence, self.ontology, label_frames_by_role=label_frames,
        )[0]
        self.assertEqual(supported_identity["semantic_change_type"], "UNKNOWN_CHANGE")
        self.assertEqual(supported_identity["interpretation_status"], "PARTIAL")
        self.assertIn("동일 대상 대응은 확인되었지만", supported_identity["description_ko"])
        event["correspondence_status"] = "UNVERIFIED"

        for role, observation_id, evidence_id, text, bbox in (
                ("REFERENCE", "room-second-reference", "raw-room-second-reference",
                 "침실2", [214, 103, 266, 121]),
                ("TARGET", "room-second-target", "raw-room-second-target",
                 "침실2", [414, 103, 466, 121])):
            add_raw(role, observation_id, evidence_id, text, bbox)
        label_frames["REFERENCE"].append({
            "frame_role": "REFERENCE", "frame_id": "REFERENCE",
            "label_frame_observation_id": "reference-label-box-2", "bbox": [210, 100, 270, 124],
        })
        label_frames["TARGET"].append({
            "frame_role": "TARGET", "frame_id": "TARGET",
            "label_frame_observation_id": "target-label-box-2", "bbox": [410, 100, 470, 124],
        })
        ambiguous = interpret_events(
            [event], evidence, self.ontology, label_frames_by_role=label_frames,
        )[0]
        self.assertIsNone(ambiguous["room_name"])
        self.assertEqual(ambiguous["room_name_status"], "UNVERIFIED")
        self.assertNotIn("침실3 인근", ambiguous["description_ko"])

    def test_dimension_tokens_do_not_become_a_symbol_without_catalog_family_and_event_overlap(self):
        event, evidence = fixture("2.080", "2")
        event["reference_geometry"] = [{
            "frame_id": "REFERENCE", "status": "OBSERVED", "bbox": [1, 1, 5, 5],
        }]
        event["target_geometry"] = [{
            "frame_id": "TARGET", "status": "OBSERVED", "bbox": [1, 1, 5, 5],
        }]
        for item in evidence:
            if item["source_algorithm"] in ("ppocrv5", "ppocrv6"):
                item["observations"]["raw_observation"]["source_view_id"] = "full-roi"
        for role, observation_id, evidence_id in (
                ("REFERENCE", "unrelated-family-reference", "unrelated-family-evidence"),
                ("TARGET", "unrelated-family-target", "unrelated-family-evidence-target")):
            raw = {
                "observation_id": observation_id, "engine_id": "ppocrv5",
                "frame_role": role, "frame_id": role, "coordinate_id": role + ":native",
                "native_bbox_xyxy_edge": [100, 100, 110, 110], "raw_text": "WD",
                "source_view_id": "full-roi",
            }
            evidence.append({
                "evidence_id": evidence_id, "source_algorithm": "ppocrv5",
                "reference_frame_id": "REFERENCE", "target_frame_id": "TARGET",
                "source_observation_ids": [observation_id],
                "observations": {"raw_observation": raw},
            })

        record = interpret_events([event], evidence, self.ontology)[0]

        self.assertEqual((record["before_value"], record["after_value"]), ("2.080", "2"))
        self.assertEqual(record["composed_symbol_candidate"]["status"], "UNAVAILABLE")
        self.assertFalse(any(
            binding.get("kind") == "INITIAL_GLOSSARY_CODE_CANDIDATE"
            and binding.get("mapping_status") == "SPATIALLY_COMPOSED_CODE_CANDIDATE"
            for binding in record["ontology_bindings"]
        ))

    def test_verified_numeric_observation_has_no_invented_units(self):
        event, evidence = fixture("1,000", "950", identity="SAME_ENTITY_SUPPORTED")
        result = interpret_events([event], evidence, self.ontology)[0]
        self.assertEqual(result["semantic_change_type"], "NUMERIC_CHANGED")
        self.assertEqual(result["before_value"], "1000")
        self.assertEqual(result["before_semantic_state"]["observations"][0]["raw_text"], "1,000")
        self.assertNotIn("mm", result["description_ko"])
        self.assertIn("미검증", result["description_ko"])
        self.assertIsNone(result["room_name"])

    def test_conflicts_and_statuses_preserve_evidence_without_asserting_change(self):
        event, evidence = fixture("123", "124")
        _, extra_items = fixture("125")
        extra_raw = extra_items[0]
        extra_raw["evidence_id"] = "raw-extra"
        extra_raw["source_observation_ids"] = ["obs-extra"]
        extra_raw["observations"]["raw_observation"]["observation_id"] = "obs-extra"
        evidence.append(extra_raw)
        evidence[-2]["source_observation_ids"].append("obs-extra")
        result = interpret_events([event], evidence, self.ontology)[0]
        self.assertIsNone(result["before_value"])
        self.assertIn("READING_CONFLICT", result["reason_codes"])
        self.assertEqual(result["semantic_change_type"], "UNKNOWN_CHANGE")
        for status, phrase in (("CONFIRMED", "변경은 확인"), ("EXCLUDED", "제외"),
                               ("NOT_COMPARABLE", "비교할 수 없습니다")):
            event["verification_status"] = status
            result = interpret_events([event], evidence, self.ontology)[0]
            self.assertIn(phrase, result["description_ko"])
            self.assertEqual(result["original_verification_status"], status)

    def test_missing_ontology_is_explicit_fallback_and_deterministic(self):
        with tempfile.TemporaryDirectory() as temp:
            ontology = load_ontology(Path(temp) / "missing.ttl")
        event, evidence = fixture("unregistered")
        originals = copy.deepcopy((event, evidence))
        first = interpret_events([event], evidence, ontology)
        self.assertEqual(first, interpret_events([event], evidence, ontology))
        self.assertEqual(first[0]["ontology_status"], "UNAVAILABLE")
        self.assertTrue(first[0]["ontology_error"])
        self.assertEqual((event, evidence), originals)
        self.assertEqual(first[0]["source_observation_ids"], ["obs-REFERENCE"])

    def test_aligned_reread_retains_comparison_frame_and_is_not_a_detection(self):
        event, evidence = fixture(None, None)
        evidence.append({
            "evidence_id": "crop", "source_algorithm": "PP_REOBSERVATION",
            "source_observation_ids": ["text"], "transform_id": "ref-to-target",
            "comparison_geometry": {"frame_id": "TARGET", "coordinate_id": "TARGET:native",
                                    "bbox": [1, 2, 3, 4]},
            "observations": {"input_role": "REFERENCE_ALIGNED", "engine": "ppocrv5",
                             "recognition": {"raw_text": "42"}},
        })
        result = interpret_events([event], evidence, self.ontology)[0]
        reading = result["before_semantic_state"]["observations"][0]
        self.assertEqual(reading["frame_id"], "REFERENCE")
        self.assertEqual(reading["geometry"]["frame_id"], "TARGET")
        self.assertEqual(reading["geometry"]["transform_id"], "ref-to-target")
        self.assertEqual(result["before_semantic_state"]["status"], "CROP_RECOGNITION_ONLY")
        self.assertIsNone(result["before_value"])
        self.assertIn("RECOGNITION_INPUT_CROP_NOT_DETECTION", result["reason_codes"])


if __name__ == "__main__":
    unittest.main()
