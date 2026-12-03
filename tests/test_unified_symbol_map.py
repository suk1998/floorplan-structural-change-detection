from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from comparison_validation.build_unified_symbol_maps import (
    CIRCULAR, DRAWINGS, SPATIAL, run, verify_preservation,
)
from floorplan_change.unified_symbol_map import (
    COLORS_BGR, build_unified_symbol_map, draw_review_candidates,
)


PRIVATE_MAPS_AVAILABLE = any(SPATIAL.glob("84*.json"))
PRIVATE_MAPS_REASON = "Private per-observation source maps are not distributed."


def sources(name="84a-reference"):
    spatial = json.loads((SPATIAL / f"{name}.json").read_text(encoding="utf-8"))
    circular = json.loads((CIRCULAR / name / "circular_symbol_map.json").read_text(encoding="utf-8"))
    return spatial, circular


class UnifiedSymbolMapTests(unittest.TestCase):
    @unittest.skipUnless(PRIVATE_MAPS_AVAILABLE, PRIVATE_MAPS_REASON)
    def test_six_maps_preserve_all_sources_candidates_and_derived_geometry(self):
        counts = Counter()
        unknown, missing_primary = 0, 0
        frame_ids, observation_ids = set(), set()
        for name in DRAWINGS:
            with self.subTest(drawing=name):
                spatial, circular = sources(name)
                before = deepcopy((spatial, circular))
                result = build_unified_symbol_map(spatial, circular)
                self.assertEqual((spatial, circular), before)
                verify_preservation(result, spatial, circular)
                frame_ids.add(result["frame"]["frame_id"])
                counts.update(result["counts"])
                matrix = np.array(result["frame"]["pdf_metadata"]["native_to_page"]["matrix"])
                space_matches = {m["label_frame_observation_id"]: m for m in spatial["matches"]}
                circles = {s["symbol_observation_id"]: s for s in circular["symbols"]}
                for o in result["observations"]:
                    self.assertEqual(o["frame_id"], result["frame"]["frame_id"])
                    self.assertNotIn(o["observation_id"], observation_ids)
                    observation_ids.add(o["observation_id"])
                    n, p = (o["geometry"][k] for k in ("native", "pdf_page"))
                    x1, y1, x2, y2 = n["bbox"]
                    self.assertEqual(n["center"], [(x1+x2)/2, (y1+y2)/2])
                    self.assertEqual([n["width"], n["height"]], [x2-x1, y2-y1])
                    point = matrix @ [*n["center"], 1]
                    np.testing.assert_allclose(p["center"], point[:2])
                    self.assertFalse(o["geometry"]["property_basis"]["physical_object_dimensions"])
                    if o["kind"] == "SPACE_NAME":
                        original = space_matches[o["observation_id"]]
                        self.assertEqual(o["candidate"], original["canonical_space_candidate"])
                        self.assertIsNone(n["radius"])
                        self.assertIsNone(p["radius"])
                        self.assertEqual(o["review_candidate"], original["status"] == "REVIEW_CANDIDATE")
                    else:
                        original = circles[o["observation_id"]]
                        self.assertEqual(o["candidate"], original["code_candidate"])
                        self.assertEqual(n["radius"], original["location"]["radius_native_px"])
                        self.assertEqual(p["radius"], original["location"]["pdf_page"]["radius_points"])
                        unknown += (o["ontology_candidate"] or {}).get("status") == "NOT_IN_EXISTING_CATALOG"
                        missing_primary += original["identification"]["primary"]["status"] == "NO_COMPLETE_COMPONENT_PAIR"
                    self.assertEqual(o["status"], original["status"])
                self.assertFalse(result["catalog_link_is_recognition_confirmation"])
        self.assertEqual(len(frame_ids), 6)
        self.assertEqual(len(observation_ids), 530)
        self.assertEqual(dict(counts), {
            "observations": 530, "space_observations": 266, "circular_observations": 264,
            "space_review_candidates": 83, "circular_review_candidates": 108,
            "other_observations": 339,
        })
        self.assertEqual((unknown, missing_primary), (2, 138))

    @unittest.skipUnless(PRIVATE_MAPS_AVAILABLE, PRIVATE_MAPS_REASON)
    def test_output_is_detached_and_source_pointers_are_checked(self):
        spatial, circular = sources()
        result = build_unified_symbol_map(spatial, circular)
        result["source_maps"]["spatial"]["matches"][0]["status"] = "CHANGED"
        self.assertNotEqual(result["source_maps"]["spatial"], spatial)
        with self.assertRaisesRegex(ValueError, "original source"):
            verify_preservation(result, spatial, circular)
        result = build_unified_symbol_map(spatial, circular)
        result["observations"][0]["source"]["observation_pointer"] = "/matches/1"
        with self.assertRaisesRegex(ValueError, "different observation"):
            verify_preservation(result, spatial, circular)

    @unittest.skipUnless(PRIVATE_MAPS_AVAILABLE, PRIVATE_MAPS_REASON)
    def test_different_drawings_metadata_and_ontology_provenance_are_rejected(self):
        spatial, circular = sources()
        _, other = sources("84a-target")
        with self.assertRaisesRegex(ValueError, "frame identity"):
            build_unified_symbol_map(spatial, other)
        for key in ("frame_id", "source_sha256", "page_index", "native_coordinate_id"):
            with self.subTest(key=key):
                changed = deepcopy(circular)
                changed["frame"][key] = "OTHER"
                with self.assertRaisesRegex(ValueError, "frame identity"):
                    build_unified_symbol_map(spatial, changed)
        changed = deepcopy(circular)
        changed["ontology_provenance"]["schema_iri"] = "https://example.org/other#"
        with self.assertRaisesRegex(ValueError, "ontology provenance"):
            build_unified_symbol_map(spatial, changed)
        del changed["ontology_provenance"]
        with self.assertRaises(KeyError):
            build_unified_symbol_map(spatial, changed)

    @unittest.skipUnless(PRIVATE_MAPS_AVAILABLE, PRIVATE_MAPS_REASON)
    def test_identical_but_invalid_coordinate_metadata_is_rejected(self):
        for mutation in ("inverse", "endpoint", "coordinate_owner"):
            with self.subTest(mutation=mutation):
                spatial, circular = sources()
                frame = spatial["spatial_symbol_map"]["frame"]
                pdf = frame["pdf_metadata"]
                if mutation == "inverse":
                    pdf["native_to_page"]["matrix"][0][2] += 1
                elif mutation == "endpoint":
                    pdf["native_to_page"]["destination_frame_id"] = "OTHER"
                else:
                    pdf["coordinate_frames"][0]["frame_id"] = "OTHER"
                circular["frame"] = deepcopy(frame)
                with self.assertRaises(ValueError):
                    build_unified_symbol_map(spatial, circular)

    @unittest.skipUnless(PRIVATE_MAPS_AVAILABLE, PRIVATE_MAPS_REASON)
    def test_foreign_duplicate_or_missing_observations_are_rejected(self):
        for mutation in ("match_owner", "evidence_owner", "duplicate_observation",
                         "missing_unresolved", "duplicate_symbol", "circular_match_owner"):
            with self.subTest(mutation=mutation):
                spatial, circular = sources()
                if mutation == "match_owner":
                    spatial["matches"][0]["frame_id"] = "OTHER"
                elif mutation == "evidence_owner":
                    spatial["matches"][0]["source_observation"]["coordinate_id"] = "OTHER"
                elif mutation == "duplicate_observation":
                    spatial["matches"].append(deepcopy(spatial["matches"][0]))
                elif mutation == "missing_unresolved":
                    spatial["spatial_symbol_map"]["unresolved_observations"].pop()
                elif mutation == "duplicate_symbol":
                    spatial["spatial_symbol_map"]["symbols"][0]["symbol_id"] = circular["symbols"][0]["symbol_id"]
                else:
                    circular["symbols"][0]["matching_observations"]["full_frame"]["frame_id"] = "OTHER"
                with self.assertRaises(ValueError):
                    build_unified_symbol_map(spatial, circular)

    @unittest.skipUnless(PRIVATE_MAPS_AVAILABLE, PRIVATE_MAPS_REASON)
    def test_inconsistent_native_pdf_and_radius_geometry_is_rejected(self):
        for mutation in ("center", "page_polygon", "page_transform", "radius", "nonfinite"):
            with self.subTest(mutation=mutation):
                spatial, circular = sources()
                loc = spatial["spatial_symbol_map"]["symbols"][0]["location"]
                if mutation == "center":
                    loc["center_native"][0] += 1
                elif mutation == "page_polygon":
                    loc["pdf_page_polygon"][0][0] += 1
                elif mutation == "page_transform":
                    loc["native_to_page_transform_id"] = "OTHER"
                else:
                    circle = circular["symbols"][0]
                    circle["location"]["radius_native_px"] = -1 if mutation == "radius" else float("nan")
                    for m in circle["matching_observations"].values():
                        m["geometry"]["radius_native_px"] = circle["location"]["radius_native_px"]
                with self.assertRaises(ValueError):
                    build_unified_symbol_map(spatial, circular)

    def test_overlay_colors_candidates_only_and_leaves_original_pixels_unchanged(self):
        image = np.full((100, 100, 3), 255, np.uint8)
        def observation(kind, bbox, center, radius, review):
            return {"kind": kind, "review_candidate": review, "visualization_marker": "1",
                    "geometry": {"native": {"bbox": bbox, "center": center, "radius": radius}}}
        data = {"frame": {"width": 100, "height": 100}, "observations": [
            observation("SPACE_NAME", [10, 60, 30, 80], [20, 70], None, True),
            observation("CIRCULAR_CODE", [50, 60, 70, 80], [60, 70], 10, True),
            observation("SPACE_NAME", [85, 85, 95, 95], [90, 90], None, False),
        ]}
        overlay = draw_review_candidates(image, data)
        np.testing.assert_array_equal(overlay[60, 10], COLORS_BGR["SPACE_NAME"])
        np.testing.assert_array_equal(overlay[70, 70], COLORS_BGR["CIRCULAR_CODE"])
        self.assertTrue(np.all(overlay[85:96, 85:96] == 255))
        self.assertTrue(np.all(image == 255))
        with self.assertRaises(ValueError):
            draw_review_candidates(image[:99], data)

    def test_existing_export_directory_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                run(Path(directory))


if __name__ == "__main__":
    unittest.main()
