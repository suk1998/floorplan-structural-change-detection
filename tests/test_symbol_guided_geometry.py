from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from backend.geometry.space_grounding_geometry import fit_arc
from floorplan_change.symbol_guided_geometry import (
    analyze_anchor, bounds, curve_line_contacts, curve_nearest, line_relations,
    segment_nearest,
)
from comparison_validation import run_symbol_guided_geometry as runner


def line(identifier, a, b, eligible=True):
    return {"id": identifier, "path_id": identifier+":path", "kind": "l",
            "segments_native": [[a, b]], "control_native": None,
            "bbox_native": bounds([a, b]), "candidate_support_eligible": eligible}


def curve(identifier, control):
    return {"id": identifier, "path_id": identifier+":path", "kind": "c",
            "segments_native": [], "control_native": control,
            "bbox_native": bounds(control), "candidate_support_eligible": True,
            "arc_fit": fit_arc(control)}


def anchor(center=(20, -20)):
    return {"frame_id": "drawing", "kind": "CIRCULAR_CODE", "review_candidate": True,
            "observation_id": "observation", "symbol_id": "symbol", "candidate": "SD/1",
            "ontology_candidate": {"catalog_entry_iri": None},
            "geometry": {"native": {"center": list(center), "radius": 10}}}


class SymbolGuidedGeometryTests(unittest.TestCase):
    def test_exact_segment_and_cubic_minimum_distances_not_bbox_distance(self):
        distance, point = segment_nearest([3, 4], [0, 0], [8, 0])
        self.assertEqual((distance, point), (4., [3., 0.]))
        distance, point = curve_nearest([.25, 2], [[0, 0], [1/3, 0], [2/3, 0], [1, 0]])
        self.assertAlmostEqual(distance, 2)
        np.testing.assert_allclose(point, [.25, 0])
        k = 4*(math.sqrt(2)-1)/3
        distance, point = curve_nearest([2, 0], [[1, 0], [1, k], [k, 1], [0, 1]])
        self.assertAlmostEqual(distance, 1)
        np.testing.assert_allclose(point, [1, 0], atol=1e-7)

    def test_door_and_parallel_possibilities_survive_wrong_code_and_rotation(self):
        k = 4*(math.sqrt(2)-1)/3
        primitives = [
            curve("arc", [[40, 0], [40, 40*k], [40*k, 40], [0, 40]]),
            line("leaf", [0, 0], [40, 0]),
            line("track1", [-10, -50], [50, -50]),
            line("track2", [-10, -44], [50, -44]),
        ]
        vectors = {"frame": {"frame_id": "drawing"}, "primitives": {p["id"]: p for p in primitives}}
        a = anchor()
        before = deepcopy((a, vectors))
        result = analyze_anchor(a, vectors)
        self.assertEqual((a, vectors), before)
        motifs = {c["motif"] for c in result["ranges"][-1]["candidates"]}
        self.assertIn("ARC_AND_RADIAL_LEAF", motifs)
        self.assertIn("PARALLEL_TRACK_OR_GRILLE_BUNDLE", motifs)
        self.assertTrue(all(c["grounded_opening_id"] is None for c in result["ranges"][-1]["candidates"]))
        changed = deepcopy(a)
        changed["candidate"] = "UNKNOWN/999"
        changed["ontology_candidate"] = None
        self.assertEqual(analyze_anchor(changed, vectors)["ranges"], result["ranges"])
        angle = math.radians(37)
        matrix = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        def rotate(points):
            return (np.asarray(points)@matrix.T+[100, 100]).tolist()
        rotated = []
        for p in primitives:
            rotated.append(curve(p["id"], rotate(p["control_native"])) if p["kind"] == "c" else
                           line(p["id"], *rotate(p["segments_native"][0])))
        changed = deepcopy(a)
        changed["geometry"]["native"]["center"] = rotate([a["geometry"]["native"]["center"]])[0]
        result_rotated = analyze_anchor(changed, {"frame": vectors["frame"], "primitives": {p["id"]: p for p in rotated}})
        self.assertEqual({c["geometry_id"] for c in result_rotated["ranges"][-1]["candidates"]},
                         {c["geometry_id"] for c in result["ranges"][-1]["candidates"]})

    def test_range_membership_uses_intersecting_geometry_not_center_or_bbox_diagonal(self):
        a = anchor((0, 0))
        p = line("long", [-1000, 10], [1000, 10])
        v = {"frame": {"frame_id": "drawing"}, "primitives": {"long": p}}
        result = analyze_anchor(a, v)
        self.assertTrue(all(r["element_ids"] == ["long"] for r in result["ranges"]))
        self.assertTrue(all(r["candidate_status"] == "NO_CANDIDATE" for r in result["ranges"]))
        self.assertEqual(p["segments_native"], [[[-1000, 10], [1000, 10]]])

    def test_annotation_elements_remain_observations_without_supporting_candidates(self):
        a = anchor((0, 0))
        p = line("glyph", [-20, 10], [20, 10], eligible=False)
        v = {"frame": {"frame_id": "drawing"}, "primitives": {"glyph": p}}
        for r in analyze_anchor(a, v)["ranges"]:
            self.assertEqual(r["element_ids"], ["glyph"])
            self.assertEqual(r["annotation_or_nonstroked_elements"], 1)
            self.assertFalse(r["candidates"])

    def test_curve_endpoint_near_roi_is_not_lost_by_its_distant_bbox_diagonal(self):
        a = anchor((2000, 0))
        p = curve("wide", [[0, 0], [0, 2000], [2000, 2000], [2000, 0]])
        v = {"frame": {"frame_id": "drawing"}, "primitives": {"wide": p}}
        self.assertTrue(all(r["element_ids"] == ["wide"] for r in analyze_anchor(a, v)["ranges"]))

    def test_intersection_gaps_and_curve_endpoint_tangency(self):
        def measured(identifier, points):
            d = np.asarray(points[1])-points[0]
            return {"id": identifier, "points": points, "length_native_px": float(np.linalg.norm(d)),
                    "direction_degrees_mod_180": float(math.degrees(math.atan2(d[1], d[0])) % 180)}
        lines = [measured("horizontal", [[-10, 0], [10, 0]]),
                 measured("vertical", [[0, -10], [0, 10]])]
        relations = line_relations(lines, np.array([0, 0]), 20, 10)
        self.assertEqual(relations["contacts"][0]["kind"], "INTERSECTION")
        self.assertEqual(relations["contacts"][0]["gap_native_px"], 0)
        k = 4*(math.sqrt(2)-1)/3
        c = curve("curve", [[1, 0], [1, k], [k, 1], [0, 1]])
        contacts = curve_line_contacts(c, [measured("tangent", [[-2, 1], [2, 1]])], np.array([0, 0]), 3)
        self.assertTrue(any(c["kind"] == "TANGENCY" for c in contacts))

    def test_wrong_frame_and_invalid_radius_are_explicit_errors(self):
        a = anchor()
        with self.assertRaises(ValueError):
            analyze_anchor(a, {"frame": {"frame_id": "OTHER"}, "primitives": {}})
        a["geometry"]["native"]["radius"] = float("nan")
        with self.assertRaises(ValueError):
            analyze_anchor(a, {"frame": {"frame_id": "drawing"}, "primitives": {}})


class VisualReviewFinalizationTests(unittest.TestCase):
    def fixture(self, root):
        output = root / "output"
        output.mkdir()
        module = root / "floorplan_change" / "symbol_guided_geometry.py"
        module.parent.mkdir()
        module.write_text("unchanged", encoding="utf-8")
        (output / "rule.json").write_text("{}", encoding="utf-8")
        (output / "summary.json").write_text("{}", encoding="utf-8")
        review = {
            "scope": "MANUAL_8R_SUPPORT_INSPECTION_NOT_OBJECT_GROUND_TRUTH_OR_ANCHOR_ASSOCIATION",
            "rule_sha256": runner._sha(output / "rule.json"),
            "geometry_module_sha256": runner._sha(module),
            "some_target_like_support_visible_in_all_36_8r_panels": True,
            "full_actual_object_membership": "NOT_ESTABLISHED",
            "anchor_to_actual_object_association": "NOT_VERIFIED",
            "drawings": {},
        }
        rows = []
        for drawing in ("84a-reference", "84a-target"):
            source = root / "unified" / drawing / "unified_symbol_map.json"
            source.parent.mkdir(parents=True)
            source.write_text("{}", encoding="utf-8")
            folder = output / drawing
            folder.mkdir()
            anchors = []
            for i in range(18):
                oid = drawing+str(i)
                anchors.append({
                    "anchor": {"visualization_marker": f"C{i}", "observation_id": oid,
                               "symbol_id": oid+":symbol", "candidate": "SD/1"},
                    "ranges": [{"radius_multiplier": m, "element_ids": [], "candidates": []}
                               for m in (2, 4, 8)],
                })
                rows.extend({"drawing": drawing, "observation_id": oid, "radius_multiplier": m,
                             "visual_review": "PENDING"} for m in (2, 4, 8))
            geometry = folder / "geometry_parsing.json"
            geometry.write_text(json.dumps({"anchors": anchors}), encoding="utf-8")
            for i in range(1, 6):
                (folder / f"review-sheet-{i}.png").write_bytes(b"fixture")
            review["drawings"][drawing] = {
                "unified_sha256": runner._sha(source),
                "geometry_result_sha256": runner._sha(geometry),
                "reviewed_contact_sheets": [1, 2, 3, 4, 5],
                "reviewed_contact_sheets_sha256": {
                    f"review-sheet-{i}.png": runner._sha(folder / f"review-sheet-{i}.png")
                    for i in range(1, 6)},
                "anchors": {f"C{i}": {"support": "FRAME_PARTIAL", "notes_ko": "partial only"}
                            for i in range(18)},
            }
        with (output / "range_summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        verification = {"status": "COMPUTED_VISUAL_REVIEW_PENDING",
                        "protected_sha256": {str(module): runner._sha(module)},
                        "result_sha256": {str(p.relative_to(output)): runner._sha(p)
                                          for p in output.rglob("*") if p.is_file()}}
        (output / "verification.json").write_text(json.dumps(verification), encoding="utf-8")
        review_path = root / "review.json"
        review_path.write_text(json.dumps(review), encoding="utf-8")
        return output, review_path, review

    def test_finalization_preserves_geometry_and_separates_reviewed_and_unreviewed_ranges(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, path, _ = self.fixture(root)
            geometry = output / "84a-target" / "geometry_parsing.json"
            digest = runner._sha(geometry)
            with patch.multiple(runner, ROOT=root, UNIFIED=root / "unified"):
                runner.finalize_visual_review(output, path)
                runner.finalize_visual_review(output, path)
            self.assertEqual(runner._sha(geometry), digest)
            with (output / "range_summary.csv").open(encoding="utf-8-sig") as file:
                ranges = list(csv.DictReader(file))
            self.assertEqual(sum(r["visual_review"].startswith("MANUAL_8R") for r in ranges), 36)
            self.assertEqual(sum(r["visual_review"] == "NOT_INDIVIDUALLY_VISUALLY_ADJUDICATED"
                                 for r in ranges), 72)
            self.assertEqual(json.loads((output / "summary.json").read_text())[
                "full_actual_object_membership"], "NOT_ESTABLISHED")

    def test_incomplete_or_wrong_result_review_is_rejected_without_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, path, original = self.fixture(root)
            for fault, message in (("hash", "does not match"), ("coverage", "18 anchors"),
                                   ("sheets", "all five"), ("image", "changed contact sheet")):
                with self.subTest(fault=fault):
                    review = deepcopy(original)
                    drawing = review["drawings"]["84a-target"]
                    if fault == "hash":
                        drawing["geometry_result_sha256"] = "0"*64
                    elif fault == "coverage":
                        del drawing["anchors"]["C0"]
                    elif fault == "sheets":
                        drawing["reviewed_contact_sheets"] = []
                    else:
                        drawing["reviewed_contact_sheets_sha256"]["review-sheet-1.png"] = "0"*64
                    path.write_text(json.dumps(review), encoding="utf-8")
                    with patch.multiple(runner, ROOT=root, UNIFIED=root / "unified"):
                        with self.assertRaisesRegex(ValueError, message):
                            runner.finalize_visual_review(output, path)
                    self.assertFalse((output / "anchor_review.csv").exists())


if __name__ == "__main__":
    unittest.main()
