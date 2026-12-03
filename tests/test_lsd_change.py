"""Focused tests for the experimental LSD-only comparison path."""
import unittest

import cv2
import numpy as np

from floorplan_change.contracts import AlignmentResult, CoordinateTransform
from floorplan_change.coordinates import invert_transform, transform_mask
from floorplan_change.lsd_change import (
    LSDSettings,
    extract_lsd_observations,
    pair_lsd_fragments,
    run_lsd_comparison,
)
from floorplan_change.roi import roi_mask
from floorplan_change.ui.pdf_loader import load_frame_bytes


def _fragment(evidence_id, start, end):
    points = np.asarray([start, end], dtype=np.float64)
    delta = points[1] - points[0]
    return {
        "evidence_id": evidence_id,
        "coordinate_id": "target:native",
        "points_target_edge": points.tolist(),
        "length_px": float(np.linalg.norm(delta)),
        "direction_degrees_mod_180": (
            float(np.degrees(np.arctan2(delta[1], delta[0])) % 180.)),
        "transform_id": "ref-to-target",
    }


def _alignment(reference, target, matrix, requested):
    reference_coordinate = reference.native_coordinate
    target_coordinate = target.native_coordinate
    forward = CoordinateTransform(
        "ref-to-target", reference_coordinate, target_coordinate,
        np.asarray(matrix, dtype=np.float64), "test_transform")
    inverse = invert_transform(forward)
    support = transform_mask(
        np.ones(reference.image.shape[:2], dtype=bool), forward)
    comparable = requested & support
    uncompared = requested & ~comparable
    status = "SUCCESS" if np.array_equal(comparable, requested) else "PARTIAL"
    ratio = float(np.count_nonzero(comparable) / np.count_nonzero(requested))
    return AlignmentResult(
        reference.frame_id, target.frame_id, target_coordinate.coordinate_id,
        forward, inverse, "test_transform", "TEST_EVIDENCE", status, "VERIFIED",
        {}, {}, requested.copy(), support, support.copy(), comparable,
        uncompared, ratio, reference.image.copy(), target.image.copy(),
    )


class LSDPairingTests(unittest.TestCase):
    def test_addition_and_deletion_are_review_candidates(self):
        target_line = _fragment("target-1", (10, 20), (90, 20))
        additions, _ = pair_lsd_fragments([], [target_line], 10000)
        removals, _ = pair_lsd_fragments([target_line], [], 10000)
        self.assertEqual([item["relation_hypothesis"] for item in additions],
                         ["ADDED_CANDIDATE"])
        self.assertEqual([item["relation_hypothesis"] for item in removals],
                         ["REMOVED_CANDIDATE"])
        self.assertTrue(all(item["status"] == "REVIEW" for item in additions + removals))

    def test_shifted_line_is_preserved_as_moved_candidate(self):
        reference = _fragment("ref-1", (10, 20), (90, 20))
        target = _fragment("target-1", (10, 28), (90, 28))
        candidates, associations = pair_lsd_fragments([reference], [target], 40000)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["relation_hypothesis"], "MOVED")
        self.assertEqual(associations[0]["status"], "CHANGE_CANDIDATE")
        self.assertAlmostEqual(
            associations[0]["measurements"]["center_displacement_px"], 8.)

    def test_length_and_direction_changes_are_measured_without_angle_gate(self):
        reference = _fragment("ref-1", (10, 50), (90, 50))
        longer = _fragment("target-longer", (10, 50), (120, 50))
        candidates, _ = pair_lsd_fragments([reference], [longer], 10000)
        self.assertIn("LENGTH_CHANGED", candidates[0]["relation_hypothesis"])

        vertical = _fragment("target-vertical", (50, 10), (50, 90))
        candidates, _ = pair_lsd_fragments([reference], [vertical], 10000)
        self.assertIn("DIRECTION_CHANGED", candidates[0]["relation_hypothesis"])

    def test_segment_split_or_merge_is_not_called_add_or_remove(self):
        reference = [_fragment("ref-1", (10, 20), (110, 20))]
        split = [
            _fragment("target-1", (10, 20), (60, 20)),
            _fragment("target-2", (60, 20), (110, 20)),
        ]
        candidates, _ = pair_lsd_fragments(reference, split, 10000)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(
            candidates[0]["relation_hypothesis"],
            "SPLIT_MERGE_OR_ASSOCIATION_AMBIGUOUS")
        self.assertEqual(candidates[0]["status"], "REVIEW")

    def test_exact_same_input_has_no_lsd_candidates(self):
        image = np.full((120, 160, 3), 255, np.uint8)
        cv2.line(image, (20, 40), (120, 40), (0, 0, 0), 1)
        ref = load_frame_bytes(
            cv2.imencode(".png", image)[1].tobytes(), "ref.png", "REFERENCE")
        target = load_frame_bytes(
            cv2.imencode(".png", image)[1].tobytes(), "target.png", "TARGET")
        requested = roi_mask(image.shape, roi=(.05, .05, .95, .95)) > 0
        alignment = _alignment(ref, target, np.eye(3), requested)
        result = run_lsd_comparison(ref, target, alignment)
        self.assertEqual(result["path_run"]["candidate_status"], "NONE")
        self.assertEqual(result["candidates"], [])
        self.assertEqual(result["path_run"]["execution_status"], "SUCCEEDED")

    def test_reference_projection_uses_pixel_edge_transform(self):
        reference_image = np.full((120, 160, 3), 255, np.uint8)
        cv2.line(reference_image, (20, 40), (100, 40), (0, 0, 0), 1)
        matrix = np.asarray([[1., 0., 10.], [0., 1., 0.], [0., 0., 1.]])
        target_image = cv2.warpAffine(
            reference_image, matrix[:2], (160, 120), borderValue=(255, 255, 255))
        ref = load_frame_bytes(
            cv2.imencode(".png", reference_image)[1].tobytes(), "ref.png", "REFERENCE")
        target = load_frame_bytes(
            cv2.imencode(".png", target_image)[1].tobytes(), "target.png", "TARGET")
        requested = roi_mask(target_image.shape, roi=(.05, .05, .9, .95)) > 0
        alignment = _alignment(ref, target, matrix, requested)
        result = run_lsd_comparison(ref, target, alignment)
        observation = result["reference_observations"][0]
        native = np.asarray(observation["points_native_edge"])
        projected = np.asarray(observation["projected_location"]["points_target_edge"])
        np.testing.assert_allclose(projected, native + [10., 0.], atol=1e-9)
        self.assertEqual(
            observation["projected_location"]["coordinate_id"],
            target.native_coordinate.coordinate_id)

    def test_partial_coverage_is_separate_from_raster_comparable_mask(self):
        image = np.full((80, 100, 3), 255, np.uint8)
        cv2.line(image, (5, 40), (95, 40), (0, 0, 0), 1)
        ref = load_frame_bytes(
            cv2.imencode(".png", image)[1].tobytes(), "ref.png", "REFERENCE")
        target = load_frame_bytes(
            cv2.imencode(".png", image)[1].tobytes(), "target.png", "TARGET")
        requested = roi_mask(image.shape, roi=(.1, .1, .9, .9)) > 0
        matrix = np.asarray([[1., 0., 25.], [0., 1., 0.], [0., 0., 1.]])
        alignment = _alignment(ref, target, matrix, requested)
        result = run_lsd_comparison(ref, target, alignment)
        self.assertEqual(result["path_run"]["comparison_status"], "PARTIALLY_COMPARABLE")
        self.assertFalse(result["path_run"]["coverage"]["used_raster_comparable_mask"])
        self.assertLess(result["path_run"]["coverage"]["ratio"], 1.)
        self.assertGreater(result["path_run"]["coverage"]["valid_pair_pixels"], 0)

    def test_failed_alignment_marks_candidates_not_evaluated(self):
        image = np.full((80, 100, 3), 255, np.uint8)
        ref = load_frame_bytes(
            cv2.imencode(".png", image)[1].tobytes(), "ref.png", "REFERENCE")
        target = load_frame_bytes(
            cv2.imencode(".png", image)[1].tobytes(), "target.png", "TARGET")
        requested = roi_mask(image.shape, roi=(.1, .1, .9, .9)) > 0
        empty = np.zeros(image.shape[:2], dtype=bool)
        failure = AlignmentResult(
            ref.frame_id, target.frame_id, target.native_coordinate.coordinate_id,
            None, None, "test_transform", "NO_RELIABLE_TRANSFORM",
            "FAILED", "FAILED", {}, {}, requested, empty, empty, empty,
            requested, 0., None, target.image, ("ALIGNMENT_FAILED",))
        result = run_lsd_comparison(ref, target, failure)
        self.assertEqual(result["path_run"]["execution_status"], "NOT_RUN")
        self.assertEqual(result["path_run"]["comparison_status"], "NOT_COMPARABLE")
        self.assertEqual(result["path_run"]["candidate_status"], "NOT_EVALUATED")
        self.assertEqual(result["candidates"], [])

    def test_lsd_observations_are_deterministic_and_keep_all_lengths(self):
        image = np.full((100, 120, 3), 255, np.uint8)
        cv2.line(image, (10, 20), (110, 20), (0, 0, 0), 1)
        first = extract_lsd_observations(image, "TARGET", "frame", "coord", "hash")
        second = extract_lsd_observations(image, "TARGET", "frame", "coord", "hash")
        self.assertEqual(first, second)
        self.assertTrue(first)
        self.assertTrue(all(item["length_native_px"] > 0 for item in first))
        self.assertTrue(all(item["geometry_type"] == "LINE_SEGMENT" for item in first))


if __name__ == "__main__":
    unittest.main()
