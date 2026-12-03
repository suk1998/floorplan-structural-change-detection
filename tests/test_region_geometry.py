"""Focused tests for independent contour and region change observations."""
import unittest

import cv2
import numpy as np

from floorplan_change.contracts import AlignmentResult, CoordinateTransform
from floorplan_change.coordinates import invert_transform, transform_mask
from floorplan_change.region_geometry import (
    GeometrySettings,
    compare_geometry_shapes,
    extract_geometry_observations,
    run_geometry_comparison,
)
from floorplan_change.roi import roi_mask
from floorplan_change.ui.pdf_loader import load_frame_bytes


def _frame(image, name, role):
    encoded = cv2.imencode(".png", image)[1].tobytes()
    return load_frame_bytes(encoded, name, role)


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
    aligned_reference = cv2.warpAffine(
        reference.image, forward.matrix[:2],
        (target.image.shape[1], target.image.shape[0]),
        borderValue=(255, 255, 255))
    return AlignmentResult(
        reference.frame_id, target.frame_id, target_coordinate.coordinate_id,
        forward, inverse, "test_transform", "TEST_EVIDENCE", status, "VERIFIED",
        {}, {}, requested.copy(), support, support.copy(), comparable,
        uncompared, ratio, aligned_reference, target.image.copy(),
    )


class RegionGeometryTests(unittest.TestCase):
    def setUp(self):
        self.shape = (120, 160, 3)
        self.roi = roi_mask(self.shape, roi=(.05, .05, .95, .95)) > 0
        self.identity = np.eye(3)

    def _run(self, reference_image, target_image, matrix=None, requested=None):
        reference = _frame(reference_image, "ref.png", "REFERENCE")
        target = _frame(target_image, "target.png", "TARGET")
        requested = self.roi.copy() if requested is None else requested
        alignment = _alignment(
            reference, target, self.identity if matrix is None else matrix, requested)
        return reference, target, run_geometry_comparison(reference, target, alignment)

    def _run_shapes(self, reference_image, target_image, matrix=None,
                    requested=None):
        reference, target, geometry = self._run(
            reference_image, target_image, matrix, requested)
        return reference, target, geometry, compare_geometry_shapes(geometry)

    def test_identical_input_has_no_geometry_candidates(self):
        image = np.full(self.shape, 255, np.uint8)
        cv2.rectangle(image, (25, 25), (100, 90), (0, 0, 0), 2)
        _, _, result = self._run(image, image.copy())
        self.assertEqual(result["path_run"]["candidate_status"], "NONE")
        self.assertEqual(result["candidates"], [])
        self.assertEqual(np.count_nonzero(result["added_mask"]), 0)
        self.assertEqual(np.count_nonzero(result["removed_mask"]), 0)

    def test_addition_and_deletion_are_independent_review_regions(self):
        reference = np.full(self.shape, 255, np.uint8)
        target = reference.copy()
        cv2.rectangle(target, (30, 30), (80, 75), (0, 0, 0), -1)
        _, _, added = self._run(reference, target)
        _, _, removed = self._run(target, reference)
        self.assertEqual(
            {item["relation_hypothesis"] for item in added["candidates"]},
            {"ADDED_GEOMETRY_REGION"})
        self.assertEqual(
            {item["relation_hypothesis"] for item in removed["candidates"]},
            {"REMOVED_GEOMETRY_REGION"})
        self.assertTrue(all(item["status"] == "REVIEW"
                            for item in added["candidates"] + removed["candidates"]))
        self.assertTrue(all(item["parent_evidence_ids"]
                            for item in added["candidates"] + removed["candidates"]))

    def test_moved_shape_produces_removed_and_added_region_evidence(self):
        reference = np.full(self.shape, 255, np.uint8)
        target = reference.copy()
        cv2.rectangle(reference, (30, 30), (70, 65), (0, 0, 0), -1)
        cv2.rectangle(target, (38, 30), (78, 65), (0, 0, 0), -1)
        _, _, result = self._run(reference, target)
        relations = {item["relation_hypothesis"] for item in result["candidates"]}
        self.assertIn("ADDED_GEOMETRY_REGION", relations)
        self.assertIn("REMOVED_GEOMETRY_REGION", relations)
        self.assertGreater(np.count_nonzero(result["added_mask"]), 0)
        self.assertGreater(np.count_nonzero(result["removed_mask"]), 0)

    def test_shape_area_deformation_is_preserved(self):
        reference = np.full(self.shape, 255, np.uint8)
        target = reference.copy()
        cv2.ellipse(reference, (70, 60), (25, 15), 0, 0, 360, (0, 0, 0), -1)
        cv2.ellipse(target, (70, 60), (15, 25), 0, 0, 360, (0, 0, 0), -1)
        _, _, result = self._run(reference, target)
        self.assertGreater(np.count_nonzero(result["added_mask"]), 0)
        self.assertGreater(np.count_nonzero(result["removed_mask"]), 0)
        self.assertTrue(result["candidates"])

    def test_component_split_is_not_merged_into_a_confirmed_event(self):
        reference = np.full(self.shape, 255, np.uint8)
        target = reference.copy()
        cv2.rectangle(reference, (20, 45), (55, 70), (0, 0, 0), -1)
        cv2.rectangle(reference, (80, 45), (115, 70), (0, 0, 0), -1)
        cv2.line(reference, (55, 57), (80, 57), (0, 0, 0), 1)
        cv2.rectangle(target, (20, 45), (55, 70), (0, 0, 0), -1)
        cv2.rectangle(target, (80, 45), (115, 70), (0, 0, 0), -1)
        _, _, result = self._run(reference, target)
        self.assertTrue(result["candidates"])
        self.assertTrue(all(item["status"] == "REVIEW"
                            for item in result["candidates"]))
        self.assertTrue(all(
            item["relation_hypothesis"] in (
                "ADDED_GEOMETRY_REGION", "REMOVED_GEOMETRY_REGION")
            for item in result["candidates"]))

    def test_holes_and_region_measurements_are_preserved(self):
        image = np.full(self.shape, 255, np.uint8)
        cv2.rectangle(image, (25, 25), (100, 90), (0, 0, 0), 3)
        frame = _frame(image, "target.png", "TARGET")
        observed = extract_geometry_observations(
            frame.image, "TARGET", frame.frame_id,
            frame.native_coordinate.coordinate_id, frame.source_sha256, self.roi)
        self.assertTrue(observed["observations"])
        region = max(
            observed["observations"],
            key=lambda item: item["measurements"]["pixel_area_px2"])
        self.assertGreater(region["measurements"]["contour_perimeter_px"], 0)
        self.assertGreaterEqual(
            region["measurements"]["aspect_ratio_bbox_width_over_height"], 0)
        self.assertGreater(region["measurements"]["hole_count"], 0)
        self.assertTrue(region["outer_rings_native_edge"])

    def test_roi_clipped_region_is_marked_as_truncated(self):
        image = np.full(self.shape, 255, np.uint8)
        cv2.rectangle(image, (2, 35), (70, 70), (0, 0, 0), -1)
        frame = _frame(image, "target.png", "TARGET")
        requested = roi_mask(self.shape, roi=(.2, .2, .8, .8)) > 0
        observed = extract_geometry_observations(
            frame.image, "TARGET", frame.frame_id,
            frame.native_coordinate.coordinate_id, frame.source_sha256, requested)
        self.assertTrue(any(
            item["boundary"]["truncated_by_requested_roi"]
            for item in observed["observations"]))

    def test_reference_contours_are_projected_in_pixel_edge_coordinates(self):
        reference_image = np.full(self.shape, 255, np.uint8)
        cv2.rectangle(reference_image, (20, 30), (70, 80), (0, 0, 0), -1)
        matrix = np.asarray([
            [1., 0., 10.], [0., 1., 0.], [0., 0., 1.]])
        target_image = cv2.warpAffine(
            reference_image, matrix[:2], (self.shape[1], self.shape[0]),
            borderValue=(255, 255, 255))
        _, _, result = self._run(reference_image, target_image, matrix)
        observation = result["reference_observations"][0]
        projected = result["projected_reference_observations"][0][
            "projected_location"]["outer_rings_target_edge"][0]
        native = observation["outer_rings_native_edge"][0]
        np.testing.assert_allclose(
            np.asarray(projected), np.asarray(native) + [10., 0.], atol=1e-9)
        self.assertEqual(np.count_nonzero(result["added_mask"]), 0)
        self.assertEqual(np.count_nonzero(result["removed_mask"]), 0)

    def test_partial_coverage_is_independent_of_raster_comparable_mask(self):
        reference_image = np.full(self.shape, 255, np.uint8)
        cv2.rectangle(reference_image, (20, 30), (70, 80), (0, 0, 0), 2)
        matrix = np.asarray([
            [1., 0., 25.], [0., 1., 0.], [0., 0., 1.]])
        target_image = cv2.warpAffine(
            reference_image, matrix[:2], (self.shape[1], self.shape[0]),
            borderValue=(255, 255, 255))
        _, _, result = self._run(reference_image, target_image, matrix)
        self.assertEqual(
            result["path_run"]["comparison_status"], "PARTIALLY_COMPARABLE")
        self.assertFalse(
            result["path_run"]["coverage"]["used_raster_comparable_mask"])
        self.assertLess(result["path_run"]["coverage"]["ratio"], 1.)
        self.assertGreater(result["path_run"]["coverage"]["valid_pair_pixels"], 0)

    def test_failed_alignment_is_not_evaluated(self):
        image = np.full(self.shape, 255, np.uint8)
        reference = _frame(image, "ref.png", "REFERENCE")
        target = _frame(image, "target.png", "TARGET")
        empty = np.zeros(self.shape[:2], dtype=bool)
        failed = AlignmentResult(
            reference.frame_id, target.frame_id,
            target.native_coordinate.coordinate_id, None, None,
            "test_transform", "NO_RELIABLE_TRANSFORM", "FAILED", "FAILED",
            {}, {}, self.roi.copy(), empty, empty, empty, self.roi.copy(), 0.,
            None, target.image, ("ALIGNMENT_FAILED",))
        result = run_geometry_comparison(reference, target, failed)
        self.assertEqual(result["path_run"]["execution_status"], "NOT_RUN")
        self.assertEqual(
            result["path_run"]["comparison_status"], "NOT_COMPARABLE")
        self.assertEqual(result["path_run"]["candidate_status"], "NOT_EVALUATED")
        self.assertEqual(result["candidates"], [])

    def test_identical_input_has_no_shape_candidates(self):
        image = np.full(self.shape, 255, np.uint8)
        cv2.rectangle(image, (25, 25), (100, 90), (0, 0, 0), 2)
        _, _, _, shapes = self._run_shapes(image, image.copy())
        self.assertEqual(shapes["path_run"]["candidate_status"], "NONE")
        self.assertEqual(shapes["candidates"], [])
        self.assertEqual(np.count_nonzero(shapes["shape_candidate_mask"]), 0)

    def test_area_perimeter_and_contour_changes_are_measured(self):
        reference = np.full(self.shape, 255, np.uint8)
        target = reference.copy()
        cv2.rectangle(reference, (35, 35), (70, 65), (0, 0, 0), -1)
        cv2.rectangle(target, (35, 35), (76, 65), (0, 0, 0), -1)
        _, _, _, shapes = self._run_shapes(reference, target)
        self.assertTrue(shapes["candidates"])
        candidate = shapes["candidates"][0]
        self.assertIn("area", candidate["changed_attributes"])
        self.assertIn("perimeter", candidate["changed_attributes"])
        self.assertIn("boundary", candidate["changed_attributes"])
        self.assertGreater(
            candidate["measurements"]["target_area_px2"],
            candidate["measurements"]["reference_area_px2"])

    def test_centroid_movement_is_preserved_as_a_shape_candidate(self):
        reference = np.full(self.shape, 255, np.uint8)
        target = reference.copy()
        cv2.rectangle(reference, (30, 30), (60, 60), (0, 0, 0), -1)
        cv2.rectangle(target, (34, 30), (64, 60), (0, 0, 0), -1)
        _, _, _, shapes = self._run_shapes(reference, target)
        self.assertTrue(shapes["candidates"])
        candidate = shapes["candidates"][0]
        self.assertIn("centroid", candidate["changed_attributes"])
        self.assertGreater(
            candidate["measurements"]["centroid_displacement_px"], 0.)

    def test_subpixel_alignment_drift_is_not_filtered_as_a_change(self):
        image = np.full(self.shape, 255, np.uint8)
        cv2.rectangle(image, (30, 30), (70, 70), (0, 0, 0), -1)
        matrix = np.asarray([
            [1., 0., .1], [0., 1., 0.], [0., 0., 1.]])
        _, _, _, shapes = self._run_shapes(image, image.copy(), matrix)
        self.assertTrue(shapes["candidates"])
        self.assertGreater(
            shapes["candidates"][0]["measurements"]["centroid_displacement_px"],
            .05)

    def test_split_relationship_is_reviewed_without_one_to_one_assignment(self):
        reference = np.full(self.shape, 255, np.uint8)
        target = reference.copy()
        cv2.rectangle(reference, (20, 45), (110, 75), (0, 0, 0), -1)
        cv2.rectangle(target, (20, 45), (55, 75), (0, 0, 0), -1)
        cv2.rectangle(target, (75, 45), (110, 75), (0, 0, 0), -1)
        _, _, _, shapes = self._run_shapes(reference, target)
        self.assertTrue(shapes["candidates"])
        self.assertTrue(any(
            item["correspondence_status"] == "AMBIGUOUS_MANY_TO_MANY"
            and item["status"] == "REVIEW"
            for item in shapes["candidates"]))

    def test_hole_count_change_is_reported_as_topology(self):
        reference = np.full(self.shape, 255, np.uint8)
        target = reference.copy()
        cv2.rectangle(reference, (35, 35), (85, 85), (0, 0, 0), -1)
        cv2.rectangle(reference, (48, 48), (72, 72), (255, 255, 255), -1)
        cv2.rectangle(target, (35, 35), (85, 85), (0, 0, 0), -1)
        _, _, _, shapes = self._run_shapes(reference, target)
        self.assertTrue(shapes["candidates"])
        self.assertTrue(any(
            "topology" in item["changed_attributes"]
            and item["measurements"]["hole_count_delta"] != 0
            for item in shapes["candidates"]))

    def test_line_density_change_is_measured_as_shape_evidence(self):
        reference = np.full(self.shape, 255, np.uint8)
        target = reference.copy()
        cv2.rectangle(reference, (35, 35), (85, 85), (0, 0, 0), 1)
        cv2.rectangle(target, (35, 35), (85, 85), (0, 0, 0), 3)
        _, _, _, shapes = self._run_shapes(reference, target)
        self.assertTrue(shapes["candidates"])
        self.assertTrue(any(
            {"area", "perimeter", "topology"} & set(item["changed_attributes"])
            for item in shapes["candidates"]))

    def test_reference_shape_is_measured_after_render_scale_projection(self):
        reference = np.full((120, 160, 3), 255, np.uint8)
        target = np.full((180, 240, 3), 255, np.uint8)
        cv2.rectangle(reference, (30, 25), (70, 55), (0, 0, 0), -1)
        cv2.rectangle(target, (45, 37), (105, 82), (0, 0, 0), -1)
        reference_frame = _frame(reference, "ref.png", "REFERENCE")
        target_frame = _frame(target, "target.png", "TARGET")
        requested = roi_mask(target.shape[:2], roi=(.05, .05, .95, .95)) > 0
        matrix = np.asarray([
            [1.5, 0., 0.], [0., 1.5, 0.], [0., 0., 1.]])
        alignment = _alignment(reference_frame, target_frame, matrix, requested)
        geometry = run_geometry_comparison(
            reference_frame, target_frame, alignment)
        shapes = compare_geometry_shapes(geometry)
        original_area = geometry["reference_observations"][0][
            "measurements"]["polygon_area_px2"]
        projected_measurement = shapes["pair_comparisons"][0][
            "measurements"]["reference_area_px2"]
        self.assertAlmostEqual(
            projected_measurement, original_area * 1.5 ** 2, delta=1e-3)
        self.assertLess(
            shapes["pair_comparisons"][0]["measurements"][
                "contour_match_shapes_i1"], 1e-9)

    def test_shape_path_preserves_partial_coverage_and_separate_attributes(self):
        reference = np.full(self.shape, 255, np.uint8)
        cv2.rectangle(reference, (20, 30), (70, 80), (0, 0, 0), 2)
        matrix = np.asarray([
            [1., 0., 25.], [0., 1., 0.], [0., 0., 1.]])
        target = cv2.warpAffine(
            reference, matrix[:2], (self.shape[1], self.shape[0]),
            borderValue=(255, 255, 255))
        _, _, _, shapes = self._run_shapes(reference, target, matrix)
        self.assertEqual(
            shapes["path_run"]["comparison_status"], "PARTIALLY_COMPARABLE")
        self.assertEqual(
            set(shapes["attribute_masks"]),
            {"area", "perimeter", "centroid", "contour", "boundary", "topology"})
        self.assertFalse(
            shapes["path_run"]["coverage"]["used_raster_comparable_mask"])


if __name__ == "__main__":
    unittest.main()
