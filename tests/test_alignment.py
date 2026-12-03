import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from floorplan_change import AlignmentResult, Config, run_pipeline
from floorplan_change.difference import difference_masks
from floorplan_change.registration import AlignmentError, _refine


def textured_image():
    image = np.full((400, 500, 3), 255, np.uint8)
    rng = np.random.default_rng(42)
    for x, y in rng.integers([20, 20], [450, 350], size=(90, 2)):
        cv2.rectangle(image, (int(x), int(y)), (int(x + 12), int(y + 9)), (0, 0, 0), 2)
    return image


class AlignmentIntegrationTests(unittest.TestCase):
    def test_exact_identity_skips_feature_extraction_and_ecc(self):
        image = textured_image()
        with patch("floorplan_change.registration._features",
                   side_effect=AssertionError("features must not run")), \
                patch("floorplan_change.registration._refine",
                      side_effect=AssertionError("ECC must not run")), \
                patch("floorplan_change.pipeline.difference_masks",
                      wraps=difference_masks) as difference:
            result = run_pipeline(image, image.copy(),
                                  config=Config(roi=(0., 0., 1., 1.)))

        alignment = result["alignment_result"]
        self.assertIsInstance(alignment, AlignmentResult)
        self.assertEqual(alignment.status, "SUCCESS")
        self.assertEqual(alignment.validation_status, "VERIFIED")
        self.assertEqual(alignment.selected_method, "identity")
        self.assertEqual(alignment.reliability_source, "EXACT_PIXEL_IDENTITY")
        np.testing.assert_array_equal(alignment.matrix_r2t, np.eye(3))
        np.testing.assert_array_equal(alignment.comparable_mask, alignment.requested_mask)
        np.testing.assert_array_equal(alignment.comparable_mask, result["comparison_mask"] > 0)
        with self.assertRaises(ValueError):
            alignment.support_mask[0, 0] = False
        reference_arg, target_arg, mask_arg, _ = difference.call_args.args
        self.assertIs(reference_arg, alignment.aligned_reference)
        self.assertIs(target_arg, alignment.target_image)
        np.testing.assert_array_equal(mask_arg > 0, alignment.comparable_mask)

    def test_equal_size_different_images_run_orb_and_holdout_validation(self):
        reference = textured_image()
        target = cv2.warpAffine(reference, np.float32([[1, 0, 9], [0, 1, 6]]),
                                (reference.shape[1], reference.shape[0]),
                                borderValue=(255, 255, 255))
        result = run_pipeline(reference, target,
                              config=Config(roi=(0., 0., 1., 1.)))
        alignment = result["alignment_result"]

        self.assertEqual(alignment.selected_method, "ORB_RANSAC_similarity")
        self.assertEqual(alignment.validation_status, "VERIFIED")
        self.assertEqual(alignment.reliability_source, "HELD_OUT_GEOMETRIC_VALIDATION")
        metrics = alignment.independent_validation_metrics
        self.assertFalse(metrics["used_for_estimation"])
        self.assertEqual(
            metrics["used_for_model_selection"],
            result["alignment"]["ecc"]["attempted"],
        )
        self.assertGreaterEqual(metrics["count"], 8)
        self.assertLessEqual(metrics["median_px"], metrics["threshold_px"])
        self.assertEqual(
            alignment.fitting_metrics["candidate_matches"] + metrics["count"],
            alignment.fitting_metrics["total_mutual_ratio_matches"],
        )
        self.assertAlmostEqual(alignment.matrix_r2t[0, 2], 9., delta=1.)
        self.assertAlmostEqual(alignment.matrix_r2t[1, 2], 6., delta=1.)

    def test_fit_only_candidate_is_preserved_as_unverified(self):
        reference = textured_image()
        target = cv2.warpAffine(reference, np.float32([[1, 0, 9], [0, 1, 6]]),
                                (reference.shape[1], reference.shape[0]),
                                borderValue=(255, 255, 255))
        with patch("floorplan_change.registration._validation_indices",
                   return_value=np.empty(0, dtype=np.int64)):
            result = run_pipeline(reference, target,
                                  config=Config(roi=(0., 0., 1., 1.)))
        alignment = result["alignment_result"]

        self.assertIn(alignment.status, ("SUCCESS", "PARTIAL"))
        self.assertEqual(alignment.validation_status, "UNVERIFIED")
        self.assertEqual(alignment.reliability_source, "RANSAC_FIT_ONLY_UNVERIFIED")
        self.assertGreaterEqual(alignment.fitting_metrics["inlier_count"], 8)
        self.assertTrue(alignment.comparable_mask.any())
        np.testing.assert_array_equal(alignment.reliable_mask, alignment.support_mask)

    def test_partial_overlap_is_distinguished_in_alignment_masks(self):
        reference = textured_image()
        target = cv2.warpAffine(reference, np.float32([[1, 0, 18], [0, 1, 11]]),
                                (reference.shape[1], reference.shape[0]),
                                borderValue=(255, 255, 255))
        result = run_pipeline(reference, target,
                              config=Config(roi=(0., 0., 1., 1.)))
        alignment = result["alignment_result"]

        self.assertEqual(alignment.status, "PARTIAL")
        self.assertLess(alignment.coverage_ratio, 1.)
        self.assertTrue(np.all(alignment.comparable_mask <= alignment.support_mask))
        self.assertTrue(np.all(alignment.comparable_mask <= alignment.reliable_mask))
        np.testing.assert_array_equal(
            alignment.comparable_mask | alignment.uncompared_mask,
            alignment.requested_mask,
        )
        np.testing.assert_array_equal(result["uncompared_mask"] > 0,
                                      alignment.uncompared_mask)

    def test_explicit_registration_skip_remains_unverified_and_diagnostic(self):
        reference = np.full((80, 100, 3), 255, np.uint8)
        target = reference.copy()
        target[30:40, 35:45] = 0
        with tempfile.TemporaryDirectory() as output_dir:
            result = run_pipeline(reference, target, output_dir=output_dir, config=Config(
                registration=False, roi=(0., 0., 1., 1.)))
            manifest = json.loads(
                (Path(output_dir) / "data" / "run_manifest.json").read_text(
                    encoding="utf-8"))
        alignment = result["alignment_result"]

        self.assertEqual(alignment.status, "SUCCESS")
        self.assertEqual(alignment.validation_status, "UNVERIFIED")
        self.assertEqual(alignment.reliability_source, "USER_ASSUMED_UNVERIFIED")
        self.assertFalse(alignment.independent_validation_metrics["used_for_estimation"])
        self.assertFalse(alignment.independent_validation_metrics["used_for_model_selection"])
        self.assertEqual(
            result["alignment"]["alignment_result"]["independent_validation_metrics"],
            alignment.independent_validation_metrics,
        )
        self.assertEqual(
            manifest["alignment"]["alignment_result"]["validation_status"],
            "UNVERIFIED",
        )
        self.assertFalse(manifest["alignment"]["alignment_result"]
                         ["independent_validation_metrics"]["used_for_model_selection"])
        self.assertIn("USER_ASSUMED_ALIGNMENT", alignment.reason_codes)
        self.assertTrue(result["changes"])

    def test_failed_registration_is_explicit_and_never_uses_identity_fallback(self):
        reference = np.full((100, 120, 3), 255, np.uint8)
        target = np.zeros_like(reference)
        with self.assertRaises(AlignmentError) as caught:
            run_pipeline(reference, target,
                         config=Config(roi=(0., 0., 1., 1.)))
        self.assertEqual(caught.exception.status, "FAILED")
        self.assertIn("INSUFFICIENT_FEATURES", caught.exception.reason_codes)
        self.assertEqual(caught.exception.alignment_result.status, "FAILED")
        self.assertTrue(caught.exception.alignment_result.reference_frame_id)
        self.assertTrue(caught.exception.alignment_result.target_frame_id)
        self.assertFalse(caught.exception.alignment_result.comparable_mask.any())
        np.testing.assert_array_equal(
            caught.exception.alignment_result.uncompared_mask,
            caught.exception.alignment_result.requested_mask,
        )

    def test_ecc_acceptance_requires_same_independent_points_to_improve(self):
        reference = np.full((220, 300, 3), 255, np.uint8)
        for y in range(20, 200, 20):
            for x in range(20, 280, 20):
                cv2.rectangle(reference, (x, y), (x + 8, y + 7), (0, 0, 0), 2)
        target = cv2.warpAffine(reference, np.float32([[1, 0, 1], [0, 1, 0]]),
                                (300, 220), borderValue=(255, 255, 255))
        roi = np.full(reference.shape[:2], 255, np.uint8)
        source = np.array([[30., 30.], [70., 60.], [110., 90.], [150., 120.],
                           [190., 150.], [230., 180.], [60., 180.], [240., 40.]])
        target_points = source + [1., 0.]
        correction = np.float32([[1, 0, -1], [0, 1, 0]])
        with patch("floorplan_change.registration.cv2.findTransformECC",
                   return_value=(.9, correction)):
            matrix, accepted, metrics = _refine(
                reference, target, np.eye(3), roi, source, target_points, 3.)

        self.assertTrue(accepted)
        self.assertEqual(metrics["reason"], "independent_validation_improved")
        np.testing.assert_allclose(
            np.asarray(metrics["raw_candidate_matrix_center"]),
            matrix,
            atol=1e-8,
        )
        np.testing.assert_allclose(matrix[:2, 2], [1., 0.], atol=1e-8)
        self.assertLess(metrics["independent_validation_after"]["median_px"],
                        metrics["independent_validation_before"]["median_px"])

    def test_ecc_failure_preserves_the_initial_transform(self):
        reference = np.full((220, 300, 3), 255, np.uint8)
        for y in range(20, 200, 20):
            for x in range(20, 280, 20):
                cv2.rectangle(reference, (x, y), (x + 8, y + 7), (0, 0, 0), 2)
        target = cv2.warpAffine(reference, np.float32([[1, 0, 1], [0, 1, 0]]),
                                (300, 220), borderValue=(255, 255, 255))
        roi = np.full(reference.shape[:2], 255, np.uint8)
        source = np.array([[30., 30.], [70., 60.], [110., 90.], [150., 120.],
                           [190., 150.], [230., 180.], [60., 180.], [240., 40.]])
        target_points = source + [1., 0.]
        with patch("floorplan_change.registration.cv2.findTransformECC",
                   side_effect=cv2.error("ECC did not converge")):
            matrix, accepted, metrics = _refine(
                reference, target, np.eye(3), roi, source, target_points, 3.)

        self.assertFalse(accepted)
        self.assertEqual(metrics["reason"], "ecc_failed")
        self.assertIsNone(metrics["raw_candidate_matrix_center"])
        np.testing.assert_array_equal(matrix, np.eye(3))


if __name__ == "__main__":
    unittest.main()
