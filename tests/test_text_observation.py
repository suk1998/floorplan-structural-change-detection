import unittest

import cv2
import numpy as np

from floorplan_change.text_observation import (
    classify_vl_generation_output,
    compose_stacked_code_candidates,
    link_duplicate_observations,
    make_local_crop_view,
    make_ocr_views,
    make_text_observation,
    map_view_polygon_to_native,
    normalize_observed_text,
    parse_vl_spotting_output,
)
from floorplan_change.ui.pdf_loader import load_frame_bytes


class OCRViewTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((120, 220, 3), 255, dtype=np.uint8)
        self.image[20:40, 30:60] = 0
        self.mask = np.zeros((120, 220), dtype=bool)
        self.mask[10:110, 20:210] = True

    def test_full_tile_and_rotation_coordinates_restore_native_edges(self):
        views = make_ocr_views(self.image, self.mask, tile_size=100, overlap=25)
        rotated = [item for item in views if item.method == "ROTATED"]
        tiles = [item for item in views if item.method == "OVERLAPPING_TILE"]
        self.assertEqual(len(rotated), 3)
        self.assertGreater(len(tiles), 1)

        for view in rotated + tiles:
            height, width = view.image.shape[:2]
            view_corners = np.asarray([
                [0., 0.], [width, 0.], [width, height], [0., height],
            ])
            native_corners = map_view_polygon_to_native(view_corners, view)
            remapped = np.column_stack((native_corners, np.ones(4)))
            remapped = remapped @ view.native_to_view.T
            np.testing.assert_allclose(
                remapped[:, :2], view_corners, atol=1e-8)

    def test_local_crop_upscale_and_offset_restore_native_coordinates(self):
        view = make_local_crop_view(
            self.image, self.mask, [50., 30., 90., 50.],
            scale=2., padding_fraction=.25)
        height, width = view.image.shape[:2]
        native = map_view_polygon_to_native(
            [[0., 0.], [width, 0.], [width, height], [0., height]], view)
        np.testing.assert_allclose(
            native, [[40., 25.], [100., 25.], [100., 55.], [40., 55.]])

    def test_outside_roi_pixels_are_blank_in_views(self):
        views = make_ocr_views(self.image, self.mask, tile_size=100, overlap=25)
        full = next(item for item in views if item.method == "FULL_ROI")
        self.assertTrue(np.all(full.image[0, 0] == 255))
        self.assertTrue(np.any(full.image[20, 20] != 255))

    def test_png_and_jpg_frames_use_the_same_native_ocr_path(self):
        for suffix in (".png", ".jpg"):
            with self.subTest(suffix=suffix):
                success, encoded = cv2.imencode(suffix, self.image)
                self.assertTrue(success)
                frame = load_frame_bytes(
                    encoded.tobytes(), "drawing" + suffix, "TARGET")
                views = make_ocr_views(frame.image, self.mask, tile_size=300)
                observation = make_text_observation(
                    source_method="test", model_version="test",
                    frame_id=frame.frame_id,
                    coordinate_id=frame.native_coordinate.coordinate_id,
                    view=views[0], raw_text="1,240",
                    polygon_view=np.asarray([[10., 10.], [30., 10.],
                                             [30., 20.], [10., 20.]]))
                self.assertEqual(frame.source_type, "IMAGE")
                self.assertEqual(
                    observation["coordinate_id"],
                    frame.native_coordinate.coordinate_id)
                np.testing.assert_allclose(
                    observation["polygon_native"],
                    [[30., 20.], [50., 20.], [50., 30.], [30., 30.]])


class OCRObservationTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((120, 220, 3), 255, dtype=np.uint8)
        self.mask = np.ones((120, 220), dtype=bool)
        self.view = make_ocr_views(self.image, self.mask, tile_size=300)[0]

    def _observation(self, text, bbox, view_id):
        view = self.view.__class__(
            view_id, "OVERLAPPING_TILE", self.view.image,
            self.view.native_to_view, self.view.metadata)
        x1, y1, x2, y2 = bbox
        polygon = np.asarray([
            [x1, y1], [x2, y1], [x2, y2], [x1, y2],
        ], dtype=float)
        view_polygon = polygon @ view.native_to_view[:2, :2].T + view.native_to_view[:2, 2]
        return make_text_observation(
            source_method="PP-OCRv5", model_version="test-model",
            frame_id="frame-a", coordinate_id="frame-a:native",
            view=view, raw_text=text, polygon_view=view_polygon, score=.91,
            score_semantics="ENGINE_RECOGNITION_SCORE")

    def test_numeric_normalization_preserves_raw_text_and_no_unit(self):
        observation = self._observation("1,240", [20, 20, 50, 30], "full-a")
        self.assertEqual(observation["raw_text"], "1,240")
        self.assertEqual(observation["normalized_text"], "1240")
        self.assertEqual(observation["numeric_value_without_unit"], "1240")
        self.assertNotIn("unit", observation)
        self.assertEqual(normalize_observed_text("  WD / 1 "), ("WD/1", None))

    def test_duplicate_tile_observations_are_linked_not_discarded(self):
        first = self._observation("WD", [20, 20, 50, 30], "tile-1")
        second = self._observation("WD", [21, 20, 51, 30], "tile-2")
        conflict = self._observation("WD1", [20, 20, 50, 30], "rotated-90")
        observations = [first, second, conflict]
        links = link_duplicate_observations(observations)
        self.assertEqual(len(observations), 3)
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]["recognition_agreement"], "CONFLICT")
        self.assertEqual(len(links[0]["observation_ids"]), 3)

    def test_stacked_code_is_review_hypothesis_with_source_lineage(self):
        letters = self._observation("WD", [40, 35, 60, 44], "tile-1")
        number = self._observation("1", [45, 46, 55, 55], "tile-2")
        candidates = compose_stacked_code_candidates([letters, number])
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["normalized_text"], "WD/1")
        self.assertEqual(candidates[0]["candidate_status"], "REVIEW")
        self.assertEqual(
            set(candidates[0]["source_observation_ids"]),
            {letters["observation_id"], number["observation_id"]})
        self.assertIsNone(candidates[0]["polygon_native"])

    def test_text_without_model_geometry_does_not_get_a_fake_box(self):
        block = make_text_observation(
            source_method="PaddleOCR-VL", model_version="test-model",
            frame_id="frame-a", coordinate_id="frame-a:native",
            view=self.view, raw_text="침실1", raw_output="raw model text",
            granularity="BLOCK")
        self.assertEqual(block["location_status"], "UNAVAILABLE")
        self.assertIsNone(block["polygon_native"])
        self.assertIsNone(block["bbox_native_xyxy_edge"])
        self.assertEqual(block["raw_output"], "raw model text")

    def test_vlm_location_tokens_produce_native_text_polygons(self):
        raw_output = (
            "DIM 1,240<|LOC_100|><|LOC_200|><|LOC_800|><|LOC_200|>"
            "<|LOC_800|><|LOC_600|><|LOC_100|><|LOC_600|>")
        parsed = parse_vl_spotting_output(raw_output, 200, 100)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["raw_text"], "DIM 1,240")
        np.testing.assert_allclose(
            parsed[0]["polygon_model_input"],
            [[20., 20.], [160., 20.], [160., 60.], [20., 60.]])
        self.assertEqual(
            parsed[0]["coordinate_encoding"], "NORMALIZED_0_TO_1000")

    def test_incomplete_or_out_of_range_vlm_locations_do_not_make_boxes(self):
        incomplete = "Text<|LOC_0|><|LOC_1|><|LOC_2|>"
        out_of_range = (
            "Text<|LOC_1001|><|LOC_0|><|LOC_1|><|LOC_0|>"
            "<|LOC_1|><|LOC_1|><|LOC_0|><|LOC_1|>")
        self.assertEqual(parse_vl_spotting_output(incomplete, 100, 50), [])
        self.assertEqual(parse_vl_spotting_output(out_of_range, 100, 50), [])

    def test_vlm_generation_preserves_eos_and_distinguishes_token_cap(self):
        complete = classify_vl_generation_output([12, 34, 2], 2, 3)
        truncated = classify_vl_generation_output([12, 34, 56], 2, 3)
        self.assertEqual(complete["status"], "COMPLETED_EOS")
        self.assertEqual(complete["generated_token_ids"], [12, 34, 2])
        self.assertEqual(truncated["status"], "TRUNCATED_MAX_NEW_TOKENS")
        self.assertEqual(truncated["generated_token_count"], 3)

    def test_vlm_generation_without_eos_or_token_cap_is_unconfirmed(self):
        result = classify_vl_generation_output([12, 34], 2, 4)
        self.assertEqual(result["status"], "STOPPED_WITHOUT_EOS")
        self.assertFalse(result["eos_terminated"])
        self.assertFalse(result["token_limit_reached"])

    def test_vlm_model_input_polygon_restores_native_coordinates(self):
        scale_view = self.view.__class__(
            "vl-resized", "FULL_ROI", self.image,
            np.asarray([[2., 0., 0.], [0., 2., 0.], [0., 0., 1.]]),
            {"model_input_resize": [[2., 0., 0.], [0., 2., 0.], [0., 0., 1.]]})
        parsed = parse_vl_spotting_output(
            "Room<|LOC_100|><|LOC_200|><|LOC_800|><|LOC_200|>"
            "<|LOC_800|><|LOC_600|><|LOC_100|><|LOC_600|>",
            200, 100)
        observation = make_text_observation(
            source_method="PaddleOCR-VL", model_version="test-model",
            frame_id="frame-a", coordinate_id="frame-a:native",
            view=scale_view, raw_text=parsed[0]["raw_text"],
            polygon_view=np.asarray(parsed[0]["polygon_model_input"]),
            raw_output=parsed[0])
        np.testing.assert_allclose(
            observation["polygon_native"],
            [[10., 10.], [80., 10.], [80., 30.], [10., 30.]])


if __name__ == "__main__":
    unittest.main()
