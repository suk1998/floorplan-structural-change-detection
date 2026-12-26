"""Coordinate contract and actual PDF raster correspondence tests."""
import json
import math
import pickle
import unittest

import cv2
import fitz
import numpy as np

from floorplan_change import Config, run_pipeline
from floorplan_change.contracts import CoordinateFrame, CoordinateTransform, SpatialLocation
from floorplan_change.coordinates import (
    compose_transforms, edge_to_opencv_center_transform, invert_transform,
    native_to_normalized, native_to_pdf_page, normalized_to_native,
    opencv_center_to_edge_transform, pdf_page_to_native, transform_bbox,
    transform_mask, transform_points, transform_polygon, validate_transform,
)
from floorplan_change.roi import comparison_roi, roi_file_settings, roi_mask
from floorplan_change.ui.pdf_loader import _matrix, _page_to_native, load_frame_bytes


def coordinate(name, frame="frame", space="NATIVE", width=120, height=100):
    return CoordinateFrame(name, frame, space, width, height, "PIXEL", "PIXEL_EDGE")


def transform(source, destination, matrix, name="transform"):
    return CoordinateTransform(name, source, destination, matrix, "test")


class CoordinateTests(unittest.TestCase):
    def test_identity_inverse_and_composition(self):
        source = coordinate("native")
        middle = coordinate("crop", space="PROCESSING", width=80, height=60)
        destination = coordinate("display", space="DISPLAY", width=300, height=200)
        crop = transform(source, middle, [[1.5, 0, -30], [0, .75, -7.5], [0, 0, 1]], "crop")
        display = transform(middle, destination, [[2, 0, 17], [0, 2, 23], [0, 0, 1]], "display")
        composed = compose_transforms(crop, display)
        points = np.array([[0., 0.], [20.25, 10.75], [101.4, 80.8]])
        sequential = transform_points(transform_points(points, crop), display)
        np.testing.assert_allclose(transform_points(points, composed), sequential, atol=1e-6, rtol=0)
        np.testing.assert_allclose(transform_points(sequential, invert_transform(composed)), points, atol=1e-6, rtol=0)
        identity = transform(source, source, np.eye(3))
        np.testing.assert_array_equal(transform_points(points, identity), points)
        np.testing.assert_array_equal(transform_polygon(points, identity), points)
        self.assertEqual(transform_bbox([2, 3, 10, 15], identity).bbox, (2., 3., 10., 15.))
        with self.assertRaises(ValueError):
            composed.matrix[0, 0] = 3
        restored = pickle.loads(pickle.dumps(composed))
        with self.assertRaises(ValueError):
            restored.matrix[0, 0] = 3

    def test_known_rotations_scales_and_round_trip(self):
        a = coordinate("a", width=130, height=110)
        b = coordinate("b", frame="target", width=260, height=220)
        points = np.array([[0., 0.], [1.25, 3.5], [120., 90.]])
        max_known_error = max_roundtrip_error = 0.
        for degrees in (90, 180, 270, 37):
            with self.subTest(degrees=degrees):
                angle = math.radians(degrees)
                rotation = np.array([[math.cos(angle), -math.sin(angle), 0],
                                     [math.sin(angle), math.cos(angle), 0], [0, 0, 1.]])
                matrix = np.array([[2., 0., 12.5], [0., .6, -7.25], [0., 0., 1.]]) @ rotation
                mapping = transform(a, b, matrix)
                expected = np.array([[2*(x*math.cos(angle)-y*math.sin(angle))+12.5,
                                      .6*(x*math.sin(angle)+y*math.cos(angle))-7.25]
                                     for x, y in points])
                converted = transform_points(points, mapping, source=a, destination=b)
                max_known_error = max(max_known_error, float(np.max(np.abs(converted - expected))))
                roundtrip = transform_points(converted, invert_transform(mapping))
                max_roundtrip_error = max(max_roundtrip_error, float(np.max(np.abs(roundtrip - points))))
                np.testing.assert_allclose(converted, expected, atol=1e-6, rtol=0)
                np.testing.assert_allclose(roundtrip, points, atol=1e-6, rtol=0)
        center = np.array([43.25, 17.5])
        shift = np.array([[1., 0., center[0]], [0., 1., center[1]], [0., 0., 1.]])
        around_center = transform(a, b, shift @ rotation @ np.linalg.inv(shift))
        np.testing.assert_allclose(transform_points([center], around_center), [center], atol=1e-6, rtol=0)
        normalized = native_to_normalized([[0, 0], [130, 110], [65, 55]], a)
        np.testing.assert_allclose(normalized, [[0, 0], [1, 1], [.5, .5]], atol=1e-6, rtol=0)
        np.testing.assert_allclose(normalized_to_native(normalized, a), [[0, 0], [130, 110], [65, 55]],
                                   atol=1e-6, rtol=0)
        print(f"Affine max known error={max_known_error:.12g}px, roundtrip error={max_roundtrip_error:.12g}px")

    def test_center_edge_and_four_corner_bbox_clipping(self):
        center = np.array([[0., -2., 11.], [3., 0., 5.]])
        edge = opencv_center_to_edge_transform(center)
        expected = np.array([[0., -2., 12.5], [3., 0., 4.], [0., 0., 1.]])
        np.testing.assert_allclose(edge, expected, atol=1e-6, rtol=0)
        np.testing.assert_allclose(edge_to_opencv_center_transform(edge), validate_transform(center), atol=1e-6, rtol=0)
        mapping = transform(coordinate("src"), coordinate("dst", width=30, height=40), edge)
        geometric = transform_bbox([1, 2, 5, 8], mapping, clip_size=(30, 40))
        self.assertIsNone(geometric.clipped_integer_bbox)
        box = transform_bbox([1, 2, 5, 8], mapping, clip_size=(30, 40), for_extraction=True)
        self.assertEqual(box.polygon, ((8.5, 7.), (8.5, 19.), (-3.5, 19.), (-3.5, 7.)))
        self.assertEqual(box.bbox, (-3.5, 7., 8.5, 19.))
        self.assertEqual(box.clipped_bbox, (0., 7., 8.5, 19.))
        self.assertEqual(box.clipped_integer_bbox, (0, 7, 9, 19))
        outside = transform_bbox([1, 30, 5, 40], mapping, clip_size=(30, 40))
        self.assertIsNone(outside.clipped_bbox)
        self.assertIsNone(outside.clipped_integer_bbox)
        self.assertEqual(outside.reason, "OUTSIDE_IMAGE")
        diamond = transform(coordinate("diamond"), coordinate("clip", width=10, height=10),
                            [[.9, -.9, 11], [.9, .9, 11], [0, 0, 1]])
        missed = transform_bbox([-1, -1, 1, 1], diamond, clip_size=(10, 10))
        self.assertLess(missed.bbox[0], 10)
        self.assertLess(missed.bbox[1], 10)
        self.assertIsNone(missed.clipped_bbox)
        self.assertEqual(missed.reason, "OUTSIDE_IMAGE")
        np.testing.assert_allclose(transform_points(box.polygon, invert_transform(mapping)),
                                   [[1, 2], [5, 2], [5, 8], [1, 8]], atol=1e-6, rtol=0)

    def test_boolean_mask_identity_translation_and_rotation(self):
        source = coordinate("src", width=7, height=5)
        target = coordinate("dst", frame="target", width=10, height=8)
        mask = np.zeros((5, 7), bool)
        mask[1:4, 2:5] = True
        np.testing.assert_array_equal(transform_mask(mask, transform(source, source, np.eye(3))), mask)
        shifted = transform_mask(mask, transform(source, target, [[1, 0, 2], [0, 1, 1], [0, 0, 1]]))
        expected = np.zeros((8, 10), bool)
        expected[2:5, 4:7] = True
        np.testing.assert_array_equal(shifted, expected)
        rotated_frame = coordinate("rotated", space="PROCESSING", width=5, height=7)
        rotated = transform_mask(mask, transform(source, rotated_frame, [[0, -1, 5], [1, 0, 0], [0, 0, 1]]))
        np.testing.assert_array_equal(rotated, np.rot90(mask, -1))
        with self.assertRaisesRegex(ValueError, "Support"):
            transform_mask(mask, transform(source, source, np.eye(3)), mask_kind="SUPPORT")
        with self.assertRaises(ValueError):
            transform_mask(mask.astype(np.uint8), transform(source, source, np.eye(3)))

    def test_invalid_matrices_and_mismatched_frames_are_rejected(self):
        bad = [np.zeros((3, 3)), np.eye(4), [[1, 0, float("nan")], [0, 1, 0]],
               [[1, 0, 0], [0, float("inf"), 0]], [[1, 0, 0], [0, 1, 0], [1e-14, 0, 1]],
               [[1, 0, 0], [0, 1e-13, 0], [0, 0, 1]],
               [[1, 0, 1e18], [0, 1, 1e18], [0, 0, 1]]]
        for matrix in bad:
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                validate_transform(matrix)
        a = coordinate("a", "ref")
        b = coordinate("b", "ref")
        b_wrong = coordinate("b", "target")
        c = coordinate("c", "target")
        first = transform(a, b, np.eye(3), "first")
        with self.assertRaises(ValueError):
            compose_transforms(first, transform(b_wrong, c, np.eye(3), "second"))
        with self.assertRaises(ValueError):
            transform_points([[1, 2]], first, source=b)
        invalid = CoordinateTransform("invalid", a, b, None, "test", "INVALID", ("NO_MATRIX",))
        with self.assertRaises(ValueError):
            invert_transform(invalid)
        with self.assertRaises(ValueError):
            SpatialLocation(b, "PROJECTED", bbox=(0, 0, 1, 1), transforms=(first,))
        with self.assertRaises(ValueError):
            SpatialLocation(b, "PROJECTED", bbox=(0, 0, 1, 1), transforms=(first,), support_confirmed=True)
        location = SpatialLocation(b, "PROJECTED", bbox=(0, 0, 1, 1), transforms=(first,),
                                   support_confirmed=True, alignment_reliable=True)
        self.assertEqual(location.transform_ids, ("first",))
        self.assertEqual(location.frame_id, "ref")
        self.assertEqual(SpatialLocation(a, "UNAVAILABLE", reason_codes=("NO_SUPPORT",)).bbox, None)
        with self.assertRaises(ValueError):
            SpatialLocation(a, "UNAVAILABLE", bbox=(0, 0, 1, 1), reason_codes=("NO_SUPPORT",))

    def test_existing_roi_json_mask_roundtrip_and_frame_binding(self):
        shape = (100, 120, 3)
        examples = ({"roi": [.1, .2, .8, .9]}, {"roi": [.5, .1, .51, .8]},
                    [[.1, .2], [.8, .2], [.7, .8], [.1, .9]])
        for data in examples:
            with self.subTest(data=data):
                settings = roi_file_settings(json.loads(json.dumps(data)))
                original = roi_mask(shape, roi=settings.get("roi"), polygon=settings.get("roi_polygon"))
                restored = roi_mask(shape, **{"roi": settings.get("roi"), "polygon": settings.get("roi_polygon")})
                np.testing.assert_array_equal(original, restored)
                roi = comparison_roi("frame", original, settings.get("roi"), settings.get("roi_polygon"))
                self.assertEqual(roi.coordinate_id, "frame:native")
                self.assertEqual(roi.frame_id, "frame")
                np.testing.assert_array_equal(roi.mask, original)
                self.assertTrue(roi.polygon_coordinate_id.startswith("frame:"))
                if roi.polygon_convention == "LEGACY_NORMALIZED_RECTANGLE":
                    serialized = {"roi": [*roi.polygon[0], *roi.polygon[2]]}
                else:
                    serialized = roi.polygon
                saved = json.loads(json.dumps(serialized))
                saved_settings = roi_file_settings(saved)
                np.testing.assert_array_equal(
                    roi_mask(shape, roi=saved_settings.get("roi"), polygon=saved_settings.get("roi_polygon")),
                    original)

    def test_pipeline_exposes_both_registration_directions_without_changing_results(self):
        image = np.full((100, 120, 3), 255, np.uint8)
        data = cv2.imencode(".png", image)[1].tobytes()
        reference = load_frame_bytes(data, "ref.png", "REFERENCE")
        image[20, 20] = 0
        target = load_frame_bytes(cv2.imencode(".png", image)[1].tobytes(), "target.png", "TARGET")
        result = run_pipeline(reference, target, config=Config(registration=False, roi=(0, 0, 1, 1)))
        self.assertEqual(result["changes"], [])
        self.assertEqual(result["requested_roi"].coordinate_id, target.native_coordinate.coordinate_id)
        r2t = result["coordinate_transforms"]["reference_to_target"]
        t2r = result["coordinate_transforms"]["target_to_reference"]
        self.assertEqual((r2t.source.frame_id, r2t.destination.frame_id), (reference.frame_id, target.frame_id))
        self.assertEqual((t2r.source.frame_id, t2r.destination.frame_id), (target.frame_id, reference.frame_id))
        np.testing.assert_allclose(t2r.matrix @ r2t.matrix, np.eye(3), atol=1e-6, rtol=0)
        self.assertEqual(result["alignment"]["coordinate_contract"]["mask_coordinate_id"], target.native_coordinate.coordinate_id)
        self.assertFalse(result["alignment"]["verified"])
        self.assertEqual(result["alignment_result"].reference_frame_id, reference.frame_id)
        self.assertEqual(result["alignment_result"].target_frame_id, target.frame_id)
        np.testing.assert_array_equal(result["alignment_result"].matrix_r2t, r2t.matrix)
        self.assertEqual(result["alignment_result"].validation_status, "UNVERIFIED")
        self.assertIsNone(reference.pdf_metadata)

    def test_existing_opencv_registration_is_only_adapted_not_changed(self):
        image = np.full((400, 500, 3), 255, np.uint8)
        rng = np.random.default_rng(42)
        for x, y in rng.integers([20, 20], [450, 350], size=(90, 2)):
            cv2.rectangle(image, (int(x), int(y)), (int(x+12), int(y+9)), (0, 0, 0), 2)
        target_image = cv2.warpAffine(image, np.float32([[1, 0, 9], [0, 1, 6]]),
                                      (500, 400), borderValue=(255, 255, 255))
        reference = load_frame_bytes(cv2.imencode(".png", image)[1].tobytes(), "ref.png", "REFERENCE")
        target = load_frame_bytes(cv2.imencode(".png", target_image)[1].tobytes(), "target.png", "TARGET")
        config = Config(roi=(0, 0, 1, 1))
        baseline = run_pipeline(image, target_image, config=config)
        adapted = run_pipeline(reference, target, config=config)
        np.testing.assert_array_equal(adapted["alignment"]["matrix"], baseline["alignment"]["matrix"])
        for name in ("comparison_mask", "subject_roi_mask", "added_mask", "removed_mask", "target_result"):
            np.testing.assert_array_equal(adapted[name], baseline[name])
        center = np.array([[30., 40.], [250., 200.]])
        cv_matrix = np.asarray(baseline["alignment"]["matrix"])
        expected_edge = center @ cv_matrix[:2, :2].T + cv_matrix[:2, 2] + .5
        edge = transform_points(center + .5, adapted["coordinate_transforms"]["reference_to_target"])
        np.testing.assert_allclose(edge, expected_edge, atol=1e-6, rtol=0)


class PdfCoordinateTests(unittest.TestCase):
    def test_user_unit_with_rotation_and_crop_matches_render(self):
        max_error = max_center_error = 0.
        for rotation in (0, 90, 180, 270):
            with fitz.open() as pdf:
                page = pdf.new_page(width=240, height=190)
                page.draw_rect(fitz.Rect(65, 55, 75, 65), color=None, fill=(0, 0, 0))
                page.set_cropbox(fitz.Rect(30, 20, 210, 160))
                page.set_rotation(rotation)
                pdf.xref_set_key(page.xref, "UserUnit", "2")
                data = pdf.tobytes()
            with fitz.open(stream=data, filetype="pdf") as pdf:
                vector = pdf[0].get_drawings()[0]["rect"]
                for scale in (1., 1.3, 1.75, 2.25):
                    with self.subTest(rotation=rotation, scale=scale):
                        frame = load_frame_bytes(data, "unit.pdf", "REFERENCE", zoom=scale)
                        metadata = frame.pdf_metadata
                        predicted = np.asarray(transform_bbox(vector, metadata.page_to_native).bbox)
                        ys, xs = np.where(np.all(frame.image < 128, axis=2))
                        measured = np.array([xs.min(), ys.min(), xs.max()+1, ys.max()+1])
                        error = float(np.max(np.abs(predicted - measured)))
                        max_error = max(max_error, error)
                        self.assertLessEqual(error, 1.)
                        user_center = transform_points([[70, 130]], metadata.pdf_user_to_page)
                        user_center = pdf_page_to_native(user_center, frame)[0]
                        actual_center = np.array([(xs.min()+xs.max()+1)/2, (ys.min()+ys.max()+1)/2])
                        center_error = float(np.max(np.abs(user_center - actual_center)))
                        max_center_error = max(max_center_error, center_error)
                        self.assertLessEqual(center_error, 1.)
        print(f"PDF UserUnit + rotation max vector error={max_error:.6f}px, "
              f"max user center error={max_center_error:.6f}px")

    def test_nonzero_pixmap_origin_is_subtracted_from_real_render(self):
        with fitz.open() as pdf:
            page = pdf.new_page(width=120, height=100)
            page.draw_rect(fitz.Rect(20, 30, 30, 40), color=None, fill=(0, 0, 0))
            page.set_rotation(90)
            render = fitz.Matrix(1.3, 1.3).pretranslate(13, -7)
            pixmap = page.get_pixmap(matrix=render, colorspace=fitz.csRGB, alpha=False)
            self.assertNotEqual((pixmap.x, pixmap.y), (0, 0))
            image = np.frombuffer(pixmap.samples, np.uint8).reshape(pixmap.height, pixmap.width, 3)
            page_coords = coordinate("page", space="PDF_PAGE", width=120, height=100)
            native = coordinate("native", width=pixmap.width, height=pixmap.height)
            mapping = transform(page_coords, native,
                                _page_to_native(_matrix(render), _matrix(page.rotation_matrix),
                                                (pixmap.x, pixmap.y)))
            predicted = np.asarray(transform_bbox(page.get_drawings()[0]["rect"], mapping).bbox)
            ys, xs = np.where(np.all(image < 128, axis=2))
            measured = np.array([xs.min(), ys.min(), xs.max()+1, ys.max()+1])
            self.assertLessEqual(np.max(np.abs(predicted - measured)), 1.)

    def test_rotated_cropped_pdf_vectors_text_and_user_space_match_pixels(self):
        max_vector_error = 0.
        max_user_error = 0.
        for rotation in (0, 90, 180, 270):
            with fitz.open() as pdf:
                page = pdf.new_page(width=240, height=190)
                page.set_mediabox(fitz.Rect(10, 20, 250, 210))
                page.draw_rect(fitz.Rect(65, 55, 75, 65), color=None, fill=(0, 0, 0))
                page.insert_text((100, 90), "I", fontname="helv", fontsize=20, color=(1, 0, 0))
                page.set_cropbox(fitz.Rect(25, 15, 205, 155))
                page.set_rotation(rotation)
                data = pdf.tobytes()
            with fitz.open(stream=data, filetype="pdf") as pdf:
                page = pdf[0]
                vector = tuple(page.get_drawings()[0]["rect"])
                character = page.get_text("rawdict")["blocks"][0]["lines"][0]["spans"][0]["chars"][0]
                for scale in (1., 1.3, 1.75, 2.25):
                    with self.subTest(rotation=rotation, scale=scale):
                        frame = load_frame_bytes(data, "page.pdf", "TARGET", zoom=scale)
                        metadata = frame.pdf_metadata
                        expected_pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB, alpha=False)
                        original_bgr = cv2.cvtColor(np.frombuffer(expected_pix.samples, np.uint8).reshape(
                            expected_pix.height, expected_pix.width, 3), cv2.COLOR_RGB2BGR)
                        np.testing.assert_array_equal(frame.image, original_bgr)
                        self.assertEqual(metadata.media_box, (10., 20., 250., 210.))
                        self.assertEqual(metadata.crop_box, (25., 15., 205., 155.))
                        self.assertEqual(metadata.page_rotation, rotation)
                        self.assertEqual(metadata.pixmap_origin, (expected_pix.x, expected_pix.y))
                        self.assertEqual(metadata.pixmap_size, (frame.width, frame.height))
                        predicted = np.asarray(transform_bbox(vector, metadata.page_to_native).bbox)
                        ys, xs = np.where(np.all(frame.image < 128, axis=2))
                        measured = np.array([xs.min(), ys.min(), xs.max()+1, ys.max()+1])
                        vector_error = float(np.max(np.abs(predicted - measured)))
                        max_vector_error = max(max_vector_error, vector_error)
                        self.assertLessEqual(vector_error, 1.)
                        # The unrotated PDF content stream contains "75 145 10 10 re".
                        user_center = transform_points([[80, 150]], metadata.pdf_user_to_page)
                        user_center = pdf_page_to_native(user_center, frame)[0]
                        measured_center = np.array([(xs.min()+xs.max()+1)/2, (ys.min()+ys.max()+1)/2])
                        user_error = float(np.max(np.abs(user_center - measured_center)))
                        max_user_error = max(max_user_error, user_error)
                        self.assertLessEqual(user_error, 1.)
                        np.testing.assert_allclose(native_to_pdf_page(pdf_page_to_native([[55, 45]], frame), frame),
                                                   [[55, 45]], atol=1e-6, rtol=0)
                        text_box = transform_bbox(character["bbox"], metadata.page_to_native).bbox
                        red = ((frame.image[:, :, 2] > 180) & (frame.image[:, :, 0] < 130) &
                               (frame.image[:, :, 1] < 130))
                        text_y, text_x = np.where(red)
                        self.assertGreater(len(text_x), 0)
                        self.assertGreaterEqual(text_x.min(), math.floor(text_box[0]) - 1)
                        self.assertGreaterEqual(text_y.min(), math.floor(text_box[1]) - 1)
                        self.assertLessEqual(text_x.max()+1, math.ceil(text_box[2]) + 1)
                        self.assertLessEqual(text_y.max()+1, math.ceil(text_box[3]) + 1)
        print(f"PDF actual pixels: max vector edge error={max_vector_error:.6f}px, "
              f"max PDF user center error={max_user_error:.6f}px")

    def test_distinct_pdf_frames_scales_and_pickle_metadata(self):
        with fitz.open() as pdf:
            pdf.new_page(width=100, height=120)
            data = pdf.tobytes()
        ref = load_frame_bytes(data, "sample.pdf", "REFERENCE", zoom=1.3)
        target = load_frame_bytes(data, "sample.pdf", "TARGET", zoom=2.25)
        self.assertNotEqual(ref.native_coordinate.coordinate_id, target.native_coordinate.coordinate_id)
        self.assertNotEqual((ref.width, ref.height), (target.width, target.height))
        self.assertEqual(ref.pdf_metadata.page_to_native.source.frame_id, ref.frame_id)
        restored = pickle.loads(pickle.dumps(target))
        self.assertEqual(restored.pdf_metadata.page_to_native.destination, restored.native_coordinate)
        with self.assertRaises(ValueError):
            restored.pdf_metadata.page_to_native.matrix[0, 0] = 0
        with self.assertRaises(ValueError):
            transform_points([[1, 1]], ref.pdf_metadata.page_to_native, destination=target.native_coordinate)
