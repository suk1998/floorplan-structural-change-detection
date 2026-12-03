import json
import unittest

import numpy as np
import pymupdf

from floorplan_change.circular_symbol_observation import frame_crops
from floorplan_change.coordinates import transform_points
from floorplan_change.ui.pdf_loader import load_frame_bytes


class CircularCodeObservationTests(unittest.TestCase):
    def frame(self):
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=100, height=80)
            page.draw_circle((40, 35), 12)
            page.draw_line((28, 35), (52, 35))
            page.insert_text((37, 32), "2", fontsize=7)
            page.insert_text((31, 42), "WD", fontsize=7)
            page.set_rotation(90)
            data = pdf.tobytes()
        return load_frame_bytes(data, "circle.pdf", "REFERENCE", zoom=2)

    def circle(self, frame):
        return {
            "frame_id": frame.frame_id,
            "coordinate_id": frame.native_coordinate.coordinate_id,
            "bbox_native": [30.25, 40.5, 65.75, 76.],
            "center_native": [48., 58.25],
        }

    def test_halves_partition_original_pixels_and_keep_frame_based_normalization(self):
        frame = self.frame()
        source = frame.image.copy()
        circle = self.circle(frame)
        geometry, crops = frame_crops(frame, circle)
        left, top, right, bottom = geometry["crop_bbox_native"]
        np.testing.assert_array_equal(crops["original"], source[top:bottom, left:right])
        np.testing.assert_array_equal(np.concatenate([crops["upper"], crops["lower"]]), crops["original"])
        self.assertEqual(crops["upper_64x32"].shape, (32, 64, 3))
        self.assertEqual(crops["lower_64x32"].shape, (32, 64, 3))
        np.testing.assert_array_equal(frame.image, source)
        expected = transform_points([circle["center_native"]], frame.pdf_metadata.native_to_page)[0]
        np.testing.assert_allclose(geometry["pdf_page"]["center"], expected)
        self.assertAlmostEqual(geometry["pdf_page"]["radius_points"], geometry["radius_native_px"]/2)
        self.assertIsNone(geometry["detected_divider"])
        json.dumps(geometry, allow_nan=False)

    def test_frame_mismatch_and_out_of_bounds_are_not_silently_clipped(self):
        frame = self.frame()
        circle = self.circle(frame)
        with self.assertRaisesRegex(ValueError, "same native drawing frame"):
            frame_crops(frame, {**circle, "frame_id": "other-frame"})
        with self.assertRaisesRegex(ValueError, "fully inside"):
            frame_crops(frame, {**circle, "bbox_native": [-1, 0, 65.75, 76.]})
        with self.assertRaisesRegex(ValueError, "center disagrees"):
            frame_crops(frame, {**circle, "center_native": [47., 58.25]})


if __name__ == "__main__":
    unittest.main()
