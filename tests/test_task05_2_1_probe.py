import unittest

import numpy as np

from comparison_validation.stage06_ocr import task05_2_1_probe


class Task0521ProbeTests(unittest.TestCase):
    def test_bbox_iou_and_overlap_are_symmetric(self):
        first = [10., 10., 30., 30.]
        second = [15., 15., 25., 25.]
        iou = task05_2_1_probe._bbox_iou(first, second)
        self.assertGreater(iou, 0.)
        self.assertEqual(
            task05_2_1_probe._bbox_iou(first, second),
            task05_2_1_probe._bbox_iou(second, first))
        self.assertTrue(
            task05_2_1_probe._overlap(first, second))

    def test_empty_strings_are_not_nonempty_text(self):
        text = ""
        self.assertFalse(str(text).strip())
        self.assertEqual(task05_2_1_probe._normalize(text), "")

    def test_native_polygon_restores_view_coordinates(self):
        view = type("View", (), {})()
        view.native_to_view = np.array([
            [1., 0., -100.],
            [0., 1., -200.],
            [0., 0., 1.],
        ], dtype=float)
        polygon = task05_2_1_probe._view_native_polygon(
            [[10., 10.], [20., 10.], [20., 20.], [10., 20.]],
            view)
        self.assertEqual(polygon,
                         [[110.0, 210.0], [120.0, 210.0],
                          [120.0, 220.0], [110.0, 220.0]])


if __name__ == "__main__":
    unittest.main()
