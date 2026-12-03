import unittest
import tempfile
import copy
from pathlib import Path

import fitz
import numpy as np

from comparison_validation.stage06_ocr.task05_3_probe import region_groups
from comparison_validation.stage06_ocr.task05_3_components import select_components
from comparison_validation.stage06_ocr.task05_3_symbol import (
    local_pdf_render, masking_inputs,
)


def observation(identifier, engine, bbox, text, frame="frame"):
    return {
        "observation_id": identifier,
        "engine_id": engine,
        "frame_id": frame,
        "coordinate_id": frame + ":native",
        "frame_role": "REFERENCE",
        "native_bbox_xyxy_edge": bbox,
        "raw_text": text,
    }


class SpatialUnionTests(unittest.TestCase):
    def test_overlap_links_different_text_and_preserves_every_source(self):
        source = [
            observation("a", "ppocrv5", [0, 0, 20, 10], "WD"),
            observation("b", "ppocrv6", [0, 0, 10, 10], "W"),
            observation("c", "ppocrv5", [40, 0, 50, 10], ""),
            observation("d", "ppocrv6", [0, 0, 20, 10], "WD", frame="other"),
        ]
        original = copy.deepcopy(source)
        groups, links = region_groups(source)
        self.assertEqual(source, original)
        combined = next(g for g in groups if "a" in g["observation_ids"])
        self.assertEqual(combined["observation_ids"], ["a", "b"])
        self.assertEqual(combined["text_relation"], "CONFLICT_OR_SEGMENTATION_DIFFERENCE")
        self.assertEqual({i for g in groups for i in g["observation_ids"]},
                         {"a", "b", "c", "d"})
        self.assertEqual(len(links), 1)

    def test_empty_recognition_does_not_make_text_agreement(self):
        groups, _ = region_groups([
            observation("a", "ppocrv5", [0, 0, 10, 10], ""),
            observation("b", "ppocrv6", [0, 0, 10, 10], "1"),
        ])
        self.assertEqual(groups[0]["text_relation"], "RECOGNITION_UNAVAILABLE")

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            region_groups([
                observation("same", "ppocrv5", [0, 0, 10, 10], "A"),
                observation("same", "ppocrv6", [0, 0, 10, 10], "A"),
            ])

    def test_components_keep_partial_without_inventing_numeric(self):
        record = {"native_crop_bbox_xyxy_edge": [0, 0, 40, 40], "frame_id": "frame"}
        geometry = {"native_center_xy": [20, 20], "native_axes_xy": [32, 32],
                    "native_angle_degrees": 0}
        observations = [
            observation("letter", "ppocrv5", [12, 22, 27, 30], "PD"),
            observation("other_frame", "ppocrv6", [12, 10, 22, 18], "2", frame="other"),
        ]
        result = select_components(record, geometry, observations)
        self.assertEqual(list(result), ["letters"])
        self.assertEqual(result["letters"]["observation_id"], "letter")

    def test_mask_preserves_interior_and_records_removed_ink(self):
        image = np.full((30, 30, 3), 255, np.uint8)
        image[15, 15] = 0
        image[1, 1] = 0
        image[1, 2] = 220
        geometry = {"native_center_xy": [115, 215], "native_axes_xy": [20, 20],
                    "native_angle_degrees": 0}
        masked, removed = masking_inputs(image, [100, 200, 130, 230], geometry)
        self.assertEqual(masked[15, 15].tolist(), [0, 0, 0])
        self.assertEqual(masked[1, 1].tolist(), [255, 255, 255])
        self.assertEqual(removed[1, 1], 255)
        self.assertEqual(removed[1, 2], 255)
        self.assertEqual(removed[15, 15], 0)

    def test_pdf_local_render_native_coordinate_transform(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "four-pages.pdf"
            doc = fitz.open()
            for _ in range(4):
                page = doc.new_page(width=100, height=100)
                page.draw_rect(fitz.Rect(10, 10, 30, 30), color=(0, 0, 0))
            doc.save(str(path))
            doc.close()
            bbox = [20, 20, 60, 60]
            local, matrix, origin = local_pdf_render(path, bbox, 6)
            self.assertEqual(local.shape[:2], (120, 120))
            point = np.asarray(matrix) @ np.asarray([bbox[0], bbox[1], 1])
            np.testing.assert_allclose(point[:2], [0, 0])
            self.assertEqual(origin, [60, 60])


if __name__ == "__main__":
    unittest.main()
