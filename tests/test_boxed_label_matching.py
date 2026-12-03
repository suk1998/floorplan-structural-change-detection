import unittest
from dataclasses import replace

import cv2
import numpy as np

from floorplan_change.boxed_label_matching import match_label_frames
from floorplan_change.contracts import DrawingFrame


class BoxedLabelMatchingTests(unittest.TestCase):
    def setUp(self):
        image = np.full((80, 100, 3), 255, np.uint8)
        cv2.putText(image, "A", (15, 23), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
        cv2.putText(image, "B", (15, 48), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
        self.reference = DrawingFrame("ref", "REFERENCE", "IMAGE", "ref-hash", None, 100, 80, None, 0, image)
        target_image = np.full_like(image, 255)
        cv2.putText(target_image, "A", (16, 23), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
        self.target = DrawingFrame("target", "TARGET", "IMAGE", "target-hash", None, 100, 80, None, 0,
                                   target_image)

        def graph(frame, boxes):
            return {
                "frame_id": frame.frame_id, "role": frame.role,
                "coordinate_id": frame.native_coordinate.coordinate_id,
                "source_sha256": frame.source_sha256, "page_index": frame.page_index,
                "boxed_label_observations": {"frames": [
                    {"frame_id": frame.frame_id, "frame_role": frame.role,
                     "coordinate_id": frame.native_coordinate.coordinate_id,
                     "label_frame_observation_id": identifier, "bbox": box}
                    for identifier, box in boxes
                ]},
            }
        self.reference_graph = graph(self.reference, [
            ("ref-a", [5, 5, 45, 28]), ("ref-b", [5, 30, 45, 53]),
        ])
        self.target_graph = graph(self.target, [
            ("target-a", [5, 5, 45, 28]), ("target-blank", [5, 30, 45, 53]),
        ])
        self.annotations = {"reference_frame_id": "ref", "templates": [
            {"label_frame_observation_id": "ref-a", "label": "침실1"},
            {"label_frame_observation_id": "ref-b", "label": "침실2"},
        ]}

    def test_match_uses_images_without_inventing_text_geometry(self):
        result = match_label_frames(self.reference, self.reference_graph, self.target,
                                    self.target_graph, self.annotations)
        matched, blank = result["matches"]
        self.assertEqual(matched["canonical_space_candidate"], "침실1")
        self.assertEqual(matched["status"], "REVIEW_CANDIDATE")
        self.assertEqual(matched["ranked_candidates"][0]["reference_label_frame_observation_id"], "ref-a")
        self.assertIsNone(matched["text_bbox_native"])
        self.assertEqual(blank["status"], "UNRESOLVED")
        self.assertIsNone(blank["canonical_space_candidate"])
        self.assertEqual(blank["reason_codes"], ["NO_VISIBLE_INK"])

    def test_identical_images_with_different_labels_are_ambiguous(self):
        image = self.reference.image.copy()
        image[30:53, 5:45] = image[5:28, 5:45]
        reference = replace(self.reference, image=image)
        result = match_label_frames(reference, self.reference_graph, self.target,
                                    self.target_graph, self.annotations)
        matched = result["matches"][0]
        self.assertEqual(matched["status"], "UNRESOLVED")
        self.assertIsNone(matched["canonical_space_candidate"])
        self.assertEqual(matched["reason_codes"], ["AMBIGUOUS_LABELS"])

    def test_missing_competitor_and_mismatched_frames_never_confirm(self):
        annotations = {**self.annotations, "templates": self.annotations["templates"][:1]}
        result = match_label_frames(self.reference, self.reference_graph, self.target,
                                    self.target_graph, annotations)
        self.assertEqual(result["matches"][0]["reason_codes"], ["NO_COMPETING_LABEL"])
        with self.assertRaisesRegex(ValueError, "same drawing frame"):
            match_label_frames(self.reference, self.target_graph, self.target, self.target_graph, annotations)
        annotations = {**annotations, "reference_frame_id": "other"}
        with self.assertRaisesRegex(ValueError, "reference drawing frame"):
            match_label_frames(self.reference, self.reference_graph, self.target, self.target_graph, annotations)

    def test_invalid_or_blank_templates_are_rejected(self):
        annotations = {**self.annotations, "templates": [
            {"label_frame_observation_id": "not-a-box", "label": "침실1"}]}
        with self.assertRaisesRegex(ValueError, "present in the reference graph"):
            match_label_frames(self.reference, self.reference_graph, self.target, self.target_graph, annotations)
        image = self.reference.image.copy()
        image[5:28, 5:45] = 255
        reference = replace(self.reference, image=image)
        with self.assertRaisesRegex(ValueError, "blank interior"):
            match_label_frames(reference, self.reference_graph, self.target,
                               self.target_graph, self.annotations)


if __name__ == "__main__":
    unittest.main()
