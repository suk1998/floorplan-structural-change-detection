import copy
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from comparison_validation.stage07_evidence_fusion.integrated_runner import run_from_frames, run_from_inputs
from floorplan_change.config import Config
from floorplan_change.contracts import DrawingFrame
from floorplan_change.evidence_fusion import bounded_reobserve, fuse_evidence, possible_relationships


def evidence(identifier, algorithm, bbox, observation_ids=None):
    def location(frame, status, transform=None):
        return {"frame_id": frame, "coordinate_id": frame + ":native", "status": status,
                "bbox": bbox, "transform_id": transform, "reason_codes": []}
    return {
        "evidence_id": identifier, "source_algorithm": algorithm,
        "reference_frame_id": "ref", "target_frame_id": "target",
        "reference_geometry": location("ref", "PROJECTED", "t2r"),
        "target_geometry": location("target", "OBSERVED"),
        "comparison_geometry": location("target", "OBSERVED"),
        "transform_id": "r2t", "observations": {"before": None, "after": None},
        "coverage": "COMPARABLE", "comparability": "COMPARABLE",
        "source_observation_ids": observation_ids or [identifier],
        "lineage": {"source": identifier}, "uncertainty": ["REVIEW"],
        "reason_codes": [], "event_eligible": True,
    }


class EvidenceFusionTests(unittest.TestCase):
    def test_single_evidence_is_preserved(self):
        original = evidence("a", "R", [1, 1, 5, 5])
        before = copy.deepcopy(original)
        fused = fuse_evidence([original])
        self.assertEqual(original, before)
        self.assertEqual(fused["evidence"], [before])
        self.assertEqual(fused["events"][0]["source_evidence_ids"], ["a"])
        self.assertEqual(fused["events"][0]["change_type"], "UNKNOWN_CHANGE")
        self.assertEqual(fused["events"][0]["provisional_status"], "REVIEW")

    def test_overlapping_evidence_is_not_silently_merged(self):
        a = evidence("a", "R", [1, 1, 6, 6])
        b = evidence("b", "T1", [2, 2, 7, 7])
        c = evidence("c", "T1", [7, 2, 9, 7])
        relations = possible_relationships([a, b, c])
        self.assertEqual(len(relations), 1)
        self.assertEqual(relations[0]["relation"], "POSSIBLE_DUPLICATE")
        fused = fuse_evidence([a, b, c], relations)
        self.assertEqual(len(fused["events"]), 3)
        self.assertEqual(len(fused["events"][0]["related_event_ids"]), 1)
        self.assertFalse(fused["events"][2]["related_event_ids"])

    def test_duplicate_merge_requires_verified_identity(self):
        a, b = evidence("a", "R", [0, 0, 4, 4]), evidence("b", "T1", [0, 0, 4, 4])
        relation = {"relation": "DUPLICATE", "evidence_ids": ["a", "b"], "reason_codes": ["IDENTITY"]}
        with self.assertRaises(ValueError):
            fuse_evidence([a, b], [relation])
        relation["identity_status"] = "VERIFIED_SAME_EVENT"
        result = fuse_evidence([a, b], [relation])
        self.assertEqual(result["events"][0]["source_evidence_ids"], ["a", "b"])
        self.assertEqual(len(result["evidence"]), 2)

    def test_invalid_coordinate_and_unsupported_relation_fail_explicitly(self):
        a = evidence("a", "R", [1, 1, 5, 5])
        a["reference_geometry"]["coordinate_id"] = "target:native"
        with self.assertRaises(ValueError):
            fuse_evidence([a])
        with self.assertRaises(ValueError):
            fuse_evidence([evidence("a", "R", [1, 1, 5, 5])],
                          [{"relation": "MADE_UP", "evidence_ids": ["a", "b"], "reason_codes": ["x"]}])

    def test_reobservation_cache_limit_and_failure_preserve_inputs(self):
        requests = [{"cache_key": key, "source_evidence_ids": [key], "reason_codes": ["CONFLICT"]}
                    for key in ["a", "a", "b", "c"]]
        saved = copy.deepcopy(requests)
        def observer(request):
            if request["cache_key"] == "b":
                raise RuntimeError("model failed")
            return {"text": "test"}
        report = bounded_reobserve(requests, observer, max_calls=2)
        self.assertEqual(requests, saved)
        self.assertEqual([x["status"] for x in report["records"]],
                         ["COMPLETED", "CACHED", "FAILED", "NOT_PROCESSED_LIMIT"])
        self.assertEqual(report["calls"], 2)
        self.assertIn("model failed", report["records"][2]["error"])

    def test_reproducibility_and_non_event_evidence(self):
        items = [evidence("b", "T1", [1, 1, 3, 3]), evidence("a", "R", [1, 1, 3, 3])]
        items[1]["event_eligible"] = False
        one = fuse_evidence(items)
        two = fuse_evidence(list(reversed(items)))
        self.assertEqual(one["events"], two["events"])
        self.assertEqual(len(one["evidence"]), 2)
        self.assertEqual(len(one["events"]), 1)

    def test_actual_frame_pipeline_preserves_independent_ocr(self):
        image = np.full((80, 80, 3), 255, dtype=np.uint8)
        reference = DrawingFrame("ref", "REFERENCE", "IMAGE", "r", None, 80, 80, None, 0, image)
        target = DrawingFrame("target", "TARGET", "IMAGE", "t", None, 80, 80, None, 0, image)
        observations = []
        for frame, raw in ((reference, "1"), (target, "2")):
            observations.append({
                "observation_id": frame.frame_id + "-ocr", "engine_id": "ppocrv5",
                "frame_role": frame.role, "frame_id": frame.frame_id,
                "coordinate_id": frame.native_coordinate.coordinate_id, "source_view": "FULL_ROI",
                "native_polygon": [[20, 20], [30, 20], [30, 30], [20, 30]],
                "native_bbox_xyxy_edge": [20, 20, 30, 30], "raw_text": raw,
            })
        result = run_from_frames(reference, target, Config(roi=(.1, .1, .9, .9)), observations)
        self.assertEqual(len(result["raw_ocr_items"]), 2)
        self.assertEqual(len(result["text_items"]), 1)
        self.assertEqual(result["text_items"][0]["observations"]["before"], "1")
        self.assertEqual(result["text_items"][0]["observations"]["after"], "2")
        self.assertEqual(len(result["fused"]["events"]), 1)
        self.assertEqual(result["fused"]["events"][0]["provisional_status"], "REVIEW")
        observations[0]["engine_id"] = "GLM-OCR"
        with self.assertRaisesRegex(ValueError, "Only PP-OCR"):
            run_from_frames(reference, target, Config(roi=(.1, .1, .9, .9)), observations)

    def test_detector_runs_when_raster_has_no_candidates(self):
        image = np.full((80, 80, 3), 255, dtype=np.uint8)
        reference = DrawingFrame("ref", "REFERENCE", "IMAGE", "r", None, 80, 80, None, 0, image)
        target = DrawingFrame("target", "TARGET", "IMAGE", "t", None, 80, 80, None, 0, image)
        calls = []
        def detector(ref, tgt, raster):
            calls.append(len(raster["changes"]))
            return [], {"status": "SUCCEEDED"}
        result = run_from_inputs(reference, target, Config(roi=(.1, .1, .9, .9)), detector)
        self.assertEqual(calls, [0])
        self.assertEqual(result["ocr_detector_timing"]["status"], "SUCCEEDED")

    def test_unverified_move_and_relation_are_rejected(self):
        item = evidence("a", "T1", [1, 1, 4, 4])
        item["change_type_assessment"] = {"type": "MOVED", "status": "SUPPORTED",
                                          "reason_codes": ["REQUESTED"]}
        with self.assertRaisesRegex(ValueError, "verified object correspondence"):
            fuse_evidence([item])
        item["change_type_assessment"] = {"type": "RELATION_CHANGED", "status": "SUPPORTED",
                                          "reason_codes": ["REQUESTED"]}
        with self.assertRaisesRegex(ValueError, "observed relationships"):
            fuse_evidence([item])

    def test_failed_alignment_is_not_sent_to_detector(self):
        detector = Mock()
        raster = {"alignment_result": SimpleNamespace(status="FAILED", validation_status="REJECTED")}
        with patch("comparison_validation.stage07_evidence_fusion.integrated_runner.run_pipeline",
                   return_value=raster):
            with self.assertRaisesRegex(ValueError, "verified alignment"):
                run_from_inputs(None, None, None, detector)
        detector.assert_not_called()


if __name__ == "__main__":
    unittest.main()
