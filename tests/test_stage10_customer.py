import csv
import io
import sys
import unittest
from dataclasses import asdict, fields, make_dataclass
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import cv2
import fitz
import numpy as np

from floorplan_change.config import Config
from floorplan_change.contracts import CoordinateFrame, CoordinateTransform, DrawingFrame
from floorplan_change.ui.customer_pipeline import _customer_visible_events, run_customer_comparison
from floorplan_change.ui.event_view import (
    crop_event, customer_rows, display_description, export_csv, raster_customer_events, render_events,
)
from floorplan_change.ui.pdf_loader import load_frame_bytes
from comparison_validation.stage07_evidence_fusion.run_live_ocr import observe_independently


class CustomerPipelineTests(unittest.TestCase):
    def setUp(self):
        image = np.full((80, 80, 3), 255, np.uint8)
        self.reference = DrawingFrame("ref", "REFERENCE", "IMAGE", "r", None, 80, 80, None, 0, image)
        self.target = DrawingFrame("target", "TARGET", "IMAGE", "t", None, 80, 80, None, 0, image.copy())
        self.config = Config(roi=(.1, .1, .9, .9))

    def observe(self, reference, target, raster, *, engines):
        engine = engines[0]
        observations = []
        for frame, text in ((reference, "1"), (target, "2")):
            observations.append({
                "observation_id": frame.frame_id + "-ocr", "engine_id": engine,
                "frame_role": frame.role, "frame_id": frame.frame_id,
                "coordinate_id": frame.native_coordinate.coordinate_id, "source_view": "FULL_ROI",
                "native_polygon": [[20, 20], [30, 20], [30, 30], [20, 30]],
                "native_bbox_xyxy_edge": [20, 20, 30, 30], "raw_text": text,
            })
        return observations, {engine: {}}

    def test_customer_event_list_keeps_only_raster_and_one_to_one_text_candidates(self):
        evidence = [
            {"evidence_id": "raster", "source_algorithm": "R", "event_eligible": True,
             "observations": {}},
            {"evidence_id": "paired", "source_algorithm": "T1", "event_eligible": True,
             "observations": {"correspondence": {"status": "ONE_TO_ONE"}}},
            {"evidence_id": "unmatched", "source_algorithm": "T1", "event_eligible": True,
             "observations": {"text_relation": "UNMATCHED_REFERENCE_NOT_CONFIRMED_CHANGE"}},
            {"evidence_id": "split", "source_algorithm": "T1", "event_eligible": True,
             "observations": {"correspondence": {"status": "ONE_TO_MANY"}}},
            {"evidence_id": "visual-residual", "source_algorithm": "T2-A", "event_eligible": True,
             "observations": {}},
            {"evidence_id": "native-text", "source_algorithm": "V3", "event_eligible": True,
             "observations": {}},
        ]
        events = [
            {"event_id": item["evidence_id"], "source_evidence_ids": [item["evidence_id"]]}
            for item in evidence
        ]
        original_evidence = [dict(item) for item in evidence]

        visible = _customer_visible_events(events, evidence)

        self.assertEqual([event["event_id"] for event in visible], ["raster", "paired"])
        self.assertEqual(evidence, original_evidence)

    @patch("pathlib.Path.is_dir", return_value=True)
    def test_live_observations_without_raster_candidates_are_verified_and_interpreted(self, _):
        with patch("floorplan_change.ui.customer_pipeline.observe_independently", side_effect=self.observe):
            result = run_customer_comparison(self.reference, self.target, self.config,
                                             [("a.png", b"a"), ("b.png", b"b")])
        customer = result["customer"]
        self.assertEqual(len(result["changes"]), 0)
        self.assertEqual(customer["status"]["fusion"], "COMPLETED")
        self.assertEqual(customer["status"]["ppocrv5"], "NOT_RUN_CONFIGURED")
        self.assertTrue(customer["status"]["ppocrv6"].startswith("COMPLETED"))
        self.assertEqual(customer["status"]["ontology"], "COMPLETED")
        self.assertEqual(len(customer["events"]), 1)
        self.assertEqual(customer["events"][0]["verification_status"], "REVIEW")
        self.assertEqual(customer["interpretations"][0]["before_value"], "1")
        self.assertEqual(customer["interpretations"][0]["after_value"], "2")
        self.assertEqual(len([v for v in customer["evidence"] if v["source_algorithm"] == "ppocrv6"]), 2)

    @patch("pathlib.Path.is_dir", return_value=True)
    def test_semantic_failure_preserves_evidence_and_events(self, _):
        with patch("floorplan_change.ui.customer_pipeline.observe_independently", side_effect=self.observe), \
             patch("floorplan_change.ui.customer_pipeline.interpret_events", side_effect=ValueError("broken")):
            result = run_customer_comparison(self.reference, self.target, self.config,
                                             [("a.png", b"a"), ("b.png", b"b")])
        customer = result["customer"]
        self.assertTrue(customer["status"]["ontology"].startswith("INTERPRETATION_FAILED"))
        self.assertTrue(customer["evidence"])
        self.assertEqual(len(customer["events"]), 1)
        rows = customer_rows(customer["events"], customer["interpretations"], [1, 1])
        self.assertIn("미검증", rows[0]["설명"])

    def test_numbering_export_and_unavailable_location(self):
        geo = {"frame_id": "ref", "coordinate_id": "ref:native", "bbox": [20, 20, 30, 30],
               "status": "OBSERVED", "reason_codes": []}
        missing = {"frame_id": "target", "coordinate_id": "target:native", "bbox": None,
                   "status": "UNAVAILABLE", "reason_codes": ["NO_LOCATION"]}
        event = {"event_id": "event", "source_evidence_ids": ["one"], "change_type": "UNKNOWN_CHANGE",
                 "verification_status": "REVIEW", "reference_geometry": [geo], "target_geometry": [missing]}
        excluded = {**event, "event_id": "excluded", "verification_status": "EXCLUDED"}
        incomparable = {**event, "event_id": "incomparable", "verification_status": "NOT_COMPARABLE"}
        rows = customer_rows([excluded, event, incomparable], [], [4, 5])
        self.assertEqual(rows[0]["번호"], 1)
        csv_rows = list(csv.DictReader(io.StringIO(export_csv(rows).decode("utf-8-sig"))))
        self.assertEqual(csv_rows[0]["Event ID"], "event")
        self.assertEqual(csv_rows[0]["번호"], "1")
        self.assertIn("UNAVAILABLE", csv_rows[0]["Target geometry"])
        self.assertEqual(csv_rows[1]["검증 상태"], "NOT_COMPARABLE")
        rendered = render_events(self.target.image, [event], rows[:1], "target")
        np.testing.assert_array_equal(rendered, self.target.image)
        self.assertEqual(crop_event(self.target.image, event, "target"), (None, "UNAVAILABLE"))

    def test_native_png_keeps_number_visible_for_image_edge_location(self):
        geo = {"frame_id": "target", "coordinate_id": "target:native",
               "bbox": [79, 79, 80, 80], "status": "OBSERVED", "reason_codes": []}
        event = {"event_id": "edge", "source_evidence_ids": ["one"], "change_type": "UNKNOWN_CHANGE",
                 "verification_status": "REVIEW", "reference_geometry": [], "target_geometry": [geo]}
        rows = customer_rows([event], [], [1, 1])
        image = render_events(self.target.image, [event], rows, "target")
        self.assertTrue(np.any(image != self.target.image))

    def test_native_png_labels_use_only_the_event_number(self):
        geo = {"bbox": [20, 20, 30, 30], "status": "OBSERVED"}
        event = {"event_id": "event", "source_evidence_ids": [], "change_type": "UNKNOWN_CHANGE",
                 "verification_status": "REVIEW",
                 "reference_geometry": [{**geo, "status": "PROJECTED"}], "target_geometry": [geo]}
        rows = customer_rows([event], [], [1, 1])
        with patch("floorplan_change.ui.event_view.cv2.putText", wraps=cv2.putText) as put_text:
            render_events(self.reference.image, [event], rows, "reference")
            render_events(self.target.image, [event], rows, "target")
        self.assertEqual([call.args[1] for call in put_text.call_args_list], ["1", "1"])

        event["target_geometry"].append({**geo, "bbox": [40, 40, 50, 50]})
        with patch("floorplan_change.ui.event_view.cv2.putText", wraps=cv2.putText) as put_text:
            render_events(self.target.image, [event], rows, "target")
        self.assertEqual(put_text.call_count, 1)

    def test_customer_description_preserves_uncertain_readings_without_claiming_change(self):
        row = {"검증 상태": "REVIEW"}
        semantic = {"before_value": "WD/2", "after_value": "WD/1", "semantic_change_type": "UNKNOWN_CHANGE"}
        self.assertEqual(display_description(row, semantic),
                         "Reference에서 ‘WD/2’, Target에서 ‘WD/1’ 표기가 관측되었습니다. 동일 대상 여부는 확인되지 않았습니다.")
        semantic["semantic_change_type"] = "TEXT_CHANGED"
        self.assertEqual(display_description(row, semantic), "문자 표기가 ‘WD/2’에서 ‘WD/1’ 표기로 바뀌었습니다.")
        semantic["reason_codes"] = ["READING_CONFLICT"]
        self.assertEqual(display_description(row, semantic), "문자 판독이 서로 달라 내용을 읽을 수 없습니다.")
        self.assertEqual(display_description({"검증 상태": "NOT_COMPARABLE"}, semantic),
                         "해당 영역은 비교할 수 없습니다.")
        self.assertEqual(display_description(row, {}),
                         "도면에서 변경 후보가 검출되었지만, 문자·기호 판독 근거가 없어 구체적인 내용은 미검증입니다.")
        detailed = {"description_ko": "침실3 인근의 문 코드 후보가 WD/2에서 WD/1로 읽혔습니다."}
        self.assertEqual(display_description(row, detailed), detailed["description_ko"])
        fallback = {"description_ko": "해당 영역에서 변경 가능성이 감지되었습니다. 상세 내용은 미검증입니다.",
                    "room_name": "침실3"}
        self.assertEqual(display_description(row, fallback),
                         "침실3 인근에서 변경 후보가 검출되었습니다. 문자·기호 판독 근거가 없어 구체적인 내용은 미검증입니다.")
        observed_values = {**fallback, "before_value": "1030", "after_value": "930"}
        self.assertEqual(display_description(row, observed_values),
                         "침실3 인근: Reference에서 ‘1030’, Target에서 ‘930’ 표기가 관측되었습니다. 동일 대상 여부는 확인되지 않았습니다.")

    def test_legacy_paddleocr_fails_before_initializing_an_unsupported_model(self):
        class LegacyPaddleOCR:
            def __init__(self, **kwargs):
                raise AssertionError("unsupported PaddleOCR must not initialize")

        fake_module = ModuleType("paddleocr")
        fake_module.PaddleOCR = LegacyPaddleOCR
        with patch.dict(sys.modules, {"paddleocr": fake_module}):
            with self.assertRaisesRegex(RuntimeError, "PaddleOCR 3.x"):
                observe_independently(None, None, None)

    @patch("pathlib.Path.is_dir", return_value=True)
    def test_native_pdf_is_read_from_actual_uploaded_bytes(self, _):
        with fitz.open() as pdf:
            page = pdf.new_page(width=80, height=80)
            page.insert_text((20, 25), "SD")
            page.draw_quad(fitz.Quad(
                fitz.Point(10, 10), fitz.Point(60, 10),
                fitz.Point(60, 30), fitz.Point(10, 30),
            ))
            data = pdf.tobytes()
        reference = load_frame_bytes(data, "ref.pdf", "REFERENCE", 1, 1)
        target = load_frame_bytes(data, "target.pdf", "TARGET", 1, 1)
        with patch("floorplan_change.ui.customer_pipeline.observe_independently", side_effect=self.observe):
            result = run_customer_comparison(reference, target, self.config,
                                             [("ref.pdf", data), ("target.pdf", data)])
        customer = result["customer"]
        self.assertEqual(customer["status"]["native_text"], "COMPLETED")
        self.assertEqual(customer["status"]["space_label_frames"], "COMPLETED: 2 vector rectangles")
        self.assertEqual(customer["native_report"]["word_counts"], {"REFERENCE": 1, "TARGET": 1})

    @patch("pathlib.Path.is_dir", return_value=False)
    def test_missing_models_and_zero_candidates_are_reported(self, _):
        with patch("floorplan_change.ui.customer_pipeline.observe_independently") as observe:
            result = run_customer_comparison(self.reference, self.target, self.config,
                                             [("a.png", b"a"), ("b.png", b"b")])
        observe.assert_not_called()
        customer = result["customer"]
        self.assertEqual(customer["status"]["ppocrv5"], "NOT_RUN_CONFIGURED")
        self.assertEqual(customer["status"]["ppocrv6"], "MODEL_UNAVAILABLE")
        self.assertEqual(customer["status"]["fusion"], "COMPLETED")
        self.assertEqual(customer["events"], [])

    def test_unverified_alignment_does_not_run_ocr_or_claim_no_changes(self):
        changed = self.target.image.copy()
        changed[20:40, 20:40] = 0
        target = DrawingFrame("changed", "TARGET", "IMAGE", "changed", None, 80, 80, None, 0, changed)
        with patch("floorplan_change.ui.customer_pipeline.observe_independently") as observe:
            result = run_customer_comparison(self.reference, target,
                                             Config(roi=(.1, .1, .9, .9), registration=False),
                                             [("a.png", b"a"), ("b.png", b"b")])
        observe.assert_not_called()
        self.assertEqual(result["customer"]["status"]["fusion"], "NOT_RUN_UNVERIFIED_ALIGNMENT")
        self.assertTrue(result["changes"])
        events, interpretations = raster_customer_events(result, self.reference, target)
        rows = customer_rows(events, interpretations, [1, 1])
        self.assertEqual(len(events), len(result["changes"]))
        self.assertEqual(events[0]["verification_status"], "REVIEW")
        self.assertEqual(events[0]["reference_geometry"][0]["status"], "PROJECTED")
        self.assertEqual(events[0]["target_geometry"][0]["bbox"], result["changes"][0]["bbox"])
        self.assertIn("정합과 실제 변경 여부는 확인이 필요", rows[0]["설명"])
        self.assertIn("UNVERIFIED_ALIGNMENT", rows[0]["사유"])

        old_frame = make_dataclass("CoordinateFrame", [(f.name, f.type) for f in fields(CoordinateFrame)])
        old_transform = make_dataclass("CoordinateTransform", [(f.name, f.type) for f in fields(CoordinateTransform)])
        old_transform.__module__ = CoordinateTransform.__module__
        transform = result["alignment_result"].target_to_reference
        stale = old_transform(transform.transform_id, old_frame(**asdict(transform.source)),
                              old_frame(**asdict(transform.destination)), transform.matrix,
                              transform.method, transform.status, transform.reason_codes)
        stored = {**result, "alignment_result": SimpleNamespace(
            target_to_reference=stale, validation_status="UNVERIFIED")}
        restored, _ = raster_customer_events(stored, self.reference, target)
        self.assertEqual(restored, events)
        stale.source.frame_id = "other"
        with self.assertRaisesRegex(ValueError, "coordinate frames"):
            raster_customer_events(stored, self.reference, target)


if __name__ == "__main__":
    unittest.main()
