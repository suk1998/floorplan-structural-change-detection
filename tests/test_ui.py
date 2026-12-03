"""Exercise the actual Compare button and state invalidation, using raster inputs."""
from pathlib import Path
from dataclasses import replace
import hashlib
import unittest
from unittest.mock import patch
import cv2
import fitz
import numpy as np
from streamlit.testing.v1 import AppTest
from floorplan_change.ui.customer_pipeline import run_customer_comparison


def compare_aligned_test_inputs(reference, target, config, sources):
    return run_customer_comparison(reference, target, replace(config, registration=False), sources)


class UserInterfaceTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("floorplan_change.ui.customer_pipeline.observe_independently",
                        side_effect=lambda *args, engines, **kwargs: ([], {engines[0]: {}}))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.event_number = 0

    def select_roi(self, app, picker, target_data, page, bounds):
        x1, y1, x2, y2 = bounds
        self.event_number += 1
        picker.return_value = {
            "image_id": hashlib.sha256(target_data + str(page).encode()).hexdigest()[:20],
            "event_id": str(self.event_number), "state": "complete",
            "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        }
        app.run()

    def test_roi_editor_has_no_coordinate_input(self):
        image = np.full((100, 100, 3), 255, np.uint8)
        data = cv2.imencode(".png", image)[1].tobytes()
        sources = [("ref.png", data), ("target.png", data)]
        with patch("floorplan_change.ui.pdf_loader.sample_sources", return_value=sources), \
             patch("floorplan_change.ui.roi_editor.roi_editor", return_value=None) as picker:
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"), default_timeout=30).run()
            app.checkbox[0].check().run()
            self.assertFalse(app.radio)
            self.assertFalse(app.text_area)
            self.assertFalse(app.tabs)
            self.assertTrue(next(b for b in app.button if b.label == "Compare").disabled)
            self.select_roi(app, picker, data, 1, (.1, .1, .9, .9))
            self.assertFalse(next(b for b in app.button if b.label == "Compare").disabled)
            self.assertFalse(app.get("download_button"))
            self.assertFalse(list(app.exception))

    def test_completed_comparison_and_list_share_screen(self):
        image = np.full((100, 100, 3), 255, np.uint8)
        data = cv2.imencode(".png", image)[1].tobytes()
        sources = [("ref.png", data), ("target.png", data)]

        def completed(reference, target, config, sources):
            from floorplan_change.pipeline import run_pipeline
            self.assertTrue(config.registration)
            self.assertEqual((config.pixel_tolerance, config.minimum_stroke_width_px,
                              config.min_change_area, config.grouping_radius), (2, 2.2, 12, 3))
            result = run_pipeline(reference, target, config=replace(config, registration=False))
            geometry = lambda frame, bbox: [{"frame_id": frame.frame_id,
                "coordinate_id": frame.native_coordinate.coordinate_id, "bbox": bbox, "status": "OBSERVED"}]
            events = [{"event_id": f"event-{number}", "source_evidence_ids": [f"evidence-{number}"],
                       "change_type": "TEXT_CHANGED", "verification_status": status,
                       "reference_geometry": geometry(reference, [10, 10, 20, 20]),
                       "target_geometry": geometry(target, [10, 10, 20, 20])}
                      for number, status in ([(1, "REVIEW"), (2, "CONFIRMED")] +
                                             [(number, "REVIEW") for number in range(3, 52)])]
            result["customer"] = {
                "status": {"fusion": "COMPLETED", "ontology": "COMPLETED",
                           "ppocrv5": "COMPLETED", "ppocrv6": "COMPLETED"},
                "timings": {}, "events": events,
                "interpretations": [{"event_id": "event-1", "description_ko": "문자 표기 변경 후보입니다.",
                                     "semantic_change_type": "TEXT_CHANGED", "before_value": "WD/2",
                                     "after_value": "WD/1"},
                                    {"event_id": "event-2", "description_ko": "수치 표기 변경이 확인되었습니다.",
                                     "semantic_change_type": "NUMERIC_CHANGED", "before_value": "1030",
                                     "after_value": "930"}],
            }
            return result

        with patch("floorplan_change.ui.pdf_loader.sample_sources", return_value=sources), \
             patch("floorplan_change.ui.roi_editor.roi_editor", return_value=None) as picker, \
             patch("floorplan_change.ui.customer_pipeline.run_customer_comparison", side_effect=completed), \
             patch("floorplan_change.ui.event_component.event_viewer") as event_viewer:
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"), default_timeout=30).run()
            app.checkbox[0].check().run()
            self.select_roi(app, picker, data, 1, (.1, .1, .9, .9))
            next(b for b in app.button if b.label == "Compare").click().run()
            self.assertFalse(app.tabs)
            self.assertFalse(app.dataframe)
            self.assertTrue(any("1. 문자 표기 변경 후보입니다." == b.label for b in app.button))
            self.assertEqual([row["번호"] for row in event_viewer.call_args.args[4]], list(range(1, 51)))
            self.assertEqual(event_viewer.call_args.args[4][0]["설명"], "문자 표기 변경 후보입니다.")
            self.assertEqual(event_viewer.call_args.args[5], 1)
            next(b for b in app.button if b.label == "2. 수치 표기 변경이 확인되었습니다.").click().run()
            select_key = "selected_event_" + app.session_state["fingerprint"]
            self.assertEqual(app.session_state[select_key], 2)
            self.assertEqual([row["번호"] for row in event_viewer.call_args.args[4]], list(range(1, 51)))
            self.assertEqual(event_viewer.call_args.args[5], 2)
            self.assertIn("result", app.session_state)
            next(n for n in app.number_input if n.label == "후보 표시 페이지").set_value(2).run()
            self.assertEqual([row["번호"] for row in event_viewer.call_args.args[4]], [51])
            self.assertEqual(event_viewer.call_args.args[5], 51)
            next(n for n in app.number_input if n.label == "후보 표시 페이지").set_value(1).run()
            self.assertEqual(event_viewer.call_args.args[5], 1)
            next(b for b in app.button if b.label == "비교 영역 다시 선택").click().run()
            self.assertNotIn("result", app.session_state)
            self.assertFalse(app.dataframe)
            self.assertFalse(next(b for b in app.button if b.label == "Compare").disabled)
            self.assertFalse(list(app.exception))

    def test_removing_an_input_clears_roi_before_reusing_same_sources(self):
        image = np.full((100, 100, 3), 255, np.uint8)
        data = cv2.imencode(".png", image)[1].tobytes()
        sources = [("ref.png", data), ("target.png", data)]
        with patch("floorplan_change.ui.pdf_loader.sample_sources", return_value=sources), \
             patch("floorplan_change.ui.roi_editor.roi_editor", return_value=None) as picker, \
             patch("floorplan_change.ui.event_component.event_viewer"):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"), default_timeout=30).run()
            app.checkbox[0].check().run()
            self.select_roi(app, picker, data, 1, (.1, .1, .9, .9))
            next(b for b in app.button if b.label == "Compare").click().run()
            self.assertIn("result", app.session_state)
            next(c for c in app.checkbox if c.label == "프로젝트 샘플 PDF 사용").uncheck().run()
            self.assertNotIn("result", app.session_state)
            self.assertNotIn("page_results", app.session_state)
            next(c for c in app.checkbox if c.label == "프로젝트 샘플 PDF 사용").check().run()
            self.assertTrue(next(b for b in app.button if b.label == "Compare").disabled)
            self.assertFalse(list(app.exception))

    def test_default_pdf_scale_and_comparison_settings(self):
        with fitz.open() as pdf:
            pdf.new_page(width=120, height=120)
            data = pdf.tobytes()
        sources = [("ref.pdf", data), ("target.pdf", data)]
        image_id = hashlib.sha256(data+b"1").hexdigest()[:20]
        polygon = [[.1, .1], [.8, .1], [.8, .8], [.1, .8]]
        with patch("floorplan_change.ui.pdf_loader.sample_sources", return_value=sources), \
             patch("floorplan_change.ui.roi_editor.roi_editor", return_value=None) as picker, \
             patch("floorplan_change.ui.event_component.event_viewer"):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"), default_timeout=30).run()
            app.checkbox[0].check().run()
            self.assertFalse(any(n.label == "비교 페이지 수" for n in app.number_input))
            self.assertFalse(any(s.label == "작업 페이지" for s in app.selectbox))
            picker.return_value = {"image_id": image_id, "event_id": "1", "state": "complete", "points": polygon}
            app.run()
            self.assertEqual(app.session_state["render_scales"], (2., 2.))
            self.assertFalse(any(exp.label == "비교 설정" for exp in app.expander))
            self.assertFalse(app.slider)
            self.assertFalse(list(app.exception))

    def test_reference_page_change_invalidates_results_but_retains_target_roi(self):
        with fitz.open() as pdf:
            pdf.new_page(width=120, height=120)
            pdf.new_page(width=120, height=120)
            data = pdf.tobytes()
        sources = [("ref.pdf", data), ("target.pdf", data)]
        with patch("floorplan_change.ui.pdf_loader.sample_sources", return_value=sources), \
             patch("floorplan_change.ui.roi_editor.roi_editor", return_value=None) as picker:
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"), default_timeout=30).run()
            app.checkbox[0].check().run()
            self.select_roi(app, picker, data, 2, (.1, .1, .9, .9))
            next(b for b in app.button if b.label == "Compare").click().run()
            self.assertIn("result", app.session_state)
            next(n for n in app.number_input if n.label == "Ref Page").set_value(1).run()
            self.assertNotIn("result", app.session_state)
            self.assertEqual(app.session_state["selected_subject_" + hashlib.sha256(data+b"2").hexdigest()[:20]],
                             ((.1, .1), (.9, .1), (.9, .9), (.1, .9)))
            next(n for n in app.number_input if n.label == "Ref Page").set_value(2).run()
            self.assertNotIn("result", app.session_state)
            self.assertFalse(list(app.exception))

    @patch("floorplan_change.ui.customer_pipeline.run_customer_comparison", side_effect=compare_aligned_test_inputs)
    def test_reference_file_change_clears_target_roi_and_results(self, _compare):
        target = np.full((100, 100, 3), 255, np.uint8)
        reference = target.copy()
        encoded = lambda image: cv2.imencode(".png", image)[1].tobytes()
        sources = [("ref.png", encoded(reference)), ("target.png", encoded(target))]
        with patch("floorplan_change.ui.pdf_loader.sample_sources", return_value=sources) as inputs, \
             patch("floorplan_change.ui.roi_editor.roi_editor", return_value=None) as picker, \
             patch("floorplan_change.ui.event_component.event_viewer"):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"), default_timeout=30).run()
            app.checkbox[0].check().run()
            self.select_roi(app, picker, sources[1][1], 1, (.1, .1, .9, .9))
            next(b for b in app.button if b.label == "Compare").click().run()
            original = app.session_state["result"]
            reference[20:30, 20:30] = 0
            inputs.return_value = [("new-ref.png", encoded(reference)), sources[1]]
            app.run()
            self.assertNotIn("result", app.session_state)
            self.assertEqual(len(app.session_state["page_results"]), 0)
            self.assertTrue(next(b for b in app.button if b.label == "Compare").disabled)
            self.select_roi(app, picker, sources[1][1], 1, (.1, .1, .9, .9))
            next(b for b in app.button if b.label == "Compare").click().run()
            result = app.session_state["result"]
            self.assertFalse(app.tabs)
            self.assertTrue(any(h.value == "변경 결과" for h in app.subheader))
            self.assertTrue(any(b.label == "비교 영역 다시 선택" for b in app.button))
            self.assertNotEqual(result["reference_frame"].frame_id, original["reference_frame"].frame_id)
            self.assertEqual(result["target_frame"].frame_id, original["target_frame"].frame_id)
            inputs.return_value = [("new-ref.png", encoded(reference)), ("renamed-target.png", encoded(target))]
            app.run()
            self.assertNotIn("result", app.session_state)
            self.assertTrue(next(b for b in app.button if b.label == "Compare").disabled)
            self.assertFalse(list(app.exception))

    def test_invalid_pdf_displays_input_error(self):
        image = np.full((100, 100, 3), 255, np.uint8)
        sources = [("bad.pdf", b"invalid pdf"), ("target.png", cv2.imencode(".png", image)[1].tobytes())]
        with patch("floorplan_change.ui.pdf_loader.sample_sources", return_value=sources):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"), default_timeout=30).run()
            app.checkbox[0].check().run()
            self.assertTrue(list(app.error))
            self.assertFalse(list(app.exception))

    def test_drawn_roi_and_result_are_scoped_to_each_page(self):
        with fitz.open() as pdf:
            pdf.new_page(width=120, height=120)
            pdf.new_page(width=120, height=120)
            data = pdf.tobytes()
        sources = [("ref.pdf", data), ("target.pdf", data)]
        page_ids = [hashlib.sha256(data + str(page).encode()).hexdigest()[:20] for page in (1, 2)]
        with patch("floorplan_change.ui.pdf_loader.sample_sources", return_value=sources), \
             patch("floorplan_change.ui.roi_editor.roi_editor", return_value=None) as picker, \
             patch("floorplan_change.ui.event_component.event_viewer"):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"), default_timeout=30).run()
            app.checkbox[0].check().run()
            next(n for n in app.number_input if n.label == "Ref Page").set_value(1).run()
            next(n for n in app.number_input if n.label == "Target Page").set_value(1).run()
            picker.return_value = {"image_id": page_ids[0], "event_id": "1", "state": "complete",
                                   "points": [[.1, .1], [.8, .1], [.8, .8], [.1, .8]]}
            app.run()
            next(b for b in app.button if b.label == "Compare").click().run()
            self.assertEqual(app.session_state["result"]["target_frame"].page_index, 0)
            next(n for n in app.number_input if n.label == "Target Page").set_value(2).run()
            self.assertTrue(next(b for b in app.button if b.label == "Compare").disabled)
            picker.return_value = {"image_id": page_ids[1], "event_id": "2", "state": "complete",
                                   "points": [[.2, .2], [.7, .2], [.7, .7], [.2, .7]]}
            app.run()
            next(b for b in app.button if b.label == "Compare").click().run()
            self.assertEqual(app.session_state["result"]["target_frame"].page_index, 1)
            next(n for n in app.number_input if n.label == "Target Page").set_value(1).run()
            self.assertEqual(app.session_state["result"]["target_frame"].page_index, 0)
            self.assertFalse(list(app.exception))

    @patch("floorplan_change.ui.customer_pipeline.run_customer_comparison", side_effect=compare_aligned_test_inputs)
    def test_drawing_events_require_completion_and_invalidate_old_results(self, _compare):
        ref = np.full((200, 300, 3), 255, np.uint8)
        target = ref.copy()
        target[80:90, 120:180] = 0
        sources = [(name, cv2.imencode(".png", image)[1].tobytes())
                   for name, image in (("ref.png", ref), ("target.png", target))]
        image_id = hashlib.sha256(sources[1][1]+b"1").hexdigest()[:20]
        with patch("floorplan_change.ui.pdf_loader.sample_sources", return_value=sources) as inputs, \
             patch("floorplan_change.ui.roi_editor.roi_editor", return_value=None) as picker:
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"), default_timeout=30).run()
            app.checkbox[0].check().run()
            self.assertTrue(next(b for b in app.button if b.label == "Compare").disabled)
            picker.return_value = {"image_id": image_id, "event_id": "1", "state": "complete",
                                   "points": [[.35,.35],[.7,.35],[.7,.5],[.35,.5]]}
            app.run()
            next(b for b in app.button if b.label == "Compare").click().run()
            self.assertEqual(len(app.session_state["result"]["changes"]), 1)
            ref[10:20, 10:20] = 0
            inputs.return_value = [("new-ref.png", cv2.imencode(".png", ref)[1].tobytes()), sources[1]]
            app.run()
            self.assertNotIn("result", app.session_state)
            self.assertTrue(next(b for b in app.button if b.label == "Compare").disabled)
            picker.return_value = {"image_id": image_id, "event_id": "1-new", "state": "complete",
                                   "points": [[.35,.35],[.7,.35],[.7,.5],[.35,.5]]}
            app.run()
            next(b for b in app.button if b.label == "Compare").click().run()
            self.assertIn("result", app.session_state)
            next(b for b in app.button if b.label == "비교 영역 다시 선택").click().run()
            picker.return_value = {"image_id": image_id, "event_id": "2", "state": "editing", "points": None}
            app.run()
            self.assertNotIn("result", app.session_state)
            self.assertTrue(next(b for b in app.button if b.label == "Compare").disabled)
            picker.return_value = {"image_id": image_id, "event_id": "3", "state": "complete",
                                   "points": [[.1,.1],[.8,.8],[.1,.8],[.8,.1]]}
            app.run()
            self.assertTrue(list(app.error))
            self.assertTrue(next(b for b in app.button if b.label == "Compare").disabled)
            picker.return_value = {"image_id": image_id, "event_id": "4", "state": "complete",
                                   "points": [[.1,.1],[.3,.1],[.3,.3],[.1,.3]]}
            app.run()
            next(b for b in app.button if b.label == "Compare").click().run()
            self.assertEqual(app.session_state["result"]["changes"], [])
            # A new Target must not consume a stale component event for the old page.
            target[150:160, 200:210] = 0
            inputs.return_value = [("new-ref.png", cv2.imencode(".png", ref)[1].tobytes()),
                                   ("target.png", cv2.imencode(".png", target)[1].tobytes())]
            app.run()
            self.assertNotIn("result", app.session_state)
            self.assertTrue(next(b for b in app.button if b.label == "Compare").disabled)
            self.assertFalse(list(app.exception))

    @patch("floorplan_change.ui.customer_pipeline.run_customer_comparison", side_effect=compare_aligned_test_inputs)
    def test_compare_renders_real_changes_and_roi_invalidates_them(self, _compare):
        ref = np.full((200, 300, 3), 255, np.uint8)
        target = ref.copy()
        cv2.rectangle(target, (120, 80), (180, 90), (0, 0, 0), -1)
        sources = [(name, cv2.imencode(".png", image)[1].tobytes())
                   for name, image in (("ref.png", ref), ("target.png", target))]
        with patch("floorplan_change.ui.pdf_loader.sample_sources", return_value=sources), \
             patch("floorplan_change.ui.roi_editor.roi_editor", return_value=None) as picker, \
             patch("floorplan_change.ui.event_component.event_viewer"):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"), default_timeout=30).run()
            next(c for c in app.checkbox if c.label == "프로젝트 샘플 PDF 사용").check().run()
            self.assertTrue(next(b for b in app.button if b.label == "Compare").disabled)
            self.select_roi(app, picker, sources[1][1], 1, (.35, .35, .7, .5))
            next(b for b in app.button if b.label == "Compare").click().run()
            self.assertFalse(list(app.exception))
            self.assertFalse(list(app.error))
            result = app.session_state["result"]
            self.assertEqual(result["manifest"]["architecture"], "aligned-image-difference-v1")
            self.assertEqual(result["requested_roi"].frame_id, result["target_frame"].frame_id)
            self.assertEqual(result["reference_frame"].role, "REFERENCE")
            self.assertEqual(len(result["changes"]), 1)
            self.assertEqual(result["changes"][0]["change_types"], ["added"])
            self.assertTrue(result["rows"])
            np.testing.assert_array_equal(result["target_result"][0, 0], target[0, 0])
            next(n for n in app.number_input if n.label == "후보 표시 페이지").set_value(1).run()
            self.assertIn("result", app.session_state)
            next(b for b in app.button if b.label == "비교 영역 다시 선택").click().run()
            picker.return_value = {"image_id": hashlib.sha256(sources[1][1]+b"1").hexdigest()[:20],
                                   "event_id": "clear", "state": "cleared", "points": None}
            app.run()
            self.assertNotIn("result", app.session_state)
            self.assertTrue(next(b for b in app.button if b.label == "Compare").disabled)
            self.select_roi(app, picker, sources[1][1], 1, (.35, .35, .7, .5))
            next(b for b in app.button if b.label == "Compare").click().run()
            # A failed re-comparison must not leave a previous successful result visible.
            with patch("floorplan_change.ui.customer_pipeline.run_customer_comparison", side_effect=ValueError("정렬 실패")):
                next(b for b in app.button if b.label == "Compare").click().run()
            self.assertTrue(list(app.error))
            self.assertNotIn("result", app.session_state)
            self.assertFalse(list(app.exception))
