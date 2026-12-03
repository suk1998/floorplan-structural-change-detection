import unittest

import fitz
import numpy as np

from floorplan_change.contracts import DrawingFrame
from floorplan_change.boxed_label_observation import recognize_label_frames
from floorplan_change.drawing_spatial_graph import (
    add_symbol_observations, build_pdf_spatial_graph, graph_from_geometry,
)
from floorplan_change.ui.pdf_loader import load_frame_bytes


class DrawingSpatialGraphTests(unittest.TestCase):
    def setUp(self):
        image = np.full((80, 100, 3), 255, np.uint8)
        self.frame = DrawingFrame("frame", "REFERENCE", "IMAGE", "hash", None, 100, 80, None, 0, image)
        components = np.zeros((80, 100), np.int32)
        components[10:70, 10:48] = 1
        components[10:70, 52:90] = 2
        self.barriers = {"components": components, "component_stats": np.array([
            [0, 0, 100, 80, 3440], [10, 10, 38, 60, 2280], [52, 10, 38, 60, 2280],
        ])}
        self.labels = [
            {"frame_role": "REFERENCE", "frame_id": "frame", "coordinate_id": "frame:native",
             "text_bbox": box, "label_frame_bbox": box, "canonical_label": name,
             "label_frame_observation_id": name + "-box", "source_observation_ids": [name + "-ocr"]}
            for name, box in (("침실1", [20, 20, 30, 25]), ("드레스룸", [65, 20, 75, 25]))
        ]
        piece = {"normal": 50., "start": 10., "end": 70., "thickness_px": 4.,
                 "polygon": [[48, 10], [52, 10], [52, 70], [48, 70]],
                 "observation_id": "pair", "boundary_ids": ["line1", "line2"]}
        self.walls = [{"id": "wall", "axis": "V", "pieces": [piece], "physical_pieces": [piece]}]
        self.opening = {
            "id": "door", "kind": "Door", "polygon": [[48, 35], [52, 35], [52, 45], [48, 45]],
            "logical_segment": [[50, 35], [50, 45]], "host_wall_ids": ["wall"],
            "axis": "V", "normal": 50., "start": 35., "end": 45., "host_thickness_px": 4.,
            "arc": {"arc_id": "swing"}, "eligible_logical_boundary": True,
        }

    def test_graph_uses_same_frame_geometry_for_boundary_and_connection(self):
        graph = graph_from_geometry(self.frame, self.labels, self.walls, [self.opening], self.barriers, 5)
        edges = graph["edges"]
        connection = next(edge for edge in edges if edge["type"] == "Connection")
        self.assertEqual(connection["via"], "door")
        self.assertEqual(connection["side_directions"], ["EAST", "WEST"])
        self.assertTrue({"door", "swing", "침실1-ocr", "드레스룸-ocr"}
                        <= set(connection["evidence_ids"]))
        self.assertEqual(len([edge for edge in edges if edge["type"] == "BoundaryAssociation"]), 2)
        self.assertEqual(len([edge for edge in edges if edge["type"] == "Adjacency"]), 1)
        self.assertTrue(all(node["status"] == "PROPOSED" for node in graph["nodes"]))
        self.assertEqual(graph["coverage"], "UNKNOWN")

    def test_shared_component_and_window_do_not_invent_connection(self):
        labels = [self.labels[0], {**self.labels[1], "text_bbox": [32, 20, 40, 25]}]
        window = {**self.opening, "kind": "Window", "arc": None}
        graph = graph_from_geometry(self.frame, labels, self.walls, [window], self.barriers, 5)
        spaces = [node for node in graph["nodes"] if node["type"] == "Space"]
        self.assertTrue(all(node["polygon_native"] is None for node in spaces))
        self.assertFalse(any(edge["type"] in ("Connection", "Adjacency") for edge in graph["edges"]))
        graph = graph_from_geometry(self.frame, self.labels, self.walls, [window], self.barriers, 5)
        self.assertTrue(any(edge["type"] == "Adjacency" for edge in graph["edges"]))
        self.assertFalse(any(edge["type"] == "Connection" for edge in graph["edges"]))

    def test_mixed_coordinate_frames_are_rejected(self):
        labels = [{**self.labels[0], "coordinate_id": "other:native"}]
        with self.assertRaisesRegex(ValueError, "native drawing frame"):
            graph_from_geometry(self.frame, labels, self.walls, [self.opening], self.barriers, 5)

    def test_pdf_boxed_ocr_label_is_not_assumed_to_be_room_geometry(self):
        with fitz.open() as pdf:
            page = pdf.new_page(width=100, height=80)
            page.draw_quad(fitz.Quad(fitz.Point(18, 18), fitz.Point(32, 18),
                                    fitz.Point(32, 32), fitz.Point(18, 32)))
            data = pdf.tobytes()
        frame = load_frame_bytes(data, "ref.pdf", "REFERENCE", 1, 1)
        observation = {
            "observation_id": "ocr", "frame_id": frame.frame_id, "frame_role": frame.role,
            "coordinate_id": frame.native_coordinate.coordinate_id, "raw_text": "침실1",
            "native_polygon": [[20, 20], [30, 20], [30, 30], [20, 30]],
            "native_bbox_xyxy_edge": [20, 20, 30, 30],
        }
        graph = build_pdf_spatial_graph(frame, data, [observation])
        spaces = [node for node in graph["nodes"] if node["type"] == "Space"]
        self.assertEqual(len(spaces), 1)
        self.assertEqual(spaces[0]["label"], "침실1")
        self.assertIsNone(spaces[0]["polygon_native"])
        self.assertIn("ocr", spaces[0]["evidence_ids"])
        with self.assertRaisesRegex(ValueError, "PDF bytes do not match"):
            build_pdf_spatial_graph(frame, b"wrong PDF", [observation])

    def test_rectangle_is_retained_and_read_without_text_detection(self):
        with fitz.open() as pdf:
            page = pdf.new_page(width=100, height=80)
            page.draw_rect(fitz.Rect(18, 18, 50, 32))
            data = pdf.tobytes()
        frame = load_frame_bytes(data, "ref.pdf", "REFERENCE", 1, 1)
        graph = build_pdf_spatial_graph(frame, data, [], label_recognizer=lambda crop: ("침실1", .99))
        frames = [node for node in graph["nodes"] if node["type"] == "LabelFrameObservation"]
        spaces = [node for node in graph["nodes"] if node["type"] == "Space"]
        self.assertEqual(len(frames), 1)
        self.assertEqual(len(spaces), 1)
        self.assertEqual(spaces[0]["label"], "침실1")
        self.assertIsNone(spaces[0]["label_bbox_native"])
        reading = graph["boxed_label_observations"]["crop_readings"][0]
        self.assertIsNone(reading["text_bbox_native"])
        self.assertEqual(reading["geometry_status"], "INPUT_CROP_NOT_TEXT_DETECTION")
        self.assertTrue(any(edge["source"] == frames[0]["id"] and edge["target"] == spaces[0]["id"]
                            for edge in graph["edges"]))

        unresolved = build_pdf_spatial_graph(frame, data, [], label_recognizer=lambda crop: ("?", .2))
        self.assertEqual(len([node for node in unresolved["nodes"]
                              if node["type"] == "LabelFrameObservation"]), 1)
        self.assertFalse(any(node["type"] == "Space" for node in unresolved["nodes"]))
        self.assertEqual(unresolved["boxed_label_observations"]["crop_readings"][0]["status"], "UNRESOLVED")

    def test_label_crop_rejects_mixed_frame_and_invalid_recognizer_output(self):
        label = {"frame_id": "other", "frame_role": "REFERENCE", "coordinate_id": "frame:native",
                 "bbox": [10, 10, 30, 20], "label_frame_observation_id": "box"}
        with self.assertRaisesRegex(ValueError, "native drawing frame"):
            recognize_label_frames(self.frame, [label], lambda crop: ("침실1", .9))
        label["frame_id"] = "frame"
        with self.assertRaisesRegex(ValueError, "confidence score"):
            recognize_label_frames(self.frame, [label], lambda crop: ("침실1", float("nan")))
        label["bbox"] = [-1, 10, 30, 20]
        with self.assertRaisesRegex(ValueError, "inside"):
            recognize_label_frames(self.frame, [label], lambda crop: ("침실1", .9))
        label["bbox"] = [10, 10, 12, 12]
        with self.assertRaisesRegex(ValueError, "interior is empty"):
            recognize_label_frames(self.frame, [label], lambda crop: ("침실1", .9))

    def test_conflicting_box_readings_remain_separate_candidates(self):
        with fitz.open() as pdf:
            page = pdf.new_page(width=100, height=80)
            page.draw_rect(fitz.Rect(18, 18, 50, 32))
            data = pdf.tobytes()
        frame = load_frame_bytes(data, "ref.pdf", "REFERENCE", 1, 1)
        observation = {
            "observation_id": "ocr", "frame_id": frame.frame_id, "frame_role": frame.role,
            "coordinate_id": frame.native_coordinate.coordinate_id, "raw_text": "침실2",
            "native_polygon": [[21, 21], [45, 21], [45, 29], [21, 29]],
            "native_bbox_xyxy_edge": [21, 21, 45, 29],
        }
        graph = build_pdf_spatial_graph(frame, data, [observation],
                                        label_recognizer=lambda crop: ("침실1", .9))
        spaces = [node for node in graph["nodes"] if node["type"] == "Space"]
        self.assertEqual({node["label"] for node in spaces}, {"침실1", "침실2"})
        self.assertTrue(all(node["polygon_native"] is None for node in spaces))

    def test_symbol_code_and_line_are_hypotheses_not_physical_identity(self):
        graph = graph_from_geometry(self.frame, self.labels, self.walls, [self.opening], self.barriers, 5)
        symbols = [{"id": "circle", "bbox": [26, 36, 34, 44], "center": [30, 40]}]
        segments = [{"id": "frame:segment", "points": [[34, 40], [49, 40]]}]
        observations = [
            {"observation_id": name, "frame_id": "frame", "coordinate_id": "frame:native",
             "frame_role": "REFERENCE", "engine_id": "ppocrv6", "source_view_id": "tile",
             "raw_text": text, "native_bbox_xyxy_edge": box}
            for name, text, box in (("letters", "WD", [28, 36, 32, 39]),
                                    ("number", "1", [28, 40, 32, 43]))
        ]
        add_symbol_observations(graph, self.frame, symbols, segments, observations,
                                self.barriers["components"])
        symbol = next(node for node in graph["nodes"] if node["type"] == "Symbol")
        self.assertEqual(symbol["code_candidates"][0]["code"], "WD/1")
        self.assertTrue(any(edge["type"] == "SYMBOL_IN_PROPOSED_SPACE_REGION"
                            for edge in graph["edges"]))
        leader = next(edge for edge in graph["edges"] if edge["type"] == "SYMBOL_OPENING_LINE_CANDIDATE")
        self.assertEqual(leader["target"], "door")
        self.assertEqual(leader["status"], "PROPOSED")
        self.assertIn("frame:segment", leader["evidence_ids"])
        self.assertIn("NOT_VERIFIED_LEADER", leader["reason_codes"][0])
        graph = graph_from_geometry(self.frame, self.labels, self.walls, [self.opening], self.barriers, 5)
        add_symbol_observations(graph, self.frame, symbols,
                                [{"id": "frame:near", "points": [[34, 40], [40, 40]]}],
                                [], self.barriers["components"])
        self.assertFalse(any(edge["type"] == "SYMBOL_OPENING_LINE_CANDIDATE" for edge in graph["edges"]))
        observations[0]["frame_id"] = "other"
        with self.assertRaisesRegex(ValueError, "belong to this drawing frame"):
            add_symbol_observations(graph, self.frame, symbols, [], observations,
                                    self.barriers["components"])


if __name__ == "__main__":
    unittest.main()
