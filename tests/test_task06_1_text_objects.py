import unittest

from comparison_validation.stage06_text_change.task06_1 import (
    compatible_objects, logical_objects, numeric_interpretations, object_correspondence,
)
from comparison_validation.stage06_text_change.build_task06_1_candidates import (
    movement_candidates, paired_crop_relations,
)


def group(identifier, engine, box, text, role="REFERENCE"):
    observation = {
        "observation_id": identifier, "engine_id": engine, "frame_role": role,
        "frame_id": role, "coordinate_id": role + ":native",
        "native_bbox_xyxy_edge": box,
        "native_polygon": [[box[0], box[1]], [box[2], box[1]],
                           [box[2], box[3]], [box[0], box[3]]],
        "raw_text": text,
    }
    return {"anchor_observation_id": identifier, "source_observations": [observation],
            "comparison_bbox": box, "comparison_polygon": observation["native_polygon"],
            "comparison_status": "COMPARABLE_REVIEW"}


class LogicalTextObjectsTest(unittest.TestCase):
    def test_equal_region_cross_engine_merged_preserving_conflict(self):
        objects = logical_objects([group("a", "ppocrv5", [0, 0, 40, 10], "1,220"),
                                   group("b", "ppocrv6", [1, 0, 41, 10], "1,240")], [])
        self.assertEqual(len(objects), 1)
        self.assertEqual(objects[0]["member_observation_ids"], ["a", "b"])
        self.assertEqual({a["raw_text"] for a in objects[0]["recognition_alternatives"]},
                         {"1,220", "1,240"})

    def test_ambiguous_neighbors_are_not_transitively_merged(self):
        objects = logical_objects([group("a", "ppocrv5", [0, 0, 40, 10], "1"),
                                   group("b", "ppocrv6", [1, 0, 41, 10], "1"),
                                   group("c", "ppocrv5", [2, 0, 42, 10], "1")], [])
        self.assertEqual(len(objects), 3)
        self.assertEqual(sum(len(o["member_observation_ids"]) for o in objects), 3)

    def test_numeric_changes_match_but_korean_numeric_conflicts_do_not(self):
        objects = logical_objects([group("a", "ppocrv5", [0, 0, 40, 10], "1,220"),
                                   group("b", "ppocrv5", [0, 0, 40, 10], "1,240", "TARGET")], [])
        links, rejected, _ = object_correspondence(objects)
        self.assertEqual(links[0]["status"], "ONE_TO_ONE")
        self.assertEqual(rejected, [])
        objects[0]["recognition_alternatives"][0]["raw_text"] = "팬트리"
        self.assertFalse(compatible_objects(*objects))
        links, rejected, statuses = object_correspondence(objects)
        self.assertEqual(links, [])
        self.assertEqual(len(rejected), 1)
        self.assertTrue(all(s["status"].startswith("UNMATCHED_") for s in statuses))

    def test_separator_interpretations_preserve_original(self):
        self.assertEqual(numeric_interpretations("1.030"), ["1.030", "1030"])
        self.assertEqual(numeric_interpretations("2,460"), ["2,460", "2460"])
        self.assertEqual(numeric_interpretations("1.03"), ["1.03"])

    def test_reobservation_distinguishes_empty_from_changed_crop(self):
        frozen = {"selection": [{"object_id": "obj", "SOURCE_CROSS_sample_id": "r",
                                 "OPPOSITE_REOBSERVATION_sample_id": "t"}]}
        paddle = {"results": [
            {"sample_id": "r", "recognizer_id": "ppocrv5", "raw_text": "2"},
            {"sample_id": "t", "recognizer_id": "ppocrv5", "raw_text": ""},
            {"sample_id": "r", "recognizer_id": "ppocrv6", "raw_text": "2"},
            {"sample_id": "t", "recognizer_id": "ppocrv6", "raw_text": "1"},
        ]}
        rows = paired_crop_relations(frozen, paddle, {"results": []})["obj"]
        self.assertEqual(rows[0]["relation"], "RECOGNITION_UNAVAILABLE")
        self.assertEqual(rows[1]["relation"], "DIFFERENT_OBSERVED_TEXT_REVIEW")
        self.assertTrue(all(x["status"] == "CROP_LEVEL_REVIEW_NO_ABSENCE_PROOF" for x in rows))

    def test_repeated_numeric_movement_remains_review(self):
        objects = logical_objects([
            group("a", "ppocrv5", [0, 0, 40, 10], "1,390"),
            group("b", "ppocrv5", [0, 100, 40, 110], "1,390", "TARGET"),
        ], [])
        statuses = [{"object_id": o["object_id"], "status": "UNMATCHED_" + o["frame_role"]}
                    for o in objects]
        moves = movement_candidates(objects, statuses)
        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0]["status"], "REVIEW_NOT_CONFIRMED_MOVE")
        self.assertEqual(moves[0]["nearby_similar_displacement_candidate_ids"], [])


if __name__ == "__main__":
    unittest.main()
