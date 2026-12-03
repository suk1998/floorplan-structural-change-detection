import unittest

from comparison_validation.stage06_ocr import task05_2_2_probe
from comparison_validation.stage06_ocr import task05_2_2_glm_visual


class Task0522ProbeTests(unittest.TestCase):
    @unittest.skipUnless(task05_2_2_probe.MANIFEST.is_file(),
                         "Private OCR crop manifest is not distributed.")
    def test_smoke_categories_are_present_and_fixed(self):
        entries = task05_2_2_probe.smoke_entries()
        self.assertEqual(len(entries), 5)
        categories = [entry["category"] for entry in entries]
        self.assertEqual(categories, [
            "KOREAN_TEXT",
            "HORIZONTAL_DIMENSION",
            "VERTICAL_TEXT",
            "SYMBOL",
            "GENERAL_DRAWING_TEXT",
        ])

    def test_empty_output_is_not_normalized_as_text(self):
        self.assertEqual(task05_2_2_probe._normalize(""), "")
        self.assertEqual(task05_2_2_probe._normalize("  1,220  "), "1,220")

    def test_model_card_preserves_no_fscd_environment_change(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            card = task05_2_2_probe.build_model_card(Path(tmp))
            self.assertFalse(card["runtime"]["existing_fscd_venv_changed"])
            self.assertEqual(card["smoke_limit"][:5], "Five ")

    def test_remaining_model_status_evidence_is_explicit(self):
        import json
        from pathlib import Path
        output = (Path(__file__).resolve().parents[1] /
                  "comparison_validation/stage06_ocr/task05-2-2")
        if not output.exists():
            self.skipTest("Task 05-2-2 evidence has not been generated.")
        surya = json.loads(
            (output / "surya_ocr_evidence.json").read_text(
                encoding="utf-8"))
        self.assertEqual(surya["status"], "ENVIRONMENT_BLOCKED")

    def test_comparison_text_collapses_obvious_output_repetition(self):
        cleaned = task05_2_2_probe._clean_comparison_text([
            "1,520 " + ("t" * 40),
        ])
        self.assertIn("1,520", cleaned)
        self.assertLess(len(cleaned), 120)

    def test_glm_crop_join_rejects_missing_or_duplicate_results(self):
        entries = [{"crop_id": "a"}, {"crop_id": "b"}]
        results = [{"crop_id": "b", "raw_output": ""},
                   {"crop_id": "a", "raw_output": "한글"}]
        joined = task05_2_2_glm_visual.join_results(entries, results)
        self.assertEqual([result["raw_output"] for _, result in joined],
                         ["한글", ""])
        with self.assertRaises(ValueError):
            task05_2_2_glm_visual.join_results(entries, results[:1])
        with self.assertRaises(ValueError):
            task05_2_2_glm_visual.join_results(entries, results + results[:1])

    def test_glm_labels_do_not_cover_crops_or_each_other(self):
        boxes = [(40, 40, 80, 80), (45, 45, 90, 90)]
        labels = task05_2_2_glm_visual._label_positions(boxes, 300, 200)
        for label in labels:
            for box in boxes:
                self.assertFalse(task05_2_2_glm_visual._intersects(label, box))
        self.assertFalse(task05_2_2_glm_visual._intersects(*labels))


if __name__ == "__main__":
    unittest.main()
