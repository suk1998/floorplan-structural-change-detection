import tempfile
import unittest
from pathlib import Path


from comparison_validation.stage06_ocr import multi_ocr_probe


class MultiOCRProbeTests(unittest.TestCase):
    def test_model_card_is_bounded_and_preserves_existing_paths(self):
        card = multi_ocr_probe.build_model_card()
        self.assertEqual(card["execution_limits"]["common_crop_max"], 40)
        self.assertIn("GT change-event location",
                      card["prohibited_inputs"])
        self.assertIn("EasyOCR", card["comparison_models"])
        self.assertIn("PP-OCRv6", card["comparison_models"])

    def test_category_separation_does_not_treat_symbols_as_text(self):
        symbol_row = {
            "raw_text": "WD",
            "bbox": [0, 0, 20, 25],
        }
        vertical_row = {
            "raw_text": "1220",
            "bbox": [0, 0, 10, 30],
        }
        self.assertIn(multi_ocr_probe._category(symbol_row),
                      ("VERTICAL_TEXT", "ENGLISH_TEXT"))
        self.assertEqual(multi_ocr_probe._category(vertical_row),
                         "VERTICAL_TEXT")
        self.assertEqual(
            multi_ocr_probe._category({
                "raw_text": "WD/2",
                "bbox": [0, 0, 20, 20],
            }),
            "ENGLISH_CODE")

    @unittest.skipUnless(multi_ocr_probe.PPV5_PATH.is_file(),
                         "Private OCR observations and source drawings are not distributed.")
    def test_common_manifest_freezes_no_gt_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest = multi_ocr_probe.build_common_crop_manifest(
                Path(temporary))
            self.assertEqual(manifest["common_crop_count"], 40)
            self.assertFalse(manifest["gt_used_for_crop_selection"])
            self.assertFalse(
                manifest["new_model_success_used_for_crop_reselection"])
            self.assertEqual(len(manifest["entries"]), 40)
            self.assertEqual(
                len({entry["crop_id"] for entry in manifest["entries"]}),
                40)


if __name__ == "__main__":
    unittest.main()
