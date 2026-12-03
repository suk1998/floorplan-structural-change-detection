import os
import subprocess
import sys
import unittest
from pathlib import Path

from comparison_validation.stage06_algorithm_selection.build_report import (
    IDS, ROOT, case_matrix, inventory, production_imports,
)


class AlgorithmSelectionTests(unittest.TestCase):
    @unittest.skipUnless(
        (ROOT / "comparison_validation" / "stage06_native_pdf" / "gt_event_visual_review.json").is_file(),
        "Private case-review inputs are not distributed.")
    def test_selection_and_unsupported_cases_are_reproducible(self):
        first = case_matrix()
        self.assertEqual(first, case_matrix())
        self.assertEqual(len(first["cases"]), 12)
        self.assertEqual({row["id"] for row in inventory()}, set(IDS))
        for case in first["cases"]:
            self.assertEqual(set(case["statuses"]), set(IDS))
            self.assertEqual(case["statuses"]["V2"], "NOT_SUPPORTED")
        self.assertEqual(first["metrics"]["recall"], "NOT_EVALUATED")
        self.assertEqual(first["cases"][1]["statuses"]["R"], "AMBIGUOUS")

    def test_production_and_ppocr_research_dependencies_are_separate(self):
        production = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
        research = (ROOT / "requirements-ppocr-research-cpu.txt").read_text(encoding="utf-8").lower()
        for name in ("paddle", "torch", "transformers", "cuda"):
            self.assertNotIn(name, production)
        self.assertIn("paddlepaddle==3.3.1", research)
        self.assertIn("paddleocr==3.7.0", research)
        self.assertEqual(production_imports(), [])

    def test_pipeline_runs_with_model_imports_blocked_and_cuda_disabled(self):
        script = """
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'transformers', 'paddle', 'paddleocr'}:
        raise RuntimeError('unexpected model import: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
import numpy as np
from floorplan_change import Config, run_pipeline
image = np.full((80, 80, 3), 255, dtype=np.uint8)
result = run_pipeline(image, image.copy(), config=Config(roi=(0.1, 0.1, 0.9, 0.9)))
assert len(result['changes']) == 0
"""
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
        result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=environment,
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
