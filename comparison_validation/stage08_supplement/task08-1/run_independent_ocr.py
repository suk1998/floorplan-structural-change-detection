"""Re-run existing PP-OCR models on the verified PDF frames."""

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_native_pdf.run_native_pdf import memory_peak
from comparison_validation.stage06_text_change.run_experiment import validate_inputs
from comparison_validation.stage07_evidence_fusion.run_live_ocr import observe_independently

OUT = Path(__file__).resolve().parent
PRIOR = ROOT / "comparison_validation" / "stage07_evidence_fusion"


def main():
    destination = OUT / "new_independent_ocr.json"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite new independent OCR evidence: {destination}")
    start = time.perf_counter()
    reference, target, raster, _, _, baseline = validate_inputs()
    hashes = {}
    for name in ("unified_evidence.json", "change_events.json",
                 "ppocrv5_live_observations.json", "ppocrv6_live_observations.json"):
        hashes[name] = hashlib.sha256((PRIOR / name).read_bytes()).hexdigest()
    observations, timings = observe_independently(reference, target, raster)
    if not observations:
        raise RuntimeError("Independent OCR produced no observations.")
    payload = {"mode": "NEW_ACTUAL_INDEPENDENT_PP_OCR", "observations": observations,
               "timings": timings, "baseline": baseline, "prior_sha256": hashes,
               "new_detector_calls": sum(len(model["views"]) for model in timings.values()),
               "elapsed_seconds": time.perf_counter() - start,
               "peak_process_working_set_bytes": memory_peak(),
               "note": "Final rec_polys, not pre-recognition raw detector output."}
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("New independent observations:", len(observations),
          "detector calls:", payload["new_detector_calls"], flush=True)


if __name__ == "__main__":
    main()
