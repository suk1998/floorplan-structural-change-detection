"""Run existing CPU recognizers only on frozen inputs missing an exact cache hit."""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paddleocr import TextRecognition
from comparison_validation.stage06_text_change.run_experiment import read, write

OUT = Path(__file__).resolve().parent / "task06-2"
MODELS = {"ppocrv5": "korean_PP-OCRv5_mobile_rec", "ppocrv6": "PP-OCRv6_medium_rec"}


def main():
    frozen = read(OUT / "local_reobservation_evidence.json")
    for engine, name in MODELS.items():
        path = OUT / (engine + "_new_recognition.json")
        previous = read(path) if path.exists() else {"results": [], "inference_seconds": 0.0}
        results = previous["results"]
        done = {r["sample_id"] for r in results}
        pending = [s for s in frozen["samples"]
                   if s["result_status_by_engine"][engine] == "NOT_PROCESSED" and s["sample_id"] not in done]
        if not pending:
            print(engine, "no missing inputs")
            continue
        model_dir = Path.home() / ".paddlex" / "official_models" / name
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Existing model weights missing: {model_dir}")
        started = time.perf_counter()
        model = TextRecognition(model_name=name, model_dir=str(model_dir), device="cpu", enable_mkldnn=False)
        load_seconds = time.perf_counter() - started
        inference_seconds = previous["inference_seconds"]
        for sample in pending:
            started = time.perf_counter()
            prediction = model.predict(sample["crop_path"], batch_size=1)
            elapsed = time.perf_counter() - started
            if len(prediction) != 1:
                raise ValueError(f"Expected one result for {sample['sample_id']}")
            payload = prediction[0].json["res"]
            inference_seconds += elapsed
            results.append({"sample_id": sample["sample_id"], "recognizer_id": engine,
                            "recognizer_model": name, "raw_text": payload["rec_text"],
                            "engine_score": float(payload["rec_score"]),
                            "execution_status": "COMPLETED", "runtime_seconds": elapsed})
            if len(results) % 25 == 0:
                write(path, {"recognizer_id": engine, "device": "CPU", "model_load_seconds": load_seconds,
                             "inference_seconds": inference_seconds, "results": results})
                print(engine, len(results), "of", len(pending) + len(done), flush=True)
        write(path, {"recognizer_id": engine, "device": "CPU", "model_load_seconds": load_seconds,
                     "inference_seconds": inference_seconds, "results": results})
        del model
    print("Paddle local recognition completed")


if __name__ == "__main__":
    main()
