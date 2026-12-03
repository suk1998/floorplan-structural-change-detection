"""Run existing PP-OCR models independently on the fixed 84A inputs."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_text_change.run_experiment import validate_inputs
from floorplan_change.coordinates import transform_mask
from floorplan_change.text_observation import make_ocr_views, map_view_polygon_to_native

OUT = Path(__file__).resolve().parent
MODELS = {
    "ppocrv5": ("PP-OCRv5_server_det", "korean_PP-OCRv5_mobile_rec"),
    "ppocrv6": ("PP-OCRv6_medium_det", "PP-OCRv6_medium_rec"),
}


def observe_independently(reference, target, result, *, output_dir=None, baseline=None, engines=None):
    from paddleocr import PaddleOCR

    if not callable(getattr(PaddleOCR, "predict", None)):
        raise RuntimeError(
            "PP-OCRv6 requires PaddleOCR 3.x with PaddleOCR.predict(); "
            "install requirements-ppocr-research-cpu.txt.")

    alignment = result["alignment_result"]
    target_roi = np.asarray(result["subject_roi_mask"], dtype=bool)
    reference_roi = transform_mask(target_roi, alignment.target_to_reference,
                                   source=target.native_coordinate,
                                   destination=reference.native_coordinate)
    models_root = Path.home() / ".paddlex" / "official_models"
    records, timings = [], {}
    selected = MODELS if engines is None else {engine: MODELS[engine] for engine in engines}
    for engine, (det, rec) in selected.items():
        destination = (output_dir / (engine + "_live_observations.json")) if output_dir else None
        if destination is not None and destination.exists():
            raise FileExistsError(f"Refusing to overwrite live OCR evidence: {destination}")
        for name in (det, rec):
            if not (models_root / name).is_dir():
                raise FileNotFoundError(f"Local model missing: {models_root / name}")
        start = time.perf_counter()
        reader = PaddleOCR(
            text_detection_model_name=det, text_detection_model_dir=str(models_root / det),
            text_recognition_model_name=rec, text_recognition_model_dir=str(models_root / rec),
            use_doc_orientation_classify=False, use_doc_unwarping=False,
            use_textline_orientation=False, enable_mkldnn=False, device="cpu")
        timing = {"model_load_seconds": time.perf_counter() - start, "views": []}
        model_records = []
        for frame, mask in ((reference, reference_roi), (target, target_roi)):
            views = [view for view in make_ocr_views(frame.image, mask)
                     if view.method in ("FULL_ROI", "OVERLAPPING_TILE")]
            for view in views:
                start = time.perf_counter()
                outputs = reader.predict(view.image)
                for page in outputs:
                    payload = page.json["res"]
                    polygons, texts, scores = payload["rec_polys"], payload["rec_texts"], payload["rec_scores"]
                    if len(polygons) != len(texts) or len(scores) != len(texts):
                        raise ValueError(f"OCR result lengths disagree for {engine} {frame.role} {view.view_id}")
                    for index, (polygon, text, score) in enumerate(zip(polygons, texts, scores)):
                        native = map_view_polygon_to_native(polygon, view)
                        xs, ys = native[:, 0], native[:, 1]
                        identity = [engine, frame.frame_id, view.view_id, index, native.tolist(), str(text)]
                        oid = "stage07-ocr:" + hashlib.sha256(
                            json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                        ).hexdigest()[:20]
                        model_records.append({
                            "observation_id": oid, "engine_id": engine, "model_version": det + "+" + rec,
                            "frame_role": frame.role, "frame_id": frame.frame_id,
                            "coordinate_id": frame.native_coordinate.coordinate_id,
                            "source_view": view.method, "source_view_id": view.view_id,
                            "native_polygon": native.tolist(),
                            "native_bbox_xyxy_edge": [float(xs.min()), float(ys.min()),
                                                       float(xs.max()), float(ys.max())],
                            "raw_text": str(text), "engine_score": float(score),
                            "execution_status": "SUCCEEDED",
                            "source_lineage": [frame.source_sha256, view.view_id],
                        })
                timing["views"].append({"frame_role": frame.role, "view_id": view.view_id,
                                        "seconds": time.perf_counter() - start})
                print(engine, frame.role, view.view_id, "observations", len(model_records), flush=True)
        if destination is not None:
            destination.write_text(json.dumps({"observations": model_records, "timing": timing,
                                                "baseline": baseline}, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        records.extend(model_records)
        timings[engine] = timing
        del reader
    return records, timings


def main():
    reference, target, result, _, _, baseline = validate_inputs()
    records, _ = observe_independently(reference, target, result, output_dir=OUT, baseline=baseline)
    print("Completed independent CPU OCR:", len(records), "observations", flush=True)


if __name__ == "__main__":
    main()
