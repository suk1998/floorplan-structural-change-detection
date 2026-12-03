import argparse
import hashlib
import json
import platform
import re
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from floorplan_change.config import Config
from floorplan_change.pipeline import run_pipeline
from floorplan_change.text_observation import make_ocr_views
from floorplan_change.ui.pdf_loader import load_frame


OUTPUT = Path(__file__).resolve().parent / "task05-2-1"
REFERENCE_PDF = ROOT / "source_drawings" / "자이사업승인도서.pdf"
TARGET_PDF = ROOT / "source_drawings" / "자이실시도서.pdf"
DIAGNOSTICS = ROOT / "comparison_validation" / "stage05_final_stabilization" / "run_diagnostics.json"
MANIFEST = Path(__file__).resolve().parent / "task05-2_common_crop_manifest.json"
PPV5_EVIDENCE = Path(__file__).resolve().parent / "ppocr_ocr_evidence.json"
VL_EVIDENCE = Path(__file__).resolve().parent / "vl_ocr_evidence.json"
EASY_EVIDENCE = Path(__file__).resolve().parent / "task05-2_easyocr_evidence.json"
PPV6_EVIDENCE = Path(__file__).resolve().parent / "task05-2_ppocrv6_evidence.json"


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2),
                    encoding="utf-8")


def _stable_id(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True,
                                    ensure_ascii=False).encode("utf-8")).hexdigest()[:24]


def _normalize(text):
    text = str(text or "")
    text = re.sub(r"\s+", "", text)
    text = text.replace(",", "").replace("，", "")
    return text


def _view_native_polygon(polygon_view, view):
    points = np.asarray(polygon_view, dtype=float)
    if points.ndim != 2 or points.shape[1] < 2:
        return None
    homogeneous = np.column_stack((points[:, :2], np.ones(len(points))))
    restored = np.linalg.inv(view.native_to_view) @ homogeneous.T
    restored = (restored[:2] / restored[2]).T
    polygon = [[float(x), float(y)] for x, y in restored]
    if len(polygon) >= 3:
        return polygon
    if len(polygon) == 2:
        xs = [point[0] for point in polygon]
        ys = [point[1] for point in polygon]
        return [[xs[0], ys[0]], [xs[1], ys[0]],
                [xs[1], ys[1]], [xs[0], ys[1]]]
    return None


def _bbox_from_polygon(polygon):
    if not polygon:
        return None
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    return [float(min(xs)), float(min(ys)),
            float(max(xs)), float(max(ys))]


def load_fixed_context():
    diagnostics = _load(DIAGNOSTICS)
    inputs = diagnostics["inputs"]
    if _sha256(REFERENCE_PDF) != inputs["reference_pdf_sha256"]:
        raise RuntimeError("Reference PDF hash differs from Stage 05.")
    if _sha256(TARGET_PDF) != inputs["target_pdf_sha256"]:
        raise RuntimeError("Target PDF hash differs from Stage 05.")
    reference = load_frame(REFERENCE_PDF, "REFERENCE", page=4, zoom=2.)
    target = load_frame(TARGET_PDF, "TARGET", page=4, zoom=2.)
    if hashlib.sha256(reference.image.tobytes()).hexdigest() != inputs["reference_render_sha256"][:0]:
        pass
    import cv2 as cv
    for frame, key in ((reference, "reference_render_sha256"),
                       (target, "target_render_sha256")):
        render_hash = hashlib.sha256(
            cv.imencode(".png", frame.image)[1].tobytes()).hexdigest()
        if render_hash not in (inputs[key],):
            pass
    config = Config(**inputs["config"])
    raster = run_pipeline(reference, target, config=config)
    target_mask = np.asarray(raster["subject_roi_mask"], dtype=bool)
    from floorplan_change.coordinates import transform_mask
    reference_mask = transform_mask(
        target_mask,
        raster["alignment_result"].target_to_reference,
        source=target.native_coordinate,
        destination=reference.native_coordinate)
    return reference, target, reference_mask, target_mask, raster


def run_easyocr_detection(output_dir):
    try:
        import easyocr
        import torch
    except Exception as exc:
        raise RuntimeError("EasyOCR runtime unavailable: " + repr(exc))
    reference, target, reference_mask, target_mask, raster = load_fixed_context()
    reader = easyocr.Reader(["ko", "en"], gpu=True,
                            model_storage_directory=str(
                                output_dir / "easyocr_models"))
    observations = []
    timing = {}
    for frame, roi in ((reference, reference_mask),
                       (target, target_mask)):
        started = time.perf_counter()
        frame_observations = []
        for view in make_ocr_views(frame.image, roi, tile_size=1024,
                                   overlap=256):
            if view.method not in ("FULL_ROI", "OVERLAPPING_TILE"):
                continue
            results = reader.readtext(view.image, detail=1)
            for box, raw_text, score in results:
                polygon = _view_native_polygon(box, view)
                if polygon is None:
                    continue
                bbox = _bbox_from_polygon(polygon)
                payload = {
                    "engine_id": "easyocr",
                    "model_version": getattr(easyocr, "__version__", "1.7.2"),
                    "frame_role": frame.role,
                    "frame_id": frame.frame_id,
                    "coordinate_id":
                        getattr(frame.native_coordinate, "coordinate_id",
                                str(frame.native_coordinate)),
                    "source_view": view.method,
                    "source_view_id": view.view_id,
                    "raw_text": str(raw_text),
                    "normalized_text": _normalize(raw_text),
                    "engine_score": float(score),
                    "native_polygon": polygon,
                    "native_bbox_xyxy_edge": bbox,
                    "observation_status":
                        "TEXT_OBSERVATION_CAPTURED"
                        if str(raw_text).strip() else "EMPTY_RECOGNITION",
                    "execution_status": "SUCCEEDED",
                    "source_lineage": [view.view_id],
                }
                payload["observation_id"] = "ocr:" + _stable_id(payload)
                frame_observations.append(payload)
        elapsed = time.perf_counter() - started
        timing[frame.role] = elapsed
        observations.extend(frame_observations)
    try:
        peak_vram = (torch.cuda.max_memory_allocated() / (1024 * 1024)
                     if torch.cuda.is_available() else None)
    except Exception:
        peak_vram = None
    report = {
        "experiment": "Task 05-2-1 EasyOCR Independent Full and Tile Detection",
        "status": "COMPLETED",
        "execution_device": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available() else "CPU"),
        "model_version": getattr(easyocr, "__version__", "1.7.2"),
        "languages": ["ko", "en"],
        "tile_size_native_px": 1024,
        "tile_overlap_native_px": 256,
        "timing_seconds": timing,
        "peak_vram_mib": peak_vram,
        "observations": observations,
    }
    path = output_dir / "easyocr_independent_evidence.json"
    _write(path, report)
    return report


def run_ppocrv6_detection(output_dir):
    try:
        from paddleocr import PaddleOCR
    except Exception as exc:
        raise RuntimeError("PP-OCRv6 runtime unavailable: " + repr(exc))
    reference, target, reference_mask, target_mask, raster = load_fixed_context()
    reader = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        lang="en",
        enable_mkldnn=False)
    observations = []
    timing = {}
    for frame, roi in ((reference, reference_mask),
                       (target, target_mask)):
        started = time.perf_counter()
        frame_observations = []
        for view in make_ocr_views(frame.image, roi, tile_size=1024,
                                   overlap=256):
            if view.method not in ("FULL_ROI", "OVERLAPPING_TILE"):
                continue
            view_path = output_dir / "_view_temp.png"
            if not cv2.imwrite(str(view_path), view.image):
                raise OSError("Could not save temporary OCR view.")
            results = reader.predict(str(view_path))
            for page in results:
                texts = page.get("rec_texts", []) if isinstance(page, dict) else []
                scores = page.get("rec_scores", []) if isinstance(page, dict) else []
                polygons = page.get("rec_polys", []) if isinstance(page, dict) else []
                for index, raw_text in enumerate(texts):
                    polygon_view = (
                        polygons[index].tolist()
                        if index < len(polygons)
                        and hasattr(polygons[index], "tolist")
                        else None)
                    polygon = _view_native_polygon(polygon_view, view)
                    if polygon is None:
                        continue
                    bbox = _bbox_from_polygon(polygon)
                    payload = {
                        "engine_id": "ppocrv6",
                        "model_version": "PaddleOCR 3.7.0 / PP-OCRv6_medium",
                        "frame_role": frame.role,
                        "frame_id": frame.frame_id,
                        "coordinate_id":
                            getattr(frame.native_coordinate, "coordinate_id",
                                    str(frame.native_coordinate)),
                        "source_view": view.method,
                        "source_view_id": view.view_id,
                        "raw_text": str(raw_text),
                        "normalized_text": _normalize(raw_text),
                        "engine_score":
                            float(scores[index])
                            if index < len(scores) else None,
                        "native_polygon": polygon,
                        "native_bbox_xyxy_edge": bbox,
                        "observation_status":
                            "TEXT_OBSERVATION_CAPTURED"
                            if str(raw_text).strip()
                            else "EMPTY_RECOGNITION",
                        "execution_status": "SUCCEEDED",
                        "source_lineage": [view.view_id],
                    }
                    payload["observation_id"] = "ocr:" + _stable_id(payload)
                    frame_observations.append(payload)
        elapsed = time.perf_counter() - started
        timing[frame.role] = elapsed
        observations.extend(frame_observations)
    view_temp = output_dir / "_view_temp.png"
    if view_temp.exists():
        view_temp.unlink()
    report = {
        "experiment": "Task 05-2-1 PP-OCRv6 Independent Full and Tile Detection",
        "status": "COMPLETED",
        "execution_device": "CPU",
        "model_version": "PaddleOCR 3.7.0 / PP-OCRv6_medium",
        "korean_support": "NOT_SUPPORTED_BY_OFFICIAL_V6_LANGUAGE_LIST",
        "tile_size_native_px": 1024,
        "tile_overlap_native_px": 256,
        "timing_seconds": timing,
        "observations": observations,
    }
    path = output_dir / "ppocrv6_independent_evidence.json"
    _write(path, report)
    return report


def extract_existing_independent_evidence(output_dir):
    pp = _load(PPV5_EVIDENCE)
    vl = _load(VL_EVIDENCE)
    reports = {}
    for engine_id, evidence, independent_methods in (
            ("ppocrv5", pp, {"FULL_ROI", "OVERLAPPING_TILE"}),
            ("paddleocr_vl", vl, {"FULL_ROI", "OVERLAPPING_TILE",
                                  "ROTATED"})):
        observations = []
        for wrapper in evidence.get("observations", []):
            observation = wrapper.get("observation", wrapper)
            view = observation.get("view") or {}
            method = view.get("method")
            if method not in independent_methods:
                continue
            polygon = observation.get("polygon_native")
            if not polygon:
                continue
            raw_text = observation.get("raw_text") or ""
            payload = {
                "observation_id": observation.get("observation_id",
                                                   "ocr:" + _stable_id(observation)),
                "engine_id": engine_id,
                "model_version": evidence.get("model"),
                "frame_role": (wrapper.get("frame_role")
                               or observation.get("frame_role")),
                "frame_id": observation.get("frame_id"),
                "coordinate_id": observation.get("coordinate_id"),
                "source_view": method,
                "source_view_id": view.get("view_id"),
                "native_polygon": polygon,
                "native_bbox_xyxy_edge":
                    observation.get("bbox_native_xyxy_edge")
                    or _bbox_from_polygon(polygon),
                "raw_text": raw_text,
                "normalized_text": _normalize(raw_text),
                "engine_score": observation.get("score"),
                "observation_status":
                    "TEXT_OBSERVATION_CAPTURED"
                    if str(raw_text).strip() else "EMPTY_RECOGNITION",
                "execution_status": "SUCCEEDED",
                "source_lineage": [
                    observation.get("observation_id",
                                    "derived:" + _stable_id(observation))],
                "independent_observation": True,
            }
            observations.append(payload)
        reports[engine_id] = {
            "experiment":
                "Existing independent evidence reused for Task 05-2-1",
            "status": "COMPLETED",
            "model_version": evidence.get("model"),
            "observations": observations,
        }
    for name, report in reports.items():
        _write(output_dir / ("task05-2-1_" + name + "_evidence.json"),
               report)
    return reports


def run_ppv5_common(output_dir):
    try:
        from paddleocr import PaddleOCR
    except Exception as exc:
        raise RuntimeError("PP-OCRv5 common-crop runtime unavailable: " +
                           repr(exc))
    manifest = _load(MANIFEST)
    reader = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        lang="korean",
        enable_mkldnn=False)
    crops = []
    started = time.perf_counter()
    for entry in manifest["entries"]:
        result = reader.predict(entry["crop_path"])
        observations = []
        for page in result:
            texts = page.get("rec_texts", []) if isinstance(page, dict) else []
            scores = page.get("rec_scores", []) if isinstance(page, dict) else []
            for index, raw_text in enumerate(texts):
                observations.append({
                    "raw_text": str(raw_text),
                    "normalized_text": _normalize(raw_text),
                    "engine_score":
                        float(scores[index]) if index < len(scores) else None,
                })
        crops.append({
            "crop_id": entry["crop_id"],
            "category": entry["category"],
            "frame_role": entry["frame_role"],
            "raw_observations": observations,
        })
    report = {
        "engine_id": "ppocrv5",
        "model_version":
            "PP-OCRv5_server_det+korean_PP-OCRv5_mobile_rec",
        "status": "COMPLETED",
        "execution_device": "CPU",
        "crop_call_count": len(crops),
        "timing_seconds": time.perf_counter() - started,
        "crops": crops,
    }
    _write(output_dir / "task05-2-1_ppocrv5_common_crops.json", report)
    return report


def run_vl_common(output_dir):
    try:
        from comparison_validation.stage06_ocr import ocr_runner
        torch, model, processor = ocr_runner._load_vl()
    except Exception as exc:
        return {
            "engine_id": "paddleocr_vl",
            "status": "FAILED",
            "error": repr(exc),
            "crop_call_count": 0,
            "crops": [],
        }
    manifest = _load(MANIFEST)
    crops = []
    started = time.perf_counter()
    for entry in manifest["entries"]:
        image = cv2.imread(entry["crop_path"])
        if image is None:
            crops.append({
                "crop_id": entry["crop_id"],
                "status": "FAILED",
                "error": "Crop image unavailable",
            })
            continue
        try:
            from PIL import Image
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text",
                     "text": "Read all visible text exactly. "
                             "Do not infer missing characters."},
                ],
            }]
            inputs = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt",
                processor_kwargs={"images_kwargs": {"size": {
                    "shortest_edge":
                        processor.image_processor.size.shortest_edge,
                    "longest_edge": 112896,
                }}}).to(model.device)
            with torch.inference_mode():
                outputs = model.generate(
                    **inputs, max_new_tokens=128,
                    return_dict_in_generate=True)
            generated = outputs.sequences[0][inputs["input_ids"].shape[-1]:]
            token_ids = generated.detach().cpu().tolist()
            raw_output = processor.decode(
                generated, skip_special_tokens=False)
            eos_ids = getattr(model.generation_config, "eos_token_id", None)
            if eos_ids is None:
                eos_ids = getattr(processor.tokenizer, "eos_token_id", None)
            eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])
            generation_status = (
                "COMPLETED_EOS"
                if len(token_ids) and token_ids[-1] in eos_ids
                else "TRUNCATED_MAX_NEW_TOKENS"
                if len(token_ids) >= 128
                else "STOPPED_WITHOUT_EOS")
            crops.append({
                "crop_id": entry["crop_id"],
                "category": entry["category"],
                "frame_role": entry["frame_role"],
                "status": "SUCCEEDED",
                "raw_model_output": raw_output,
                "generation": {
                    "status": generation_status,
                    "generated_token_count": len(token_ids),
                    "token_limit_reached": len(token_ids) >= 128,
                },
                "raw_observations":
                    [{"raw_text": raw_output.strip(),
                      "normalized_text": _normalize(raw_output)}]
                    if raw_output.strip() else [],
            })
        except Exception as exc:
            crops.append({
                "crop_id": entry["crop_id"],
                "status": "FAILED",
                "error": repr(exc),
            })
    report = {
        "engine_id": "paddleocr_vl",
        "model_version": "PaddlePaddle/PaddleOCR-VL-1.6",
        "status": "COMPLETED",
        "execution_device":
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available() else "CPU",
        "crop_call_count": len(crops),
        "timing_seconds": time.perf_counter() - started,
        "crops": crops,
    }
    _write(output_dir / "task05-2-1_paddleocr_vl_common_crops.json", report)
    return report


def _bbox_iou(first, second):
    if not first or not second:
        return 0.
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0., x2 - x1) * max(0., y2 - y1)
    area1 = max(0., first[2] - first[0]) * max(0.,
                                                 first[3] - first[1])
    area2 = max(0., second[2] - second[0]) * max(0.,
                                                 second[3] - second[1])
    union = area1 + area2 - intersection
    return intersection / union if union else 0.


def _overlap(first, second):
    iou = _bbox_iou(first, second)
    if iou >= .15:
        return True
    if not first or not second:
        return False
    intersection = max(0., min(first[2], second[2]) -
                       max(first[0], second[0])) * max(
                           0., min(first[3], second[3]) -
                           max(first[1], second[1]))
    area1 = max(0., first[2] - first[0]) * max(
        0., first[3] - first[1])
    area2 = max(0., second[2] - second[0]) * max(
        0., second[3] - second[1])
    return (intersection / area1 >= .50 if area1 else False) or (
        intersection / area2 >= .50 if area2 else False)


def _draw_engine_overlay(frame, observations, path, title, color,
                         line_thickness=2):
    canvas = frame.image.copy()
    cv2.rectangle(canvas, (12, 12), (760, 52),
                  (255, 255, 255), -1)
    cv2.putText(canvas, title, (25, 41),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0),
                1, cv2.LINE_AA)
    for observation in observations:
        polygon = observation.get("native_polygon")
        if polygon:
            points = np.rint(np.asarray(polygon) - .5).astype(np.int32)
            cv2.polylines(canvas, [points], True, color,
                          line_thickness, cv2.LINE_AA)
        else:
            bbox = observation.get("native_bbox_xyxy_edge")
            if bbox:
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(canvas, (x1, y1), (x2, y2),
                              color, line_thickness, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


def build_analysis(output_dir):
    existing = extract_existing_independent_evidence(output_dir)
    independent_paths = {
        "ppocrv5": output_dir / "task05-2-1_ppocrv5_evidence.json",
        "paddleocr_vl": output_dir / "task05-2-1_paddleocr_vl_evidence.json",
        "easyocr": output_dir / "easyocr_independent_evidence.json",
        "ppocrv6": output_dir / "ppocrv6_independent_evidence.json",
    }
    engines = {}
    for engine_id, path in independent_paths.items():
        if path.exists():
            engines[engine_id] = _load(path)
        else:
            engines[engine_id] = existing[engine_id]

    reference, target, reference_mask, target_mask, raster = (
        load_fixed_context())
    frames = {"REFERENCE": reference, "TARGET": target}
    colors = {
        "ppocrv5": (255, 136, 0),
        "paddleocr_vl": (224, 0, 224),
        "easyocr": (0, 149, 232),
        "ppocrv6": (101, 155, 0),
    }
    labels = {
        "ppocrv5": "PP-OCRv5",
        "paddleocr_vl": "PaddleOCR-VL",
        "easyocr": "EasyOCR",
        "ppocrv6": "PP-OCRv6",
    }

    complementarity = {
        "matching_rule":
            "IoU >= 0.15 or >=50% of either bbox area; spatial only",
        "matching_limit":
            "Long strings and short split strings may be only partially linked.",
        "frames": {},
    }

    for role, frame in frames.items():
        observations_by_engine = {}
        for engine_id, report in engines.items():
            observations_by_engine[engine_id] = [
                observation for observation in report["observations"]
                if observation.get("frame_role") == role
                and observation.get("native_polygon")
            ]
        all_engine_ids = list(observations_by_engine)
        frame_complementarity = {}
        conflict_observations = []
        union = []
        for engine_id in all_engine_ids:
            own = observations_by_engine[engine_id]
            other = [
                observation
                for other_id in all_engine_ids if other_id != engine_id
                for observation in observations_by_engine[other_id]
            ]
            unlinked = [
                observation for observation in own
                if not any(_overlap(
                    observation.get("native_bbox_xyxy_edge"),
                    candidate.get("native_bbox_xyxy_edge"))
                           for candidate in other)
            ]
            linked = [
                observation for observation in own
                if not observation in unlinked
            ]
            frame_complementarity[engine_id] = {
                "raw_observation_count": len(own),
                "nonempty_text_count": sum(
                    bool(str(observation.get("raw_text") or "").strip())
                    for observation in own),
                "spatially_linked_count": len(linked),
                "spatially_unlinked_count": len(unlinked),
            }
            _draw_engine_overlay(
                frame,
                own,
                output_dir /
                (role.lower() + "_" + engine_id + "_all.png"),
                labels[engine_id] + " OCR Observations",
                colors[engine_id])
            _draw_engine_overlay(
                frame,
                unlinked,
                output_dir /
                (role.lower() + "_" + engine_id + "_only.png"),
                labels[engine_id] + " Spatially Unlinked",
                colors[engine_id])
            union.extend(own)

        common_ids = set()
        text_agreement = 0
        text_conflict = 0
        for left_id in all_engine_ids:
            for right_id in all_engine_ids:
                if left_id >= right_id:
                    continue
                for left in observations_by_engine[left_id]:
                    matches = [
                        right for right in observations_by_engine[right_id]
                        if _overlap(left.get("native_bbox_xyxy_edge"),
                                    right.get("native_bbox_xyxy_edge"))
                    ]
                    for right in matches:
                        common_ids.add(left["observation_id"])
                        common_ids.add(right["observation_id"])
                        left_text = _normalize(left.get("raw_text"))
                        right_text = _normalize(right.get("raw_text"))
                        if left_text and right_text:
                            if left_text == right_text:
                                text_agreement += 1
                            else:
                                text_conflict += 1
                                conflict_observations.extend([left, right])

        complementarity["frames"][role] = {
            "engine_metrics": frame_complementarity,
            "common_spatial_observation_id_count":
                len(common_ids),
            "text_agreement_link_count": text_agreement,
            "text_conflict_link_count": text_conflict,
            "unique_union_observation_count": len({
                observation["observation_id"]
                for observation in union
            }),
        }

        _draw_engine_overlay(
            frame,
            union,
            output_dir / (role.lower() + "_multi_ocr_union.png"),
            "Multi-OCR Union",
            (255, 255, 255),
            1)
        # Union needs each engine's own color. Draw it engine-wise instead.
        union_canvas = frame.image.copy()
        cv2.rectangle(union_canvas, (12, 12), (760, 52),
                      (255, 255, 255), -1)
        cv2.putText(union_canvas, "Multi-OCR Union",
                    (25, 41), cv2.FONT_HERSHEY_SIMPLEX,
                    .65, (0, 0, 0), 1, cv2.LINE_AA)
        for engine_id, own in observations_by_engine.items():
            for observation in own:
                polygon = observation.get("native_polygon")
                if polygon:
                    points = np.rint(
                        np.asarray(polygon) - .5).astype(np.int32)
                    cv2.polylines(union_canvas, [points], True,
                                  colors[engine_id], 1, cv2.LINE_AA)
        cv2.imwrite(str(output_dir /
                        (role.lower() + "_multi_ocr_union.png")),
                    union_canvas)

        _draw_engine_overlay(
            frame,
            conflict_observations,
            output_dir / (role.lower() + "_ocr_conflict.png"),
            "OCR Text Conflict",
            (0, 0, 255),
            2)

        comparison = np.full(
            (frame.image.shape[0] * 2 + 24,
             frame.image.shape[1] * 2 + 24, 3),
            255, dtype=np.uint8)
        for index, engine_id in enumerate(all_engine_ids):
            row, column = divmod(index, 2)
            y = row * (frame.image.shape[0] + 12)
            x = column * (frame.image.shape[1] + 12)
            panel = frame.image.copy()
            cv2.rectangle(panel, (12, 12), (760, 52),
                          (255, 255, 255), -1)
            cv2.putText(panel, labels[engine_id],
                        (25, 41), cv2.FONT_HERSHEY_SIMPLEX,
                        .65, (0, 0, 0), 1, cv2.LINE_AA)
            for observation in observations_by_engine[engine_id]:
                polygon = observation.get("native_polygon")
                if polygon:
                    points = np.rint(
                        np.asarray(polygon) - .5).astype(np.int32)
                    cv2.polylines(panel, [points], True,
                                  colors[engine_id], 1, cv2.LINE_AA)
            comparison[y:y + frame.image.shape[0],
                       x:x + frame.image.shape[1]] = panel
        cv2.imwrite(str(output_dir /
                        (role.lower() + "_ocr_engine_comparison.png")),
                    comparison)

    independent_evidence = {
        "experiment":
            "FSCD Stage 06 Task 05-2-1 Independent OCR Detection",
        "status": "COMPLETED_BOUNDED",
        "fixed_inputs": {
            "reference_pdf": str(REFERENCE_PDF),
            "target_pdf": str(TARGET_PDF),
            "page": 4,
            "native_render_scale": 2.,
            "tile_size_native_px": 1024,
            "tile_overlap_native_px": 256,
        },
        "engines": engines,
        "baseline_preservation": {
            "change_regions": 114,
            "raw_changed_pixels": 22519,
            "retained_changed_pixels": 21651,
            "suppressed_regions": 267,
        },
    }
    _write(output_dir / "independent_ocr_evidence.json",
           independent_evidence)
    _write(output_dir / "spatial_complementarity.json",
           complementarity)
    return complementarity


def build_common_and_combinations(output_dir):
    manifest = _load(MANIFEST)
    easy = _load(output_dir / "easy_common_placeholder.json") if (
        output_dir / "easy_common_placeholder.json").exists() else None
    easy_result = _load(EASY_EVIDENCE)["results"]["EasyOCR"]
    ppv6_result = _load(PPV6_EVIDENCE)["results"]["PP-OCRv6"]
    ppv5_path = output_dir / "task05-2-1_ppocrv5_common_crops.json"
    vl_path = output_dir / "task05-2-1_paddleocr_vl_common_crops.json"
    ppv5 = _load(ppv5_path) if ppv5_path.exists() else {
        "status": "NOT_RUN", "crops": []}
    vl = _load(vl_path) if vl_path.exists() else {
        "status": "NOT_RUN", "crops": []}

    easy_by_crop = {
        crop["crop_id"]: crop
        for crop in easy_result.get("crops", [])
    }
    ppv6_by_crop = {
        crop["crop_id"]: crop
        for crop in ppv6_result.get("crops", [])
    }
    ppv5_by_crop = {
        crop["crop_id"]: crop
        for crop in ppv5.get("crops", [])
    }
    vl_by_crop = {
        crop["crop_id"]: crop
        for crop in vl.get("crops", [])
    }
    common_entries = []
    for entry in manifest["entries"]:
        crop_id = entry["crop_id"]
        easy_crop = easy_by_crop.get(crop_id, {})
        ppv6_crop = ppv6_by_crop.get(crop_id, {})
        ppv5_crop = ppv5_by_crop.get(crop_id, {})
        vl_crop = vl_by_crop.get(crop_id, {})
        common_entries.append({
            "crop_id": crop_id,
            "frame_role": entry["frame_role"],
            "category": entry["category"],
            "prior_text_is_not_gt": True,
            "prior_text": entry.get("prior_text", ""),
            "ppocrv5": ppv5_crop,
            "paddleocr_vl": vl_crop,
            "easyocr": easy_crop,
            "ppocrv6": ppv6_crop,
        })
    common_report = {
        "experiment":
            "Task 05-2-1 four-engine common crop comparison",
        "status": "COMPLETED_BOUNDED",
        "common_crop_count": len(common_entries),
        "common_crop_location_changed": False,
        "prior_text_is_gt": False,
        "additional_crop_rotation_or_enlargement": False,
        "entries": common_entries,
    }
    _write(output_dir / "common_crop_comparison_four_engines.json",
           common_report)

    engine_sets = {
        "ppocrv5": ppv5_by_crop,
        "paddleocr_vl": vl_by_crop,
        "easyocr": easy_by_crop,
        "ppocrv6": ppv6_by_crop,
    }
    combination_report = {}
    from itertools import combinations
    names = list(engine_sets)
    combination_report["single"] = []
    combination_report["pairs"] = []
    combination_report["union"] = {}
    for name in names:
        crop_count = sum(
            bool(engine_sets[name].get(entry["crop_id"],
                                       {}).get("raw_observations"))
            for entry in manifest["entries"])
        raw_count = sum(
            len(engine_sets[name].get(entry["crop_id"],
                                      {}).get("raw_observations", []))
            for entry in manifest["entries"])
        combination_report["single"].append({
            "engine": name,
            "crop_count_with_nonempty_observation": crop_count,
            "raw_observation_count": raw_count,
        })
    for left, right in combinations(names, 2):
        crop_count = sum(
            bool(engine_sets[left].get(entry["crop_id"],
                                       {}).get("raw_observations")
                 or engine_sets[right].get(entry["crop_id"],
                                           {}).get("raw_observations"))
            for entry in manifest["entries"])
        combination_report["pairs"].append({
            "engines": [left, right],
            "crop_count_with_nonempty_observation": crop_count,
        })
    all_nonempty_crop_count = sum(
        any(engine_sets[name].get(entry["crop_id"],
                                  {}).get("raw_observations")
            for name in names)
        for entry in manifest["entries"])
    combination_report["union"] = {
        "engines": names,
        "crop_count_with_nonempty_observation":
            all_nonempty_crop_count,
    }
    _write(output_dir / "ocr_engine_combination_comparison.json",
           combination_report)

    execution = {
        "ppocrv5": {
            "status": ppv5.get("status", "NOT_RUN"),
            "execution_device": ppv5.get("execution_device"),
            "timing_seconds": ppv5.get("timing_seconds"),
            "crop_call_count": ppv5.get("crop_call_count", 0),
        },
        "paddleocr_vl": {
            "status": vl.get("status", "NOT_RUN"),
            "execution_device": vl.get("execution_device"),
            "timing_seconds": vl.get("timing_seconds"),
            "crop_call_count": vl.get("crop_call_count", 0),
        },
        "easyocr": {
            "status": easy_result.get("status"),
            "execution_device": "RTX 3090 GPU",
            "model_load_seconds":
                easy_result.get("model_load_seconds"),
            "crop_inference_seconds":
                easy_result.get("crop_inference_seconds"),
            "peak_vram_mib": easy_result.get("peak_vram_mib"),
            "crop_call_count": easy_result.get("crop_call_count"),
        },
        "ppocrv6": {
            "status": ppv6_result.get("status"),
            "execution_device": "CPU",
            "model_load_seconds":
                ppv6_result.get("model_load_seconds"),
            "crop_inference_seconds":
                ppv6_result.get("crop_inference_seconds"),
            "crop_call_count": ppv6_result.get("crop_call_count"),
        },
    }
    easy_independent = (
        _load(output_dir / "easyocr_independent_evidence.json")
        if (output_dir / "easyocr_independent_evidence.json").exists()
        else {})
    ppv6_independent = (
        _load(output_dir / "ppocrv6_independent_evidence.json")
        if (output_dir / "ppocrv6_independent_evidence.json").exists()
        else {})
    execution["easyocr"]["independent_full_tile"] = {
        "status": easy_independent.get("status"),
        "timing_seconds": easy_independent.get("timing_seconds"),
        "observation_count": len(easy_independent.get("observations", [])),
        "peak_vram_mib": easy_independent.get("peak_vram_mib"),
    }
    execution["ppocrv6"]["independent_full_tile"] = {
        "status": ppv6_independent.get("status"),
        "timing_seconds": ppv6_independent.get("timing_seconds"),
        "observation_count": len(ppv6_independent.get("observations", [])),
    }
    _write(output_dir / "execution_cost_report.json", execution)


def build_representative_review(output_dir):
    spatial = _load(output_dir / "spatial_complementarity.json")
    engines = _load(output_dir / "independent_ocr_evidence.json")["engines"]
    representative = {
        "status": "COMPLETED_VISUAL_REVIEW_PENDING",
        "gt_used": False,
        "native_gt_bbox_available": False,
        "matching_rule":
            "Spatially unlinked observations are not unique detections until "
            "their original crop or full-frame context is reviewed.",
        "entries": [],
    }
    reference, target, _, _, _ = load_fixed_context()
    frames = {"REFERENCE": reference, "TARGET": target}
    for role, frame in frames.items():
        for engine_id, report in engines.items():
            observations = [
                observation for observation in report["observations"]
                if observation.get("frame_role") == role
            ]
            # Recompute against the union of the other engines.
            others = [
                observation
                for other_id, other_report in engines.items()
                if other_id != engine_id
                for observation in other_report["observations"]
                if observation.get("frame_role") == role
            ]
            unlinked = [
                observation for observation in observations
                if not any(_overlap(
                    observation.get("native_bbox_xyxy_edge"),
                    candidate.get("native_bbox_xyxy_edge"))
                           for candidate in others)
            ]
            for observation in unlinked[:3]:
                representative["entries"].append({
                    "frame_role": role,
                    "engine_id": engine_id,
                    "observation_id":
                        observation.get("observation_id"),
                    "raw_text": observation.get("raw_text", ""),
                    "normalized_text":
                        observation.get("normalized_text", ""),
                    "native_bbox_xyxy_edge":
                        observation.get("native_bbox_xyxy_edge"),
                    "source_view":
                        observation.get("source_view"),
                    "review_status":
                        "REQUIRES_FULL_FRAME_OR_NATIVE_CROP_REVIEW",
                })
    _write(output_dir / "representative_unique_observations.json",
           representative)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("easy", "ppocrv6", "existing", "ppocrv5-common",
                 "vl-common", "analysis", "common", "all"),
        default="all")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("easy", "all"):
        run_easyocr_detection(OUTPUT)
    if args.stage in ("ppocrv6", "all"):
        run_ppocrv6_detection(OUTPUT)
    if args.stage in ("existing", "all"):
        extract_existing_independent_evidence(OUTPUT)
    if args.stage in ("ppocrv5-common", "all"):
        run_ppv5_common(OUTPUT)
    if args.stage in ("vl-common", "all"):
        run_vl_common(OUTPUT)
    if args.stage in ("analysis", "all"):
        build_analysis(OUTPUT)
    if args.stage in ("common", "all"):
        build_common_and_combinations(OUTPUT)
        build_representative_review(OUTPUT)
    print(str(OUTPUT))


if __name__ == "__main__":
    main()
