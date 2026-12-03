"""Run independent Stage 06 OCR observations without changing the production pipeline."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from floorplan_change.config import Config
from floorplan_change.coordinates import transform_mask
from floorplan_change.pipeline import run_pipeline
from floorplan_change.text_observation import (
    classify_vl_generation_output,
    compose_stacked_code_candidates,
    link_duplicate_observations,
    make_local_crop_view,
    make_ocr_views,
    make_text_observation,
    parse_vl_spotting_output,
)
from floorplan_change.ui.pdf_loader import load_frame


DIAGNOSTICS_PATH = (
    ROOT / "comparison_validation" / "stage05_final_stabilization"
    / "run_diagnostics.json"
)
REFERENCE_PATH = ROOT / "source_drawings" / "\uC790\uC774\uC0AC\uC5C5\uC2B9\uC778\uB3C4\uC11C.pdf"
TARGET_PATH = ROOT / "source_drawings" / "\uC790\uC774\uC2E4\uC2DC\uB3C4\uC11C.pdf"
DEFAULT_OUTPUT = Path(__file__).resolve().parent
TILE_SIZE = 1024
TILE_OVERLAP = 256
LOCAL_CROP_SCALE = 2.
LOCAL_CROP_PADDING = .25
SPOTTING_MAX_PIXELS = 2048 * 28 * 28
SPOTTING_UPSCALE_THRESHOLD = 1500


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _hash_array(array):
    return _sha256(np.ascontiguousarray(array).tobytes())


def _stable_id(prefix, payload):
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), default=str).encode("utf-8")
    return prefix + ":" + _sha256(encoded)[:20]


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def _frame_views(frame, mask):
    return make_ocr_views(
        frame.image, mask, tile_size=TILE_SIZE, overlap=TILE_OVERLAP)


def _paddle_payload(result):
    payload = getattr(result, "json", None)
    if callable(payload):
        payload = payload()
    if payload is None:
        payload = getattr(result, "res", None)
    if isinstance(payload, str):
        payload = json.loads(payload)
    if not isinstance(payload, dict):
        raise TypeError("PaddleOCR result did not expose a JSON object.")
    if isinstance(payload.get("res"), dict):
        payload = payload["res"]
    return payload


def _paddle_observations(ocr, view, frame, engine_name, source_ids=()):
    observations = []
    started = time.perf_counter()
    results = ocr.predict(view.image)
    elapsed = time.perf_counter() - started
    for result in results:
        payload = _paddle_payload(result)
        polygons = payload.get("rec_polys")
        if polygons is None:
            polygons = payload.get("dt_polys")
        texts = payload.get("rec_texts", [])
        scores = payload.get("rec_scores")
        if scores is None:
            scores = []
        if polygons is None:
            raise KeyError("PaddleOCR result has neither rec_polys nor dt_polys.")
        if len(polygons) != len(texts):
            raise ValueError("PaddleOCR polygon and text counts do not match.")
        if len(scores) > 0 and len(scores) != len(texts):
            raise ValueError("PaddleOCR score and text counts do not match.")
        for index, (polygon, text) in enumerate(zip(polygons, texts)):
            observation = make_text_observation(
                source_method=engine_name,
                model_version="PP-OCRv5_server_det+korean_PP-OCRv5_mobile_rec",
                frame_id=frame.frame_id,
                coordinate_id=frame.native_coordinate.coordinate_id,
                view=view,
                raw_text=str(text),
                polygon_view=np.asarray(polygon, dtype=np.float64),
                score=float(scores[index]) if len(scores) else None,
                score_semantics="ENGINE_RECOGNITION_SCORE",
                raw_output={
                    "rec_text": str(text),
                    "rec_polygon_view": _jsonable(polygon),
                    "rec_score": (
                        float(scores[index]) if len(scores) else None),
                },
                source_observation_ids=source_ids,
            )
            observations.append(observation)
    return observations, elapsed


def _load_ppocr():
    try:
        from paddleocr import PaddleOCR
    except ImportError as exc:
        raise RuntimeError(
            "PaddleOCR is unavailable in the selected OCR runtime.") from exc
    return PaddleOCR(
        text_detection_model_name="PP-OCRv5_server_det",
        text_recognition_model_name="korean_PP-OCRv5_mobile_rec",
        lang="korean",
        ocr_version="PP-OCRv5",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False,
        device="cpu",
    )


def _run_ppocr(ocr, frame_views, frame, roi_mask):
    observations = []
    view_results = []
    for view in frame_views:
        view_observations, seconds = _paddle_observations(
            ocr, view, frame, "PP-OCRv5")
        observations.extend(view_observations)
        view_results.append({
            "view_id": view.view_id,
            "method": view.method,
            "status": "SUCCEEDED",
            "observation_count": len(view_observations),
            "runtime_seconds": seconds,
            "view_metadata": view.metadata,
        })

    links = link_duplicate_observations(observations)
    crop_groups = {}
    observations_by_id = {item["observation_id"]: item for item in observations}
    for link in links:
        member = observations_by_id[link["observation_ids"][0]]
        if member.get("bbox_native_xyxy_edge") is not None:
            crop_groups[link["duplicate_group_id"]] = (link, member)
    for observation in observations:
        if observation["observation_id"] not in {
                item_id for link in links for item_id in link["observation_ids"]}:
            if observation.get("bbox_native_xyxy_edge") is not None:
                crop_groups[observation["observation_id"]] = (
                    {"observation_ids": [observation["observation_id"]]},
                    observation)

    crop_views = []
    for group_id, (link, observation) in sorted(crop_groups.items()):
        view = make_local_crop_view(
            frame.image, roi_mask,
            observation["bbox_native_xyxy_edge"],
            scale=LOCAL_CROP_SCALE,
            padding_fraction=LOCAL_CROP_PADDING,
            view_id="local-crop-" + group_id,
        )
        crop_views.append((view, link["observation_ids"]))
    crop_results = []
    for view, source_ids in crop_views:
        crop_observations, seconds = _paddle_observations(
            ocr, view, frame, "PP-OCRv5-LOCAL-CROP", source_ids)
        observations.extend(crop_observations)
        crop_results.append({
            "view_id": view.view_id,
            "method": view.method,
            "status": "SUCCEEDED",
            "source_observation_ids": list(source_ids),
            "observation_count": len(crop_observations),
            "runtime_seconds": seconds,
            "view_metadata": view.metadata,
        })
    return observations, view_results + crop_results, links


def _load_vl():
    try:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except ImportError as exc:
        raise RuntimeError(
            "Transformers and PyTorch must be installed in the isolated VLM runtime.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError(
            "PaddleOCR-VL requires the isolated CUDA runtime; torch.cuda.is_available() is false.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected CUDA device does not support BF16 inference.")
    model_id = "PaddlePaddle/PaddleOCR-VL-1.6"
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, torch_dtype=torch.bfloat16).to("cuda").eval()
    processor = AutoProcessor.from_pretrained(model_id)
    return torch, model, processor


def _run_vl_view(torch, model, processor, view, frame, source_ids=(),
                 *, max_new_tokens=512, max_pixels=SPOTTING_MAX_PIXELS,
                 prompt_text="Spotting:", parse_spotting=True):
    from PIL import Image

    rgb = cv2.cvtColor(view.image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    original_width, original_height = pil_image.size
    if (original_width < SPOTTING_UPSCALE_THRESHOLD and
            original_height < SPOTTING_UPSCALE_THRESHOLD):
        new_size = (original_width * 2, original_height * 2)
        pil_image = pil_image.resize(new_size, Image.Resampling.LANCZOS)
        view_to_model = np.array([
            [2., 0., 0.], [0., 2., 0.], [0., 0., 1.],
        ])
    else:
        view_to_model = np.eye(3)

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": pil_image},
            {"type": "text", "text": prompt_text},
        ],
    }]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"images_kwargs": {"size": {
            "shortest_edge": processor.image_processor.size.shortest_edge,
            "longest_edge": max_pixels,
        }}},
    ).to(model.device)
    started = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            return_dict_in_generate=True)
    seconds = time.perf_counter() - started
    generated_tokens = outputs.sequences[0][inputs["input_ids"].shape[-1]:]
    generated_token_ids = generated_tokens.detach().cpu().tolist()
    eos_token_ids = getattr(model.generation_config, "eos_token_id", None)
    if eos_token_ids is None:
        eos_token_ids = getattr(processor.tokenizer, "eos_token_id", None)
    if eos_token_ids is None:
        raise RuntimeError("The VLM runtime does not expose an EOS token ID.")
    generation = classify_vl_generation_output(
        generated_token_ids, eos_token_ids, max_new_tokens)
    raw_output = processor.decode(
        generated_tokens,
        skip_special_tokens=False)
    parsed_detections = (
        parse_vl_spotting_output(raw_output, pil_image.width, pil_image.height)
        if parse_spotting else [])
    model_view = type(view)(
        view.view_id, view.method, view.image,
        view_to_model @ view.native_to_view,
        {**view.metadata, "model_input_resize": view_to_model.tolist()},
    )
    block_observation = make_text_observation(
        source_method="PaddleOCR-VL-1.6-Transformers",
        model_version="PaddlePaddle/PaddleOCR-VL-1.6",
        frame_id=frame.frame_id,
        coordinate_id=frame.native_coordinate.coordinate_id,
        view=model_view,
        raw_text=None,
        raw_output={
            "model_output": raw_output,
            "prompt_type": "SPOTTING" if parse_spotting else "LOCAL_TEXT_READING",
            "generation": generation,
        },
        source_observation_ids=source_ids,
        granularity="BLOCK",
    )
    text_observations = []
    for detection in parsed_detections:
        text_observations.append(make_text_observation(
            source_method="PaddleOCR-VL-1.6-Transformers",
            model_version="PaddlePaddle/PaddleOCR-VL-1.6",
            frame_id=frame.frame_id,
            coordinate_id=frame.native_coordinate.coordinate_id,
            view=model_view,
            raw_text=detection["raw_text"],
            polygon_view=np.asarray(
                detection["polygon_model_input"], dtype=np.float64),
            score=None,
            score_semantics="NOT_PROVIDED",
            raw_output={
                "raw_spotting_text": detection["raw_text"],
                "raw_location_tokens": detection["location_tokens"],
                "raw_location_segment": detection["raw_segment"],
                "coordinate_encoding": detection["coordinate_encoding"],
                "generation": generation,
            },
            source_observation_ids=source_ids,
            granularity="TEXT_LINE",
        ))
    return block_observation, text_observations, raw_output, seconds, generation


def run_vl_smoke(paddle_evidence_path, output_dir):
    diagnostics = json.loads(DIAGNOSTICS_PATH.read_text(encoding="utf-8"))
    inputs = diagnostics["inputs"]
    target = load_frame(TARGET_PATH, "TARGET", page=4, zoom=2.)
    if _sha256(TARGET_PATH.read_bytes()) != inputs["target_pdf_sha256"]:
        raise RuntimeError("The target PDF differs from the frozen baseline.")
    if _hash_array(target.image) != inputs["target_render_sha256"]:
        raise RuntimeError("The target render differs from the frozen baseline.")
    config = Config(**inputs["config"])
    from floorplan_change.roi import roi_mask

    target_roi = roi_mask(
        target.image.shape, config.roi, config.roi_polygon).astype(bool)
    paddle_records = json.loads(
        Path(paddle_evidence_path).read_text(encoding="utf-8"))
    eligible = [
        item["observation"] for item in paddle_records["observations"]
        if item["frame_role"] == "TARGET" and
        item["observation"].get("bbox_native_xyxy_edge") is not None and
        item["observation"].get("view", {}).get("method") == "FULL_ROI"
    ]
    parent = max(
        eligible,
        key=lambda item: (
            (item["bbox_native_xyxy_edge"][2] -
             item["bbox_native_xyxy_edge"][0]) *
            (item["bbox_native_xyxy_edge"][3] -
             item["bbox_native_xyxy_edge"][1])))
    crop = make_local_crop_view(
        target.image, target_roi, parent["bbox_native_xyxy_edge"],
        scale=LOCAL_CROP_SCALE,
        padding_fraction=LOCAL_CROP_PADDING,
        view_id="vl-smoke-local-crop",
    )
    torch, model, processor = _load_vl()
    block_observation, text_observations, raw_output, seconds, generation = _run_vl_view(
        torch, model, processor, crop, target, [parent["observation_id"]],
        max_new_tokens=64, max_pixels=112896)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / "vl_smoke_local_crop.png"
    if not cv2.imwrite(str(image_path), crop.image):
        raise OSError("Could not save VLM smoke input: " + str(image_path))
    report = {
        "experiment": "Stage 06 Task 05 VLM bounded local-crop API smoke test",
        "status": "SUCCEEDED",
        "model": "PaddlePaddle/PaddleOCR-VL-1.6",
        "device": torch.cuda.get_device_name(0),
        "test_only": True,
        "not_a_full_84a_observation_run": True,
        "crop_selection": "Largest PP-OCRv5 text bbox; smoke-only and not GT-guided.",
        "source_observation_id": parent["observation_id"],
        "source_bbox_native_xyxy_edge": parent["bbox_native_xyxy_edge"],
        "crop_view_metadata": crop.metadata,
        "max_new_tokens": 64,
        "max_pixels": 112896,
        "runtime_seconds": seconds,
        "generation": generation,
        "raw_spotting_output": raw_output,
        "block_observation": block_observation,
        "text_observations": text_observations,
        "smoke_input_image": image_path.name,
    }
    output_path = output_dir / "vl_smoke_report.json"
    output_path.write_text(
        json.dumps(_jsonable(report), ensure_ascii=False, indent=2),
        encoding="utf-8")
    return output_path


def _draw_observation_overlay(frame, observations, output_path):
    canvas = frame.image.copy()
    colors = {
        "FULL_ROI": (0, 0, 255),
        "OVERLAPPING_TILE": (255, 0, 255),
        "ROTATED": (0, 165, 255),
        "LOCAL_CROP": (0, 220, 0),
    }
    for observation in observations:
        polygon = observation.get("polygon_native")
        if polygon is None:
            continue
        method = observation.get("view", {}).get("method", "LOCAL_CROP")
        points = np.rint(np.asarray(polygon) - .5).astype(np.int32)
        if len(points) >= 3:
            cv2.polylines(
                canvas, [points], True, colors.get(method, (0, 255, 255)),
                1, cv2.LINE_AA)
            text = observation.get("raw_text")
            if text:
                cv2.putText(
                    canvas, text[:40], tuple(points[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, colors.get(method, (0, 255, 255)),
                    1, cv2.LINE_AA)
    if not cv2.imwrite(str(output_path), canvas):
        raise OSError("Could not save OCR overlay: " + str(output_path))


def compare_engine_evidence(ppocr_path, vl_path, output_dir, *,
                            artifact_suffix=""):
    ppocr = json.loads(Path(ppocr_path).read_text(encoding="utf-8"))
    vl = json.loads(Path(vl_path).read_text(encoding="utf-8"))
    if ppocr.get("engine") != "ppocr" or vl.get("engine") != "vl":
        raise ValueError("Comparison requires PP-OCRv5 and PaddleOCR-VL evidence.")
    if ppocr.get("status") != "COMPLETED" or vl.get("status") != "COMPLETED":
        raise ValueError("Only completed observation runs can be compared.")
    if ppocr.get("input_hashes") != vl.get("input_hashes"):
        raise ValueError("OCR evidence does not share the same frozen inputs.")
    ppocr_path_run = ppocr.get("path_run")
    if ppocr_path_run is None:
        ppocr_path_run = {
            "run_id": "derived-from-ppocr-completed-evidence",
            "execution_status": "SUCCEEDED",
            "observation_status": (
                "TEXT_OBSERVATIONS_CAPTURED"
                if ppocr.get("total_observation_records", 0) else
                "NO_TEXT_OBSERVATION"),
            "comparison_status": "NOT_EVALUATED",
            "candidate_status": (
                "REVIEW_CANDIDATES_GENERATED"
                if ppocr.get("stacked_code_candidates") else
                "NOT_APPLICABLE"),
            "metadata_origin": (
                "DERIVED: source PP-OCRv5 report predates PathRun metadata"),
        }
    vl_path_run = vl.get("path_run")
    if vl_path_run is None:
        raise ValueError("PaddleOCR-VL evidence is missing PathRun metadata.")
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = (
        load_frame(REFERENCE_PATH, "REFERENCE", page=4, zoom=2.),
        load_frame(TARGET_PATH, "TARGET", page=4, zoom=2.),
    )
    comparison = {
        "experiment": "Stage 06 Task 05 OCR engine observation comparison",
        "status": "COMPLETED",
        "input_hashes": ppocr["input_hashes"],
        "matching_rule": (
            "Existing bbox IoU >= 0.5; links are spatial observation diagnostics, "
            "not confirmed same-text or same-event identity."),
        "visual_grouping_note": (
            "Within-engine duplicate links collapse repeated views only for "
            "visual readability. All original observations and lineages remain "
            "in combined_ocr_observation_evidence.json."),
        "overlay_legend_bgr": {
            "ppocr_only_amber": [0, 191, 255],
            "vl_only_magenta": [255, 0, 255],
            "common_agreement_green": [0, 200, 0],
            "common_conflict_orange": [0, 165, 255],
            "common_without_text_agreement_cyan": [255, 255, 0],
        },
        "frames": {},
    }
    combined_evidence = {
        "experiment": comparison["experiment"],
        "status": "COMPLETED",
        "input_hashes": ppocr["input_hashes"],
        "ppocr_path_run": ppocr_path_run,
        "vl_path_run": vl_path_run,
        "frames": {},
    }
    for frame in frames:
        pp_all = [
            item["observation"] for item in ppocr["observations"]
            if item["frame_role"] == frame.role
        ]
        vl_all = [
            item["observation"] for item in vl["observations"]
            if item["frame_role"] == frame.role
        ]
        pp_items = [
            item for item in pp_all
            if item.get("location_status") == "OBSERVED"
        ]
        vl_items = [
            item for item in vl_all
            if item.get("location_status") == "OBSERVED"
        ]
        if (ppocr["frames"][frame.role]["frame_id"] != frame.frame_id or
                vl["frames"][frame.role]["frame_id"] != frame.frame_id):
            raise RuntimeError("OCR observations do not match the loaded source frame.")

        def visual_representatives(items):
            links = link_duplicate_observations(items)
            grouped_ids = set()
            groups = []
            by_item_id = {item["observation_id"]: item for item in items}
            for link in links:
                members = [
                    by_item_id[item_id] for item_id in link["observation_ids"]]
                grouped_ids.update(link["observation_ids"])
                groups.append((link, members))
            for item in items:
                if item["observation_id"] not in grouped_ids:
                    groups.append(({
                        "observation_ids": [item["observation_id"]],
                        "normalized_texts": [item.get("normalized_text")],
                        "recognition_agreement": "SINGLE_OBSERVATION",
                    }, [item]))
            method_priority = {
                "FULL_ROI": 0, "OVERLAPPING_TILE": 1,
                "ROTATED": 2, "LOCAL_CROP": 3,
            }
            representatives, descriptions = [], []
            for link, members in groups:
                representative = min(
                    members,
                    key=lambda item: (
                        -float(item["score"])
                        if item.get("score") is not None else 0.,
                        method_priority.get(
                            item.get("view", {}).get("method"), 4),
                        item["observation_id"],
                    ))
                representatives.append(representative)
                descriptions.append({
                    "representative_observation_id":
                        representative["observation_id"],
                    "member_observation_ids": link["observation_ids"],
                    "normalized_texts": link["normalized_texts"],
                    "recognition_agreement": link["recognition_agreement"],
                    "visual_only": True,
                })
            return representatives, descriptions

        pp_representatives, pp_visual_groups = visual_representatives(pp_items)
        vl_representatives, vl_visual_groups = visual_representatives(vl_items)
        pp_ids = {item["observation_id"] for item in pp_representatives}
        vl_ids = {item["observation_id"] for item in vl_representatives}
        by_id = {
            item["observation_id"]: item
            for item in pp_representatives + vl_representatives
        }
        pp_group_members = {
            group["representative_observation_id"]:
                group["member_observation_ids"]
            for group in pp_visual_groups
        }
        vl_group_members = {
            group["representative_observation_id"]:
                group["member_observation_ids"]
            for group in vl_visual_groups
        }
        links = link_duplicate_observations(
            pp_representatives + vl_representatives)
        cross_links = []
        linked_pp, linked_vl = set(), set()
        for link in links:
            members = [by_id[item_id] for item_id in link["observation_ids"]]
            member_ids = {item["observation_id"] for item in members}
            group_pp = member_ids & pp_ids
            group_vl = member_ids & vl_ids
            if not group_pp or not group_vl:
                continue
            linked_pp.update(group_pp)
            linked_vl.update(group_vl)
            source_texts = sorted({
                text
                for item_id in group_pp
                for text in next(
                    group["normalized_texts"] for group in pp_visual_groups
                    if group["representative_observation_id"] == item_id)
                if text is not None
            } | {
                text
                for item_id in group_vl
                for text in next(
                    group["normalized_texts"] for group in vl_visual_groups
                    if group["representative_observation_id"] == item_id)
                if text is not None
            })
            cross_links.append({
                **link,
                "normalized_texts": source_texts,
                "recognition_agreement": (
                    "AGREED" if len(source_texts) == 1 else
                    "CONFLICT" if len(source_texts) > 1 else "NO_TEXT"),
                "ppocr_observation_ids": sorted(group_pp),
                "vl_observation_ids": sorted(group_vl),
                "ppocr_source_observation_ids": sorted({
                    source_id for item_id in group_pp
                    for source_id in pp_group_members[item_id]
                }),
                "vl_source_observation_ids": sorted({
                    source_id for item_id in group_vl
                    for source_id in vl_group_members[item_id]
                }),
                "source_methods": sorted({
                    item["source_method"] for item in members
                }),
                "interpretation": (
                    "SPATIAL_OVERLAP_ONLY; recognition agreement does not establish "
                    "text correctness or event identity."),
            })

        pp_only = [by_id[item_id] for item_id in sorted(pp_ids - linked_pp)]
        vl_only = [by_id[item_id] for item_id in sorted(vl_ids - linked_vl)]
        common_items = list({
            item_id: by_id[item_id]
            for link in cross_links
            for item_id in (
                link["ppocr_observation_ids"] + link["vl_observation_ids"])
        }.values())

        def draw(path, observations, color, legend):
            canvas = frame.image.copy()
            for item in observations:
                polygon = item.get("polygon_native")
                if polygon is None:
                    continue
                points = np.rint(np.asarray(polygon) - .5).astype(np.int32)
                cv2.polylines(canvas, [points], True, color, 2, cv2.LINE_AA)
            cv2.putText(
                canvas, legend, (30, 45), cv2.FONT_HERSHEY_SIMPLEX,
                .8, color, 2, cv2.LINE_AA)
            if not cv2.imwrite(str(path), canvas):
                raise OSError("Could not save OCR comparison overlay: " + str(path))

        prefix = frame.role.lower()
        crop_directory = output_dir / ("engine_comparison_crops" + artifact_suffix)
        crop_directory.mkdir(parents=True, exist_ok=True)
        review_crops = []
        ranked_links = []
        for link in cross_links:
            members = [
                by_id[item_id] for item_id in
                link["ppocr_observation_ids"] + link["vl_observation_ids"]
            ]
            boxes = [
                item["bbox_native_xyxy_edge"] for item in members
                if item.get("bbox_native_xyxy_edge") is not None
            ]
            if not boxes:
                continue
            x1 = min(box[0] for box in boxes)
            y1 = min(box[1] for box in boxes)
            x2 = max(box[2] for box in boxes)
            y2 = max(box[3] for box in boxes)
            ranked_links.append(((x2 - x1) * (y2 - y1), link, members, (x1, y1, x2, y2)))
        ranked_links.sort(
            key=lambda entry: (-entry[0], entry[1]["duplicate_group_id"]))
        for index, (_, link, members, box) in enumerate(ranked_links[:6], start=1):
            x1, y1, x2, y2 = box
            pad_x = max(8., (x2 - x1) * .5)
            pad_y = max(8., (y2 - y1) * .5)
            left = max(0, int(np.floor(x1 - pad_x)))
            top = max(0, int(np.floor(y1 - pad_y)))
            right = min(frame.image.shape[1], int(np.ceil(x2 + pad_x)))
            bottom = min(frame.image.shape[0], int(np.ceil(y2 + pad_y)))
            crop = frame.image[top:bottom, left:right].copy()
            for item in members:
                polygon = item.get("polygon_native")
                if polygon is None:
                    continue
                points = np.rint(
                    np.asarray(polygon) - .5 - np.asarray([left, top])
                ).astype(np.int32)
                color = (0, 191, 255) if item["observation_id"] in pp_ids else (
                    (255, 0, 255))
                cv2.polylines(crop, [points], True, color, 2, cv2.LINE_AA)
            filename = f"{prefix}_spatial_overlap_{index:02d}.png"
            crop_path = crop_directory / filename
            if not cv2.imwrite(str(crop_path), crop):
                raise OSError("Could not save OCR review crop: " + str(crop_path))
            review_crops.append({
                "image_file": (
                    "engine_comparison_crops" + artifact_suffix + "/" + filename),
                "duplicate_group_id": link["duplicate_group_id"],
                "bbox_native_xyxy_edge": [left, top, right, bottom],
                "recognition_agreement": link["recognition_agreement"],
                "ppocr_texts": sorted({
                    (by_id[item_id].get("raw_text") or "")
                    for item_id in link["ppocr_observation_ids"]
                }),
                "vl_texts": sorted({
                    (by_id[item_id].get("raw_text") or "")
                    for item_id in link["vl_observation_ids"]
                }),
                "selection": (
                    "LARGEST_SPATIAL_OVERLAP_CROP_FOR_VISUAL_REVIEW_ONLY; "
                    "does not filter or rank OCR observations."),
            })
        draw(output_dir / (prefix + artifact_suffix + "_ppocr_only.png"), pp_only,
             (0, 191, 255), "PP-OCRv5 spatially unlinked observations (amber)")
        draw(output_dir / (prefix + artifact_suffix + "_vl_only.png"), vl_only,
             (255, 0, 255), "PaddleOCR-VL spatially unlinked observations")
        combined_canvas = frame.image.copy()

        def draw_group(canvas, observations, color):
            for item in observations:
                polygon = item.get("polygon_native")
                if polygon is None:
                    continue
                points = np.rint(np.asarray(polygon) - .5).astype(np.int32)
                cv2.polylines(canvas, [points], True, color, 2, cv2.LINE_AA)
        draw_group(combined_canvas, pp_only, (0, 191, 255))
        draw_group(combined_canvas, vl_only, (255, 0, 255))
        for link in cross_links:
            members = [
                by_id[item_id] for item_id in
                link["ppocr_observation_ids"] + link["vl_observation_ids"]
            ]
            color = (0, 200, 0) if link["recognition_agreement"] == "AGREED" else (
                (0, 165, 255) if link["recognition_agreement"] == "CONFLICT"
                else (255, 255, 0))
            draw_group(combined_canvas, members, color)
        cv2.putText(
            combined_canvas,
            "PP-only: amber | VL-only: magenta | agreed: green | conflict: orange | unresolved: cyan",
            (30, 45), cv2.FONT_HERSHEY_SIMPLEX, .62, (0, 0, 0), 2, cv2.LINE_AA)
        combined_path = output_dir / (
            prefix + artifact_suffix + "_engine_combined.png")
        if not cv2.imwrite(str(combined_path), combined_canvas):
            raise OSError("Could not save combined OCR overlay: " + str(combined_path))

        common_canvas = frame.image.copy()
        for link in cross_links:
            members = [
                by_id[item_id] for item_id in
                link["ppocr_observation_ids"] + link["vl_observation_ids"]
            ]
            color = (0, 200, 0) if link["recognition_agreement"] == "AGREED" else (
                (0, 165, 255) if link["recognition_agreement"] == "CONFLICT"
                else (255, 255, 0))
            for item in members:
                polygon = item.get("polygon_native")
                if polygon is None:
                    continue
                points = np.rint(np.asarray(polygon) - .5).astype(np.int32)
                cv2.polylines(
                    common_canvas, [points], True, color, 2, cv2.LINE_AA)
        common_path = output_dir / (
            prefix + artifact_suffix + "_engine_common_discrepancies.png")
        if not cv2.imwrite(str(common_path), common_canvas):
            raise OSError("Could not save common-observation overlay: " + str(common_path))

        comparison["frames"][frame.role] = {
            "ppocr_located_text_observations": len(pp_items),
            "vl_located_text_observations": len(vl_items),
            "ppocr_total_observation_records": len(pp_all),
            "vl_total_observation_records": len(vl_all),
            "ppocr_visual_representative_count": len(pp_representatives),
            "vl_visual_representative_count": len(vl_representatives),
            "ppocr_visual_groups": pp_visual_groups,
            "vl_visual_groups": vl_visual_groups,
            "spatially_linked_groups": cross_links,
            "visual_review_crops": review_crops,
            "ppocr_spatially_unlinked_count": len(pp_only),
            "vl_spatially_unlinked_count": len(vl_only),
            "recognition_conflict_count": sum(
                item["recognition_agreement"] == "CONFLICT"
                for item in cross_links),
            "event_comparison_status": "NOT_EVALUATED",
        }
        combined_evidence["frames"][frame.role] = {
            "frame_id": frame.frame_id,
            "coordinate_id": frame.native_coordinate.coordinate_id,
            "ppocr_observations": pp_all,
            "vl_observations": vl_all,
            "spatial_links": cross_links,
        }

    comparison_path = output_dir / (
        "ocr_engine_comparison" + artifact_suffix + ".json")
    comparison_path.write_text(
        json.dumps(_jsonable(comparison), ensure_ascii=False, indent=2),
        encoding="utf-8")
    combined_path = output_dir / (
        "combined_ocr_observation_evidence" + artifact_suffix + ".json")
    combined_path.write_text(
        json.dumps(_jsonable(combined_evidence), ensure_ascii=False, indent=2),
        encoding="utf-8")
    return comparison_path


def run(engine, output_dir, paddle_evidence_path=None, *,
        vl_max_new_tokens=64, vl_max_pixels=SPOTTING_MAX_PIXELS):
    diagnostics = json.loads(DIAGNOSTICS_PATH.read_text(encoding="utf-8"))
    inputs = diagnostics["inputs"]
    for path, key in ((REFERENCE_PATH, "reference_pdf_sha256"),
                      (TARGET_PATH, "target_pdf_sha256")):
        if _sha256(path.read_bytes()) != inputs[key]:
            raise RuntimeError("The original PDF source hash differs from the frozen baseline.")
    reference = load_frame(REFERENCE_PATH, "REFERENCE", page=4, zoom=2.)
    target = load_frame(TARGET_PATH, "TARGET", page=4, zoom=2.)
    for frame, key in ((reference, "reference_render_sha256"),
                       (target, "target_render_sha256")):
        if _hash_array(frame.image) != inputs[key]:
            raise RuntimeError("The rendered input differs from the frozen Stage 05 baseline.")

    raster = run_pipeline(reference, target, config=Config(**inputs["config"]))
    expected_counts = {
        "change_regions": 114,
        "raw_changed_pixels": 22519,
        "retained_changed_pixels": 21651,
        "suppressed_regions": 267,
    }
    actual_counts = {
        "change_regions": len(raster["changes"]),
        "raw_changed_pixels": int(raster["manifest"]["raw_changed_pixels"]),
        "retained_changed_pixels": int(np.count_nonzero(
            raster["added_mask"] | raster["removed_mask"])),
        "suppressed_regions": len(raster["rejected_candidates"]),
    }
    if actual_counts != expected_counts:
        raise RuntimeError("Raster baseline mismatch; OCR run refused: " + str(actual_counts))

    alignment = raster["alignment_result"]
    target_roi = np.asarray(raster["subject_roi_mask"], dtype=bool)
    reference_roi = transform_mask(
        target_roi, alignment.target_to_reference,
        source=target.native_coordinate, destination=reference.native_coordinate)
    frames_and_masks = ((reference, reference_roi), (target, target_roi))
    views = {frame.role: _frame_views(frame, mask)
             for frame, mask in frames_and_masks}

    model_load_started = time.perf_counter()
    paddle_records = None
    if engine == "vl":
        if paddle_evidence_path is None:
            raise ValueError("PaddleOCR evidence is required for VL crop re-reading.")
        paddle_records = json.loads(
            Path(paddle_evidence_path).read_text(encoding="utf-8"))
        torch, model, processor = _load_vl()
    else:
        torch = model = processor = None
        ppocr = _load_ppocr()

    model_load_seconds = time.perf_counter() - model_load_started
    output_dir.mkdir(parents=True, exist_ok=True)
    all_observations = []
    all_composite_candidates = []
    frame_reports = {}
    runtime_started = time.perf_counter()
    paddle_by_frame = {}
    if paddle_records is not None:
        for item in paddle_records["observations"]:
            observation = item["observation"]
            if observation.get("view", {}).get("method") == "FULL_ROI":
                paddle_by_frame.setdefault(item["frame_role"], []).append(observation)
    for frame, mask in frames_and_masks:
        frame_views = views[frame.role]
        if engine == "ppocr":
            observations, view_results, duplicate_links = _run_ppocr(
                ppocr, frame_views, frame, mask)
        else:
            observations, view_results, duplicate_links = [], [], []
            for view in frame_views:
                block_observation, text_observations, raw_output, seconds, generation = _run_vl_view(
                    torch, model, processor, view, frame,
                    max_new_tokens=vl_max_new_tokens,
                    max_pixels=vl_max_pixels)
                observations.append(block_observation)
                observations.extend(text_observations)
                view_results.append({
                    "view_id": view.view_id,
                    "method": view.method,
                    "status": "SUCCEEDED",
                    "block_output_count": 1,
                    "text_observation_count": len(text_observations),
                    "observation_count": len(text_observations),
                    "runtime_seconds": seconds,
                    "max_new_tokens": vl_max_new_tokens,
                    "max_pixels": vl_max_pixels,
                    "generation": generation,
                    "raw_spotting_output": raw_output,
                    "view_metadata": view.metadata,
                })
            parent_observations = paddle_by_frame.get(frame.role, [])
            links = link_duplicate_observations(parent_observations)
            parent_by_id = {item["observation_id"]: item for item in parent_observations}
            groups = {
                link["duplicate_group_id"]: link["observation_ids"]
                for link in links
            }
            grouped = {item_id for member_ids in groups.values() for item_id in member_ids}
            for item in parent_observations:
                if item["observation_id"] not in grouped:
                    groups[item["observation_id"]] = [item["observation_id"]]
            for group_id, source_ids in sorted(groups.items()):
                parent = parent_by_id[source_ids[0]]
                bbox = parent.get("bbox_native_xyxy_edge")
                if bbox is None:
                    continue
                local_view = make_local_crop_view(
                    frame.image, mask, bbox, scale=LOCAL_CROP_SCALE,
                    padding_fraction=LOCAL_CROP_PADDING,
                    view_id="vl-local-crop-" + group_id)
                block_observation, text_observations, raw_output, seconds, generation = _run_vl_view(
                    torch, model, processor, local_view, frame, source_ids,
                    max_new_tokens=vl_max_new_tokens,
                    max_pixels=vl_max_pixels)
                observations.append(block_observation)
                observations.extend(text_observations)
                view_results.append({
                    "view_id": local_view.view_id,
                    "method": local_view.method,
                    "status": "SUCCEEDED",
                    "source_observation_ids": source_ids,
                    "block_output_count": 1,
                    "text_observation_count": len(text_observations),
                    "observation_count": len(text_observations),
                    "runtime_seconds": seconds,
                    "max_new_tokens": vl_max_new_tokens,
                    "max_pixels": vl_max_pixels,
                    "generation": generation,
                    "raw_spotting_output": raw_output,
                    "view_metadata": local_view.metadata,
                })
            duplicate_links = link_duplicate_observations([
                item for item in observations
                if item.get("location_status") == "OBSERVED"])
        for observation in observations:
            observation["frame_role"] = frame.role
        all_observations.extend(observations)
        composite_candidates = (
            compose_stacked_code_candidates(observations)
            if engine == "ppocr" else [])
        for candidate in composite_candidates:
            candidate["frame_role"] = frame.role
        all_composite_candidates.extend(composite_candidates)
        frame_reports[frame.role] = {
            "frame_id": frame.frame_id,
            "coordinate_id": frame.native_coordinate.coordinate_id,
            "execution_status": "SUCCEEDED",
            "observation_status": (
                "TEXT_OBSERVATIONS_CAPTURED"
                if engine == "ppocr" and observations else
                "NO_TEXT_OBSERVATION"
                if engine == "ppocr" else
                "TEXT_OBSERVATIONS_CAPTURED"
                if any(item.get("granularity") == "TEXT_LINE"
                       for item in observations) else
                "RAW_MODEL_OUTPUT_CAPTURED"),
            "comparison_status": "NOT_EVALUATED",
            "candidate_status": "NOT_APPLICABLE",
            "roi_pixels": int(np.count_nonzero(mask)),
            "input_coverage_status": "FULL_ROI_INPUT_PROCESSED",
            "character_observation_coverage": "NOT_QUANTIFIED",
            "observation_count": len(observations),
            "duplicate_links": duplicate_links,
            "stacked_code_candidate_count": len(composite_candidates),
            "views": view_results,
        }
        _draw_observation_overlay(
            frame, observations,
            output_dir / (frame.role.lower() + "_" + engine + "_observations.png"))

    runtime = time.perf_counter() - runtime_started
    model_name = ("PP-OCRv5_server_det+korean_PP-OCRv5_mobile_rec"
                  if engine == "ppocr" else "PaddlePaddle/PaddleOCR-VL-1.6")
    report = {
        "experiment": "Stage 06 Task 05 independent OCR observation",
        "engine": engine,
        "model": model_name,
        "status": "COMPLETED",
        "path_run": {
            "run_id": _stable_id("ocr-run", {
                "engine": engine,
                "model": model_name,
                "reference_pdf_sha256": inputs["reference_pdf_sha256"],
                "target_pdf_sha256": inputs["target_pdf_sha256"],
                "roi_pixels": int(np.count_nonzero(target_roi)),
                "settings": {
                    "tile_size": TILE_SIZE,
                    "tile_overlap": TILE_OVERLAP,
                    "local_crop_scale": LOCAL_CROP_SCALE,
                    "local_crop_padding": LOCAL_CROP_PADDING,
                    "vl_max_new_tokens": vl_max_new_tokens,
                    "vl_max_pixels": vl_max_pixels,
                },
            }),
            "execution_status": "SUCCEEDED",
            "observation_status": (
                "TEXT_OBSERVATIONS_CAPTURED"
                if engine == "ppocr" and all_observations else
                "NO_TEXT_OBSERVATION"
                if engine == "ppocr" else
                "TEXT_OBSERVATIONS_CAPTURED"
                if any(item.get("granularity") == "TEXT_LINE"
                       for item in all_observations) else
                "RAW_MODEL_OUTPUT_CAPTURED"),
            "comparison_status": "NOT_EVALUATED",
            "candidate_status": (
                "REVIEW_CANDIDATES_GENERATED"
                if all_composite_candidates else
                "NOT_APPLICABLE"),
        },
        "scope": "84A page 4; original source PDFs; 2x native rendering; fixed Stage 05 manual ROI",
        "input_hashes": {
            "reference_pdf": inputs["reference_pdf_sha256"],
            "target_pdf": inputs["target_pdf_sha256"],
            "reference_render": inputs["reference_render_sha256"],
            "target_render": inputs["target_render_sha256"],
        },
        "roi": {
            "coordinate_id": target.native_coordinate.coordinate_id,
            "requested_pixels_target": int(np.count_nonzero(target_roi)),
            "reference_pixels_projected_for_independent_observation": int(
                np.count_nonzero(reference_roi)),
            "alignment_transform_id": alignment.target_to_reference.transform_id,
            "raster_comparable_mask_applied_to_ocr": False,
        },
        "frozen_settings": {
            "tile_size_native_px": TILE_SIZE,
            "tile_overlap_native_px": TILE_OVERLAP,
            "local_crop_scale": LOCAL_CROP_SCALE,
            "local_crop_padding_fraction": LOCAL_CROP_PADDING,
            "spotting_upscale_threshold_px": SPOTTING_UPSCALE_THRESHOLD,
            "spotting_max_pixels": SPOTTING_MAX_PIXELS,
            "vl_max_new_tokens": vl_max_new_tokens,
            "vl_max_pixels": vl_max_pixels,
        },
        "baseline_preservation": {
            "raster_counts": actual_counts,
            "expected_raster_counts": expected_counts,
            "unchanged": actual_counts == expected_counts,
        },
        "frames": frame_reports,
        "total_observation_records": len(all_observations),
        "stacked_code_candidates": all_composite_candidates,
        "runtime_seconds": runtime,
        "model_load_seconds": model_load_seconds,
        "observation_coverage_status": "NOT_QUANTIFIED",
        "note": (
            "Processed ROI area is input coverage, not character detection completeness. "
            "VLM text and geometry are emitted as separate line and block observations. "
            "Only complete groups of eight valid LOC tokens are mapped to text polygons."),
        "observations": [
            {"frame_role": item["frame_role"], "observation": item}
            for item in all_observations
        ],
    }
    evidence_path = output_dir / (engine + "_ocr_evidence.json")
    evidence_path.write_text(
        json.dumps(_jsonable(report), ensure_ascii=False, indent=2),
        encoding="utf-8")
    return evidence_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("ppocr", "vl"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--paddle-evidence", type=Path)
    parser.add_argument("--compare-evidence", type=Path)
    parser.add_argument("--artifact-suffix", default="")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--vl-max-new-tokens", type=int, default=64)
    parser.add_argument("--vl-max-pixels", type=int, default=SPOTTING_MAX_PIXELS)
    arguments = parser.parse_args()
    if arguments.compare_evidence is not None:
        if arguments.paddle_evidence is None:
            parser.error("--compare-evidence requires --paddle-evidence.")
        if arguments.engine is not None or arguments.smoke:
            parser.error("--compare-evidence cannot be combined with --engine or --smoke.")
        result = compare_engine_evidence(
            arguments.paddle_evidence, arguments.compare_evidence,
            arguments.output, artifact_suffix=arguments.artifact_suffix)
    elif arguments.smoke:
        if arguments.paddle_evidence is None:
            parser.error("--smoke requires --paddle-evidence.")
        result = run_vl_smoke(arguments.paddle_evidence, arguments.output)
    elif arguments.engine is None:
        parser.error("--engine is required unless --smoke is selected.")
    else:
        if arguments.vl_max_new_tokens <= 0 or arguments.vl_max_pixels <= 0:
            parser.error("--vl-max-new-tokens and --vl-max-pixels must be positive.")
        result = run(
            arguments.engine, arguments.output, arguments.paddle_evidence,
            vl_max_new_tokens=arguments.vl_max_new_tokens,
            vl_max_pixels=arguments.vl_max_pixels)
    print(result)


if __name__ == "__main__":
    main()
