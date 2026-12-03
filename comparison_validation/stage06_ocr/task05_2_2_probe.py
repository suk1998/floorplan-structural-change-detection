import argparse
import json
import platform
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

OUTPUT = Path(__file__).resolve().parent / "task05-2-2"
MANIFEST = Path(__file__).resolve().parent / "task05-2_common_crop_manifest.json"


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2),
                    encoding="utf-8")


def _normalize(text):
    text = str(text or "")
    text = re.sub(r"\s+", "", text)
    return text


def smoke_entries():
    manifest = _load(MANIFEST)
    wanted = (
        ("KOREAN_TEXT", "REFERENCE"),
        ("HORIZONTAL_DIMENSION", "REFERENCE"),
        ("VERTICAL_TEXT", "REFERENCE"),
        ("SYMBOL", "TARGET"),
        ("GENERAL_DRAWING_TEXT", "TARGET"),
    )
    entries = []
    for category, role in wanted:
        entry = next(
            item for item in manifest["entries"]
            if item["category"] == category
            and item["frame_role"] == role)
        entries.append(entry)
    return entries


def run_got(output_dir):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    report = {
        "model_id": "stepfun-ai/GOT-OCR-2.0-hf",
        "status": "INITIALIZING",
        "smoke_status": "NOT_RUN",
        "common_crop_status": "NOT_RUN",
        "independent_detection_status": "NOT_SUPPORTED",
    }
    try:
        started = time.perf_counter()
        processor = AutoProcessor.from_pretrained(
            "stepfun-ai/GOT-OCR-2.0-hf", use_fast=True)
        model = AutoModelForImageTextToText.from_pretrained(
            "stepfun-ai/GOT-OCR-2.0-hf",
            dtype=torch.float32,
            device_map="auto")
        model.eval()
        report["model_load_seconds"] = time.perf_counter() - started
        report["processor_type"] = type(processor).__name__
        report["model_class"] = type(model).__name__
    except Exception as exc:
        report["status"] = "LOAD_FAILED"
        report["error"] = repr(exc)
        _write(output_dir / "got_ocr2_evidence.json", report)
        return report

    smoke_results = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for entry in smoke_entries():
        crop_started = time.perf_counter()
        try:
            image = Image.open(entry["crop_path"]).convert("RGB")
            inputs = processor(
                images=image,
                return_tensors="pt").to(model.device)
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, do_sample=False, max_new_tokens=512)
            raw_output = processor.decode(
                generated[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True)
            smoke_results.append({
                "crop_id": entry["crop_id"],
                "category": entry["category"],
                "frame_role": entry["frame_role"],
                "status": "SUCCEEDED",
                "raw_output": raw_output,
                "normalized_text": _normalize(raw_output),
                "runtime_seconds": time.perf_counter() - crop_started,
            })
        except Exception as exc:
            smoke_results.append({
                "crop_id": entry["crop_id"],
                "category": entry["category"],
                "frame_role": entry["frame_role"],
                "status": "FAILED",
                "error": repr(exc),
                "runtime_seconds": time.perf_counter() - crop_started,
            })
    report["smoke_status"] = (
        "COMPLETED" if any(item["status"] == "SUCCEEDED"
                           for item in smoke_results)
        else "FAILED")
    report["smoke_results"] = smoke_results
    report["execution_device"] = (
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available() else "CPU")
    if torch.cuda.is_available():
        report["peak_vram_mib"] = (
            torch.cuda.max_memory_allocated() / (1024 * 1024))
    if report["smoke_status"] != "COMPLETED":
        report["status"] = "SMOKE_FAILED"
        _write(output_dir / "got_ocr2_evidence.json", report)
        return report

    crops = []
    manifest = _load(MANIFEST)
    inference_started = time.perf_counter()
    for entry in manifest["entries"]:
        crop_started = time.perf_counter()
        try:
            image = Image.open(entry["crop_path"]).convert("RGB")
            inputs = processor(
                images=image,
                return_tensors="pt").to(model.device)
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, do_sample=False, max_new_tokens=512)
            raw_output = processor.decode(
                generated[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True)
            crops.append({
                "crop_id": entry["crop_id"],
                "category": entry["category"],
                "frame_role": entry["frame_role"],
                "status": "SUCCEEDED",
                "raw_output": raw_output,
                "normalized_text": _normalize(raw_output),
                "runtime_seconds": time.perf_counter() - crop_started,
            })
        except Exception as exc:
            crops.append({
                "crop_id": entry["crop_id"],
                "category": entry["category"],
                "frame_role": entry["frame_role"],
                "status": "FAILED",
                "error": repr(exc),
                "runtime_seconds": time.perf_counter() - crop_started,
            })
    report["common_crop_status"] = "COMPLETED"
    report["common_crop_call_count"] = len(crops)
    report["common_crop_inference_seconds"] = (
        time.perf_counter() - inference_started)
    report["crops"] = crops
    report["status"] = "COMPLETED"
    _write(output_dir / "got_ocr2_evidence.json", report)
    return report


def run_glm(output_dir):
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from transformers import GlmOcrForConditionalGeneration

    report = {
        "model_id": "zai-org/GLM-OCR",
        "status": "INITIALIZING",
        "smoke_status": "NOT_RUN",
        "common_crop_status": "NOT_RUN",
        "independent_detection_status": "NOT_SUPPORTED",
    }
    try:
        started = time.perf_counter()
        processor = AutoProcessor.from_pretrained("zai-org/GLM-OCR")
        model = GlmOcrForConditionalGeneration.from_pretrained(
            "zai-org/GLM-OCR",
            dtype=torch.bfloat16,
            device_map="auto")
        model.eval()
        report["model_load_seconds"] = time.perf_counter() - started
        report["processor_type"] = type(processor).__name__
        report["model_class"] = type(model).__name__
    except Exception as exc:
        report["status"] = "LOAD_FAILED"
        report["error"] = repr(exc)
        _write(output_dir / "glm_ocr_evidence.json", report)
        return report

    smoke_results = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for entry in smoke_entries():
        crop_started = time.perf_counter()
        try:
            image = Image.open(entry["crop_path"]).convert("RGB")
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": "Text Recognition:"},
                ],
            }]
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                outputs = model.generate(
                    **inputs, do_sample=False, max_new_tokens=512)
            raw_output = processor.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True)
            smoke_results.append({
                "crop_id": entry["crop_id"],
                "category": entry["category"],
                "frame_role": entry["frame_role"],
                "status": "SUCCEEDED",
                "raw_output": raw_output,
                "normalized_text": _normalize(raw_output),
                "runtime_seconds": time.perf_counter() - crop_started,
            })
        except Exception as exc:
            smoke_results.append({
                "crop_id": entry["crop_id"],
                "category": entry["category"],
                "frame_role": entry["frame_role"],
                "status": "FAILED",
                "error": repr(exc),
                "runtime_seconds": time.perf_counter() - crop_started,
            })
    report["smoke_status"] = (
        "COMPLETED" if any(item["status"] == "SUCCEEDED"
                           for item in smoke_results)
        else "FAILED")
    report["smoke_results"] = smoke_results
    report["execution_device"] = (
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available() else "CPU")
    if torch.cuda.is_available():
        report["peak_vram_mib"] = (
            torch.cuda.max_memory_allocated() / (1024 * 1024))
    if report["smoke_status"] != "COMPLETED":
        report["status"] = "SMOKE_FAILED"
        _write(output_dir / "glm_ocr_evidence.json", report)
        return report

    crops = []
    manifest = _load(MANIFEST)
    inference_started = time.perf_counter()
    for entry in manifest["entries"]:
        crop_started = time.perf_counter()
        try:
            image = Image.open(entry["crop_path"]).convert("RGB")
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": "Text Recognition:"},
                ],
            }]
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                outputs = model.generate(
                    **inputs, do_sample=False, max_new_tokens=512)
            raw_output = processor.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True)
            crops.append({
                "crop_id": entry["crop_id"],
                "category": entry["category"],
                "frame_role": entry["frame_role"],
                "status": "SUCCEEDED",
                "raw_output": raw_output,
                "normalized_text": _normalize(raw_output),
                "runtime_seconds": time.perf_counter() - crop_started,
            })
        except Exception as exc:
            crops.append({
                "crop_id": entry["crop_id"],
                "category": entry["category"],
                "frame_role": entry["frame_role"],
                "status": "FAILED",
                "error": repr(exc),
                "runtime_seconds": time.perf_counter() - crop_started,
            })
    report["common_crop_status"] = "COMPLETED"
    report["common_crop_call_count"] = len(crops)
    report["common_crop_inference_seconds"] = (
        time.perf_counter() - inference_started)
    report["crops"] = crops
    report["status"] = "COMPLETED"
    _write(output_dir / "glm_ocr_evidence.json", report)
    return report


def run_deepseek(output_dir):
        import torch
        from PIL import Image
        from transformers import AutoModelForImageTextToText, AutoProcessor

        report = {
            "model_id": "deepseek-community/DeepSeek-OCR-2",
            "original_model_id": "deepseek-ai/DeepSeek-OCR-2",
            "status": "INITIALIZING",
            "checkpoint_relationship":
                "Transformers-native community checkpoint; conversion source "
                "and original-weight identity require separate verification",
            "plain_ocr_status": "NOT_RUN",
            "grounding_status": "NOT_RUN",
            "common_crop_status": "NOT_RUN",
            "independent_detection_status": "NOT_EVALUATED",
        }
        try:
            started = time.perf_counter()
            processor = AutoProcessor.from_pretrained(
                "deepseek-community/DeepSeek-OCR-2")
            model = AutoModelForImageTextToText.from_pretrained(
                "deepseek-community/DeepSeek-OCR-2",
                dtype=torch.bfloat16,
                device_map="auto")
            model.eval()
            report["model_load_seconds"] = time.perf_counter() - started
            report["processor_type"] = type(processor).__name__
            report["model_class"] = type(model).__name__
        except Exception as exc:
            report["status"] = "LOAD_FAILED"
            report["error"] = repr(exc)
            _write(output_dir / "deepseek_ocr2_evidence.json", report)
            return report

        modes = (
            ("PLAIN", "<image>\nFree OCR."),
            ("GROUNDING",
             "<image>\n<|grounding|>Convert the document to markdown."),
        )
        smoke_results = []
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        for mode_name, prompt in modes:
            for entry in smoke_entries():
                crop_started = time.perf_counter()
                try:
                    image = Image.open(entry["crop_path"]).convert("RGB")
                    inputs = processor(
                        images=image, text=prompt,
                        return_tensors="pt").to(model.device, dtype=model.dtype)
                    with torch.inference_mode():
                        outputs = model.generate(
                            **inputs, do_sample=False, max_new_tokens=256)
                    raw_output = processor.decode(
                        outputs[0][inputs["input_ids"].shape[1]:],
                        skip_special_tokens=False)
                    smoke_results.append({
                        "mode": mode_name,
                        "crop_id": entry["crop_id"],
                        "category": entry["category"],
                        "frame_role": entry["frame_role"],
                        "status": "SUCCEEDED",
                        "raw_output": raw_output,
                        "normalized_text": _normalize(raw_output),
                        "runtime_seconds": time.perf_counter() - crop_started,
                    })
                except Exception as exc:
                    smoke_results.append({
                        "mode": mode_name,
                        "crop_id": entry["crop_id"],
                        "category": entry["category"],
                        "frame_role": entry["frame_role"],
                        "status": "FAILED",
                        "error": repr(exc),
                        "runtime_seconds": time.perf_counter() - crop_started,
                    })
        report["smoke_status"] = (
            "COMPLETED" if any(item["status"] == "SUCCEEDED"
                               for item in smoke_results)
            else "FAILED")
        report["smoke_results"] = smoke_results
        report["execution_device"] = (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available() else "CPU")
        if torch.cuda.is_available():
            report["peak_vram_mib"] = (
                torch.cuda.max_memory_allocated() / (1024 * 1024))
        report["plain_ocr_status"] = (
            "COMPLETED" if any(item["mode"] == "PLAIN"
                               and item["status"] == "SUCCEEDED"
                               for item in smoke_results)
            else "FAILED")
        report["grounding_status"] = (
            "COMPLETED" if any(item["mode"] == "GROUNDING"
                               and item["status"] == "SUCCEEDED"
                               for item in smoke_results)
            else "FAILED")
        if report["smoke_status"] != "COMPLETED":
            report["status"] = "SMOKE_FAILED"
            _write(output_dir / "deepseek_ocr2_evidence.json", report)
            return report

        manifest = _load(MANIFEST)
        crops = []
        inference_started = time.perf_counter()
        for mode_name, prompt in modes:
            for entry in manifest["entries"]:
                crop_started = time.perf_counter()
                try:
                    image = Image.open(entry["crop_path"]).convert("RGB")
                    inputs = processor(
                        images=image, text=prompt,
                        return_tensors="pt").to(model.device, dtype=model.dtype)
                    with torch.inference_mode():
                        outputs = model.generate(
                            **inputs, do_sample=False, max_new_tokens=256)
                    raw_output = processor.decode(
                        outputs[0][inputs["input_ids"].shape[1]:],
                        skip_special_tokens=False)
                    crops.append({
                        "mode": mode_name,
                        "crop_id": entry["crop_id"],
                        "category": entry["category"],
                        "frame_role": entry["frame_role"],
                        "status": "SUCCEEDED",
                        "raw_output": raw_output,
                        "normalized_text": _normalize(raw_output),
                        "runtime_seconds": time.perf_counter() - crop_started,
                    })
                except Exception as exc:
                    crops.append({
                        "mode": mode_name,
                        "crop_id": entry["crop_id"],
                        "category": entry["category"],
                        "frame_role": entry["frame_role"],
                        "status": "FAILED",
                        "error": repr(exc),
                        "runtime_seconds": time.perf_counter() - crop_started,
                    })
        report["common_crop_status"] = "COMPLETED"
        report["common_crop_call_count"] = len(crops)
        report["common_crop_inference_seconds"] = (
            time.perf_counter() - inference_started)
        report["crops"] = crops
        report["status"] = "COMPLETED"
        _write(output_dir / "deepseek_ocr2_evidence.json", report)
        return report


def run_surya(output_dir):
        report = {
            "model_id": "surya-ocr / Surya 2.5",
            "status": "ENVIRONMENT_CHECK",
            "smoke_status": "NOT_RUN",
            "common_crop_status": "NOT_RUN",
            "independent_detection_status": "NOT_RUN",
            "license":
                "OpenRAIL-M; restricted commercial terms; final card required",
            "korean_support":
                "Official README documents Korean",
        }
        try:
            import surya
            report["surya_import"] = getattr(surya, "__version__", "unknown")
            report["status"] = "PACKAGE_AVAILABLE_RUNTIME_UNCONFIRMED"
        except Exception as exc:
            report["status"] = "IMPORT_FAILED"
            report["error"] = repr(exc)
        report["remaining_problem"] = (
            "No WSL/Docker/Podman runtime is installed. Surya 2.5 NVIDIA runtime "
            "requires an external vLLM/container or supported local backend.")
        _write(output_dir / "surya_ocr_evidence.json", report)
        return report


def build_model_card(output_dir):
        try:
            import torch
            import transformers
            versions = {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_version": torch.version.cuda,
                "device":
                    torch.cuda.get_device_name(0)
                    if torch.cuda.is_available() else None,
            }
        except Exception as exc:
            versions = {"error": repr(exc)}
        card = {
            "experiment": "FSCD Stage 06 Task 05-2-2",
            "status": "COMPLETED_BOUNDED",
            "models": {
                "GOT-OCR-2.0": {
                    "model_id": "stepfun-ai/GOT-OCR-2.0-hf",
                    "license": "Apache-2.0",
                    "coordinates": "NOT_PROVIDED_AS_OUTPUT",
                },
                "GLM-OCR": {
                    "model_id": "zai-org/GLM-OCR",
                    "license": "MIT",
                    "coordinates": "layout dependency separate",
                },
                "DeepSeek-OCR-2": {
                    "original_model_id": "deepseek-ai/DeepSeek-OCR-2",
                    "native_checkpoint":
                        "deepseek-community/DeepSeek-OCR-2",
                    "coordinates":
                        "grounding output; coordinate scale unverified",
                },
                "Surya-OCR": {
                    "model_id": "surya-ocr / Surya 2.5",
                    "license":
                        "OpenRAIL-M; commercial restrictions",
                },
            },
            "runtime": {
                "platform": platform.platform(),
                "versions": versions,
                "separated_environment":
                    "C:\\Users\\HS\\.copilot\\session-state\\3631495e-7907-445d-"
                    "9065-93b068ccd4c3\\paddleocr-vl-venv",
                "wsl_installed": False,
                "docker_installed": False,
                "podman_installed": False,
                "existing_fscd_venv_changed": False,
            },
            "smoke_limit":
                "Five frozen crop categories: Korean, horizontal dimension, "
                "vertical dimension, circular symbol, no-text geometry.",
        }
        _write(output_dir / "remaining_ocr_model_card.json", card)
        return card


def _clean_comparison_text(values):
        if not values:
            return "-"
        if not isinstance(values, list):
            values = [values]
        text = " / ".join(str(value or "") for value in values)
        text = re.sub(r"<\|[^>]*\|>", " ", text)
        text = re.sub(r"</s>|<\|end[^>]*\|>", " ", text)
        text = re.sub(r"(.)\1{7,}", r"\1", text)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > 90:
            text = text[:87] + "..."
        return text or "-"


def _render_text_pil(canvas, text, xy, font, fill):
        from PIL import Image, ImageDraw
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil)
        draw.text(xy, text, font=font, fill=fill)
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _load_common_frame(role):
        from floorplan_change.ui.pdf_loader import load_frame
        pdf = (ROOT / "source_drawings" /
               ("자이사업승인도서.pdf" if role == "REFERENCE"
                else "자이실시도서.pdf"))
        return load_frame(pdf, role, page=4, zoom=2.).image


def build_real_drawing_visual_references(output_dir):
        manifest = _load(MANIFEST)
        comparison = _load(
            output_dir / "eight_model_common_crop_comparison.json")
        comparison_by_id = {
            entry["crop_id"]: entry
            for entry in comparison["entries"]
        }

        from PIL import ImageFont
        font_candidates = [
            r"C:\Windows\Fonts\malgun.ttf",
            r"C:\Windows\Fonts\malgunbd.ttf",
        ]
        font_path = next(
            (path for path in font_candidates if Path(path).exists()),
            None)
        font = (ImageFont.truetype(font_path, 18)
                if font_path else ImageFont.load_default())
        small_font = (ImageFont.truetype(font_path, 14)
                      if font_path else ImageFont.load_default())

        engine_names = [
            "PP-OCRv5",
            "PaddleOCR-VL",
            "EasyOCR",
            "PP-OCRv6",
            "GOT-OCR-2.0",
            "GLM-OCR",
            "DeepSeek-OCR-2-Plain",
            "DeepSeek-OCR-2-Grounding",
            "Surya-OCR",
        ]
        engine_colors = {
            "PP-OCRv5": (255, 136, 0),
            "PaddleOCR-VL": (224, 0, 224),
            "EasyOCR": (0, 149, 232),
            "PP-OCRv6": (101, 155, 0),
            "GOT-OCR-2.0": (70, 70, 255),
            "GLM-OCR": (0, 165, 255),
            "DeepSeek-OCR-2-Plain": (255, 80, 150),
            "DeepSeek-OCR-2-Grounding": (180, 80, 255),
            "Surya-OCR": (128, 128, 128),
        }

        drawings = {}
        for role in ("REFERENCE", "TARGET"):
            drawing = _load_common_frame(role)
            drawing_marked = drawing.copy()
            role_entries = [
                entry for entry in manifest["entries"]
                if entry["frame_role"] == role
            ]
            cv2.rectangle(drawing_marked, (12, 12), (1060, 62),
                          (255, 255, 255), -1)
            drawing_marked = _render_text_pil(
                drawing_marked,
                role + " - 40-Crop Reference Markers (A01-A20 / B01-B20)",
                (24, 22),
                font,
                (0, 0, 0))

            for index, entry in enumerate(role_entries, 1):
                x1, y1, x2, y2 = map(int,
                                      entry["native_crop_bbox_xyxy_edge"])
                crop_index = "A" + str(index).zfill(2) if role == "REFERENCE" \
                    else "B" + str(index).zfill(2)
                cv2.rectangle(drawing_marked, (x1, y1), (x2, y2),
                              (0, 188, 255), 2, cv2.LINE_AA)
                label_x = max(0, x1)
                label_y = max(18, y1 - 5)
                cv2.rectangle(drawing_marked,
                              (label_x, label_y - 17),
                              (label_x + 54, label_y + 3),
                              (255, 255, 255), -1)
                cv2.putText(drawing_marked, crop_index,
                            (label_x + 4, label_y),
                            cv2.FONT_HERSHEY_SIMPLEX, .38,
                            (0, 0, 0), 1, cv2.LINE_AA)

            marked_path = output_dir / (
                role.lower() + "_task05-2-2_real_drawing_markers.png")
            cv2.imwrite(str(marked_path), drawing_marked)
            drawings[role] = drawing_marked

            sheet_width = 1700
            sheet_height = 20 * 205 + 40
            sheet = np.full((sheet_height, sheet_width, 3), 245,
                            dtype=np.uint8)
            sheet = _render_text_pil(
                sheet,
                role + " - Original Crops and 8-Model Raw/Output Comparison",
                (20, 14),
                font,
                (0, 0, 0))

            for index, entry in enumerate(role_entries):
                column = index % 2
                row = index // 2
                x = 20 + column * 840
                y = 52 + row * 205
                crop = cv2.imread(entry["crop_path"])
                if crop is not None:
                    crop_h, crop_w = crop.shape[:2]
                    scale = min(260 / crop_w, 150 / crop_h)
                    crop = cv2.resize(
                        crop,
                        (max(1, int(crop_w * scale)),
                         max(1, int(crop_h * scale))),
                        interpolation=cv2.INTER_AREA)
                    ih, iw = crop.shape[:2]
                    sheet[y:y + ih, x:x + iw] = crop
                text_x = x + 290
                sheet = _render_text_pil(
                    sheet,
                    ("A" if role == "REFERENCE" else "B") +
                    str(index + 1).zfill(2) + " " +
                    entry["category"],
                    (text_x, y),
                    small_font,
                    (0, 0, 0))
                text_y = y + 23
                comparison_entry = comparison_by_id.get(entry["crop_id"], {})
                for engine_name in engine_names:
                    values = comparison_entry.get(engine_name, [])
                    text = _clean_comparison_text(values)
                    sheet = _render_text_pil(
                        sheet,
                        engine_name + ": " + text,
                        (text_x, text_y),
                        small_font,
                        engine_colors[engine_name])
                    text_y += 18
            sheet_path = output_dir / (
                role.lower() +
                "_task05-2-2_real_crop_comparison_sheet.png")
            cv2.imwrite(str(sheet_path), sheet)

        comparison_width = drawings["REFERENCE"].shape[1] * 2
        comparison_height = drawings["REFERENCE"].shape[0]
        paired = np.full((comparison_height, comparison_width, 3),
                         255, dtype=np.uint8)
        paired[:, :drawings["REFERENCE"].shape[1]] = drawings["REFERENCE"]
        paired[:, drawings["REFERENCE"].shape[1]:] = drawings["TARGET"]
        paired_path = output_dir / (
            "task05-2-2_real_reference_comparison.png")
        cv2.imwrite(str(paired_path), paired)
        return {
            "status": "COMPLETED",
            "paired_comparison": str(paired_path),
            "reference_markers":
                str(output_dir /
                    "reference_task05-2-2_real_drawing_markers.png"),
            "target_markers":
                str(output_dir /
                    "target_task05-2-2_real_drawing_markers.png"),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("got", "glm", "deepseek", "surya", "card", "visual",
                 "all"),
        default="all")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("got", "all"):
        run_got(OUTPUT)
    if args.stage in ("glm", "all"):
        run_glm(OUTPUT)
    if args.stage in ("deepseek", "all"):
        run_deepseek(OUTPUT)
    if args.stage in ("surya", "all"):
        run_surya(OUTPUT)
    if args.stage in ("card", "all"):
        build_model_card(OUTPUT)
    if args.stage in ("visual", "all"):
        build_real_drawing_visual_references(OUTPUT)
    print(str(OUTPUT))


if __name__ == "__main__":
    main()
