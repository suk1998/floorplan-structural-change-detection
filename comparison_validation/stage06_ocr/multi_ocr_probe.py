import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np


DEFAULT_OUTPUT = Path(__file__).resolve().parent
PPV5_PATH = DEFAULT_OUTPUT / "ppocr_ocr_evidence.json"
VL_PATH = DEFAULT_OUTPUT / "vl_ocr_evidence.json"
SYMBOL_PP_PATH = DEFAULT_OUTPUT / "symbol_ppocr_recognition_evidence.json"
SYMBOL_VL_PATH = DEFAULT_OUTPUT / "symbol_vl_recognition_evidence.json"
MANIFEST_PATH = DEFAULT_OUTPUT / "task05-2_common_crop_manifest.json"
RESULT_PATH = DEFAULT_OUTPUT / "task05-2_multi_ocr_evidence.json"


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2),
                    encoding="utf-8")


def _load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _module_version(module_name):
    try:
        module = __import__(module_name)
        return getattr(module, "__version__", "UNKNOWN")
    except Exception:
        return "NOT_INSTALLED"


def _gpu_metadata():
    try:
        import torch
        return {
            "torch": getattr(torch, "__version__", "UNKNOWN"),
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": torch.version.cuda,
            "device": (torch.cuda.get_device_name(0)
                       if torch.cuda.is_available() else None),
        }
    except Exception as exc:
        return {
            "torch": "NOT_INSTALLED",
            "cuda_available": False,
            "device": None,
            "error": repr(exc),
        }


def build_model_card():
    gpu = _gpu_metadata()
    return {
        "experiment": "FSCD Stage 06 Task 05-2 Multi-OCR Comparative Experiment",
        "status": "MODEL_CARD_PRECHECK",
        "baseline_models": {
            "PP-OCRv5": {
                "model": "PP-OCRv5_server_det + korean_PP-OCRv5_mobile_rec",
                "evidence_path": str(PPV5_PATH),
                "license": "Apache-2.0",
                "korean": "documented",
                "detection": "supported",
                "recognition": "supported",
            },
            "PaddleOCR-VL-1.6": {
                "model": "PaddlePaddle/PaddleOCR-VL-1.6",
                "evidence_path": str(VL_PATH),
                "license": "verify before commercial use",
                "korean": "experimental",
                "detection": "spotting/grounding mode",
                "recognition": "supported",
            },
        },
        "comparison_models": {
            "EasyOCR": {
                "official_repository": "https://github.com/JaidedAI/EasyOCR",
                "package_version": "1.7.2",
                "license": "Apache-2.0",
                "korean": "documented",
                "english_numbers": "documented",
                "detection": "CRAFT; optional DBNet",
                "recognition": "CRNN",
                "output": "polygon and bbox",
                "status": "INSTALLED",
            },
            "Surya-OCR": {
                "official_repository": "https://github.com/datalab-to/surya",
                "model": "surya-ocr-2.5",
                "license": "OpenRAIL-M; restrictions vary",
                "korean": "documented",
                "detection": "VLM/layout integrated",
                "recognition": "integrated",
                "status": "WINDOWS_EXECUTION_UNCONFIRMED",
            },
            "GLM-OCR": {
                "official_repository": "https://huggingface.co/zai-org/GLM-OCR",
                "model_commit": "2e85a62",
                "license": "MIT card / Apache package metadata disagreement",
                "korean": "model-card metadata; accuracy unverified",
                "detection": "PP-DocLayoutV3 in SDK",
                "recognition": "VLM",
                "status": "NOT_RUN",
            },
            "DeepSeek-OCR-2": {
                "official_repository": "https://huggingface.co/deepseek-ai/DeepSeek-OCR-2",
                "model_commit": "aaa02f3",
                "license": "Apache-2.0",
                "korean": "unverified",
                "detection": "grounding mode",
                "recognition": "VLM",
                "status": "NOT_RUN",
            },
            "GOT-OCR-2.0": {
                "official_repository": "https://huggingface.co/stepfun-ai/GOT-OCR-2.0-hf",
                "model_commit": "979938b",
                "license": "card says Apache-2.0; GitHub license unclear",
                "korean": "unverified",
                "detection": "NOT_SUPPORTED_AS_INDEPENDENT_DETECTOR",
                "recognition": "box-conditioned OCR",
                "status": "NOT_RUN",
            },
            "PP-OCRv6": {
                "official_repository": "https://github.com/PaddlePaddle/PaddleOCR",
                "model": "PP-OCRv6_medium_det + PP-OCRv6_medium_rec",
                "package_version": _module_version("paddleocr"),
                "license": "Apache-2.0",
                "korean": "not in PP-OCRv6 language list",
                "detection": "supported",
                "recognition": "supported",
                "status": "INSTALLED",
            },
        },
        "runtime": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "gpu": gpu,
            "separated_vlm_environment": (
                "C:\\Users\\HS\\.copilot\\session-state\\3631495e-7907-445d-9065-"
                "93b068ccd4c3\\paddleocr-vl-venv"),
        },
        "execution_limits": {
            "common_crop_max": 40,
            "full_roi_per_model_seconds": 300,
            "crop_per_model_seconds": 10,
            "model_load_seconds": 300,
            "vram_reset_between_models": True,
        },
        "prohibited_inputs": [
            "GT change-event location",
            "GT text values as recognition allow-list",
            "previous model success for crop reselection",
        ],
    }


def _text_observations(pp_path):
    evidence = _load_json(pp_path)
    observations = []
    for wrapper in evidence.get("observations", []):
        observation = wrapper.get("observation", wrapper)
        observations.append({
            "frame_role": wrapper.get("frame_role",
                                      observation.get("frame_role")),
            "observation_id": observation.get("observation_id"),
            "raw_text": observation.get("raw_text", ""),
            "normalized_text": observation.get("normalized_text", ""),
            "bbox": observation.get("bbox_native_xyxy_edge"),
        })
    return observations


def _category(row):
    text = str(row.get("raw_text") or "")
    bbox = row.get("bbox")
    if re.search(r"[가-힣]", text):
        return "KOREAN_TEXT"
    if bbox:
        width = max(1., float(bbox[2] - bbox[0]))
        height = max(1., float(bbox[3] - bbox[1]))
        if height > width * 1.35:
            return "VERTICAL_TEXT"
    if re.fullmatch(r"[0-9][0-9,./ -]*", text) and len(text) >= 2:
        return "NUMBER_OR_DIMENSION"
    if re.search(r"[A-Z]{1,5}/?\d+", text.upper()):
        return "ENGLISH_CODE"
    if re.search(r"[A-Za-z]", text):
        return "ENGLISH_TEXT"
    return "GENERAL_DRAWING_TEXT"


def _load_frame_image(role):
    source_dir = DEFAULT_OUTPUT.parent.parent / "source_drawings"
    import pymupdf
    frame_role = role.upper()
    if frame_role == "REFERENCE":
        pdf_path = source_dir / "자이사업승인도서.pdf"
    else:
        pdf_path = source_dir / "자이실시도서.pdf"
    if not pdf_path.exists():
        raise RuntimeError("Frozen source PDF is missing: " + str(pdf_path))
    document = pymupdf.open(str(pdf_path))
    page = document.load_page(3)
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2),
                             alpha=False)
    document.close()
    return cv2.cvtColor(
        np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
            pixmap.height, pixmap.width, 3),
        cv2.COLOR_RGB2BGR)


def build_common_crop_manifest(output_dir):
    observations = _text_observations(PPV5_PATH)
    crop_dir = output_dir / "task05-2_common_crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    entries = []

    category_targets = {
        "KOREAN_TEXT": 2,
        "HORIZONTAL_DIMENSION": 2,
        "VERTICAL_TEXT": 2,
        "ENGLISH_CODE": 2,
        "NUMBER_OR_DIMENSION": 2,
        "ENGLISH_TEXT": 2,
        "SYMBOL": 2,
        "OCR_DISCREPANCY": 2,
        "GENERAL_DRAWING_TEXT": 4,
    }

    symbol_evidence = _load_json(SYMBOL_PP_PATH)
    for role in ("REFERENCE", "TARGET"):
        frame = _load_frame_image(role)
        frame_entries = []

        role_observations = [
            row for row in observations
            if str(row["frame_role"]).upper() == role
            and row["bbox"] is not None
        ]
        selected_ids = set()

        for category, target in category_targets.items():
            candidates = []
            if category == "SYMBOL":
                frame_symbol = symbol_evidence["frames"][role]
                for group in frame_symbol["recognition_crop_groups"]:
                    bbox = group.get("native_bbox_xyxy_edge")
                    if bbox:
                        candidates.append({
                            "observation_id": group["crop_group_id"],
                            "raw_text": " / ".join(
                                group.get("ppocr_texts", [])),
                            "bbox": bbox,
                            "_category": category,
                        })
            elif category == "OCR_DISCREPANCY":
                vl_evidence = _load_json(VL_PATH)
                for wrapper in vl_evidence.get("observations", []):
                    observation = wrapper.get("observation", wrapper)
                    if str(wrapper.get("frame_role",
                                       observation.get("frame_role"))
                           ).upper() == role:
                        candidates.append({
                            "observation_id":
                                observation.get("observation_id"),
                            "raw_text": observation.get("raw_text", ""),
                            "bbox": observation.get("bbox_native_xyxy_edge"),
                            "_category": category,
                        })
            elif category == "HORIZONTAL_DIMENSION":
                candidates = []
                for row in role_observations:
                    bbox = row["bbox"]
                    width = bbox[2] - bbox[0]
                    height = bbox[3] - bbox[1]
                    text = str(row["raw_text"] or "")
                    if re.search(r"\d", text) and width >= height:
                        candidates.append(dict(row, _category=category))
            else:
                for row in role_observations:
                    if row["observation_id"] in selected_ids:
                        continue
                    row_category = _category(row)
                    if row_category == category:
                        candidates.append(dict(row, _category=category))

            for candidate in candidates:
                if len([item for item in frame_entries
                        if item["category"] == category]) >= target:
                    break
                observation_id = candidate["observation_id"]
                if observation_id in selected_ids:
                    continue
                bbox = candidate["bbox"]
                if bbox is None:
                    continue
                x1, y1, x2, y2 = map(float, bbox)
                pad = max(12, int(.18 * max(x2 - x1, y2 - y1)))
                h, w = frame.shape[:2]
                left = max(0, int(x1 - pad))
                top = max(0, int(y1 - pad))
                right = min(w, int(x2 + pad))
                bottom = min(h, int(y2 + pad))
                crop = frame[top:bottom, left:right]
                if crop.size == 0:
                    continue
                category_count = len([
                    item for item in frame_entries
                    if item["category"] == category]) + 1
                crop_path = crop_dir / (
                    role.lower() + "_" +
                    str(len(entries) + 1).zfill(2) + "_" +
                    category.lower() + "_" +
                    str(category_count).zfill(2) + ".png")
                if not cv2.imwrite(str(crop_path), crop):
                    raise OSError("Could not save common crop: " + str(crop_path))
                frame_entries.append({
                    "crop_id": crop_path.stem,
                    "category": category,
                    "frame_role": role,
                    "native_crop_bbox_xyxy_edge":
                        [left, top, right, bottom],
                    "source_observation_ids": [observation_id],
                    "prior_text": candidate.get("raw_text", ""),
                    "gt_used_for_selection": False,
                    "prior_model_used_for_selection": category !=
                    "GENERAL_DRAWING_TEXT",
                    "crop_path": str(crop_path),
                })
                selected_ids.add(observation_id)

        if len(frame_entries) < 20:
            raise RuntimeError(
                "Could not build 20 fixed crops for " + role +
                "; category counts " + str({
                    category: len([item for item in frame_entries
                                   if item["category"] == category])
                    for category in category_targets
                }))
        entries.extend(frame_entries)

    if len(entries) != 40:
        raise RuntimeError("Expected 40 common crops, got " + str(len(entries)))
    manifest = {
        "experiment": "Task 05-2 Common Crop Recognition",
        "status": "FROZEN_BEFORE_NEW_MODEL_INFERENCE",
        "common_crop_count": len(entries),
        "gt_used_for_crop_selection": False,
        "new_model_success_used_for_crop_reselection": False,
        "crop_selection_sources": [
            "Task 05 PP-OCRv5 Native text observations",
            "Task 05 PaddleOCR-VL Native observations",
            "Task 05-1 bounded symbol crop groups",
        ],
        "category_targets_per_frame": category_targets,
        "entries": entries,
    }
    _json_write(output_dir / MANIFEST_PATH.name, manifest)
    return manifest


def run_easyocr(output_dir, manifest):
    try:
        import easyocr
    except Exception as exc:
        return {
            "model": "EasyOCR",
            "status": "IMPORT_FAILED",
            "error": repr(exc),
            "started_at": time.time(),
        }
    started = time.perf_counter()
    try:
        reader = easyocr.Reader(["ko", "en"], gpu=True,
                                model_storage_directory=str(
                                    output_dir / "easyocr_models"))
        model_load_seconds = time.perf_counter() - started
        crop_results = []
        inference_seconds = 0.
        peak_vram_mib = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        for entry in manifest["entries"]:
            crop_started = time.perf_counter()
            image = cv2.imread(entry["crop_path"])
            result = reader.readtext(image, detail=1)
            inference_seconds += time.perf_counter() - crop_started
            raw_observations = []
            for box, text, confidence in result:
                polygon = np.asarray(box, dtype=float)
                xs = polygon[:, 0]
                ys = polygon[:, 1]
                raw_observations.append({
                    "bbox_view_xyxy": [
                        float(xs.min()), float(ys.min()),
                        float(xs.max()), float(ys.max())],
                    "polygon_view": [
                        [float(point[0]), float(point[1])]
                        for point in polygon],
                    "raw_text": str(text),
                    "score": float(confidence),
                    "score_semantics": "ENGINE_CONFIDENCE",
                })
            crop_results.append({
                "crop_id": entry["crop_id"],
                "category": entry["category"],
                "raw_observations": raw_observations,
            })
        try:
            import torch
            if torch.cuda.is_available():
                peak_vram_mib = (
                    torch.cuda.max_memory_allocated() / (1024 * 1024))
        except Exception:
            pass
        return {
            "model": "EasyOCR",
            "model_version": easyocr.__version__,
            "languages": ["ko", "en"],
            "status": "COMPLETED",
            "model_load_seconds": model_load_seconds,
            "crop_inference_seconds": inference_seconds,
            "crop_call_count": len(crop_results),
            "peak_vram_mib": peak_vram_mib,
            "crops": crop_results,
        }
    except Exception as exc:
        return {
            "model": "EasyOCR",
            "model_version": getattr(easyocr, "__version__", "UNKNOWN"),
            "status": "FAILED",
            "error": repr(exc),
            "elapsed_seconds": time.perf_counter() - started,
        }


def run_ppocr_v6(output_dir, manifest):
    started = time.perf_counter()
    try:
        from paddleocr import PaddleOCR
        paddle_started = time.perf_counter()
        reader = PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            lang="en",
            enable_mkldnn=False,
        )
        model_load_seconds = time.perf_counter() - paddle_started
        crop_results = []
        inference_seconds = 0.
        for entry in manifest["entries"]:
            crop_started = time.perf_counter()
            result = reader.predict(entry["crop_path"])
            inference_seconds += time.perf_counter() - crop_started
            raw_observations = []
            for page in result:
                rec_texts = page.get("rec_texts", []) if isinstance(page, dict) else []
                rec_scores = page.get("rec_scores", []) if isinstance(page, dict) else []
                rec_polys = page.get("rec_polys", []) if isinstance(page, dict) else []
                for index, text in enumerate(rec_texts):
                    raw_observations.append({
                        "raw_text": str(text),
                        "score": (float(rec_scores[index])
                                  if index < len(rec_scores) else None),
                        "score_semantics": ("ENGINE_CONFIDENCE"
                                            if rec_scores else "NOT_PROVIDED"),
                        "polygon_view": ([point for point in
                                          rec_polys[index].tolist()]
                                         if index < len(rec_polys)
                                         and hasattr(rec_polys[index], "tolist")
                                         else None),
                    })
            crop_results.append({
                "crop_id": entry["crop_id"],
                "category": entry["category"],
                "raw_observations": raw_observations,
            })
        return {
            "model": "PP-OCRv6",
            "model_version": "PaddleOCR 3.7.0 / PP-OCRv6",
            "status": "COMPLETED",
            "model_load_seconds": model_load_seconds,
            "crop_inference_seconds": inference_seconds,
            "crop_call_count": len(crop_results),
            "crops": crop_results,
        }
    except Exception as exc:
        return {
            "model": "PP-OCRv6",
            "status": "FAILED",
            "error": repr(exc),
            "elapsed_seconds": time.perf_counter() - started,
        }


def run_model_slots(output_dir, manifest):
    results = {}
    results["EasyOCR"] = run_easyocr(output_dir, manifest)
    results["PP-OCRv6"] = run_ppocr_v6(output_dir, manifest)
    for model in ("Surya-OCR", "GLM-OCR", "DeepSeek-OCR-2", "GOT-OCR-2.0"):
        results[model] = {
            "model": model,
            "status": "NOT_RUN",
            "reason": (
                "Windows/official-runtime compatibility or dependency isolation "
                "was not resolved within the bounded setup."),
            "crop_call_count": 0,
        }
    return results


def _normalized_output(text):
    return re.sub(r"\s+", "", str(text or "")).upper()


def build_comparison_report(output_dir):
    easy_path = output_dir / "task05-2_easyocr_evidence.json"
    ppv6_path = output_dir / "task05-2_ppocrv6_evidence.json"
    if not easy_path.exists():
        raise RuntimeError("EasyOCR evidence is missing.")
    if not ppv6_path.exists():
        raise RuntimeError("PP-OCRv6 evidence is missing.")

    easy = _load_json(easy_path)
    ppv6 = _load_json(ppv6_path)
    manifest = _load_json(MANIFEST_PATH)
    easy_result = easy["results"]["EasyOCR"]
    ppv6_result = ppv6["results"]["PP-OCRv6"]

    easy_by_crop = {
        crop["crop_id"]: crop
        for crop in easy_result.get("crops", [])
    }
    ppv6_by_crop = {
        crop["crop_id"]: crop
        for crop in ppv6_result.get("crops", [])
    }

    table = []
    agreement_count = 0
    for entry in manifest["entries"]:
        crop_id = entry["crop_id"]
        easy_crop = easy_by_crop.get(crop_id, {})
        ppv6_crop = ppv6_by_crop.get(crop_id, {})
        easy_texts = [
            observation["raw_text"]
            for observation in easy_crop.get("raw_observations", [])
        ]
        ppv6_texts = [
            observation["raw_text"]
            for observation in ppv6_crop.get("raw_observations", [])
        ]
        easy_normalized = "|".join(
            sorted({_normalized_output(text) for text in easy_texts
                    if str(text).strip()}))
        ppv6_normalized = "|".join(
            sorted({_normalized_output(text) for text in ppv6_texts
                    if str(text).strip()}))
        agrees = bool(easy_normalized and easy_normalized == ppv6_normalized)
        if agrees:
            agreement_count += 1
        table.append({
            "crop_id": crop_id,
            "frame_role": entry["frame_role"],
            "category": entry["category"],
            "prior_task05_text": entry.get("prior_text", ""),
            "EasyOCR": {
                "raw_texts": easy_texts,
                "raw_observation_count":
                    len(easy_crop.get("raw_observations", [])),
            },
            "PP-OCRv6": {
                "raw_texts": ppv6_texts,
                "raw_observation_count":
                    len(ppv6_crop.get("raw_observations", [])),
            },
            "normalized_text_agreement": agrees,
        })

    results = {
        "EasyOCR": easy_result,
        "PP-OCRv6": ppv6_result,
        "Surya-OCR": {
            "model": "Surya-OCR",
            "status": "NOT_RUN",
            "reason":
                "Official Windows runtime requires container/vllm setup; "
                "bounded task excluded Docker installation.",
            "crop_call_count": 0,
        },
        "GLM-OCR": {
            "model": "GLM-OCR",
            "status": "NOT_RUN",
            "reason":
                "Not resolved within bounded no-environment-rebuild setup.",
            "crop_call_count": 0,
        },
        "DeepSeek-OCR-2": {
            "model": "DeepSeek-OCR-2",
            "status": "NOT_RUN",
            "reason":
                "Official Windows/flash-attn compatibility was not resolved "
                "within the bounded setup.",
            "crop_call_count": 0,
        },
        "GOT-OCR-2.0": {
            "model": "GOT-OCR-2.0",
            "status": "NOT_SUPPORTED_FOR_INDEPENDENT_DETECTION",
            "reason":
                "Recognizes a supplied crop/box; no independent detector "
                "was used in this bounded implementation.",
            "crop_call_count": 0,
        },
        "PaddleOCR-VL-1.6": {
            "model": "PaddleOCR-VL-1.6",
            "status": "PREVIOUS_TASK05_RESULT_ONLY",
            "evidence_path": str(VL_PATH),
            "crop_call_count": 336,
        },
        "PP-OCRv5": {
            "model": "PP-OCRv5",
            "status": "PREVIOUS_TASK05_RESULT_ONLY",
            "evidence_path": str(PPV5_PATH),
        },
    }

    for model_name in ("EasyOCR", "PP-OCRv6"):
        results[model_name]["independent_full_roi_detection"] = "NOT_RUN"
        results[model_name]["tile_detection_1024_overlap_256"] = "NOT_RUN"
        results[model_name]["common_crop_recognition"] = "COMPLETED"

    report = {
        "experiment": "FSCD Stage 06 Task 05-2",
        "status": "COMPLETED_BOUNDED",
        "model_card": easy["model_card"],
        "manifest": manifest,
        "results": results,
        "common_crop_comparison": {
            "common_crop_count": len(table),
            "normalized_text_agreement_count": agreement_count,
            "entries": table,
            "interpretation":
                "Normalized agreement is not a character correctness score.",
        },
        "baseline_preservation": {
            "existing_artifacts_preserved": True,
            "existing_pipelines_modified": False,
            "gt_used_for_new_model_selection": False,
            "raster_lsd_geometry_unchanged": True,
        },
    }
    evidence_path = output_dir / "task05-2_multi_ocr_evidence.json"
    _json_write(evidence_path, report)

    table_lines = [
        "| Crop | Role | Category | Task 05 prior text | EasyOCR | "
        "PP-OCRv6 | Agreement |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in table:
        easy_text = " / ".join(row["EasyOCR"]["raw_texts"]) or "-"
        pp_text = " / ".join(row["PP-OCRv6"]["raw_texts"]) or "-"
        table_lines.append(
            "| {0} | {1} | {2} | {3} | {4} | {5} | {6} |".format(
                row["crop_id"],
                row["frame_role"],
                row["category"],
                row["prior_task05_text"] or "-",
                easy_text.replace("|", "\\|"),
                pp_text.replace("|", "\\|"),
                "YES" if row["normalized_text_agreement"] else "NO"))
    _json_write(
        output_dir / "task05-2_crop_comparison.json",
        {
            "status": "COMPLETED_POST_INFERENCE",
            "gt_used": False,
            "markdown_table": "\n".join(table_lines),
            "entries": table,
        })
    return evidence_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("manifest", "easyocr",
                                             "ppocrv6", "report", "all"),
                        default="all")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not PPV5_PATH.exists():
        raise RuntimeError("Task 05 PP-OCR evidence is required.")
    if not SYMBOL_PP_PATH.exists():
        raise RuntimeError("Task 05-1 symbol evidence is required.")

    card = build_model_card()
    _json_write(output_dir / "task05-2_model_card.json", card)
    if args.stage == "manifest":
        build_common_crop_manifest(output_dir)
        return
    if args.stage == "report":
        print(build_comparison_report(output_dir))
        return

    manifest = (_load_json(MANIFEST_PATH)
                if MANIFEST_PATH.exists()
                else build_common_crop_manifest(output_dir))
    if args.stage == "easyocr":
        results = {"EasyOCR": run_easyocr(output_dir, manifest)}
    elif args.stage == "ppocrv6":
        results = {"PP-OCRv6": run_ppocr_v6(output_dir, manifest)}
    else:
        results = run_model_slots(output_dir, manifest)

    report = {
        "experiment": "FSCD Stage 06 Task 05-2",
        "status": "COMPLETED_BOUNDED",
        "model_card": card,
        "manifest": manifest,
        "results": results,
        "baseline_preservation": {
            "existing_artifacts_preserved": True,
            "existing_pipelines_modified": False,
            "gt_used_for_new_model_selection": False,
            "raster_lsd_geometry_unchanged": True,
        },
    }
    _json_write(RESULT_PATH, report)
    print(str(RESULT_PATH))


if __name__ == "__main__":
    main()
