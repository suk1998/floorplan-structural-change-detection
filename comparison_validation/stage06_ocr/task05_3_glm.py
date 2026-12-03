"""Run locally cached GLM-OCR on the frozen symbol preprocessing variants."""

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, GlmOcrForConditionalGeneration

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "task05-3"
MODEL = "zai-org/GLM-OCR"
MAX_NEW_TOKENS = 128


def main(input_name, output_name):
    prepared = json.loads((OUTPUT / input_name).read_text(
        encoding="utf-8"))
    samples = [sample for sample in prepared["recognition_samples"]
               if sample["preprocessing_method"] != "P0_original"]
    if not torch.cuda.is_available():
        raise RuntimeError("The existing GLM GPU runtime is unavailable")
    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = GlmOcrForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="auto", local_files_only=True)
    model.eval()
    load_seconds = time.perf_counter() - started
    torch.cuda.reset_peak_memory_stats()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()
    results = []
    for sample in samples:
        started = time.perf_counter()
        with Image.open(sample["crop_path"]) as source:
            image = source.convert("RGB")
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Text Recognition:"},
        ]}]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, do_sample=False,
                                       max_new_tokens=MAX_NEW_TOKENS)
        ids = generated[0][inputs["input_ids"].shape[1]:].tolist()
        eos_reached = any(token in eos_ids for token in ids)
        status = ("EOS" if eos_reached else "TRUNCATED_TOKEN_LIMIT"
                  if len(ids) >= MAX_NEW_TOKENS else "STOP_WITHOUT_EOS")
        raw_with_special = processor.decode(ids, skip_special_tokens=False)
        text = processor.decode(ids, skip_special_tokens=True)
        results.append({
            "sample_id": sample["sample_id"],
            "source_observation_id": sample["source_observation_id"],
            "frame_role": sample["frame_role"], "frame_id": sample["frame_id"],
            "coordinate_id": sample["coordinate_id"],
            "native_crop_bbox_xyxy_edge": sample["native_crop_bbox_xyxy_edge"],
            "input_crop_path": sample["crop_path"],
            "recognizer_id": MODEL, "preprocessing_method": sample["preprocessing_method"],
            "raw_text": text, "raw_output_with_special_tokens": raw_with_special,
            "generated_token_ids": ids, "generated_token_count": len(ids),
            "eos_token_ids": sorted(eos_ids), "generation_status": status,
            "recognition_status": "OUTPUT_CAPTURED_UNVERIFIED" if text.strip() else "EMPTY_OUTPUT",
            "source_lineage": [sample["source_observation_id"]],
            "runtime_seconds": time.perf_counter() - started,
        })
    report = {
        "model_id": MODEL, "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "model_load_seconds": load_seconds, "max_new_tokens": MAX_NEW_TOKENS,
        "call_count": len(results),
        "peak_vram_mib": torch.cuda.max_memory_allocated() / (1024 * 1024),
        "results": results,
        "P0": "Existing GLM common-crop evidence reused separately; no inference repeated.",
    }
    (OUTPUT / output_name).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("GLM calls:", len(results), "peak VRAM MiB:", report["peak_vram_mib"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="symbol_preprocessing_evidence.json")
    parser.add_argument("--output", default="glm_symbol_recognition.json")
    args = parser.parse_args()
    main(args.input, args.output)
