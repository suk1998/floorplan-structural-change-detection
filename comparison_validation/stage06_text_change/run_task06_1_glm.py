"""Use the existing isolated GLM runtime on a bounded subset of frozen crops."""

import json
import time
from pathlib import Path

import torch
import transformers
from PIL import Image
from transformers import AutoProcessor, GlmOcrForConditionalGeneration

OUT = Path(__file__).resolve().parent / "task06-1"
MODEL = "zai-org/GLM-OCR"
MAX_NEW_TOKENS = 128


def main():
    frozen = json.loads((OUT / "local_reobservation_evidence.json").read_text(encoding="utf-8"))
    samples = {s["sample_id"]: s for s in frozen["samples"]}
    selected_ids = []
    for role in ("REFERENCE", "TARGET"):
        selections = [s for s in frozen["selection"] if s["source_role"] == role
                      and "SOURCE_CROSS_sample_id" in s and "OPPOSITE_REOBSERVATION_sample_id" in s]
        # Equally spaced in the frozen, evidence-derived selection ordering.
        n = min(8, len(selections))
        indices = [round(i * (len(selections) - 1) / max(1, n - 1)) for i in range(n)]
        for i in indices:
            for kind in ("SOURCE_CROSS", "OPPOSITE_REOBSERVATION"):
                sample_id = selections[i][kind + "_sample_id"]
                if sample_id not in selected_ids:
                    selected_ids.append(sample_id)
    if not torch.cuda.is_available():
        raise RuntimeError("Existing GLM CUDA runtime is unavailable")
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
    for sample_id in selected_ids:
        sample = samples[sample_id]
        started = time.perf_counter()
        with Image.open(sample["crop_path"]) as source:
            image = source.convert("RGB")
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Text Recognition:"}]}]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
        ids = generated[0][inputs["input_ids"].shape[1]:].tolist()
        reached = any(token in eos_ids for token in ids)
        raw = processor.decode(ids, skip_special_tokens=True)
        results.append({"sample_id": sample_id, "frame_role": sample["frame_role"],
                        "frame_id": sample["frame_id"], "coordinate_id": sample["coordinate_id"],
                        "input_crop_bbox": sample["native_crop_bbox_xyxy_edge"],
                        "input_crop_path": sample["crop_path"], "consumers": sample["consumers"],
                        "recognizer_id": MODEL, "raw_text": raw,
                        "raw_output_with_special_tokens": processor.decode(ids, skip_special_tokens=False),
                        "generated_token_ids": ids, "eos_token_ids": sorted(eos_ids),
                        "generation_status": "EOS" if reached else "TRUNCATED_TOKEN_LIMIT" if len(ids) >= MAX_NEW_TOKENS else "STOP_WITHOUT_EOS",
                        "runtime_seconds": time.perf_counter() - started})
    report = {"selection_rule": "Up to eight frozen selections per source frame, evenly spaced in frozen order; original and opposite inputs, deduplicated.",
              "gt_used": False, "prompt": "Text Recognition:", "model_id": MODEL,
              "device": torch.cuda.get_device_name(0), "torch_version": torch.__version__,
              "cuda_version": torch.version.cuda, "transformers_version": transformers.__version__,
              "model_load_seconds": load_seconds, "max_new_tokens": MAX_NEW_TOKENS,
              "call_count": len(results), "peak_vram_mib": torch.cuda.max_memory_allocated() / (1024 * 1024),
              "results": results}
    (OUT / "local_glm_recognition.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("GLM calls:", len(results), "peak VRAM MiB:", report["peak_vram_mib"])


if __name__ == "__main__":
    main()
