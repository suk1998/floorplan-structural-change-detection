"""Use cached GLM OCR only on a frozen, bounded unresolved local subset."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from PIL import Image
from transformers import AutoProcessor, GlmOcrForConditionalGeneration

OUT = Path(__file__).resolve().parent / "task06-2"
OLD = Path(__file__).resolve().parent / "task06-1"
MODEL = "zai-org/GLM-OCR"
MAX_NEW_TOKENS = 128
MAX_OBJECTS = 32


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pixel_digest(path):
    # PIL RGB is used consistently for both inputs and does not depend on PNG metadata.
    with Image.open(path) as image:
        return hashlib.sha256(np.ascontiguousarray(image.convert("RGB")).tobytes()).hexdigest()


def main():
    frozen = load(OUT / "local_reobservation_evidence.json")
    samples = {s["sample_id"]: s for s in frozen["samples"]}
    paddle_results = frozen["cached_results"]
    for engine in ("ppocrv5", "ppocrv6"):
        paddle_results += load(OUT / (engine + "_new_recognition.json"))["results"]
    results = {(r["sample_id"], r["recognizer_id"]): r["raw_text"].strip() for r in paddle_results}
    unresolved = []
    for decision in frozen["decisions"]:
        if decision["selection_status"] != "SELECTED":
            continue
        a = decision.get("SOURCE_CROSS_sample_id")
        b = decision.get("OPPOSITE_REOBSERVATION_sample_id")
        if not a or not b:
            continue
        a_values = [results[(a, e)] for e in ("ppocrv5", "ppocrv6")]
        b_values = [results[(b, e)] for e in ("ppocrv5", "ppocrv6")]
        if not all(a_values + b_values) or len(set(a_values)) > 1 or len(set(b_values)) > 1:
            unresolved.append(decision)
    if len(unresolved) > MAX_OBJECTS:
        indices = np.linspace(0, len(unresolved) - 1, MAX_OBJECTS, dtype=int)
        selected = [unresolved[int(i)] for i in indices]
    else:
        selected = unresolved
    requested = []
    for decision in selected:
        for key in ("SOURCE_CROSS_sample_id", "OPPOSITE_REOBSERVATION_sample_id"):
            sample_id = decision[key]
            if sample_id not in requested:
                requested.append(sample_id)
    old_samples = {s["sample_id"]: s for s in load(OLD / "local_reobservation_evidence.json")["samples"]}
    cache = {}
    for result in load(OLD / "local_glm_recognition.json")["results"]:
        s = old_samples[result["sample_id"]]
        cache[(s["frame_id"], tuple(s["native_crop_bbox_xyxy_edge"]),
               pixel_digest(s["crop_path"]))] = result
    reused, pending = [], []
    for sample_id in requested:
        sample = samples[sample_id]
        key = (sample["frame_id"], tuple(sample["native_crop_bbox_xyxy_edge"]),
               pixel_digest(sample["crop_path"]))
        if key in cache:
            old = cache[key]
            reused.append(dict(old, sample_id=sample_id, reused_from_sample_id=old["sample_id"],
                               execution_status="REUSED_IDENTICAL_INPUT_AND_SETTINGS"))
        else:
            pending.append(sample_id)
    plan = {"selection_rule": "All unresolved V5/V6 crop pairs enumerated, then up to 32 objects evenly sampled in fixed object order; no GT or expected strings.",
            "unresolved_pair_count": len(unresolved), "selected_object_ids": [d["object_id"] for d in selected],
            "requested_sample_ids": requested, "unprocessed_unresolved_count": len(unresolved) - len(selected),
            "cache_hit_count": len(reused), "new_call_count_planned": len(pending), "gt_used": False}
    (OUT / "glm_selection_manifest.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    new = []
    load_seconds = 0.0
    peak = 0.0
    if pending:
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
        for sample_id in pending:
            sample = samples[sample_id]
            started = time.perf_counter()
            with Image.open(sample["crop_path"]) as image:
                rgb = image.convert("RGB")
            messages = [{"role": "user", "content": [{"type": "image", "image": rgb},
                                                       {"type": "text", "text": "Text Recognition:"}]}]
            inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                   return_dict=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                output = model.generate(**inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
            ids = output[0][inputs["input_ids"].shape[1]:].tolist()
            eos_reached = any(t in eos_ids for t in ids)
            new.append({"sample_id": sample_id, "recognizer_id": MODEL,
                        "raw_text": processor.decode(ids, skip_special_tokens=True),
                        "raw_output_with_special_tokens": processor.decode(ids, skip_special_tokens=False),
                        "generated_token_ids": ids, "eos_token_ids": sorted(eos_ids),
                        "generation_status": "EOS" if eos_reached else "TRUNCATED_TOKEN_LIMIT" if len(ids) >= MAX_NEW_TOKENS else "STOP_WITHOUT_EOS",
                        "runtime_seconds": time.perf_counter() - started, "execution_status": "COMPLETED"})
        peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
    report = {"model_id": MODEL, "torch_version": torch.__version__, "transformers_version": transformers.__version__,
              "cuda_version": torch.version.cuda, "device": torch.cuda.get_device_name(0) if pending else "NO_NEW_INFERENCE",
              "model_load_seconds": load_seconds, "peak_vram_mib": peak,
              "new_call_count": len(new), "reuse_count": len(reused), "results": reused + new}
    (OUT / "glm_recognition.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("unresolved pairs", len(unresolved), "selected", len(selected), "new GLM", len(new), "reused", len(reused))


if __name__ == "__main__":
    main()
