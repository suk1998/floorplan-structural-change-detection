"""Run Stage 09 interpretation on the frozen PDF and preserved Stage 08 events."""

import collections
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_geometry.stage06_geometry_probe import REFERENCE_PATH, TARGET_PATH
from comparison_validation.stage06_native_pdf.run_native_pdf import memory_peak
from comparison_validation.stage06_text_change.run_experiment import read, validate_inputs
from comparison_validation.stage07_evidence_fusion.integrated_runner import run_from_frames
from floorplan_change.change_verification import integrity_check
from floorplan_change.semantic_interpretation import Ontology, interpret_events, load_ontology

OUT = Path(__file__).resolve().parent
PRIOR = ROOT / "comparison_validation" / "stage07_evidence_fusion"
TASK07 = ROOT / "comparison_validation" / "stage08_supplement_2" / "task08-7"
STAGE08 = ROOT / "comparison_validation" / "stage08_minimum_exit"
GT = ROOT / "comparison_validation" / "stage06_native_pdf" / "gt_event_visual_review.json"


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def frequencies(rows, key):
    return dict(sorted(collections.Counter(row[key] for row in rows).items()))


def main():
    started = time.perf_counter()
    paths = [PRIOR / "unified_evidence.json", PRIOR / "change_events.json",
             PRIOR / "ppocrv5_live_observations.json", PRIOR / "ppocrv6_live_observations.json",
             TASK07 / "change_events.json", TASK07 / "decision_trace.json",
             STAGE08 / "review_regions.json", STAGE08 / "posthoc_gt_review.json",
             ROOT / "ontology" / "schemas" / "fpue_understanding_v0_5.ttl",
             ROOT / "ontology" / "rules.py", ROOT / "ontology" / "vocabulary.py"]
    before_hashes = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    ontology_start = time.perf_counter()
    ontology = load_ontology()
    ontology_seconds = time.perf_counter() - ontology_start
    reference, target, raster, cfg, _, baseline = validate_inputs()
    alignment = raster["alignment_result"]
    evidence = read(paths[0])["evidence"]
    originals = read(paths[1])["events"]
    events = read(paths[4])["events"]
    prior_decisions = read(paths[5])["decisions"]
    region_data = read(paths[6])["regions"]
    observations = []
    for path in paths[2:4]:
        observations.extend(read(path)["observations"])
    pdf_start = time.perf_counter()
    live = run_from_frames(reference, target, cfg, observations, raster_result=raster,
                           native_pdf_paths=(REFERENCE_PATH, TARGET_PATH))
    pdf_fusion_seconds = time.perf_counter() - pdf_start
    native_ids = {word["observation_id"] for role in ("REFERENCE", "TARGET")
                  for word in live["native_report"]["words"][role]["words"]}
    original_by_id = integrity_check(
        evidence, originals, reference=reference, target=target,
        transform_id=alignment.reference_to_target.transform_id,
        inverse_transform_id=alignment.target_to_reference.transform_id,
        native_observation_ids=native_ids)
    live_by_id = {item["evidence_id"]: item for item in live["fused"]["evidence"]}
    prior_base = {item["evidence_id"] for item in evidence if item["source_algorithm"] != "PP_REOBSERVATION"}
    if set(live_by_id) != prior_base or any(live_by_id[eid] != original_by_id[eid] for eid in prior_base):
        raise RuntimeError("Live PDF-derived evidence disagrees with the original Stage 07 evidence.")
    original_event_by_id = {event["event_id"]: event for event in originals}
    if set(original_event_by_id) != {event["event_id"] for event in events}:
        raise RuntimeError("Stage 08 event IDs do not match Stage 07.")
    for event in events:
        old = original_event_by_id[event["event_id"]]
        if any(event[key] != old[key] for key in ("source_evidence_ids", "reference_geometry", "target_geometry")):
            raise RuntimeError(f"Stage 08 changed existing geometry or sources: {event['event_id']}")
    if {r["event_ids"][0] for r in region_data} != {e["event_id"] for e in events}:
        raise RuntimeError("Stage 08 review region IDs do not cover the original events.")

    original_evidence_digest, original_event_digest = digest(evidence), digest(events)
    on_start = time.perf_counter()
    interpreted = interpret_events(events, evidence, ontology, prior_decisions=tuple(prior_decisions))
    on_seconds = time.perf_counter() - on_start
    off_start = time.perf_counter()
    disabled = Ontology(False, {"status": "DISABLED", "error": "ONTOLOGY_DISABLED_FOR_COMPARISON"})
    without = interpret_events(events, evidence, disabled, prior_decisions=tuple(prior_decisions))
    off_seconds = time.perf_counter() - off_start
    if digest(evidence) != original_evidence_digest or digest(events) != original_event_digest:
        raise RuntimeError("Semantic interpretation mutated original inputs.")
    if len(interpreted) != len(events) or [r["event_id"] for r in interpreted] != [e["event_id"] for e in events]:
        raise RuntimeError("Event interpretation coverage or ordering changed.")
    observation_ids = {oid for item in evidence for oid in item["source_observation_ids"]}
    for event, result in zip(events, interpreted):
        if (result["original_verification_status"] != event["verification_status"] or
                not set(event["source_evidence_ids"]) <= set(result["source_evidence_ids"]) or
                not set(result["source_evidence_ids"]) <= set(original_by_id) or
                not set(result["source_observation_ids"]) <= observation_ids or
                not result["description_ko"]):
            raise RuntimeError(f"Semantic source or status preservation failed: {event['event_id']}")
    after_hashes = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    if before_hashes != after_hashes:
        raise RuntimeError("Read-only Stage 07/08 or ontology files changed.")
    result_by_id = {record["event_id"]: record for record in interpreted}
    all_rules = [{"event_id": record["event_id"], **trace}
                 for record in interpreted for trace in record["rule_trace"]]
    with_candidates = [r for r in interpreted if any(
        b.get("mapping_status") == "CANDIDATE" for b in r["ontology_bindings"])]
    changed_description = [a["event_id"] for a, b in zip(interpreted, without)
                           if a["description_ko"] != b["description_ko"]]
    changed_ids = set(changed_description)
    contribution = [{
        "event_id": a["event_id"], "ontology_status": a["ontology_status"],
        "with_ontology": a["description_ko"], "without_ontology": b["description_ko"],
        "ontology_candidate_bindings": [x for x in a["ontology_bindings"] if x.get("mapping_status") == "CANDIDATE"],
        "rule_trace": a["rule_trace"],
    } for a, b in zip(interpreted, without) if a["event_id"] in changed_ids]
    applied = sum(row["status"] == "APPLIED" for row in all_rules)
    stage_status = "PASS" if ontology.available and applied and with_candidates else "PARTIAL"
    preservation = {
        "baseline": baseline, "frozen_sha256_before": before_hashes, "frozen_sha256_after": after_hashes,
        "events_before_digest": original_event_digest, "events_after_digest": digest(events),
        "evidence_before_digest": original_evidence_digest, "evidence_after_digest": digest(evidence),
        "evidence_count": len(evidence), "live_regenerated_evidence_count": len(live_by_id),
        "replayed_reobservation_count": len(evidence) - len(live_by_id),
        "events": len(events), "semantic_records": len(interpreted), "review_regions": len(region_data),
        "original_verification_statuses": frequencies(events, "verification_status"),
        "semantic_copy_verification_statuses": frequencies(interpreted, "original_verification_status"),
        "event_geometry_and_sources_match_stage07": True, "input_mutated": False,
        "suppressed_original_evidence_count": sum(e["source_algorithm"] == "R_SUPPRESSED" for e in evidence),
        "suppressed_promoted": 0, "event_order_changed": False,
        "prior_ocr_model_weights_and_full_config_identity": "NOT_VERIFIABLE",
    }
    summary = {
        "stage_status": stage_status, "event_count": len(events), "descriptions": len(interpreted),
        "interpretation_status_counts": frequencies(interpreted, "interpretation_status"),
        "ontology_status_counts": frequencies(interpreted, "ontology_status"),
        "semantic_change_type_counts": frequencies(interpreted, "semantic_change_type"),
        "verification_status_counts": frequencies(interpreted, "original_verification_status"),
        "ontology_candidate_event_count": len(with_candidates),
        "ontology_changed_description_count": len(changed_description),
        "fallback_no_ontology_candidates": len(interpreted) - len(with_candidates),
        "rule_call_count": len(all_rules),
        "rule_signature_counts": frequencies(all_rules, "signature"),
        "rule_decision_counts": frequencies(all_rules, "status"),
        "recognition_conflict_event_count": sum("READING_CONFLICT" in r["reason_codes"] for r in interpreted),
        "unverified_identity_event_count": sum("IDENTITY_NOT_VERIFIED" in r["reason_codes"] for r in interpreted),
        "reason_counts": dict(sorted(collections.Counter(
            reason for record in interpreted for reason in record["reason_codes"]).items())),
        "specific_semantic_change_count": sum(r["semantic_change_type"] != "UNKNOWN_CHANGE" for r in interpreted),
        "general_fallback_count": sum(r["interpretation_status"] == "UNAVAILABLE" for r in interpreted),
        "ocr_replay": "STAGE07_PPOCR_V5_V6; PRIOR_WEIGHT_HASH_NOT_AVAILABLE",
        "new_ocr_calls": 0, "ontology_load_seconds": ontology_seconds,
        "ontology_on_interpretation_seconds": on_seconds, "ontology_off_interpretation_seconds": off_seconds,
        "pdf_fusion_seconds_excluding_load_and_raster": pdf_fusion_seconds,
        "elapsed_seconds_to_automatic_outputs": time.perf_counter() - started,
        "peak_process_working_set_bytes": memory_peak(),
        "accuracy_metrics": "NOT_EVALUATED",
    }
    save("semantic_interpretations.json", {"records": interpreted})
    save("interpretation_summary.json", summary)
    save("ontology_inventory.json", ontology.inventory)
    save("ontology_grounding.json", {"records": [{
        "event_id": r["event_id"], "ontology_status": r["ontology_status"],
        "ontology_bindings": r["ontology_bindings"], "before_semantic_state": r["before_semantic_state"],
        "after_semantic_state": r["after_semantic_state"], "semantic_relations": r["semantic_relations"],
        "reason_codes": r["reason_codes"]} for r in interpreted]})
    save("ontology_rule_trace.json", {"rule_calls": all_rules, "summary": summary["rule_decision_counts"]})
    save("ontology_contribution_report.json", {
        "comparison": "SAME_OBSERVATIONS_AND_EVENTS_WITH_ONTOLOGY_ENABLED_VS_EXPLICITLY_DISABLED",
        "candidate_event_count": len(with_candidates), "changed_description_event_count": len(changed_description),
        "records": contribution,
        "fallback_examples": [{"event_id": r["event_id"], "ontology_status": r["ontology_status"],
                               "reason_codes": r["reason_codes"], "description_ko": r["description_ko"]}
                              for r in interpreted if r["ontology_status"] in ("UNMAPPED", "UNAVAILABLE")][:10],
        "warning": "CANDIDATE_CONCEPTS_ARE_NOT_PHYSICAL_OBJECTS_OR_DETECTION_ACCURACY"})
    save("preservation_report.json", preservation)

    # The existing approximate GT windows are only accessed after the automated output is saved.
    cases = read(GT)["cases"]
    old_cases = {case["gt_number"]: case for case in read(paths[7])["cases"]}
    posthoc = []
    for case in cases:
        prior = old_cases[case["gt_number"]]
        overlapping = [result_by_id[eid] for eid in prior["event_ids_with_window_overlap"]]
        posthoc.append({
            "gt_number": case["gt_number"], "target_review_window": case["target_review_window"],
            "target_review_window_fraction_in_requested_roi": case["target_review_window_fraction_in_requested_roi"],
            "event_count_in_approximate_window": len(overlapping),
            "interpretations_in_window": [{"event_id": r["event_id"],
                                            "status": r["interpretation_status"],
                                            "ontology_status": r["ontology_status"],
                                            "description_ko": r["description_ko"]} for r in overlapping],
            "actual_event_match": "NOT_EVALUATED",
            "note": "APPROXIMATE_WINDOW_OVERLAP_DOES_NOT_VERIFY_EVENT_IDENTITY",
        })
    save("posthoc_case_review.json", {"cases": posthoc, "metrics": "NOT_EVALUATED",
                                      "limitations": "#4/#8 uncertain; #12 partial ROI"})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
