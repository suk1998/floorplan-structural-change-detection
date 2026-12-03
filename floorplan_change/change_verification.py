"""Conservative verification of Stage 07 evidence without changing its sources."""

from collections import defaultdict
from copy import deepcopy
import hashlib
import json

from floorplan_change.evidence_fusion import validate_evidence


ALGORITHMS = {"R", "R_SUPPRESSED", "ppocrv5", "ppocrv6", "T1",
              "T2-A", "T2-B", "T2-C", "V3", "PP_REOBSERVATION",
              "L", "G0", "G1", "V1"}


def integrity_check(evidence, events, *, reference, target, transform_id, inverse_transform_id=None,
                    native_observation_ids=()):
    """Reject mixed sources, unknown lineage and unsupported inference engines."""
    by_id = {}
    for item in evidence:
        validate_evidence(item)
        identifier = item["evidence_id"]
        if identifier in by_id:
            raise ValueError(f"Duplicate evidence ID: {identifier}")
        if item["source_algorithm"] not in ALGORITHMS:
            raise ValueError(f"Unsupported evidence algorithm: {item['source_algorithm']}")
        if (item["reference_frame_id"], item["target_frame_id"], item["transform_id"]) != (
                reference.frame_id, target.frame_id, transform_id):
            raise ValueError(f"Frame or transform mismatch: {identifier}")
        if (item["comparison_geometry"]["status"] == "PROJECTED" and
                item["comparison_geometry"]["transform_id"] != transform_id):
            raise ValueError(f"Comparison projection mismatch: {identifier}")
        if (inverse_transform_id is not None and item["reference_geometry"]["status"] == "PROJECTED" and
                item["reference_geometry"]["transform_id"] != inverse_transform_id):
            raise ValueError(f"Reference projection mismatch: {identifier}")
        lineage = item["lineage"]
        if (lineage.get("reference_source_sha256"), lineage.get("target_source_sha256")) != (
                reference.source_sha256, target.source_sha256):
            raise ValueError(f"Source identity mismatch: {identifier}")
        if not item["source_observation_ids"] or (
                lineage.get("source_observation_ids") != item["source_observation_ids"]):
            raise ValueError(f"Missing or inconsistent lineage: {identifier}")
        obs = item["observations"]
        if any(engine not in ("ppocrv5", "ppocrv6") for engine in obs.get("source_engines", [])):
            raise ValueError(f"Unsupported derived OCR lineage: {identifier}")
        if obs.get("engine", "ppocrv5") not in ("ppocrv5", "ppocrv6"):
            raise ValueError(f"Unsupported reobservation engine: {identifier}")
        if (item["source_algorithm"] == "PP_REOBSERVATION" and
                obs.get("input_role") not in ("REFERENCE_ALIGNED", "TARGET")):
            raise ValueError(f"Invalid reobservation frame role: {identifier}")
        raw = obs.get("raw_observation", {})
        if raw and raw.get("engine_id") not in ("ppocrv5", "ppocrv6"):
            raise ValueError(f"Unsupported raw OCR lineage: {identifier}")
        by_id[identifier] = item
    raw_ids = set()
    for item in evidence:
        if item["source_algorithm"] not in ("ppocrv5", "ppocrv6"):
            continue
        raw = item["observations"].get("raw_observation", {})
        if (raw.get("engine_id") != item["source_algorithm"] or
                raw.get("observation_id") not in item["source_observation_ids"]):
            raise ValueError(f"OCR observation identity mismatch: {item['evidence_id']}")
        raw_ids.add(raw["observation_id"])
    native_ids = set(native_observation_ids)
    for item in evidence:
        algorithm = item["source_algorithm"]
        source_ids = set(item["source_observation_ids"])
        if algorithm in ("T1", "T2-A", "T2-B", "T2-C") and not source_ids <= raw_ids:
            raise ValueError(f"Unknown OCR source lineage: {item['evidence_id']}")
        if algorithm == "V3" and not source_ids <= (raw_ids | native_ids):
            raise ValueError(f"Unknown native/OCR source lineage: {item['evidence_id']}")
        if algorithm == "PP_REOBSERVATION" and any(
                source not in by_id or by_id[source]["source_algorithm"] != "T1" for source in source_ids):
            raise ValueError(f"Unknown reobservation source: {item['evidence_id']}")
    event_ids = set()
    referenced = set()
    for event in events:
        if event["event_id"] in event_ids:
            raise ValueError("Duplicate event ID")
        event_ids.add(event["event_id"])
        ids = event["source_evidence_ids"]
        if not ids or any(i not in by_id or not by_id[i]["event_eligible"] for i in ids):
            raise ValueError(f"Invalid event sources: {event['event_id']}")
        if referenced.intersection(ids):
            raise ValueError("Evidence cannot belong to multiple Stage 07 events")
        referenced.update(ids)
    if referenced != {i for i, v in by_id.items() if v["event_eligible"]}:
        raise ValueError("Stage 07 event evidence coverage is incomplete")
    return by_id


def _validate_review(item, review):
    if (review.get("method") != "MANUAL_REFERENCE_TARGET_VISUAL_REVIEW" or
            not review.get("reviewer") or not review.get("reason") or
            item["evidence_id"] not in review.get("source_evidence_ids", [])):
        raise ValueError("An explicit traceable visual review is required.")


def assess_sameness(item, review=None):
    """Treat spatial one-to-one pairing as a hypothesis, never as proof."""
    if item["comparison_geometry"]["status"] == "UNAVAILABLE" or item["comparability"] == "NOT_COMPARABLE":
        return {"status": "NOT_COMPARABLE", "reason_codes": ["NO_COMPARABLE_GEOMETRY"]}
    if review is not None:
        _validate_review(item, review)
        if review.get("entity_status") not in ("SAME_ENTITY_SUPPORTED", "DIFFERENT_ENTITY_SUPPORTED",
                                                "AMBIGUOUS", "UNMATCHED"):
            raise ValueError("Invalid reviewed entity status")
        return {"status": review["entity_status"], "reason_codes": ["MANUAL_VISUAL_REVIEW"],
                "review": deepcopy(review)}
    obs = item["observations"]
    link = obs.get("correspondence")
    if link:
        return {"status": "AMBIGUOUS", "reason_codes": [
            "SPATIAL_PAIR_" + link["status"], "SPATIAL_MATCH_NOT_ENTITY_PROOF"],
                "reference_observation_id": link["reference_id"],
                "target_observation_id": link["target_id"]}
    if str(obs.get("text_relation", "")).startswith("UNMATCHED_"):
        return {"status": "UNMATCHED", "reason_codes": ["OPPOSITE_OCR_NOT_OBSERVED"]}
    return {"status": "AMBIGUOUS", "reason_codes": ["IDENTITY_NOT_ESTABLISHED"]}


def assess_change(item, sameness, local_result=None, review=None, recognition_context=()):
    """An uncertain OCR or image residual can only support review."""
    if sameness["status"] == "NOT_COMPARABLE":
        return {"status": "NOT_COMPARABLE", "change_type": "UNKNOWN_CHANGE",
                "reason_codes": ["NO_COMPARABLE_GEOMETRY"]}
    if review is not None:
        _validate_review(item, review)
        if review.get("finding") == "VISIBLE_CHANGE":
            if review.get("candidate_change_verified") is not True:
                raise ValueError("Confirmation requires a verified change in this candidate.")
            return {"status": "CONFIRMED", "change_type": "UNKNOWN_CHANGE",
                    "reason_codes": ["MANUAL_VISUAL_CHANGE_VERIFIED"], "review": deepcopy(review)}
        if review.get("finding") == "SAME_OBSERVED_ATTRIBUTE":
            if sameness["status"] != "SAME_ENTITY_SUPPORTED":
                raise ValueError("Exclusion requires positive same-entity evidence.")
            if (not review.get("observed_attribute") or
                    review.get("attribute_matches_candidate") is not True or
                    review.get("comparison_complete") is not True):
                raise ValueError("Exclusion requires a specific unchanged attribute.")
            return {"status": "EXCLUDED", "change_type": "UNKNOWN_CHANGE",
                    "reason_codes": ["MANUAL_SAME_ATTRIBUTE_VERIFIED"], "review": deepcopy(review)}
        raise ValueError("Unsupported manual review finding")
    reasons = ["CHANGE_NOT_INDEPENDENTLY_VERIFIED"]
    if item["source_algorithm"] == "R_SUPPRESSED":
        reasons.append("SMALL_RASTER_REGION_PRESERVED")
    if local_result is not None:
        if local_result["status"] == "COMPLETED":
            reasons.append("LOCAL_RESIDUAL_PRESENT" if local_result["residual_pixels"]
                           else "NO_LOCAL_RESIDUAL_NOT_PROOF_OF_NO_CHANGE")
        else:
            reasons.append("REOBSERVATION_" + local_result["status"])
    recognition = []
    for rec in recognition_context:
        side = "before" if rec["input_role"] == "REFERENCE_ALIGNED" else "after"
        observed = item["observations"].get(side)
        text = rec["raw_text"]
        relation = ("UNAVAILABLE" if not text or not observed else
                    "AGREES" if text == observed else "CONFLICTS")
        recognition.append({**rec, "source_side": side, "relation": relation})
        if relation != "UNAVAILABLE":
            reasons.append("CROP_RECOGNITION_" + relation + "_NOT_GROUND_TRUTH")
    return {"status": "REVIEW", "change_type": "UNKNOWN_CHANGE", "reason_codes": sorted(set(reasons)),
            "recognition_context": recognition}


def select_reobservations(evidence, *, per_category):
    """Deterministic category-balanced selection, independent of GT."""
    if not isinstance(per_category, int) or isinstance(per_category, bool) or per_category < 0:
        raise ValueError("per_category must be a nonnegative integer")
    groups = defaultdict(list)
    text_visual = [item for item in evidence
                   if item["source_algorithm"] in ("T1", "T2-A", "T2-B", "T2-C", "V3") and
                   item["comparison_geometry"]["status"] != "UNAVAILABLE"]
    for item in evidence:
        if item["comparison_geometry"]["status"] == "UNAVAILABLE":
            continue
        algorithm = item["source_algorithm"]
        if algorithm == "R_SUPPRESSED":
            category = "SMALL_SUPPRESSED"
        elif algorithm == "T1" and "correspondence" in item["observations"]:
            category = "AMBIGUOUS_CORRESPONDENCE"
        elif algorithm == "T1" and str(item["observations"].get("text_relation", "")).startswith("UNMATCHED_"):
            category = "UNMATCHED_TEXT"
        else:
            continue
        neighbors = []
        if category == "SMALL_SUPPRESSED":
            a = item["comparison_geometry"]["bbox"]
            for other in text_visual:
                b = other["comparison_geometry"]["bbox"]
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    neighbors.append(other["evidence_id"])
        link = item["observations"].get("correspondence", {})
        priority = (bool(neighbors) if category == "SMALL_SUPPRESSED" else
                    link.get("status") != "ONE_TO_ONE" if category == "AMBIGUOUS_CORRESPONDENCE" else False)
        groups[category].append((item, sorted(neighbors), priority))
    selected, unselected = [], []
    for category in sorted(groups):
        items = sorted(groups[category], key=lambda entry: (not entry[2], entry[0]["evidence_id"]))
        for index, (item, neighbors, priority) in enumerate(items):
            row = {"evidence_id": item["evidence_id"], "category": category,
                   "priority_reason": ("NEAR_TEXT_VISUAL_EVIDENCE_NOT_EVENT_IDENTITY" if neighbors else
                                       "MULTIPLE_POSSIBLE_CORRESPONDENCES" if priority else
                                       "CATEGORY_ONLY"),
                   "nearby_evidence_ids_not_verified_correspondence": neighbors}
            if index < per_category:
                selected.append(row)
            else:
                unselected.append({**row, "status": "NOT_PROCESSED_LIMIT"})
    return selected, unselected


def consolidate(events, evidence_by_id):
    """Merge only repeated T1 records with the same exact observation pair and state."""
    by_key = defaultdict(list)
    singles = []
    for event in events:
        if len(event["source_evidence_ids"]) != 1:
            singles.append([event])
            continue
        item = evidence_by_id[event["source_evidence_ids"][0]]
        obs = item["observations"]
        pair = obs.get("correspondence")
        if item["source_algorithm"] != "T1" or not pair or not obs.get("before") or not obs.get("after"):
            singles.append([event])
            continue
        key = (pair["reference_id"], pair["target_id"], obs["before"], obs["after"])
        by_key[key].append(event)
    groups = singles + list(by_key.values())
    output, mapping = [], {}
    for group in sorted(groups, key=lambda group: min(e["event_id"] for e in group)):
        ids = sorted(event["event_id"] for event in group)
        representative = ids[0]
        for identifier in ids:
            mapping[identifier] = representative
        merged = deepcopy(next(e for e in group if e["event_id"] == representative))
        merged["source_event_ids"] = ids
        merged["source_evidence_ids"] = sorted({i for event in group for i in event["source_evidence_ids"]})
        merged["reference_geometry"] = [geo for event in group for geo in event["reference_geometry"]]
        merged["target_geometry"] = [geo for event in group for geo in event["target_geometry"]]
        output.append(merged)
    for event in output:
        event["related_event_ids"] = sorted({mapping[other] for source in events
                                              if source["event_id"] in event["source_event_ids"]
                                              for other in source["related_event_ids"]
                                              if other in mapping and mapping[other] != event["event_id"]})
    return output, mapping


def verify_events(events, assessments):
    """Keep conflicted and partially unreviewed groups in review."""
    result = []
    for source in events:
        event = deepcopy(source)
        values = [assessments[eid] for eid in event["source_evidence_ids"]]
        statuses = {value["status"] for value in values}
        if "CONFIRMED" in statuses and "EXCLUDED" not in statuses:
            status = "CONFIRMED"
        elif statuses == {"EXCLUDED"}:
            status = "EXCLUDED"
        elif statuses == {"NOT_COMPARABLE"}:
            status = "NOT_COMPARABLE"
        else:
            status = "REVIEW"
        event["verification_status"] = status
        event["verification_reason_codes"] = sorted({
            reason for value in values for reason in value["reason_codes"]})
        result.append(event)
    return result


def stable_key(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
