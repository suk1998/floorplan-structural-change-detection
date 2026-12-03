"""Reconstruct bounded correspondence and verify change without mutating sources."""

import hashlib
import json
from copy import deepcopy

from floorplan_change.cooperative_observation import spatial_overlap


def stable_id(prefix, payload):
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return prefix + hashlib.sha256(encoded).hexdigest()[:20]


def reconstruct(seed, readings, opposite_candidates, context, *, coverage_complete):
    """Create a candidate from real readings, without treating its crop as a detection."""
    valid = [r for r in readings if r["status"] in ("COMPLETED", "CACHED") and r.get("raw_text")]
    sides = {role: [r for r in valid if r["role"] == role] for role in ("REFERENCE", "TARGET")}
    competing = [c for c in opposite_candidates if spatial_overlap(seed["comparison_bbox"], c["comparison_bbox"])]
    previous = seed["previous_status"]
    if not coverage_complete or context["status"] == "NOT_COMPARABLE":
        status, reason = "NOT_COMPARABLE", "INCOMPLETE_COMPARISON_COVERAGE"
    elif not sides["REFERENCE"] or not sides["TARGET"]:
        status, reason = "UNMATCHED", "NO_USABLE_READING_ON_BOTH_SIDES"
    else:
        # A detector polygon can establish position; a recognition input cannot.
        observed_opposite = [c for c in competing if c["geometry_status"] == "OBSERVED"]
        supported_context = (context["context_coverage_fraction"] >= .95 and
                             context["reference_ink_pixels"] >= 40 and
                             context["target_ink_pixels"] >= 40 and
                             context["symmetric_1px_ink_agreement"] is not None and
                             context["symmetric_1px_ink_agreement"] >= .95)
        if (len(competing) == len(observed_opposite) == 1 and supported_context and
                not seed.get("reverse_competitor_ids") and seed.get("observed_seed") and
                observed_opposite[0].get("reading_supports_candidate")):
            status, reason = "SAME_ENTITY_SUPPORTED", "UNIQUE_OBSERVED_CANDIDATE_WITH_STABLE_CONTEXT"
        else:
            status, reason = "AMBIGUOUS", "PROJECTED_OR_COMPETING_OR_WEAK_CONTEXT"
    payload = {"seed_id": seed["evidence_id"], "reading_ids": sorted(r["observation_id"] for r in valid),
               "opposite_candidate_ids": sorted(c["observation_id"] for c in competing)}
    return {"correspondence_id": stable_id("corr08-6:", payload), **payload,
            "previous_status": previous, "status": status, "reason": reason,
            "observation_unit": "TEXT_REGION_CANDIDATE", "context": context,
            "opposite_candidates": competing, "reverse_competitor_ids": seed.get("reverse_competitor_ids", []),
            "recognition_crop_is_not_detection": True}


def physical_change_support(coverage_complete, counts, *, same_observed_region):
    """Conservative localized two-sided stroke signal, not independent votes."""
    pixel = counts.get("T2_A", {})
    supported = (coverage_complete and same_observed_region and
                 pixel.get("added", 0) >= 3 and pixel.get("removed", 0) >= 3)
    return {"coverage_complete": coverage_complete, "counts": counts,
            "localized_change_supported": supported,
            "same_observed_region": same_observed_region,
            "method": "T2_A_1PX_TOLERANCE_MIN_3_ADDED_AND_REMOVED",
            "limitation": "HEURISTIC_RESIDUAL_NOT_INDEPENDENT_OF_RENDER_AND_ALIGNMENT"}


def verify_change(correspondence, before, after, physical):
    """Require supported identity, usable text, full coverage and localized physical change."""
    if correspondence["status"] == "NOT_COMPARABLE" or not physical["coverage_complete"]:
        return {"status": "NOT_COMPARABLE", "change_type": "UNKNOWN_CHANGE",
                "reasons": ["INCOMPLETE_COVERAGE"]}
    if correspondence["status"] != "SAME_ENTITY_SUPPORTED":
        return {"status": "REVIEW", "change_type": "UNKNOWN_CHANGE",
                "reasons": ["IDENTITY_NOT_SUPPORTED"]}
    if not before or not after or physical.get("recognition_conflict", False):
        return {"status": "REVIEW", "change_type": "UNKNOWN_CHANGE",
                "reasons": ["READING_MISSING_OR_CONFLICTING"]}
    if before != after and physical["localized_change_supported"]:
        return {"status": "CONFIRMED", "change_type": "TEXT_CHANGED",
                "reasons": ["SUPPORTED_IDENTITY", "DIFFERING_READINGS", "LOCALIZED_PHYSICAL_CHANGE"]}
    if before == after and physical.get("exact_visible_equality") and physical.get("attribute_complete"):
        return {"status": "EXCLUDED", "change_type": "UNKNOWN_CHANGE",
                "reasons": ["SAME_COMPLETE_VISIBLE_ATTRIBUTE"]}
    return {"status": "REVIEW", "change_type": "UNKNOWN_CHANGE",
            "reasons": ["INSUFFICIENT_PHYSICAL_OR_ATTRIBUTE_EVIDENCE"]}


def consolidate_verified(events):
    """Merge only explicitly verified identical change units, without spatial chaining."""
    groups, output = {}, []
    for event in sorted(events, key=lambda x: x["event_id"]):
        proof = event.get("same_unit_proof")
        if (event.get("verification_status") != "CONFIRMED" or not proof or
                not proof.get("verified") or not all(proof.get(k) for k in
                    ("reference_observation_id", "target_observation_id", "attribute", "physical_change_id"))):
            output.append(deepcopy(event))
            continue
        key = tuple(proof[k] for k in ("reference_observation_id", "target_observation_id",
                                       "attribute", "physical_change_id"))
        groups.setdefault(key, []).append(event)
    for group in groups.values():
        result = deepcopy(group[0])
        result["source_event_ids"] = sorted({i for e in group for i in e.get("source_event_ids", [e["event_id"]])})
        result["source_evidence_ids"] = sorted({i for e in group for i in e["source_evidence_ids"]})
        if len(group) > 1:
            for key in ("reference_geometry", "target_geometry"):
                if all(key in event for event in group):
                    result[key] = [deepcopy(geo) for event in group for geo in event[key]]
            result["consolidation_reason"] = "VERIFIED_SAME_PAIRED_OBSERVATIONS_ATTRIBUTE_AND_PHYSICAL_CHANGE"
        output.append(result)
    return sorted(output, key=lambda x: x["event_id"])
