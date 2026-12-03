"""OCR-independent physical review using existing Stage 08 verification."""

from collections import Counter
from copy import deepcopy

from floorplan_change.change_verification import assess_change, assess_sameness, stable_key


def assess_physical(item, physical, *, review=None):
    """Assess one physical observation without requiring OCR or entity identity.

    Automatic residuals remain uncertain. A positive conclusion requires the
    existing traceable visual-review contract plus the comparison safeguards.
    """
    if physical["source_evidence_id"] != item["evidence_id"]:
        raise ValueError("Physical observation belongs to another evidence item.")
    if physical["status"] == "NOT_COMPARABLE":
        return {"status": "NOT_COMPARABLE", "change_type": "UNKNOWN_CHANGE",
                "physical_status": "NOT_COMPARABLE", "object_identity": "NOT_ASSESSED",
                "recognition_status": physical.get("recognition_status", "NOT_REQUIRED"),
                "reason_codes": ["INCOMPLETE_COMPARABLE_AREA"]}
    if physical["status"] != "COMPLETED":
        raise ValueError("Physical observation was not completed.")
    if review is not None:
        for key in ("stable_spatial_correspondence", "artifacts_excluded"):
            if review.get(key) is not True:
                raise ValueError(f"Physical confirmation requires {key}.")
        if review.get("finding") == "VISIBLE_CHANGE" and review.get("candidate_change_verified") is not True:
            raise ValueError("Physical confirmation requires candidate_change_verified.")
        for key in ("reference_crop", "target_crop", "comparison_mask"):
            if not physical.get(key) or review.get(key) != physical[key]:
                raise ValueError(f"Visual review must identify the actual {key}.")
    sameness = assess_sameness(item, review if review and review.get("finding") == "SAME_OBSERVED_ATTRIBUTE"
                              else None)
    result = assess_change(item, sameness, local_result=physical, review=review)
    physical_status = ("NOT_COMPARABLE" if result["status"] == "NOT_COMPARABLE" else
                       "OBSERVED_UNVERIFIED" if review is None else "VISUALLY_VERIFIED")
    return {**result, "physical_status": physical_status,
            "object_identity": sameness["status"],
            "recognition_status": physical.get("recognition_status", "NOT_REQUIRED")}


def suppressed_hypothesis(item, assessment):
    """Promote only a separately verified suppressed physical change."""
    if item["source_algorithm"] != "R_SUPPRESSED":
        raise ValueError("Expected suppressed raster evidence.")
    if assessment["status"] != "CONFIRMED":
        return None
    review = assessment.get("review") or {}
    if (assessment.get("physical_status") != "VISUALLY_VERIFIED" or
            assessment.get("change_type") != "UNKNOWN_CHANGE" or
            review.get("method") != "MANUAL_REFERENCE_TARGET_VISUAL_REVIEW" or
            not review.get("reviewer") or not review.get("reason") or
            item["evidence_id"] not in review.get("source_evidence_ids", []) or
            any(review.get(key) is not True for key in
                ("candidate_change_verified", "stable_spatial_correspondence", "artifacts_excluded"))):
        raise ValueError("Suppressed evidence requires traceable physical verification.")
    return {"event_id": stable_key("minimum-exit-suppressed", item["evidence_id"]),
            "source_evidence_ids": [item["evidence_id"]],
            "source_observation_ids": list(item["source_observation_ids"]),
            "reference_geometry": deepcopy(item["reference_geometry"]),
            "target_geometry": deepcopy(item["target_geometry"]),
            "comparison_geometry": deepcopy(item["comparison_geometry"]),
            "verification_status": "CONFIRMED", "change_type": "UNKNOWN_CHANGE",
            "verification": deepcopy(assessment)}


def review_regions(events, by_id, assessments=None):
    """Keep distinct event hypotheses distinct, including their native geometries."""
    assessments = assessments or {}
    regions = []
    for event in events:
        ids = event["source_evidence_ids"]
        if not ids or any(identifier not in by_id for identifier in ids):
            raise ValueError("Event refers to missing evidence.")
        results = [assessments[i] for i in ids if i in assessments]
        display_status = (results[0]["status"] if len(results) == len(ids) and
                          len({result["status"] for result in results}) == 1 and
                          results[0]["status"] != "NOT_COMPARABLE"
                          else event["verification_status"])
        regions.append({
            "region_id": stable_key("review-region", event["event_id"]),
            "event_ids": [event["event_id"]],
            "source_evidence_ids": list(ids),
            "original_status": event["verification_status"],
            "display_status": display_status,
            "current_physical_assessments": deepcopy(results),
            "reference_geometry": deepcopy(event["reference_geometry"]),
            "target_geometry": deepcopy(event["target_geometry"]),
            "comparison_geometries": [deepcopy(by_id[i]["comparison_geometry"]) for i in ids],
            "related_event_ids_not_verified_duplicates": list(event.get("related_event_ids", [])),
            "display_group_is_not_event_merge": True,
        })
    return regions


def classify_blockers(events, by_id, selected_ids=(), coverage_by_id=None, prior_decisions=None):
    """Report known baseline barriers; reasons overlap and are not diagnoses."""
    selected = set(selected_ids)
    coverage_by_id = coverage_by_id or {}
    prior_decisions = prior_decisions or {}
    rows = []
    for event in events:
        reasons = {"AUTOMATIC_PHYSICAL_VERIFICATION_NOT_IMPLEMENTED_BASELINE",
                   "SAME_EVENT_MERGE_NOT_VERIFIED"}
        for identifier in event["source_evidence_ids"]:
            item = by_id[identifier]
            obs = item["observations"]
            if item["comparison_geometry"]["status"] == "UNAVAILABLE" or item["comparability"] == "NOT_COMPARABLE":
                reasons.add("COMPARABILITY_UNAVAILABLE")
            elif item["comparability"] != "COMPARABLE":
                reasons.add("COMPARABILITY_REVIEW_OR_UNKNOWN")
            if identifier in coverage_by_id and not coverage_by_id[identifier]:
                reasons.add("RASTER_COMPARABLE_MASK_INCOMPLETE")
            if item["source_algorithm"] == "T1":
                reasons.add("TEXT_CHANGE_BRANCH_REQUIRES_OCR_AND_IDENTITY")
                reasons.add("CROP_COMPLETENESS_UNKNOWN")
                if str(obs.get("text_relation", "")).startswith("UNMATCHED_"):
                    reasons.add("OPPOSITE_OCR_NOT_OBSERVED")
                link = obs.get("correspondence")
                if link:
                    reasons.add("CORRESPONDENCE_NOT_VERIFIED")
                    if link.get("status") in ("ONE_TO_MANY", "MANY_TO_ONE"):
                        reasons.add("COMPETING_CORRESPONDENCE")
                    elif link.get("status") != "ONE_TO_ONE":
                        reasons.add("SPATIAL_PAIR_AMBIGUOUS")
            else:
                reasons.add("ENTITY_IDENTITY_NOT_ASSESSED")
            if item["source_algorithm"] in ("R", "T2-A", "T2-B", "T2-C"):
                reasons.add("RESIDUAL_NOT_INDEPENDENT_PROOF")
            if identifier not in selected:
                reasons.add("CURRENT_LOCAL_CHECK_NOT_EXECUTED")
            for decision in prior_decisions.get(identifier, []):
                if decision.get("physical", {}).get("recognition_conflict"):
                    reasons.add("PRIOR_TASK05_07_RECOGNITION_CONFLICT")
                if not decision.get("before_text") or not decision.get("after_text"):
                    reasons.add("PRIOR_TASK05_07_READING_UNAVAILABLE")
        for decision in event.get("cooperative_decisions", []):
            context = decision.get("context") or {}
            if context.get("competing_candidate_ids") or context.get("all_spatial_competitors_including_same_text"):
                reasons.add("PRIOR_COMPETING_CANDIDATES")
            reobservation = decision.get("reobservation") or {}
            after = reobservation.get("after") or {}
            if after.get("reason") == "OCR_CONFLICT_REVIEW":
                reasons.add("PRIOR_RECOGNITION_CONFLICT")
            if "MISSING" in after.get("recognition_relations", []):
                reasons.add("PRIOR_RECOGNITION_MISSING")
        rows.append({"event_id": event["event_id"], "source_evidence_ids": list(event["source_evidence_ids"]),
                     "original_status": event["verification_status"], "reason_codes": sorted(reasons)})
    counts = Counter(reason for row in rows for reason in row["reason_codes"])
    return {"counting": "MULTIPLE_REASONS_PER_EVENT; NOT MUTUALLY EXCLUSIVE",
            "total_events": len(rows), "reason_counts": dict(sorted(counts.items())), "events": rows}
