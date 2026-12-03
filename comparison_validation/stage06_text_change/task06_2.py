"""GT-independent Task 06-2 selection and recognition validity rules."""

import re
import unicodedata


def compact(value):
    return "".join(unicodedata.normalize("NFKC", value).split())


def classify_glm_output(text, generation_status):
    if generation_status != "EOS":
        return "INVALID_INCOMPLETE_GENERATION"
    stripped = text.strip()
    if not stripped:
        return "INVALID_EMPTY"
    if re.fullmatch(r"```(?:markdown|text)?\s*```", stripped, re.IGNORECASE):
        return "INVALID_EMPTY_MARKDOWN"
    if "```" in stripped or (stripped.startswith("{") and stripped.endswith("}")):
        return "UNVERIFIED_STRUCTURED_OUTPUT"
    if (re.match(r"(?i)^(?:the image|this image|the text (?:is|reads))\b", stripped) or
            re.match(r"^(?:이미지에는|그림에는|이미지에서|도면에는)", stripped)):
        return "UNVERIFIED_EXPLANATION"
    words = stripped.split()
    if len(words) >= 8 and len(set(words)) == 1:
        return "INVALID_REPETITION"
    flat = compact(stripped)
    if len(flat) >= 12:
        for size in range(1, min(32, len(flat) // 4) + 1):
            if len(flat) % size == 0 and flat == flat[:size] * (len(flat) // size):
                return "INVALID_REPETITION"
    return "OUTPUT_UNVERIFIED"


def texts(obj):
    return {compact(a["raw_text"]) for a in obj["recognition_alternatives"]
            if compact(a["raw_text"])}


def select_reobservation(objects, links):
    """Classify every object without filtering any links based on character type."""
    by_id = {obj["object_id"]: obj for obj in objects}
    peers = {oid: [] for oid in by_id}
    for link in links:
        peers[link["reference_id"]].append(link["target_id"])
        peers[link["target_id"]].append(link["reference_id"])
    result = []
    for obj in objects:
        oid = obj["object_id"]
        reasons = []
        if obj["comparison_status"] == "NOT_COMPARABLE":
            result.append({"object_id": oid, "reasons": ["OUTSIDE_COMPARABLE_AREA"],
                           "selection_status": "REOBSERVATION_NOT_COMPARABLE"})
            continue
        neighbors = peers[oid]
        own = texts(obj)
        if not neighbors:
            reasons.append("UNMATCHED")
        if len(neighbors) > 1 or any(len(peers[p]) > 1 for p in neighbors):
            reasons.append("SPLIT_MERGE_OR_AMBIGUOUS")
        if not own or any(not compact(a["raw_text"]) for a in obj["recognition_alternatives"]):
            reasons.append("EMPTY_OR_PARTIAL_RECOGNITION")
        if len(own) > 1:
            reasons.append("RECOGNITION_CONFLICT")
        for peer_id in neighbors:
            other = texts(by_id[peer_id])
            if not other or own != other or len(other) > 1:
                reasons.append("OPPOSITE_DISAGREEMENT_OR_PARTIAL")
        result.append({"object_id": oid, "reasons": sorted(set(reasons)),
                       "selection_status": "SELECTED" if reasons else "NO_REOBSERVATION_NEEDED",
                       "opposite_object_ids": neighbors})
    return result


def evidence_relation(*, comparable, ocr_difference, t2_positive, exact_same_pixels,
                      correspondence_unique):
    """Classify evidence without treating an undetected T2 change as a contradiction."""
    if not comparable:
        return "NOT_COMPARABLE"
    if ocr_difference and exact_same_pixels and correspondence_unique:
        return "CONFLICT"
    if ocr_difference and t2_positive:
        return "POSSIBLE_DUPLICATE"
    if ocr_difference:
        return "OCR_ONLY"
    if t2_positive:
        return "VISUAL_ONLY"
    return "NO_CHANGE_EVIDENCE"
