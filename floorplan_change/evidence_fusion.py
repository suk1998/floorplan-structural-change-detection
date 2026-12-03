"""Conservative, opt-in fusion of independently produced change evidence."""

from copy import deepcopy
import hashlib
import json
import math


RELATIONS = {
    "UNIQUE", "CORROBORATING", "COMPLEMENTARY", "DUPLICATE",
    "POSSIBLE_DUPLICATE", "CONFLICT", "NOT_COMPARABLE",
}
CHANGE_TYPES = {
    "ADDED", "REMOVED", "MOVED", "GEOMETRY_CHANGED", "ATTRIBUTE_CHANGED",
    "TEXT_CHANGED", "NUMERIC_CHANGED", "SYMBOL_CHANGED", "RELATION_CHANGED",
    "UNKNOWN_CHANGE",
}


def _stable_id(prefix, parts):
    encoded = json.dumps(parts, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return prefix + hashlib.sha256(encoded).hexdigest()[:20]


def _validate_location(location, frame_id):
    if not isinstance(location, dict) or location.get("status") not in (
            "OBSERVED", "PROJECTED", "UNAVAILABLE"):
        raise ValueError("A location must have an explicit observation status.")
    if location.get("frame_id") != frame_id:
        raise ValueError("Location frame does not match the evidence frame.")
    box = location.get("bbox")
    if location["status"] == "UNAVAILABLE":
        if box is not None or not location.get("reason_codes"):
            raise ValueError("Unavailable locations need a reason and no geometry.")
        return
    if (not isinstance(box, (tuple, list)) or len(box) != 4 or
            not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box) or
            box[0] >= box[2] or box[1] >= box[3]):
        raise ValueError("Location requires a finite nonempty xyxy bbox.")
    if location.get("coordinate_id") != frame_id + ":native":
        raise ValueError("Location must be in the specified native frame.")
    if location["status"] == "PROJECTED" and not location.get("transform_id"):
        raise ValueError("Projected geometry requires its transform ID.")


def validate_evidence(item):
    required = ("evidence_id", "source_algorithm", "reference_frame_id", "target_frame_id",
                "reference_geometry", "target_geometry", "comparison_geometry", "transform_id",
                "observations", "coverage", "comparability", "source_observation_ids",
                "lineage", "uncertainty", "reason_codes", "event_eligible")
    if not isinstance(item, dict) or any(key not in item for key in required):
        raise ValueError("Evidence is missing required contract fields.")
    if not all(item[key] for key in ("evidence_id", "source_algorithm", "reference_frame_id",
                                     "target_frame_id", "transform_id")):
        raise ValueError("Evidence identifiers cannot be empty.")
    for role in ("reference", "target"):
        _validate_location(item[role + "_geometry"], item[role + "_frame_id"])
    comparison = item["comparison_geometry"]
    _validate_location(comparison, item["target_frame_id"])
    if not isinstance(item["source_observation_ids"], list) or not isinstance(item["lineage"], dict):
        raise ValueError("Evidence requires source IDs and lineage.")
    if not isinstance(item["event_eligible"], bool):
        raise ValueError("event_eligible must be boolean.")
    return item


def _overlap(a, b):
    return (a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3])


def possible_relationships(evidence):
    """Generate spatial hypotheses only; overlaps do not establish event identity."""
    items = sorted((item for item in evidence if item["event_eligible"] and
                    item["comparison_geometry"]["status"] != "UNAVAILABLE"),
                   key=lambda item: (item["comparison_geometry"]["bbox"][0], item["evidence_id"]))
    active = []
    relationships = []
    for item in items:
        box = item["comparison_geometry"]["bbox"]
        active = [other for other in active if other["comparison_geometry"]["bbox"][2] > box[0]]
        for other in active:
            if other["source_algorithm"] == item["source_algorithm"]:
                continue
            if _overlap(box, other["comparison_geometry"]["bbox"]):
                ids = sorted((item["evidence_id"], other["evidence_id"]))
                relationships.append({"relationship_id": _stable_id("relation:", ids),
                                      "evidence_ids": ids, "relation": "POSSIBLE_DUPLICATE",
                                      "reason_codes": ["BBOX_OVERLAP_NOT_EVENT_IDENTITY"]})
        active.append(item)
    return sorted(relationships, key=lambda x: x["relationship_id"])


def fuse_evidence(evidence, relationships=()):
    """Preserve every source item; merge only explicitly justified duplicate links."""
    items = [deepcopy(validate_evidence(item)) for item in evidence]
    ids = [item["evidence_id"] for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("Evidence IDs must be unique.")
    if len({(item["reference_frame_id"], item["target_frame_id"], item["transform_id"])
            for item in items}) > 1:
        raise ValueError("Evidence from different frame pairs or transforms cannot be fused.")
    by_id = {item["evidence_id"]: item for item in items}
    pairs = []
    parent = {key: key for key in ids}

    def find(key):
        while parent[key] != key:
            key = parent[key]
        return key

    for relation in relationships:
        relation = deepcopy(relation)
        if relation.get("relation") not in RELATIONS:
            raise ValueError("Unknown evidence relation.")
        members = relation.get("evidence_ids")
        expected_length = 1 if relation["relation"] == "UNIQUE" else 2
        if (not isinstance(members, list) or len(members) != expected_length or
                len(set(members)) != len(members) or any(key not in by_id for key in members)):
            raise ValueError("Relationship must identify existing, distinct evidence items.")
        if not relation.get("reason_codes"):
            raise ValueError("Relationship requires a reason.")
        if relation["relation"] == "DUPLICATE":
            if relation.get("identity_status") != "VERIFIED_SAME_EVENT":
                raise ValueError("Duplicate merge requires explicit verified event identity.")
            if not all(by_id[key]["event_eligible"] for key in members):
                raise ValueError("Non-event evidence cannot be merged into an event.")
            a, b = map(find, members)
            parent[max(a, b)] = min(a, b)
        pairs.append(relation)

    groups = {}
    for key in sorted(ids):
        if by_id[key]["event_eligible"]:
            groups.setdefault(find(key), []).append(key)
    events = []
    mapping = {}
    for members in sorted(groups.values()):
        event_id = _stable_id("event:", members)
        for key in members:
            mapping[key] = event_id
        # A reviewed candidate alone does not establish a semantic event type.
        supported_types = set()
        for key in members:
            item = by_id[key]
            assessment = item.get("change_type_assessment")
            if assessment is None:
                continue
            kind = assessment.get("type")
            if kind not in CHANGE_TYPES:
                raise ValueError("Unknown change type.")
            if assessment.get("status") != "SUPPORTED":
                continue
            if not assessment.get("reason_codes"):
                raise ValueError("Supported type requires explicit evidence reasons.")
            if kind == "RELATION_CHANGED" and not assessment.get("observed_relation_ids"):
                raise ValueError("RELATION_CHANGED requires observed relationships.")
            if kind in {"MOVED", "GEOMETRY_CHANGED", "ATTRIBUTE_CHANGED", "TEXT_CHANGED",
                        "NUMERIC_CHANGED", "SYMBOL_CHANGED"}:
                if assessment.get("object_correspondence") != "VERIFIED_SAME_OBJECT":
                    raise ValueError(f"{kind} requires verified object correspondence.")
                if item["observations"].get("before") is None or item["observations"].get("after") is None:
                    raise ValueError(f"{kind} requires before and after observations.")
                if kind == "MOVED" and any(item[role + "_geometry"]["status"] != "OBSERVED"
                                           for role in ("reference", "target")):
                    raise ValueError("MOVED requires observed locations in both frames.")
            if kind in {"ADDED", "REMOVED"}:
                side = "after" if kind == "ADDED" else "before"
                if (item["observations"].get(side) is None or
                        assessment.get("opposite_coverage_status") != "COMPLETE_COMPARABLE"):
                    raise ValueError(f"{kind} requires an observation and complete opposite coverage.")
            supported_types.add(kind)
        change_type = next(iter(supported_types)) if len(supported_types) == 1 else "UNKNOWN_CHANGE"
        events.append({"event_id": event_id, "source_evidence_ids": members,
                       "reference_geometry": [by_id[key]["reference_geometry"] for key in members],
                       "target_geometry": [by_id[key]["target_geometry"] for key in members],
                       "before_state": [by_id[key]["observations"].get("before") for key in members
                                        if by_id[key]["observations"].get("before") is not None],
                       "after_state": [by_id[key]["observations"].get("after") for key in members
                                       if by_id[key]["observations"].get("after") is not None],
                       "change_type": change_type,
                       "correspondence_status": "UNVERIFIED",
                       "related_event_ids": [],
                       "uncertainty": ["Candidate evidence does not establish event identity or type."],
                       "provisional_status": "REVIEW"})
    event_by_id = {event["event_id"]: event for event in events}
    for relation in pairs:
        if relation["relation"] == "UNIQUE":
            continue
        a, b = (mapping.get(key) for key in relation["evidence_ids"])
        if a and b and a != b:
            event_by_id[a]["related_event_ids"].append(b)
            event_by_id[b]["related_event_ids"].append(a)
    for event in events:
        event["related_event_ids"] = sorted(set(event["related_event_ids"]))
    return {"evidence": items, "relationships": pairs, "events": events}


def bounded_reobserve(requests, observe, *, max_calls, cache=None):
    """Run bounded, keyed re-observation without modifying original evidence."""
    if isinstance(max_calls, bool) or not isinstance(max_calls, int) or max_calls < 0:
        raise ValueError("max_calls must be a nonnegative integer.")
    cache = {} if cache is None else cache
    records = []
    calls = 0
    for request in requests:
        key = request["cache_key"]
        if not key or not request.get("source_evidence_ids") or not request.get("reason_codes"):
            raise ValueError("Reobservation requires cache key, source evidence, and reason.")
        if key in cache:
            records.append({**request, "status": "CACHED", "result": deepcopy(cache[key])})
        elif calls >= max_calls:
            records.append({**request, "status": "NOT_PROCESSED_LIMIT", "result": None})
        else:
            calls += 1
            try:
                result = observe(request)
            except (RuntimeError, ValueError, OSError) as exc:
                records.append({**request, "status": "FAILED", "error": str(exc), "result": None})
            else:
                cache[key] = deepcopy(result)
                records.append({**request, "status": "COMPLETED", "result": deepcopy(result)})
    return {"records": records, "calls": calls, "max_calls": max_calls,
            "termination": "REQUESTS_EXHAUSTED_OR_CALL_LIMIT"}
