"""Bounded cooperative research without changing the existing fusion results."""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np

from comparison_validation.stage06_native_pdf.native_pdf import line_correspondences
from floorplan_change.cooperative_observation import bounds, context_measurement, spatial_overlap
from floorplan_change.cooperative_line_association import reconstruct_line_association
from floorplan_change.evidence_fusion import validate_evidence
from floorplan_change.lsd_change import pair_lsd_fragments


_CATEGORIES = ("TEXT_DIFFERENCE", "ONE_SIDE_MISSING", "CONFLICT", "PHYSICAL_WITHOUT_OCR")
_ROLES = ("REFERENCE", "TARGET")


class ObservationNotComparable(ValueError):
    """The requested crop lacks comparable source coverage."""


def _id(prefix, value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return prefix + hashlib.sha256(data.encode("utf-8")).hexdigest()[:20]


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CooperativeSettings:
    max_rounds: int = 2
    max_ocr_calls: int = 24
    max_calls_per_site: int = 4
    max_site_diameter: float = 128.0
    category_reservation: int = 6
    max_spatial_sites: int = 12

    def __post_init__(self):
        for name in ("max_rounds", "max_ocr_calls", "max_calls_per_site", "category_reservation",
                     "max_spatial_sites"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not math.isfinite(self.max_site_diameter) or self.max_site_diameter <= 0:
            raise ValueError("max_site_diameter must be positive and finite")


def _union(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def _diameter(box):
    return math.hypot(box[2] - box[0], box[3] - box[1])


def _box(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 4 or
            not all(isinstance(v, (int, float)) and math.isfinite(v) for v in value) or
            value[0] >= value[2] or value[1] >= value[3]):
        raise ValueError("A finite nonempty xyxy comparison bbox is required")
    return list(value)


def _validate_bundle(bundle):
    required = ("evidence", "events", "reference_frame_id", "target_frame_id", "transform_id",
                "source_hashes", "comparable_mask", "raw_added", "raw_removed",
                "retained_added", "retained_removed", "aligned_reference", "target_image")
    missing = [key for key in required if key not in bundle]
    if missing:
        raise ValueError(f"Missing bundle fields: {missing}")
    if not all(bundle[key] for key in ("reference_frame_id", "target_frame_id", "transform_id")):
        raise ValueError("Frame and transform identifiers are required")
    if not all(bundle["source_hashes"].get(role) for role in _ROLES):
        raise ValueError("Both source hashes are required")
    mask = bundle["comparable_mask"]
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError("Comparable mask must be a two-dimensional boolean array")
    for key in ("raw_added", "raw_removed", "retained_added", "retained_removed"):
        if not isinstance(bundle[key], np.ndarray) or bundle[key].shape != mask.shape:
            raise ValueError(f"{key} must have the comparable mask shape")
    for key in ("aligned_reference", "target_image"):
        image = bundle[key]
        if (not isinstance(image, np.ndarray) or image.shape != (*mask.shape, 3)
                or image.dtype != np.uint8):
            raise ValueError(f"{key} must be a comparable-frame uint8 BGR image")
    evidence = bundle["evidence"]
    if not isinstance(evidence, list) or not isinstance(bundle["events"], list):
        raise ValueError("Evidence and events must be lists")
    ids = set()
    for item in evidence:
        validate_evidence(item)
        if item["evidence_id"] in ids:
            raise ValueError("Duplicate evidence ID")
        ids.add(item["evidence_id"])
        if (item["reference_frame_id"], item["target_frame_id"], item["transform_id"]) != (
                bundle["reference_frame_id"], bundle["target_frame_id"], bundle["transform_id"]):
            raise ValueError("Evidence frame or transform mismatch")
        if (item["comparison_geometry"]["status"] == "PROJECTED" and
                item["comparison_geometry"]["transform_id"] != bundle["transform_id"]):
            raise ValueError("Comparison projection transform mismatch")
        lineage = item["lineage"]
        for role in _ROLES:
            source = lineage.get(role.lower() + "_source_sha256")
            if source != bundle["source_hashes"][role]:
                raise ValueError("Evidence source hash mismatch")
        if not item["source_observation_ids"] or (
                lineage.get("source_observation_ids") != item["source_observation_ids"]):
            raise ValueError("Evidence source observation lineage mismatch")
        raw = item["observations"].get("raw_observation")
        if raw is not None:
            role = raw.get("frame_role")
            if (role not in _ROLES or raw.get("frame_id") != bundle[role.lower() + "_frame_id"] or
                    raw.get("observation_id") not in item["source_observation_ids"]):
                raise ValueError("Original OCR observation identity mismatch")
    event_ids = set()
    for event in bundle["events"]:
        eid = event["event_id"]
        if eid in event_ids or any(i not in ids for i in event["source_evidence_ids"]):
            raise ValueError("Duplicate event ID or event references missing evidence")
        event_ids.add(eid)
    if np.any((np.asarray(bundle["retained_added"], dtype=bool) &
               ~np.asarray(bundle["raw_added"], dtype=bool)) |
              (np.asarray(bundle["retained_removed"], dtype=bool) &
               ~np.asarray(bundle["raw_removed"], dtype=bool))):
        raise ValueError("Retained pixels must be a subset of raw pixels")


def _cells(box, size):
    x1, y1, x2, y2 = box
    # Oversized boxes are indexed separately to avoid expanding an arbitrary grid.
    if _diameter(box) > size:
        return []
    return [(x, y) for x in range(math.floor(x1 / size), math.floor(x2 / size) + 1)
            for y in range(math.floor(y1 / size), math.floor(y2 / size) + 1)]


def _build_sites(bundle, settings):
    evidence = sorted(bundle["evidence"], key=lambda item: item["evidence_id"])
    seeds = [item for item in evidence if item["event_eligible"] or
             item["source_algorithm"] == "R_SUPPRESSED"]
    seed_ids = {item["evidence_id"] for item in seeds}
    supplemental = [item for item in evidence if item["evidence_id"] not in seed_ids]
    sites, index, oversized, unlocated = [], defaultdict(set), [], []

    def matches(box):
        candidates = set(oversized)
        if _diameter(box) > settings.max_site_diameter:
            candidates.update(range(len(sites)))
        else:
            for cell in _cells(box, settings.max_site_diameter):
                candidates.update(index[cell])
        return [i for i in sorted(candidates)
                if any(spatial_overlap(member_box, box) for member_box in sites[i]["_member_boxes"])]

    def add_member(site, item, box):
        site["member_evidence_ids"].append(item["evidence_id"])
        site["_member_boxes"].append(box)
        site["comparison_bbox"] = _union(site["comparison_bbox"], box)
        if item["evidence_id"] != site["seed_evidence_id"]:
            site["candidate_links"].append({"evidence_id": item["evidence_id"],
                                            "relation": "SPATIAL_ASSOCIATION_CANDIDATE"})

    for item in seeds:
        geo = item["comparison_geometry"]
        if geo["status"] == "UNAVAILABLE":
            unlocated.append(item["evidence_id"])
            continue
        box = _box(geo["bbox"])
        nearby = matches(box)
        eligible = [i for i in nearby if not sites[i]["oversized"] and
                    spatial_overlap(sites[i]["seed_bbox"], box) and
                    _diameter(_union(sites[i]["comparison_bbox"], box)) <= settings.max_site_diameter]
        if eligible and _diameter(box) <= settings.max_site_diameter:
            selected = eligible[0]
            add_member(sites[selected], item, box)
            for cell in _cells(box, settings.max_site_diameter):
                index[cell].add(selected)
        else:
            selected = len(sites)
            site_id = _id("site:", [bundle["reference_frame_id"], bundle["target_frame_id"],
                                    bundle["transform_id"], item["evidence_id"]])
            sites.append({"site_id": site_id, "revision": 0, "seed_evidence_id": item["evidence_id"],
                          "seed_bbox": box, "comparison_bbox": box.copy(),
                          "_member_boxes": [box],
                          "oversized": _diameter(box) > settings.max_site_diameter,
                          "member_evidence_ids": [item["evidence_id"]], "candidate_links": [],
                          "possible_related_site_ids": [], "request_ids": [], "decision_revision_ids": []})
            if sites[-1]["oversized"]:
                oversized.append(selected)
            else:
                for cell in _cells(box, settings.max_site_diameter):
                    index[cell].add(selected)
        for other in nearby:
            if other != selected:
                for left, right in ((selected, other), (other, selected)):
                    related = sites[left]["possible_related_site_ids"]
                    if sites[right]["site_id"] not in related:
                        related.append(sites[right]["site_id"])
    # Raw observations can support every overlapping site without becoming event seeds.
    for item in supplemental:
        geo = item["comparison_geometry"]
        if geo["status"] == "UNAVAILABLE":
            continue
        box = _box(geo["bbox"])
        for i in matches(box):
            sites[i]["member_evidence_ids"].append(item["evidence_id"])
            sites[i]["candidate_links"].append({"evidence_id": item["evidence_id"],
                                               "relation": "SPATIAL_ASSOCIATION_CANDIDATE"})
    for site in sites:
        del site["_member_boxes"]
    return sites, unlocated


def _original_readings(site, by_id):
    observations = []
    for eid in site["member_evidence_ids"]:
        item = by_id[eid]
        obs = item["observations"].get("raw_observation")
        if obs is None:
            continue
        role = obs.get("frame_role")
        if role not in _ROLES:
            raise ValueError("OCR observation requires a valid role")
        observations.append({"observation_id": obs["observation_id"], "role": role,
                             "kind": "READING", "geometry_status": "OBSERVED",
                             "comparison_bbox": item["comparison_geometry"]["bbox"],
                             "raw_text": obs.get("raw_text", ""),
                             "detector_observation_id": obs["observation_id"],
                             "lineage": {"source_evidence_id": eid,
                                         "source_lineage": obs.get("source_lineage", [])}})
    return observations


def _line_fragment(identifier, points):
    points = np.asarray(points, dtype=np.float64)
    delta = points[1] - points[0]
    length = float(np.linalg.norm(delta))
    if length == 0:
        return None
    return {"evidence_id": identifier, "coordinate_id": "comparison",
            "points_target_edge": points.tolist(), "length_px": length,
            "direction_degrees_mod_180": math.degrees(math.atan2(delta[1], delta[0])) % 180}


def _cross_representation_links(site, geometry, vectors):

    links = []
    box = site["seed_bbox"]
    area = (box[2] - box[0]) * (box[3] - box[1])
    for role, native in vectors.items():
        native_lines = [_line_fragment(v["observation_id"], v["comparison_clipped_segments"][0])
                        for v in native["vector_primitives"] if v["primitive_type"] == "l" and
                        len(v["comparison_clipped_segments"]) == 1]
        geometry_lines = [_line_fragment(f["feature_id"], f["points_comparison"])
                          for f in geometry["features"][role] if f["kind"] == "LINE_SEGMENT"]
        _, associations = pair_lsd_fragments([f for f in native_lines if f is not None],
                                             [f for f in geometry_lines if f is not None], area)
        for association in associations:
            link = {"role": role, "native_primitive_ids": association["reference_observation_ids"],
                    "geometry_feature_ids": association["target_observation_ids"],
                    "association_status": ("AMBIGUOUS" if association["status"] == "AMBIGUOUS"
                                           else "SINGLE_CANDIDATE"),
                    "measurements": association.get("measurements"),
                    "relation": "CANDIDATE_NOT_VISIBILITY_OR_CHANGE_PROOF",
                    "native_observation_id": native["observation_id"],
                    "geometry_observation_id": geometry["observation_id"],
                    "truncated": native["truncated"] or geometry["truncated"],
                    "partial_coverage": (native["coverage_status"] != "FULL" or
                                         geometry["coverage_status"] != "FULL")}
            link["reconstruction"] = reconstruct_line_association(
                link, native["vector_primitives"], geometry["features"][role])
            links.append(link)
    return links


def _native_fragment_associations(site, reference, target):
    refs = [v for v in reference["vector_primitives"] if v["primitive_type"] == "l" and
            len(v["comparison_clipped_segments"]) == 1]
    targets = [v for v in target["vector_primitives"] if v["primitive_type"] == "l" and
               len(v["comparison_clipped_segments"]) == 1]
    left = [_line_fragment(v["observation_id"], v["comparison_clipped_segments"][0]) for v in refs]
    right = [_line_fragment(v["observation_id"], v["comparison_clipped_segments"][0]) for v in targets]
    box = site["seed_bbox"]
    _, associations = pair_lsd_fragments([f for f in left if f is not None],
                                         [f for f in right if f is not None],
                                         (box[2] - box[0]) * (box[3] - box[1]))
    target_features = [{"feature_id": v["observation_id"],
                        "points_comparison": v["comparison_clipped_segments"][0]} for v in targets]
    results = []
    for association in associations:
        group = {"native_primitive_ids": association["reference_observation_ids"],
                 "geometry_feature_ids": association["target_observation_ids"]}
        reconstruction = reconstruct_line_association(group, refs, target_features)
        results.append({"reference_primitive_ids": group["native_primitive_ids"],
                        "target_primitive_ids": group["geometry_feature_ids"],
                        "association_status": ("AMBIGUOUS" if association["status"] == "AMBIGUOUS"
                                               else "SINGLE_CANDIDATE"),
                        "measurements": association.get("measurements"),
                        "reconstruction": reconstruction,
                        "status": "REVIEW",
                        "interpretation": "REFERENCE_NATIVE_VS_TARGET_NATIVE_NOT_CONFIRMED_CHANGE"})
    return results


def _hypothesis(site, by_id, observations, physical, revision):
    members = [by_id[eid] for eid in site["member_evidence_ids"]]
    readings = [o for o in observations if o["kind"] == "READING"]
    # A detector establishes a candidate location even when recognition fails.
    positioned = [o for o in observations if o["geometry_status"] == "OBSERVED" and
                  (o["kind"] == "DETECTOR" or
                   o.get("detector_observation_id") == o["observation_id"])]
    linked_text = defaultdict(list)
    for reading in readings:
        if reading.get("detector_observation_id") and reading.get("raw_text"):
            linked_text[reading["detector_observation_id"]].append(reading["raw_text"])
    references = [o for o in positioned if o["role"] == "REFERENCE"]
    targets = [o for o in positioned if o["role"] == "TARGET"]
    pairs = [{"reference_observation_id": a["observation_id"], "target_observation_id": b["observation_id"],
              "before_candidates": sorted(set(linked_text[a["observation_id"]])),
              "after_candidates": sorted(set(linked_text[b["observation_id"]])),
              "relation": "SAME_CANDIDATE_NOT_VERIFIED"}
             for a in references for b in targets
             if spatial_overlap(a["comparison_bbox"], b["comparison_bbox"])]
    pair_ids = {(p["reference_observation_id"], p["target_observation_id"]) for p in pairs}
    alternatives = {role: sorted({str(o["raw_text"]) for o in readings
                                  if o["role"] == role and o.get("raw_text")})
                    for role in _ROLES}
    claims = [{"source_evidence_id": item["evidence_id"], "algorithm": item["source_algorithm"],
               "before": item["observations"].get("before"), "after": item["observations"].get("after"),
               "reason": "ORIGINAL_CANDIDATE_NOT_VERIFIED"}
              for item in members if item["event_eligible"] or item["source_algorithm"] == "R_SUPPRESSED"]
    vectors = {o["role"]: o for o in physical if o.get("source") == "FRESH_NATIVE_PDF_PATHS"}
    geometry = next((o for o in physical if o.get("source") == "FRESH_LOCAL_LSD_AND_OTSU_REGIONS"), None)
    native_geometry_links = _cross_representation_links(site, geometry, vectors) if geometry else []
    native_comparison = None
    if all(role in vectors for role in _ROLES):
        refs = vectors["REFERENCE"]["vector_primitives"]
        targets = vectors["TARGET"]["vector_primitives"]
        links = line_correspondences(refs, targets)
        reference_ids = {line["observation_id"] for line in refs
                         if line["primitive_type"] == "l" and
                         len(line["comparison_clipped_segments"]) == 1}
        target_ids = {line["observation_id"] for line in targets
                      if line["primitive_type"] == "l" and
                      len(line["comparison_clipped_segments"]) == 1}
        native_comparison = {
            "reference_observation_id": vectors["REFERENCE"]["observation_id"],
            "target_observation_id": vectors["TARGET"]["observation_id"],
            "line_candidate_links": links,
            "fragment_associations": _native_fragment_associations(
                site, vectors["REFERENCE"], vectors["TARGET"]),
            "unmatched_reference_line_candidates": sorted(
                reference_ids - {link["reference_observation_id"] for link in links}),
            "unmatched_target_line_candidates": sorted(
                target_ids - {link["target_observation_id"] for link in links}),
            "truncated": any(vectors[role]["truncated"] for role in _ROLES),
            "partial_coverage": any(vectors[role]["coverage_status"] != "FULL" for role in _ROLES),
            "interpretation": "ENDPOINT_CANDIDATES_NOT_VISIBLE_CHANGE_PROOF",
        }
    return {"hypothesis_id": _id("hypothesis:", site["site_id"]), "site_id": site["site_id"],
            "revision": revision, "status": "REVIEW", "object_relation": "UNKNOWN",
            "source_evidence_ids": sorted(site["member_evidence_ids"]), "candidate_pairs": pairs,
            "candidate_pair_count": len(pair_ids), "reading_alternatives": alternatives,
            "observation_ids": sorted({o["observation_id"] for o in observations}),
            "claims": claims, "local_physical_observations": deepcopy(physical),
            "native_line_comparison": native_comparison,
            "native_geometry_links": native_geometry_links,
            "uncertainty": ["SPATIAL_LINKS_NOT_VERIFIED", "CORRELATED_INPUTS_NOT_INDEPENDENT_VOTES"],
            "supersedes_revision": revision - 1 if revision else None}


def _capabilities(site, observations, bundle, requests, by_id):
    bbox = site["comparison_bbox"]
    x1, y1, x2, y2 = bounds(bbox, bundle["comparable_mask"].shape[1], bundle["comparable_mask"].shape[0])
    mask = bundle["comparable_mask"][y1:y2, x1:x2]
    coverage = "NONE" if not mask.size or not mask.any() else "FULL" if mask.all() else "PARTIAL"
    records = []
    members = [by_id[eid] for eid in site["member_evidence_ids"]]
    raster_observed = bool(np.any((bundle["raw_added"][y1:y2, x1:x2] |
                                   bundle["raw_removed"][y1:y2, x1:x2]) & mask))
    for algorithm, names in (
            ("RASTER", ("R", "R_SUPPRESSED")), ("T1", ("T1",)),
            ("T2-A", ("T2-A",)), ("T2-B", ("T2-B",)), ("T2-C", ("T2-C",)),
            ("NATIVE_TEXT_OCR", ("V3",)), ("LSD", ("L",)), ("G0", ("G0",)), ("G1", ("G1",))):
        matching = [item["evidence_id"] for item in members if item["source_algorithm"] in names]
        # Only the Raster masks establish that the comparison ran in this bundle.
        execution = "COMPLETED" if algorithm == "RASTER" or matching else "UNKNOWN"
        observation_status = ("OBSERVED" if matching or (algorithm == "RASTER" and raster_observed) else
                              "NO_OBSERVATION" if algorithm == "RASTER" and coverage == "FULL"
                              else "UNKNOWN")
        records.append({"site_id": site["site_id"], "algorithm": algorithm, "role": "COMPARISON",
                        "frame_id": bundle["target_frame_id"], "execution_status": execution,
                        "coverage_status": coverage if algorithm == "RASTER" else "UNKNOWN",
                        "observation_status": observation_status, "sensitivity_status": "UNVALIDATED",
                        "source_ids": matching,
                        "limitations": ["SITE_LINKS_ARE_NOT_EVENT_IDENTITY",
                                        "ABSENCE_IS_NOT_NEGATIVE_EVIDENCE"]})
    for role in _ROLES:
        role_obs = [o for o in observations if o["role"] == role and
                    o["lineage"].get("representation") != "PDF_NATIVE_WORD"]
        role_requests = [r for r in requests if r.get("role") == role and
                         r["kind"].startswith("LOCAL_OCR")]
        statuses = [r["status"] for r in role_requests]
        execution = ("COMPLETED" if any(s == "COMPLETED" for s in statuses)
                     else "FAILED" if "FAILED" in statuses
                     else "NOT_PROCESSED_LIMIT" if "NOT_PROCESSED_LIMIT" in statuses else "NOT_RUN")
        completed = [r for r in role_requests if r["status"] == "COMPLETED"]
        actual_coverage = (completed[-1]["coverage_status"] if completed else
                           "NONE" if "NOT_COMPARABLE" in statuses else "UNKNOWN")
        local_ids = {oid for r in completed for oid in r.get("result_ids", [])}
        local_observations = [o for o in role_obs if o["observation_id"] in local_ids]
        records.append({"site_id": site["site_id"], "algorithm": "LOCAL_OCR", "role": role,
                        "frame_id": bundle[role.lower() + "_frame_id"], "execution_status": execution,
                        "coverage_status": actual_coverage, "comparison_coverage_status": coverage,
                        "observation_status": ("OBSERVED" if local_observations else
                                               "NO_OBSERVATION" if completed else "UNKNOWN"),
                        "local_geometry_statuses": sorted({o["geometry_status"] for o in local_observations}),
                        "sensitivity_status": "UNVALIDATED",
                        "limitations": ["COMPARABLE_MASK_NOT_OCR_SENSITIVITY",
                                        "ORIGINAL_OCR_AND_LOCAL_EXECUTION_DISTINCT"],
                        "original_observation_ids": [o["observation_id"] for o in role_obs
                                                     if "source_evidence_id" in o["lineage"]],
                        "source_ids": [o["observation_id"] for o in role_obs]})
    for kind, algorithm, roles in (("LOCAL_GEOMETRY", "LOCAL_GEOMETRY", ("COMPARISON",)),
                                   ("LOCAL_NATIVE_PDF", "LOCAL_NATIVE_PDF", _ROLES)):
        for role in roles:
            local = [r for r in requests if r["kind"] == kind and
                     (r.get("role") or "COMPARISON") == role]
            completed = [r for r in local if r["status"] == "COMPLETED"]
            status = (completed[-1]["status"] if completed else
                      local[-1]["status"] if local else "NOT_RUN")
            records.append({"site_id": site["site_id"], "algorithm": algorithm, "role": role,
                            "frame_id": bundle["target_frame_id"] if role == "COMPARISON" else
                            bundle[role.lower() + "_frame_id"], "execution_status": status,
                            "coverage_status": (completed[-1]["coverage_status"] if completed else
                                                "NONE" if status == "NOT_COMPARABLE" else "UNKNOWN"),
                            "observation_status": ("OBSERVED" if completed and completed[-1]["has_features"]
                                                   else "NO_OBSERVATION" if completed else "UNKNOWN"),
                            "sensitivity_status": "UNVALIDATED",
                            "source_ids": completed[-1]["result_ids"] if completed else [],
                            "limitations": ["ABSENCE_IS_NOT_NEGATIVE_EVIDENCE",
                                            "LOCAL_OBSERVATIONS_NOT_CONFIRMED_CHANGE"]})
    return records


def _validate_observation(obs, request):
    required = ("observation_id", "role", "geometry_status", "comparison_bbox", "native_bbox",
                "raw_text", "kind", "lineage")
    if any(key not in obs for key in required) or not obs["observation_id"]:
        raise ValueError("Incomplete new OCR observation")
    if obs["role"] != request["role"] or obs["geometry_status"] not in ("OBSERVED", "INPUT_CROP"):
        raise ValueError("Observation role or geometry status is invalid")
    if obs["kind"] not in ("DETECTOR", "READING") or not isinstance(obs["lineage"], dict):
        raise ValueError("Observation kind or lineage is invalid")
    if ((request["kind"] == "LOCAL_OCR_DETECT" and obs["kind"] != "DETECTOR") or
            (request["kind"] == "LOCAL_OCR_RECOGNIZE" and obs["kind"] != "READING")):
        raise ValueError("Observation kind does not match the requested operation")
    if obs["kind"] == "DETECTOR" and obs["geometry_status"] != "OBSERVED":
        raise ValueError("Detector output must use observed geometry")
    if obs["kind"] == "READING" and obs["geometry_status"] == "OBSERVED" and not obs.get("detector_observation_id"):
        raise ValueError("Positioned reading requires its detector observation")
    _box(obs["comparison_bbox"])
    _box(obs["native_bbox"])


def _category(site, by_id, observations, physical=()):
    members = [by_id[eid] for eid in site["member_evidence_ids"]]
    t1 = [i for i in members if i["source_algorithm"] == "T1"]
    native_roles = {o["role"] for o in observations
                    if o.get("lineage", {}).get("representation") == "PDF_NATIVE_WORD"}
    reading_roles = {o["role"] for o in observations if o["kind"] == "READING" and o.get("raw_text")}
    if native_roles and len(reading_roles) == 1:
        return "ONE_SIDE_MISSING"
    for role in _ROLES:
        texts = {o["raw_text"] for o in observations
                 if o["role"] == role and o["kind"] == "READING" and o.get("raw_text")}
        if len(texts) > 1:
            return "CONFLICT"
    if any(i["observations"].get("correspondence", {}).get("status") in
           ("ONE_TO_MANY", "MANY_TO_ONE", "AMBIGUOUS") for i in t1):
        return "CONFLICT"
    if any(str(i["observations"].get("text_relation", "")).startswith("UNMATCHED_") for i in t1):
        return "ONE_SIDE_MISSING"
    if any(i["observations"].get("before") and i["observations"].get("after") and
           i["observations"]["before"] != i["observations"]["after"] for i in t1):
        return "TEXT_DIFFERENCE"
    if ((any(i["source_algorithm"] in ("R", "R_SUPPRESSED", "T2-A", "T2-B", "T2-C",
                                      "L", "G0", "G1", "V1", "V2", "V3")
             for i in members) or
         any(p.get("source") in ("FRESH_LOCAL_LSD_AND_OTSU_REGIONS", "FRESH_NATIVE_PDF_PATHS")
             and p.get("has_features") for p in physical)) and
            not any(o["kind"] == "READING" and o.get("raw_text") and
                    o.get("lineage", {}).get("representation") != "PDF_NATIVE_WORD" for o in observations)):
        return "PHYSICAL_WITHOUT_OCR"
    return None


def _raw_review(site, by_id, bundle):
    out = []
    mask = bundle["comparable_mask"]
    for eid in site["member_evidence_ids"]:
        item = by_id[eid]
        obs = item["observations"]
        if (item["source_algorithm"] != "T1" or not obs.get("before") or not obs.get("after")
                or obs["before"] == obs["after"]):
            continue
        box = item["comparison_geometry"]["bbox"]
        x1, y1, x2, y2 = bounds(box, mask.shape[1], mask.shape[0])
        valid = mask[y1:y2, x1:x2]
        inside = box[0] >= 0 and box[1] >= 0 and box[2] <= mask.shape[1] and box[3] <= mask.shape[0]
        coverage = "NONE" if not valid.size or not valid.any() else "FULL" if valid.all() and inside else "PARTIAL"
        counts = {}
        for direction in ("added", "removed"):
            raw = np.asarray(bundle["raw_" + direction][y1:y2, x1:x2], dtype=bool) & valid
            kept = np.asarray(bundle["retained_" + direction][y1:y2, x1:x2], dtype=bool) & valid
            counts[direction] = {"raw": int(raw.sum()), "retained": int(kept.sum()),
                                 "suppressed": int((raw & ~kept).sum())}
        out.append({"observation_id": _id("raw-review:", [site["site_id"], eid, box]),
                    "source_evidence_id": eid, "comparison_bbox": [x1, y1, x2, y2],
                    "coverage_status": coverage, "counts": counts,
                    "interpretation": "RESIDUAL_NOT_VERIFIED_CHANGE",
                    "source": "BASELINE_RAW_AND_RETAINED_MASKS"})
    return out


def _request(site, category, role, kind, bundle, by_id, detector=None):
    box = detector["comparison_bbox"] if detector else site["seed_bbox"]
    payload = {"site_id": site["site_id"], "kind": kind, "role": role,
               "comparison_bbox": box, "engine": "ppocrv5",
               "detector_id": detector["observation_id"] if detector else None}
    return {"request_id": _id("request:", payload), **payload,
            "site_revision": site["revision"], "category": category,
            "frame_id": bundle[role.lower() + "_frame_id"], "transform_id": bundle["transform_id"],
            "source_evidence_ids": sorted(eid for eid in site["member_evidence_ids"]
                                          if by_id[eid]["event_eligible"] or
                                          by_id[eid]["source_algorithm"] == "R_SUPPRESSED"),
            "reason_codes": [category], "priority_factors": {"category": category,
                                                             "tie_breaker": "SITE_ID_AND_ROLE"},
            "detector_observation": deepcopy(detector)}


def _spatial_requests(sites, by_id, bundle, site_observations):
    queues = {category: [] for category in _CATEGORIES}
    for site in sites:
        category = _category(site, by_id, site_observations[site["site_id"]])
        if category:
            queues[category].append(site)
    for queue in queues.values():
        queue.sort(key=lambda site: site["site_id"])
    ordered = []
    while any(queues.values()):
        for category in _CATEGORIES:
            if queues[category]:
                ordered.append((queues[category].pop(0), category))
    for site, category in ordered:
        for kind, roles in (("LOCAL_GEOMETRY", (None,)), ("LOCAL_NATIVE_PDF", _ROLES)):
            for role in roles:
                payload = {"site_id": site["site_id"], "kind": kind, "role": role,
                           "comparison_bbox": site["seed_bbox"]}
                yield {"request_id": _id("request:", payload), **payload,
                       "site_revision": site["revision"], "category": category,
                       "transform_id": bundle["transform_id"],
                       "frame_id": bundle[role.lower() + "_frame_id"] if role else bundle["target_frame_id"],
                       "source_evidence_ids": sorted(eid for eid in site["member_evidence_ids"]
                                                     if by_id[eid]["event_eligible"] or
                                                     by_id[eid]["source_algorithm"] == "R_SUPPRESSED"),
                       "reason_codes": [category], "priority_factors": {
                           "selection": "CATEGORY_ROUND_ROBIN_THEN_SITE_ID"}}


def _validate_spatial_response(response, req, bundle, known_ids):
    if not isinstance(response, dict) or response.get("coverage_status") not in ("FULL", "PARTIAL"):
        raise ValueError("Spatial adapter must return coverage and an observation")
    observation = response.get("observation")
    if not isinstance(observation, dict) or not observation.get("observation_id"):
        raise ValueError("Spatial observation identity is required")
    _box(observation.get("comparison_bbox"))
    lineage = observation.get("lineage")
    if not isinstance(lineage, dict) or lineage.get("transform_id") != bundle["transform_id"]:
        raise ValueError("Spatial observation transform lineage mismatch")
    if req["kind"] == "LOCAL_GEOMETRY":
        if (observation.get("source") != "FRESH_LOCAL_LSD_AND_OTSU_REGIONS" or
                lineage.get("source_hashes") != bundle["source_hashes"]):
            raise ValueError("Geometry observation source mismatch")
        counts = observation["counts"]
        has_features = any(counts[role]["valid_features"] for role in _ROLES)
        readings = []
    else:
        if (observation.get("source") != "FRESH_NATIVE_PDF_PATHS" or
                observation.get("role") != req["role"] or
                lineage.get("source_sha256") != bundle["source_hashes"][req["role"]] or
                lineage.get("frame_id") != req["frame_id"] or
                lineage.get("request_id") != req["request_id"]):
            raise ValueError("Native observation source mismatch")
        readings = response.get("observations")
        if not isinstance(readings, list):
            raise ValueError("Native readings must be a list")
        has_features = bool(observation["vector_count"] or observation["word_count"])
    ids = {observation["observation_id"]}
    if ids & known_ids:
        raise ValueError("Duplicate spatial observation ID")
    for obs in readings:
        oid = obs.get("observation_id")
        if (not oid or oid in ids or oid in known_ids or obs.get("role") != req["role"] or
                obs.get("kind") != "READING" or obs.get("geometry_status") != "OBSERVED" or
                obs.get("detector_observation_id") != oid or not isinstance(obs.get("raw_text"), str) or
                obs.get("lineage", {}).get("request_id") != req["request_id"] or
                obs.get("lineage", {}).get("source_sha256") != bundle["source_hashes"][req["role"]] or
                not spatial_overlap(_box(obs.get("comparison_bbox")), req["comparison_bbox"])):
            raise ValueError("Invalid native word observation")
        _box(obs.get("native_bbox"))
        ids.add(oid)
    return observation, readings, ids, bool(has_features)


def run_cooperative_fusion(bundle, adapters, settings=None):
    """Run bounded, review-only cooperation over validated Stage 07 evidence."""
    settings = settings or CooperativeSettings()
    if not isinstance(settings, CooperativeSettings):
        raise ValueError("settings must be CooperativeSettings")
    _validate_bundle(bundle)
    if not isinstance(adapters, dict) or any(not callable(adapter) for adapter in adapters.values()):
        raise ValueError("adapters must contain callable adapters")
    before_evidence, before_events = _digest(bundle["evidence"]), _digest(bundle["events"])
    by_id = {i["evidence_id"]: i for i in bundle["evidence"]}
    sites, unlocated = _build_sites(bundle, settings)
    site_by_id = {site["site_id"]: site for site in sites}
    site_observations = {site["site_id"]: _original_readings(site, by_id) for site in sites}
    known_ids = {o["observation_id"] for items in site_observations.values() for o in items}
    physical = {site["site_id"]: [] for site in sites}
    hypotheses, traces, requests, capabilities = [], [], [], []
    current = {}
    for site in sites:
        sid = site["site_id"]
        hyp = _hypothesis(site, by_id, site_observations[sid], physical[sid], 0)
        current[sid] = hyp
        hypotheses.append(hyp)
        found = _raw_review(site, by_id, bundle)
        for result in found:
            request_id = _id("request-raw:", [sid, result["source_evidence_id"],
                                               result["comparison_bbox"]])
            requests.append({"request_id": request_id, "site_id": sid, "site_revision": site["revision"],
                             "kind": "RAW_RASTER_REVIEW", "role": None,
                             "source_evidence_ids": [result["source_evidence_id"]],
                             "comparison_bbox": result["comparison_bbox"],
                             "status": "COMPLETED", "coverage_status": result["coverage_status"],
                             "result_ids": [result["observation_id"]]})
            site["request_ids"].append(request_id)
            physical[sid].append(result)
            previous = current[sid]
            site["revision"] += 1
            updated = _hypothesis(site, by_id, site_observations[sid], physical[sid], site["revision"])
            current[sid] = updated
            hypotheses.append(updated)
            trace = {"site_id": sid, "request_id": request_id, "previous_revision": previous["revision"],
                     "revision": updated["revision"], "changed_fields": ["local_physical_observations"],
                     "classification": "RECONSTRUCTED"}
            trace["trace_id"] = _id("decision:", [sid, request_id, updated["revision"]])
            traces.append(trace)
            site["decision_revision_ids"].append(trace["trace_id"])
    spatial_selected = {"LOCAL_GEOMETRY": set(), "LOCAL_NATIVE_PDF": set()}
    for req in _spatial_requests(sites, by_id, bundle, site_observations):
        kind, sid = req["kind"], req["site_id"]
        adapter_key = "geometry" if kind == "LOCAL_GEOMETRY" else "native_pdf"
        if adapter_key not in adapters:
            continue
        site = site_by_id[sid]
        site["request_ids"].append(req["request_id"])
        if sid not in spatial_selected[kind] and len(spatial_selected[kind]) >= settings.max_spatial_sites:
            requests.append({**req, "status": "NOT_PROCESSED_LIMIT", "reason": "SPATIAL_SITE_BUDGET"})
            continue
        spatial_selected[kind].add(sid)
        try:
            response = adapters[adapter_key](deepcopy(req))
            observation, readings, ids, has_features = _validate_spatial_response(
                response, req, bundle, known_ids)
        except ObservationNotComparable as exc:
            requests.append({**req, "status": "NOT_COMPARABLE", "coverage_status": "NONE",
                             "reason": str(exc)})
            continue
        except (ValueError, RuntimeError, OSError, ImportError, KeyError) as exc:
            requests.append({**req, "status": "FAILED", "error": str(exc)})
            continue
        known_ids.update(ids)
        record = deepcopy(observation)
        record["has_features"] = has_features
        record["coverage_status"] = response["coverage_status"]
        physical[sid].append(record)
        site_observations[sid].extend(deepcopy(readings))
        requests.append({**req, "status": "COMPLETED", "coverage_status": response["coverage_status"],
                         "has_features": has_features, "result_ids": sorted(ids)})
        previous = current[sid]
        site["revision"] += 1
        updated = _hypothesis(site, by_id, site_observations[sid], physical[sid], site["revision"])
        current[sid] = updated
        hypotheses.append(updated)
        changed = [key for key in ("candidate_pairs", "reading_alternatives", "observation_ids",
                                    "local_physical_observations", "native_line_comparison",
                                    "native_geometry_links")
                   if previous[key] != updated[key]]
        trace = {"site_id": sid, "request_id": req["request_id"], "previous_revision": previous["revision"],
                 "revision": updated["revision"], "changed_fields": changed,
                 "classification": "RECONSTRUCTED" if changed else "REASON_ONLY"}
        trace["trace_id"] = _id("decision:", [sid, req["request_id"], updated["revision"]])
        traces.append(trace)
        site["decision_revision_ids"].append(trace["trace_id"])
    calls = 0
    site_calls = Counter()
    category_calls = Counter()
    attempted = set()
    categories = {site["site_id"]: _category(site, by_id, site_observations[site["site_id"]],
                                               physical[site["site_id"]])
                  for site in sites}
    for round_index in range(settings.max_rounds):
        queues = {category: [] for category in _CATEGORIES}
        for site in sites:
            sid = site["site_id"]
            category = categories[sid]
            if not category:
                continue
            obs = site_observations[sid]
            for role in _ROLES:
                if round_index == 0:
                    req = _request(site, category, role, "LOCAL_OCR_DETECT", bundle, by_id)
                else:
                    if not any(r["site_id"] == sid and r.get("role") == role and
                               r["kind"] == "LOCAL_OCR_DETECT" and r["status"] == "COMPLETED"
                               for r in requests):
                        continue
                    detectors = [o for o in obs if o["role"] == role and o["kind"] == "DETECTOR"]
                    detector = sorted(detectors, key=lambda o: o["observation_id"])[0] if detectors else None
                    req = _request(site, category, role, "LOCAL_OCR_RECOGNIZE", bundle, by_id, detector)
                if req["request_id"] not in attempted:
                    queues[category].append(req)
        for queue in queues.values():
            queue.sort(key=lambda req: (site_calls[req["site_id"]], req["site_id"], req["role"]))
        round_limit = math.ceil(settings.max_ocr_calls / max(1, settings.max_rounds))
        processed_round = 0
        enforce_reservations = True
        while any(queues.values()) and processed_round < round_limit:
            progressed = False
            for category in _CATEGORIES:
                if not queues[category] or processed_round >= round_limit:
                    continue
                req = queues[category].pop(0)
                sid = req["site_id"]
                if (calls >= settings.max_ocr_calls or site_calls[sid] >= settings.max_calls_per_site or
                        (enforce_reservations and category_calls[category] >= settings.category_reservation)):
                    queues[category].append(req)
                    continue
                progressed = True
                attempted.add(req["request_id"])
                site = site_by_id[sid]
                site["request_ids"].append(req["request_id"])
                req["round"] = round_index + 1
                if "ocr" not in adapters:
                    requests.append({**req, "status": "NOT_RUN", "reason": "OCR_ADAPTER_UNAVAILABLE"})
                    continue
                calls += 1
                site_calls[sid] += 1
                category_calls[category] += 1
                processed_round += 1
                try:
                    response = adapters["ocr"](deepcopy(req))
                    if not isinstance(response, dict) or response.get("coverage_status") not in ("FULL", "PARTIAL"):
                        raise ValueError("OCR adapter must return observations and coverage status")
                    added = response["observations"]
                    if not isinstance(added, list):
                        raise ValueError("OCR observations must be a list")
                    response_ids = set()
                    for obs in added:
                        _validate_observation(obs, req)
                        if obs["observation_id"] in known_ids or obs["observation_id"] in response_ids:
                            raise ValueError("Duplicate new observation ID")
                        if obs.get("detector_observation_id") and obs.get("geometry_status") == "OBSERVED":
                            detector = req.get("detector_observation")
                            if not detector or detector["observation_id"] != obs["detector_observation_id"]:
                                raise ValueError("Positioned reading does not reference the requested detector")
                        response_ids.add(obs["observation_id"])
                except ObservationNotComparable as exc:
                    requests.append({**req, "status": "NOT_COMPARABLE",
                                     "coverage_status": "NONE", "reason": str(exc)})
                    continue
                except (ValueError, RuntimeError, OSError, ImportError) as exc:
                    requests.append({**req, "status": "FAILED", "error": str(exc)})
                    continue
                known_ids.update(response_ids)
                site_observations[sid].extend(deepcopy(added))
                categories[sid] = _category(site, by_id, site_observations[sid], physical[sid])
                requests.append({**req, "status": "COMPLETED",
                                 "coverage_status": response["coverage_status"],
                                 "result_ids": [o["observation_id"] for o in added]})
                previous = current[sid]
                site["revision"] += 1
                updated = _hypothesis(site, by_id, site_observations[sid], physical[sid], site["revision"])
                current[sid] = updated
                hypotheses.append(updated)
                changed = [key for key in ("candidate_pairs", "reading_alternatives", "observation_ids",
                                            "local_physical_observations")
                           if previous[key] != updated[key]]
                trace = {"site_id": sid, "request_id": req["request_id"],
                         "previous_revision": previous["revision"], "revision": updated["revision"],
                         "changed_fields": changed, "classification": "RECONSTRUCTED" if changed else "REASON_ONLY"}
                trace["trace_id"] = _id("decision:", [sid, req["request_id"], updated["revision"]])
                traces.append(trace)
                site["decision_revision_ids"].append(trace["trace_id"])
            if not progressed:
                if enforce_reservations:
                    enforce_reservations = False
                    continue
                break
        for queue in queues.values():
            for req in queue:
                if req["request_id"] not in attempted:
                    attempted.add(req["request_id"])
                    requests.append({**req, "round": round_index + 1, "status": "NOT_PROCESSED_LIMIT",
                                     "reason": "ROUND_CATEGORY_SITE_OR_TOTAL_BUDGET"})
    for site in sites:
        sid = site["site_id"]
        if site["request_ids"] or physical[sid]:
            box = bounds(site["seed_bbox"], bundle["comparable_mask"].shape[1],
                         bundle["comparable_mask"].shape[0], 24)
            if box[0] < box[2] and box[1] < box[3]:
                site["alignment_assessment"] = {
                    "status": "DIAGNOSTIC_NOT_PROOF",
                    "measurement": context_measurement(bundle["aligned_reference"], bundle["target_image"],
                                                       bundle["comparable_mask"], site["seed_bbox"])}
            else:
                site["alignment_assessment"] = {"status": "NOT_COMPARABLE", "reason": "OUTSIDE_FRAME"}
        else:
            site["alignment_assessment"] = {"status": "NOT_RUN"}
        site["hypothesis_ids"] = [current[sid]["hypothesis_id"]]
        site["possible_related_site_ids"].sort()
        capabilities.extend(_capabilities(site, site_observations[sid], bundle,
                                          [r for r in requests if r["site_id"] == sid], by_id))
    after_evidence, after_events = _digest(bundle["evidence"]), _digest(bundle["events"])
    if before_evidence != after_evidence or before_events != after_events:
        raise RuntimeError("Original evidence or events were modified")
    new_observations = [deepcopy(o) for sid in site_observations for o in site_observations[sid]
                        if "source_evidence_id" not in o["lineage"]]
    return {"sites": sites, "unlocated_evidence_ids": unlocated, "hypotheses": hypotheses,
            "capabilities": capabilities, "requests": requests, "observations": new_observations,
            "decision_revisions": traces,
            "termination": {"reason": "ROUND_OR_REQUEST_EXHAUSTION", "max_rounds": settings.max_rounds,
                            "ocr_call_attempts": calls, "category_call_attempts": dict(category_calls),
                            "spatial_site_counts": {k: len(v) for k, v in spatial_selected.items()},
                            "model_call_count_limitation": "FAILED_ATTEMPTS_MAY_FAIL_BEFORE_PREDICT",
                            "cross_site_inference_cache": "NOT_IMPLEMENTED"},
            "preservation_audit": {"evidence_sha256_before": before_evidence,
                                   "evidence_sha256_after": after_evidence,
                                   "events_sha256_before": before_events,
                                   "events_sha256_after": after_events,
                                   "original_evidence_count": len(bundle["evidence"]),
                                   "original_event_count": len(bundle["events"])}}
