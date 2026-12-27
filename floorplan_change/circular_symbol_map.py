"""Review-only circular maps assembled from two unchanged matching results."""

from copy import deepcopy
import hashlib
import math
from typing import Any


MIN_CODE_SIMILARITY = 0.7141


def _component(result: dict[str, Any]) -> dict[str, Any]:
    values = result["value_rankings"]
    scores = [v["score"] for v in values]
    if (any(not isinstance(s, (int, float)) or isinstance(s, bool) or
            not math.isfinite(s) or not 0 <= s <= 1 for s in scores) or
            scores != sorted(scores, reverse=True) or
            any(not isinstance(v["value"], str) or not v["value"] for v in values) or
            len({v["value"] for v in values}) != len(values)):
        raise ValueError("Component rankings require unique values and finite descending scores.")
    top = [v for v in values if v["score"] == scores[0]] if values else []
    return {
        "status": "NO_CANDIDATE" if not top else "UNIQUE_TOP1" if len(top) == 1 else "TIED_TOP1",
        "value": top[0]["value"] if len(top) == 1 else None,
        "top_values": [v["value"] for v in top],
        "similarity": scores[0] if scores else None, "margin": result["margin"],
        "top_samples": deepcopy(top),
    }


def _identification(match: dict[str, Any]) -> dict[str, Any]:
    family, number = (_component(match[k+"_matching"]) for k in ("type", "number"))
    missing = any(c["status"] == "NO_CANDIDATE" for c in (family, number))
    tied = any(c["status"] == "TIED_TOP1" for c in (family, number))
    return {
        "status": ("NO_COMPLETE_COMPONENT_PAIR" if missing else
                   "AMBIGUOUS_COMPONENT_TOP1" if tied else "UNIQUE_COMPONENT_TOP1_COMBINATION"),
        "code": family["value"]+"/"+number["value"] if not missing and not tied else None,
        "top_code_options": [t+"/"+n for t in family["top_values"] for n in number["top_values"]],
        "type": family, "number": number,
    }


def _agreement(a: dict[str, Any], b: dict[str, Any]) -> str:
    if "NO_CANDIDATE" in (a["status"], b["status"]):
        return "NO_COMPARABLE_CANDIDATE"
    if "TIED_TOP1" in (a["status"], b["status"]):
        return "COMPONENT_TIE"
    return "AGREE" if a["value"] == b["value"] else "DISAGREE"


def build_circular_symbol_map(full_frame: dict[str, Any],
                              frame_excluded: dict[str, Any]) -> dict[str, Any]:
    """Keep presence eligibility separate from independent component identification."""
    for key in ("frame", "library_digest", "normalization", "shares_library_source_pdf_page"):
        if full_frame[key] != frame_excluded[key]:
            raise ValueError(f"Circular matching documents disagree on {key}.")
    if (full_frame["method"] == frame_excluded["method"] or
            not frame_excluded.get("experiment_rule_sha256")):
        raise ValueError("The second result must identify its separate frame-exclusion method and rule.")
    frame = full_frame["frame"]
    by_id = {}
    for name, result in (("full_frame", full_frame), ("frame_excluded", frame_excluded)):
        indexed = {m["symbol_observation_id"]: m for m in result["matches"]}
        if len(indexed) != len(result["matches"]):
            raise ValueError("Circular observation IDs must be unique.")
        by_id[name] = indexed
    if set(by_id["full_frame"]) != set(by_id["frame_excluded"]):
        raise ValueError("Both methods must preserve exactly the same observation IDs.")
    symbols = []
    for observation_id, original in by_id["full_frame"].items():
        excluded = by_id["frame_excluded"][observation_id]
        for key in ("frame_id", "coordinate_id", "source_observation", "geometry",
                    "exact_library_source_observation"):
            if original[key] != excluded[key]:
                raise ValueError(f"Matching observations disagree on {key}.")
        if (original["frame_id"] != frame["frame_id"] or
                original["coordinate_id"] != frame["native_coordinate_id"] or
                original["source_observation"]["id"] != observation_id or
                original["source_observation"]["frame_id"] != frame["frame_id"] or
                original["source_observation"]["coordinate_id"] != frame["native_coordinate_id"]):
            raise ValueError("Circular observations must belong to their original drawing frame.")
        if any(m["grounded_opening_id"] is not None for m in (original, excluded)):
            raise ValueError("Circular maps must not contain grounded architectural objects.")
        primary, secondary = _identification(excluded), _identification(original)
        candidates = original["ranked_code_candidates"]
        similarity = candidates[0]["score"] if candidates else None
        if similarity is not None and (not isinstance(similarity, (float, int)) or
                                       isinstance(similarity, bool) or
                                       not math.isfinite(similarity) or not 0 <= similarity <= 1):
            raise ValueError("Code similarity must be finite and in [0, 1].")
        status = ("NO_CANDIDATE" if similarity is None else
                  "REVIEW_CANDIDATE" if similarity >= MIN_CODE_SIMILARITY else "BELOW_THRESHOLD")
        symbol_id = hashlib.sha256((frame["frame_id"]+":"+observation_id).encode("utf-8")).hexdigest()[:20]
        symbols.append({
            "symbol_id": "circular-symbol:"+symbol_id,
            "symbol_observation_id": observation_id, "status": status,
            "presence": {
                "status": status, "full_frame_code_similarity": similarity,
                "reason_codes": [{"NO_CANDIDATE": "NO_FULL_FRAME_CODE_SCORE",
                                  "REVIEW_CANDIDATE": "MEETS_PROVISIONAL_CODE_SIMILARITY",
                                  "BELOW_THRESHOLD": "BELOW_PROVISIONAL_CODE_SIMILARITY"}[status]],
            },
            "code_candidate": primary["code"] if status == "REVIEW_CANDIDATE" else None,
            "identification": {"primary": primary, "secondary": secondary},
            "agreement": {k: _agreement(secondary[k], primary[k]) for k in ("type", "number")},
            "location": {
                "frame_id": original["frame_id"], "coordinate_id": original["coordinate_id"],
                "location_type": "OBSERVED_CIRCULAR_SYMBOL_FRAME_NOT_PHYSICAL_OPENING",
                **deepcopy(original["geometry"]),
            },
            "source_observation": deepcopy(original["source_observation"]),
            "matching_observations": {"full_frame": deepcopy(original), "frame_excluded": deepcopy(excluded)},
            "grounded_opening_id": None,
        })
    return {
        "version": "circular_symbol_map/1", "status": "EXPERIMENTAL_REVIEW_ONLY",
        "frame": deepcopy(frame), "library_digest": full_frame["library_digest"],
        "shares_library_source_pdf_page": full_frame["shares_library_source_pdf_page"],
        "threshold": {
            "full_frame_code_similarity_min": MIN_CODE_SIMILARITY, "comparison": ">=",
            "status": "PROVISIONAL_EMPIRICAL_NOT_INDEPENDENTLY_CALIBRATED",
            "basis": "CURRENT_REVIEWED_SAMPLES", "matching_margin_required": False,
        },
        "identification_policy": {
            "primary": "FRAME_EXCLUDED_INDEPENDENT_COMPONENT_TOP1",
            "secondary": "FULL_FRAME_INDEPENDENT_COMPONENT_TOP1",
            "min_combination_used_for_name": False,
            "component_ties": "PRESERVE_OPTIONS_WITHOUT_SELECTING_A_CODE",
            "missing_primary": "PRESERVE_WITHOUT_SECONDARY_FALLBACK",
        },
        "matching_provenance": {
            "full_frame_method": full_frame["method"], "frame_excluded_method": frame_excluded["method"],
            "frame_exclusion_rule_sha256": frame_excluded["experiment_rule_sha256"],
        },
        "symbols": symbols,
    }
