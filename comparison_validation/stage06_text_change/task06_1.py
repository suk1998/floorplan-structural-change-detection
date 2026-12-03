"""Conservative logical text-object hypotheses for the Task 06-1 experiment."""

import hashlib
import re
import unicodedata

from comparison_validation.stage06_ocr.task05_3_probe import overlap_metrics
from comparison_validation.stage06_text_change.text_change import spatial_correspondence


def normalize_text(value):
    return "".join(unicodedata.normalize("NFKC", value).split())


def text_kind(value):
    value = normalize_text(value)
    if not value:
        return "UNKNOWN"
    if re.fullmatch(r"[+-]?[0-9][0-9.,]*", value):
        return "NUMERIC"
    if re.search(r"[\uac00-\ud7a3]", value):
        return "KOREAN"
    if re.fullmatch(r"[A-Za-z]+", value):
        return "LATIN"
    return "OTHER"


def numeric_interpretations(value):
    value = normalize_text(value)
    if not re.fullmatch(r"[+-]?[0-9]+(?:[.,][0-9]+)?", value):
        return []
    values = {value}
    if re.search(r"[.,][0-9]{3}$", value):
        values.add(value.replace(",", "").replace(".", ""))
    return sorted(values)


def recognition_alternative(raw, source_id, recognizer, *, source_kind, bbox=None):
    return {"raw_text": raw, "normalized_text": normalize_text(raw),
            "numeric_interpretations": numeric_interpretations(raw),
            "recognizer_id": recognizer, "source_id": source_id,
            "source_kind": source_kind, "input_crop_bbox": bbox,
            "status": "UNVERIFIED" if raw.strip() else "EMPTY_OUTPUT"}


def bbox_orientation(box):
    width, height = box[2] - box[0], box[3] - box[1]
    if min(width, height) <= 0:
        raise ValueError("Invalid text observation bbox")
    return "HORIZONTAL" if width > height * 1.5 else "VERTICAL" if height > width * 1.5 else "SQUARE"


def logical_objects(groups, cross_results):
    """Merge only mutually unique cross-engine full-overlap pairs, never transitively."""
    by_observation = {}
    for result in cross_results:
        by_observation.setdefault(result["source_observation_id"], []).append(result)
    options = {}
    for i, a in enumerate(groups):
        oa = a["source_observations"][0]
        for j in range(i + 1, len(groups)):
            b = groups[j]
            ob = b["source_observations"][0]
            if (oa["frame_id"], oa["coordinate_id"]) != (ob["frame_id"], ob["coordinate_id"]):
                continue
            if oa["engine_id"] == ob["engine_id"]:
                continue
            iou, containment = overlap_metrics(oa["native_bbox_xyxy_edge"], ob["native_bbox_xyxy_edge"])
            ka, kb = text_kind(oa.get("raw_text", "")), text_kind(ob.get("raw_text", ""))
            incompatible = {ka, kb} == {"KOREAN", "NUMERIC"}
            if (iou >= .7 and not incompatible and
                    bbox_orientation(oa["native_bbox_xyxy_edge"]) == bbox_orientation(ob["native_bbox_xyxy_edge"])):
                options.setdefault(i, []).append((iou, j, containment))
                options.setdefault(j, []).append((iou, i, containment))
    # A single spatial option on both sides avoids arbitrary tie-breaking.
    pairs = {}
    for index, choices in options.items():
        if len(choices) != 1:
            continue
        _, other, _ = choices[0]
        if len(options.get(other, [])) == 1 and options[other][0][1] == index:
            pairs[index] = other
    done = set()
    objects = []
    for i, group in enumerate(groups):
        if i in done:
            continue
        members = [group]
        done.add(i)
        if i in pairs:
            members.append(groups[pairs[i]])
            done.add(pairs[i])
        sources = [obs for item in members for obs in item["source_observations"]]
        ids = sorted(obs["observation_id"] for obs in sources)
        alternatives = []
        for obs in sources:
            alternatives.append(recognition_alternative(
                obs.get("raw_text", ""), obs["observation_id"], obs["engine_id"],
                source_kind="ORIGINAL_OCR"))
            for result in by_observation.get(obs["observation_id"], []):
                alternatives.append(recognition_alternative(
                    result["raw_text"], result["sample_id"], result["recognizer_id"],
                    source_kind="PRIOR_CROSS_RECOGNITION",
                    bbox=result["native_crop_bbox_xyxy_edge"]))
        anchor = group["source_observations"][0]
        peer_options = []
        for index in [i] + ([pairs[i]] if i in pairs else []):
            for iou, other, containment in options.get(index, []):
                if other != i and (i not in pairs or other != pairs[i]):
                    peer_options.append({"anchor_observation_id": groups[other]["anchor_observation_id"],
                                         "iou": iou, "intersection_over_smaller": containment,
                                         "status": "POSSIBLE_DUPLICATE"})
        obj_id = "textobj:" + hashlib.sha256("\n".join(ids).encode()).hexdigest()[:20]
        objects.append({
            "object_id": obj_id, "frame_role": anchor["frame_role"],
            "frame_id": anchor["frame_id"], "coordinate_id": anchor["coordinate_id"],
            "native_bbox": anchor["native_bbox_xyxy_edge"], "native_polygon": anchor["native_polygon"],
            "comparison_bbox": group["comparison_bbox"], "comparison_polygon": group["comparison_polygon"],
            "comparison_status": group["comparison_status"],
            "anchor_observation_ids": [item["anchor_observation_id"] for item in members],
            "member_observation_ids": ids, "source_observations": sources,
            "recognition_alternatives": alternatives,
            "geometry_status": "SAME_TEXT_OBJECT_HYPOTHESIS" if len(members) == 2 else "UNRESOLVED_SINGLE_ENGINE",
            "possible_duplicates": peer_options,
        })
    return objects


def compatible_objects(a, b):
    """Reject clear Korean versus numeric conflicts; OCR alternatives remain intact."""
    kinds = []
    for obj in (a, b):
        kinds.append({text_kind(x["raw_text"]) for x in obj["recognition_alternatives"]}
                     - {"UNKNOWN", "OTHER"})
    return not (kinds[0] and kinds[1] and (
        kinds[0] == {"KOREAN"} and kinds[1] == {"NUMERIC"} or
        kinds[0] == {"NUMERIC"} and kinds[1] == {"KOREAN"}))


def object_correspondence(objects):
    adapted = [{"anchor_observation_id": o["object_id"], "frame_role": o["frame_role"],
                "comparison_bbox": o["comparison_bbox"],
                "comparison_status": o["comparison_status"]} for o in objects]
    original_links, _ = spatial_correspondence(adapted)
    by_id = {obj["object_id"]: obj for obj in objects}
    rejected = [dict(link, status="TYPE_CONFLICT_REOBSERVE")
                for link in original_links
                if not compatible_objects(by_id[link["reference_id"]], by_id[link["target_id"]])]
    accepted_pairs = {(link["reference_id"], link["target_id"]) for link in original_links
                      if compatible_objects(by_id[link["reference_id"]], by_id[link["target_id"]])}
    degrees = {}
    for a, b in accepted_pairs:
        degrees[a] = degrees.get(a, 0) + 1
        degrees[b] = degrees.get(b, 0) + 1
    links = []
    for link in original_links:
        a, b = link["reference_id"], link["target_id"]
        if (a, b) not in accepted_pairs:
            continue
        r, t = degrees[a], degrees[b]
        status = ("ONE_TO_ONE" if r == 1 and t == 1 else
                  "ONE_TO_MANY" if r > 1 and t == 1 else
                  "MANY_TO_ONE" if r == 1 and t > 1 else "AMBIGUOUS")
        links.append(dict(link, status=status))
    statuses = [{"object_id": o["object_id"],
                 "status": ("NOT_COMPARABLE" if o["comparison_status"] == "NOT_COMPARABLE" else
                            "LINKED" if o["object_id"] in degrees else "UNMATCHED_" + o["frame_role"])}
                for o in objects]
    return links, rejected, statuses
