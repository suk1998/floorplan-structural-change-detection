"""Experimental, review-only matching of annotated boxed space-label images."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from floorplan_change.boxed_label_observation import label_frame_interior
from floorplan_change.ui.pdf_loader import load_frame_bytes
from ontology.vocabulary import normalize_label


METHOD = "BOX_INTERIOR_TRANSLATION_COSINE_V1"
MIN_SCORE = 0.90
MIN_MARGIN = 0.05


def _check_graph(frame, graph):
    if (graph["frame_id"] != frame.frame_id or graph["role"] != frame.role or
            graph["coordinate_id"] != frame.native_coordinate.coordinate_id or
            graph["source_sha256"] != frame.source_sha256 or graph["page_index"] != frame.page_index):
        raise ValueError("Graph and image must belong to the same drawing frame.")
    boxes = graph["boxed_label_observations"]["frames"]
    by_id = {box["label_frame_observation_id"]: box for box in boxes}
    if len(by_id) != len(boxes):
        raise ValueError("Label frame observation IDs must be unique.")
    return by_id


def _appearance(frame, box):
    crop, crop_bbox = label_frame_interior(frame, box)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (160, 48), interpolation=cv2.INTER_CUBIC)
    ink = (255 - resized).astype(np.float32) / 255.
    bounds = box["bbox"]
    aspect = (bounds[2] - bounds[0]) / (bounds[3] - bounds[1])
    return ink, aspect, crop_bbox


def match_label_frames(reference_frame, reference_graph, target_frame, target_graph, annotations):
    """Compare every target rectangle against explicitly annotated reference rectangles."""
    if reference_frame.role != "REFERENCE" or target_frame.role != "TARGET":
        raise ValueError("Template and query frames must have REFERENCE and TARGET roles.")
    reference_boxes = _check_graph(reference_frame, reference_graph)
    target_boxes = _check_graph(target_frame, target_graph)
    if annotations["reference_frame_id"] != reference_frame.frame_id:
        raise ValueError("Template annotations must identify the reference drawing frame.")
    templates = []
    seen = set()
    for annotation in annotations["templates"]:
        box_id, label = annotation["label_frame_observation_id"], annotation["label"]
        if not isinstance(label, str) or not normalize_label(label):
            raise ValueError("Each template requires a nonempty annotated label.")
        if box_id in seen or box_id not in reference_boxes:
            raise ValueError("Template box IDs must be unique and present in the reference graph.")
        seen.add(box_id)
        appearance, aspect, crop_bbox = _appearance(reference_frame, reference_boxes[box_id])
        if np.linalg.norm(appearance) < 1e-6:
            raise ValueError("An annotated template has a blank interior.")
        templates.append({
            "label": normalize_label(label), "box_id": box_id, "appearance": appearance,
            "aspect": aspect, "crop_bbox": crop_bbox,
        })
    if not templates:
        raise ValueError("At least one annotated reference template is required.")

    template_identity = [{"label": item["label"], "label_frame_observation_id": item["box_id"]}
                         for item in templates]
    template_digest = hashlib.sha256(json.dumps(
        template_identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    results = []
    for box_id, box in target_boxes.items():
        ink, aspect, crop_bbox = _appearance(target_frame, box)
        scores_by_label = {}
        if np.linalg.norm(ink) >= 1e-6:
            padded = cv2.copyMakeBorder(ink, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=0)
            for template in templates:
                ratio = min(aspect, template["aspect"]) / max(aspect, template["aspect"])
                correlation = float(cv2.matchTemplate(
                    padded, template["appearance"], cv2.TM_CCORR_NORMED).max())
                score = min(1., max(0., correlation * ratio))
                candidate = {
                    "label": template["label"], "score": score,
                    "reference_label_frame_observation_id": template["box_id"],
                    "reference_crop_bbox_native": template["crop_bbox"],
                }
                previous = scores_by_label.get(template["label"])
                if previous is None or score > previous["score"]:
                    scores_by_label[template["label"]] = candidate
        ranked = sorted(scores_by_label.values(), key=lambda item: (-item["score"], item["label"]))
        margin = ranked[0]["score"] - ranked[1]["score"] if len(ranked) >= 2 else None
        eligible = bool(margin is not None and ranked[0]["score"] >= MIN_SCORE and margin >= MIN_MARGIN)
        if not ranked:
            reason = "NO_VISIBLE_INK"
        elif margin is None:
            reason = "NO_COMPETING_LABEL"
        elif ranked[0]["score"] < MIN_SCORE:
            reason = "LOW_SIMILARITY"
        elif margin < MIN_MARGIN:
            reason = "AMBIGUOUS_LABELS"
        else:
            reason = "REVIEW_REQUIRED_NOT_VERIFIED"
        identifier = hashlib.sha256(
            (METHOD + ":" + box_id + ":" + template_digest).encode("utf-8")
        ).hexdigest()[:20]
        results.append({
            "observation_id": "label-match:" + identifier,
            "frame_id": target_frame.frame_id, "coordinate_id": target_frame.native_coordinate.coordinate_id,
            "label_frame_observation_id": box_id, "label_frame_bbox_native": box["bbox"],
            "matching_input_bbox_native": crop_bbox, "text_bbox_native": None,
            "status": "REVIEW_CANDIDATE" if eligible else "UNRESOLVED",
            "canonical_space_candidate": ranked[0]["label"] if eligible else None,
            "best_score": ranked[0]["score"] if ranked else None,
            "margin_to_next_label": margin, "ranked_candidates": ranked,
            "reason_codes": [reason],
        })
    return {
        "version": "boxed_label_matching/1", "method": METHOD,
        "status": "EXPERIMENTAL_REVIEW_ONLY",
        "thresholds": {"min_score": MIN_SCORE, "min_margin": MIN_MARGIN,
                       "status": "HEURISTIC_NOT_INDEPENDENTLY_CALIBRATED"},
        "reference_frame_id": reference_frame.frame_id,
        "target_frame_id": target_frame.frame_id,
        "template_annotation_sha256": template_digest,
        "templates": template_identity, "matches": results,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Review-only reference-to-target boxed-label image matching.")
    parser.add_argument("reference_pdf", type=Path)
    parser.add_argument("reference_graph", type=Path)
    parser.add_argument("target_pdf", type=Path)
    parser.add_argument("target_graph", type=Path)
    parser.add_argument("template_annotations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--page", type=int, default=1, help="One-based page in both PDFs")
    parser.add_argument("--zoom", type=float, default=2.0)
    args = parser.parse_args()
    reference = load_frame_bytes(args.reference_pdf.read_bytes(), args.reference_pdf.name,
                                 "REFERENCE", args.page, args.zoom)
    target = load_frame_bytes(args.target_pdf.read_bytes(), args.target_pdf.name,
                              "TARGET", args.page, args.zoom)
    reference_graph = json.loads(args.reference_graph.read_text(encoding="utf-8"))
    target_graph = json.loads(args.target_graph.read_text(encoding="utf-8"))
    annotations = json.loads(args.template_annotations.read_text(encoding="utf-8"))
    result = match_label_frames(reference, reference_graph, target, target_graph, annotations)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"Saved {len(result['matches'])} review-only matches to {args.output}")


if __name__ == "__main__":
    main()
