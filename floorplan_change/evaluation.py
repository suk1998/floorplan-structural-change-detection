"""Ground-truth evaluation and FP/FN provenance reporting."""
import json
import math
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    aa = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    bb = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return intersection / max(aa+bb-intersection, 1e-12)


def load_ground_truth(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return normalize_ground_truth(payload)


def normalize_ground_truth(payload):
    records = payload.get("ground_truth", payload) if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise ValueError("Ground truth must be a JSON list or {ground_truth: [...]}.")
    result = []
    for index, item in enumerate(records, 1):
        if not isinstance(item, dict) or "ground_truth_id" not in item or "bbox" not in item:
            raise ValueError(f"Ground truth item {index} requires ground_truth_id and bbox.")
        if not isinstance(item["bbox"], (list, tuple)) or len(item["bbox"]) != 4:
            raise ValueError("Ground truth bbox must contain four numbers.")
        try:
            x, y, width, height = [float(value) for value in item["bbox"]]
        except (TypeError, ValueError) as exc:
            raise ValueError("Ground truth bbox must contain four numbers.") from exc
        if not all(math.isfinite(v) for v in (x, y, width, height)) or width <= 0 or height <= 0:
            raise ValueError("Ground truth bbox must be [x, y, width, height].")
        types = item.get("change_types", [])
        if not isinstance(types, list) or not all(isinstance(t, str) for t in types):
            raise ValueError("Ground truth change_types must be a list of strings.")
        result.append({**item, "bbox": [x, y, x+width, y+height],
                       "change_types": item.get("change_types", [])})
    return result


def scope_ground_truth(truth, comparison_mask):
    """Evaluate only observable portions of annotations inside the subject ROI."""
    height, width = comparison_mask.shape
    scoped, ignored, partial = [], [], []
    for item in truth:
        x1, y1, x2, y2 = item["bbox"]
        left, top = max(0, math.floor(x1)), max(0, math.floor(y1))
        right, bottom = min(width, math.ceil(x2)), min(height, math.ceil(y2))
        if left >= right or top >= bottom:
            ignored.append(item["ground_truth_id"])
            continue
        window = comparison_mask[top:bottom, left:right]
        ys, xs = np.where(window > 0)
        if not len(xs):
            ignored.append(item["ground_truth_id"])
            continue
        clipped = [max(x1, left+int(xs.min())), max(y1, top+int(ys.min())),
                   min(x2, left+int(xs.max())+1), min(y2, top+int(ys.max())+1)]
        if not (window > 0).all() or clipped != list(item["bbox"]):
            partial.append(item["ground_truth_id"])
        scoped.append({**item, "bbox": clipped})
    return scoped, ignored, partial


def _type_metrics(matches, predictions, truth):
    tp = fp = fn = 0
    for row, col, _ in matches:
        expected = set(truth[col].get("change_types", []))
        if not expected:  # Geometry-only annotations do not grade change types.
            continue
        predicted = set(predictions[row].get("change_types", []))
        tp += len(predicted & expected)
        fp += len(predicted - expected)
        fn += len(expected - predicted)
    return {"type_true_positive": tp, "type_false_positive": fp, "type_false_negative": fn,
            "type_precision": tp/(tp+fp) if tp+fp else (0. if fn else 1.),
            "type_recall": tp/(tp+fn) if tp+fn else 1.,
            "type_f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.}


def _provenance_category(region):
    events = region.get("events", [region])
    types = {item for event in events for item in event.get("change_type", [])}
    metrics = [event.get("internal_metrics", {}) for event in events]
    if "correspondence_uncertain" in types:
        return "FP_WRONG_CORRESPONDENCE"
    if "topology_changed" in types:
        return "FP_TOPOLOGY"
    if "opening_moved" in types:
        return "FP_OPENING"
    if "moved" in types:
        return "FP_MOVED"
    if "added" in types:
        return "FP_ADDED"
    if "removed" in types:
        return "FP_REMOVED"
    if any(item.get("unmatched") for item in metrics):
        return "FP_EXTRACTION"
    if len(events) > 1:
        return "FP_AGGREGATION"
    return "FP_UNKNOWN"


def _match_rows(predictions, truth, threshold):
    scores = np.array([[iou(pred["bbox"], item["bbox"]) for item in truth] for pred in predictions])
    representative = []
    if predictions and truth:
        valid = scores >= threshold
        reward = valid * (max(len(predictions), len(truth))+1+scores)
        rows, cols = linear_sum_assignment(-reward)
        representative = [(int(row), int(col), float(scores[row, col]))
                          for row, col in zip(rows, cols) if valid[row, col]]
    matched_rows = {row for row, _, _ in representative}
    duplicate = []
    for row in range(len(predictions)):
        candidates = [(col, float(scores[row, col])) for col in range(len(truth)) if scores[row, col] >= threshold]
        if row not in matched_rows and candidates:
            col, score = max(candidates, key=lambda item: item[1])
            duplicate.append((row, col, score))
    return representative, duplicate


def evaluate_predictions(confirmed, review, suppressed, truth, threshold=.3):
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be in (0,1]")
    representative, duplicate = _match_rows(confirmed, truth, threshold)
    representative_rows = {row for row, _, _ in representative}
    matched_gts = {col for _, col, _ in representative}
    false_positive = [index for index in range(len(confirmed))
                      if index not in representative_rows and index not in {row for row, _, _ in duplicate}]
    false_negative = [index for index in range(len(truth)) if index not in matched_gts]
    review_matches, _ = _match_rows(review, truth, threshold)
    suppressed_matches, _ = _match_rows(suppressed, truth, threshold)
    review_gt = {col for _, col, _ in review_matches}
    suppressed_gt = {col for _, col, _ in suppressed_matches}
    denominator = len(representative) + len(false_positive) + len(duplicate)
    precision = len(representative)/denominator if denominator else (1. if not truth else 0.)
    recall = len(representative)/len(truth) if truth else 1.
    type_metrics = _type_metrics(representative, confirmed, truth)
    return {"tp": len(representative), "fp": len(false_positive), "duplicate_tp": len(duplicate),
            "fn": len(false_negative), "precision": precision, "recall": recall,
            "f1": 2*precision*recall/(precision+recall) if precision+recall else 0.,
            "mean_iou": float(np.mean([score for _, _, score in representative])) if representative else None,
            "median_iou": float(np.median([score for _, _, score in representative])) if representative else None,
            "matches": representative, "duplicates": duplicate, "false_positive_ids": false_positive,
            "false_negative_ids": false_negative, "review_gt_ids": sorted(review_gt),
            "suppressed_gt_ids": sorted(suppressed_gt), **type_metrics}


def evaluate(predictions, truth, threshold=.5):
    """Backward-compatible evaluator using confirmed predictions only."""
    result = evaluate_predictions(predictions, [], [], truth, threshold)
    return {"true_positive": result["tp"], "false_positive": result["fp"] + result["duplicate_tp"],
            "false_negative": result["fn"], "precision": result["precision"], "recall": result["recall"],
            "f1": result["f1"], "mean_matched_iou": result["mean_iou"],
            "change_type_accuracy": None, "matches": result["matches"]}


def _row(region, truth_item, match_type, overlap, category=""):
    if region and truth_item:
        distance = float(np.linalg.norm(np.array(region["bbox"][:2])-np.array(truth_item["bbox"][:2])))
    else:
        distance = 0.
    return {"ground_truth_id": truth_item.get("ground_truth_id", "") if truth_item else "",
            "change_id": region.get("change_id", "") if region else "", "match_type": match_type,
            "iou": round(overlap, 4), "center_distance": round(distance, 2),
            "gt_change_type": "|".join(truth_item.get("change_types", [])) if truth_item else "",
            "pred_change_type": "|".join(region.get("change_types", region.get("change_type", []))) if region else "",
            "type_match": bool(truth_item and region and set(truth_item.get("change_types", [])) &
                                set(region.get("change_types", region.get("change_type", [])))),
            "provenance_category": category,
            "bbox": truth_item.get("bbox") if truth_item and not region else region.get("bbox") if region else None}


def build_evaluation_artifacts(result, truth, threshold=.3):
    confirmed = result.get("changes", [])
    review = result.get("review_candidates", [])
    suppressed = result.get("rejected_candidates", [])
    metrics = evaluate_predictions(confirmed, review, suppressed, truth, threshold)
    matches = [_row(confirmed[row], truth[col], "TP", score)
               for row, col, score in metrics["matches"]]
    duplicates = [_row(confirmed[row], truth[col], "DUPLICATE_TP", score, "FP_AGGREGATION")
                  for row, col, score in metrics["duplicates"]]
    false_positives = [_row(confirmed[row], None, "FP", 0., _provenance_category(confirmed[row]))
                       for row in metrics["false_positive_ids"]]
    false_negatives = []
    for index in metrics["false_negative_ids"]:
        category = "FN_REVIEW_ONLY" if index in metrics["review_gt_ids"] else \
            "FN_SUPPRESSED" if index in metrics["suppressed_gt_ids"] else "FN_UNKNOWN"
        false_negatives.append(_row(None, truth[index], "FN", 0., category))
    review_rows = [_row(review[row], truth[col], "REVIEW_MATCH", score)
                   for row, col, score in _match_rows(review, truth, threshold)[0]]
    suppressed_rows = [_row(suppressed[row], truth[col], "SUPPRESSED_MATCH", score)
                       for row, col, score in _match_rows(suppressed, truth, threshold)[0]]
    return {"metrics": metrics, "gt_cr_matches": matches, "duplicates": duplicates,
            "false_positives": false_positives, "false_negatives": false_negatives,
            "review_matches": review_rows, "suppressed_matches": suppressed_rows}


def evaluation_overlay(image, result, truth, threshold=.3):
    canvas = image.copy()
    artifacts = build_evaluation_artifacts(result, truth, threshold)
    color = {"TP": (255, 0, 0), "DUPLICATE_TP": (0, 165, 255), "FP": (0, 0, 255), "FN": (255, 0, 180)}
    for row in artifacts["gt_cr_matches"] + artifacts["duplicates"] + artifacts["false_positives"]:
        region = next((item for item in result.get("all_change_regions", [])
                       if item.get("change_id") == row["change_id"]), None)
        if region:
            x1, y1, x2, y2 = [int(value) for value in region["bbox"]]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color[row["match_type"]], 2)
    for row in artifacts["false_negatives"]:
        x1, y1, x2, y2 = [int(value) for value in row.get("bbox", [0, 0, 0, 0])]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color["FN"], 2)
    return canvas, artifacts
