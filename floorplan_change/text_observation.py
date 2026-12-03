"""Coordinate-safe OCR observations and non-destructive evidence linking."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import re
import unicodedata

import cv2
import numpy as np


class OCRObservationError(ValueError):
    """Raised when an OCR view or observation violates its coordinate contract."""


_VL_LOCATION_GROUP = re.compile(r"(?:<\|LOC_(\d+)\|>\s*){8}")


@dataclass(frozen=True)
class OCRView:
    view_id: str
    method: str
    image: np.ndarray
    native_to_view: np.ndarray
    metadata: dict


def _translation(x, y):
    return np.array([[1., 0., -float(x)],
                     [0., 1., -float(y)],
                     [0., 0., 1.]], dtype=np.float64)


def _masked_crop(image, mask, x1, y1, x2, y2):
    crop = image[y1:y2, x1:x2].copy()
    crop_mask = mask[y1:y2, x1:x2]
    crop[~crop_mask] = 255
    return crop


def _axis_starts(length, tile_size, overlap):
    if length <= tile_size:
        return [0]
    step = tile_size - overlap
    starts = list(range(0, length - tile_size + 1, step))
    final = length - tile_size
    if starts[-1] != final:
        starts.append(final)
    return starts


def make_ocr_views(image, roi_mask, *, tile_size=1024, overlap=256):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
            image.ndim != 3 or image.shape[2] != 3):
        raise OCRObservationError("OCR input must be a uint8 BGR image.")
    if (not isinstance(roi_mask, np.ndarray) or roi_mask.dtype != np.bool_ or
            roi_mask.shape != image.shape[:2] or not np.any(roi_mask)):
        raise OCRObservationError("OCR ROI must be a nonempty boolean image mask.")
    if (isinstance(tile_size, bool) or not isinstance(tile_size, int) or
            tile_size <= 0 or isinstance(overlap, bool) or
            not isinstance(overlap, int) or not 0 <= overlap < tile_size):
        raise OCRObservationError("Tile size must be positive and overlap smaller than tile size.")

    ys, xs = np.nonzero(roi_mask)
    x1, y1 = int(xs.min()), int(ys.min())
    x2, y2 = int(xs.max()) + 1, int(ys.max()) + 1
    crop_mask = roi_mask[y1:y2, x1:x2]
    crop = _masked_crop(image, roi_mask, x1, y1, x2, y2)
    crop_height, crop_width = crop.shape[:2]
    native_to_crop = _translation(x1, y1)
    views = [
        OCRView(
            "full-roi", "FULL_ROI", crop, native_to_crop,
            {"native_crop_bbox_xyxy_edge": [x1, y1, x2, y2],
             "crop_width": crop_width, "crop_height": crop_height}),
    ]

    for row, top in enumerate(_axis_starts(crop_height, tile_size, overlap)):
        for column, left in enumerate(_axis_starts(crop_width, tile_size, overlap)):
            right = min(crop_width, left + tile_size)
            bottom = min(crop_height, top + tile_size)
            tile = crop[top:bottom, left:right].copy()
            tile_mask = crop_mask[top:bottom, left:right]
            tile[~tile_mask] = 255
            views.append(OCRView(
                f"tile-r{row:02d}-c{column:02d}", "OVERLAPPING_TILE",
                tile, _translation(left, top) @ native_to_crop,
                {"native_crop_bbox_xyxy_edge": [x1 + left, y1 + top,
                                                x1 + right, y1 + bottom],
                 "tile_size": tile_size, "overlap": overlap,
                 "tile_row": row, "tile_column": column}))

    rotations = (
        (90, cv2.ROTATE_90_COUNTERCLOCKWISE,
         np.array([[0., 1., 0.], [-1., 0., float(crop_width)],
                   [0., 0., 1.]], dtype=np.float64)),
        (180, cv2.ROTATE_180,
         np.array([[-1., 0., float(crop_width)],
                   [0., -1., float(crop_height)],
                   [0., 0., 1.]], dtype=np.float64)),
        (270, cv2.ROTATE_90_CLOCKWISE,
         np.array([[0., -1., float(crop_height)], [1., 0., 0.],
                   [0., 0., 1.]], dtype=np.float64)),
    )
    for degrees, code, rotation in rotations:
        views.append(OCRView(
            f"rotated-{degrees}", "ROTATED", cv2.rotate(crop, code),
            rotation @ native_to_crop,
            {"rotation_degrees_clockwise": degrees,
             "native_crop_bbox_xyxy_edge": [x1, y1, x2, y2]}))
    return views


def make_local_crop_view(image, roi_mask, bbox_native, *, scale=2.0,
                         padding_fraction=0.25, view_id="local-crop"):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
            image.ndim != 3 or image.shape[2] != 3):
        raise OCRObservationError("OCR input must be a uint8 BGR image.")
    if (not isinstance(roi_mask, np.ndarray) or roi_mask.dtype != np.bool_ or
            roi_mask.shape != image.shape[:2]):
        raise OCRObservationError("OCR ROI must be a boolean image mask.")
    box = np.asarray(bbox_native, dtype=np.float64)
    if (box.shape != (4,) or not np.isfinite(box).all() or
            box[2] <= box[0] or box[3] <= box[1]):
        raise OCRObservationError("Local crop requires a finite nonempty native bbox.")
    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(padding_fraction) or padding_fraction < 0:
        raise OCRObservationError("Crop scale must be positive and padding nonnegative.")

    pad_x = (box[2] - box[0]) * padding_fraction
    pad_y = (box[3] - box[1]) * padding_fraction
    height, width = roi_mask.shape
    x1 = max(0, int(math.floor(box[0] - pad_x)))
    y1 = max(0, int(math.floor(box[1] - pad_y)))
    x2 = min(width, int(math.ceil(box[2] + pad_x)))
    y2 = min(height, int(math.ceil(box[3] + pad_y)))
    crop = _masked_crop(image, roi_mask, x1, y1, x2, y2)
    output_width = max(1, int(round(crop.shape[1] * scale)))
    output_height = max(1, int(round(crop.shape[0] * scale)))
    enlarged = cv2.resize(crop, (output_width, output_height),
                          interpolation=cv2.INTER_CUBIC)
    scale_x = output_width / crop.shape[1]
    scale_y = output_height / crop.shape[0]
    native_to_view = np.array([
        [scale_x, 0., -x1 * scale_x],
        [0., scale_y, -y1 * scale_y],
        [0., 0., 1.],
    ], dtype=np.float64)
    return OCRView(
        view_id, "LOCAL_CROP", enlarged, native_to_view,
        {"native_crop_bbox_xyxy_edge": [x1, y1, x2, y2],
         "requested_scale": scale, "effective_scale_xy": [scale_x, scale_y],
         "padding_fraction": padding_fraction})


def map_view_polygon_to_native(points_view, view):
    points = np.asarray(points_view, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise OCRObservationError("OCR polygon must contain finite xy pairs.")
    if len(points) < 3:
        raise OCRObservationError("OCR polygon requires at least three points.")
    matrix = np.asarray(view.native_to_view, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise OCRObservationError("OCR view transform must be a finite 3x3 matrix.")
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise OCRObservationError("OCR view transform is singular.") from exc
    homogeneous = np.column_stack((points, np.ones(len(points))))
    mapped = homogeneous @ inverse.T
    native = mapped[:, :2] / mapped[:, 2:3]
    if not np.isfinite(native).all():
        raise OCRObservationError("Mapped OCR polygon is not finite.")
    return native


def parse_vl_spotting_output(raw_output, image_width, image_height):
    if not isinstance(raw_output, str):
        raise OCRObservationError("VLM spotting output must be a string.")
    if (isinstance(image_width, bool) or not isinstance(image_width, (int, float)) or
            not math.isfinite(image_width) or image_width <= 0 or
            isinstance(image_height, bool) or not isinstance(image_height, (int, float)) or
            not math.isfinite(image_height) or image_height <= 0):
        raise OCRObservationError("VLM model-input dimensions must be positive and finite.")

    detections = []
    cursor = 0
    for match in _VL_LOCATION_GROUP.finditer(raw_output):
        raw_text = raw_output[cursor:match.start()].strip()
        location_tokens = [
            int(item.group(1)) for item in re.finditer(
                r"<\|LOC_(\d+)\|>", match.group(0))
        ]
        cursor = match.end()
        if not raw_text or len(location_tokens) != 8:
            continue
        if any(value < 0 or value > 1000 for value in location_tokens):
            continue
        polygon = np.asarray(location_tokens, dtype=np.float64).reshape(4, 2)
        polygon[:, 0] *= float(image_width) / 1000.
        polygon[:, 1] *= float(image_height) / 1000.
        detections.append({
            "raw_text": raw_text,
            "polygon_model_input": polygon.tolist(),
            "location_tokens": location_tokens,
            "raw_segment": raw_output[match.start():match.end()],
            "output_char_span": [match.start(), match.end()],
            "coordinate_encoding": "NORMALIZED_0_TO_1000",
        })
    return detections


def classify_vl_generation_output(token_ids, eos_token_ids, max_new_tokens):
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
        raise OCRObservationError("VLM generation limit must be a positive integer.")
    if isinstance(eos_token_ids, int):
        eos_ids = {eos_token_ids}
    elif isinstance(eos_token_ids, (list, tuple, set)):
        eos_ids = set(eos_token_ids)
    else:
        raise OCRObservationError("VLM EOS token IDs must be an integer or a collection.")
    try:
        tokens = [int(token) for token in token_ids]
    except (TypeError, ValueError) as exc:
        raise OCRObservationError("VLM generated token IDs must be integers.") from exc

    eos_terminated = bool(tokens and tokens[-1] in eos_ids)
    limit_reached = len(tokens) >= max_new_tokens
    status = (
        "COMPLETED_EOS" if eos_terminated else
        "TRUNCATED_MAX_NEW_TOKENS" if limit_reached else
        "EMPTY_OUTPUT" if not tokens else
        "STOPPED_WITHOUT_EOS")
    return {
        "status": status,
        "generated_token_count": len(tokens),
        "max_new_tokens": max_new_tokens,
        "token_limit_reached": limit_reached,
        "eos_terminated": eos_terminated,
        "terminal_token_id": tokens[-1] if tokens else None,
        "generated_token_ids": tokens,
    }


def normalize_observed_text(raw_text):
    if raw_text is None:
        return None, None
    normalized = unicodedata.normalize("NFKC", str(raw_text))
    normalized = re.sub(r"\s+", "", normalized)
    numeric = None
    if re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", normalized):
        try:
            numeric = format(Decimal(normalized.replace(",", "")).normalize(), "f")
        except InvalidOperation:
            numeric = None
        if numeric is not None:
            normalized = numeric
    return normalized, numeric


def _observation_id(payload):
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), default=str).encode("utf-8")
    return "ocr:" + hashlib.sha256(encoded).hexdigest()[:20]


def make_text_observation(*, source_method, model_version, frame_id,
                          coordinate_id, view, raw_text, polygon_view=None,
                          score=None, score_semantics="NOT_PROVIDED",
                          raw_output=None, source_observation_ids=(),
                          granularity="TEXT_LINE"):
    normalized, numeric = normalize_observed_text(raw_text)
    polygon_native = None
    bbox_native = None
    direction = None
    if polygon_view is not None:
        polygon = map_view_polygon_to_native(polygon_view, view)
        polygon_native = polygon.tolist()
        bbox_native = [
            float(polygon[:, 0].min()), float(polygon[:, 1].min()),
            float(polygon[:, 0].max()), float(polygon[:, 1].max()),
        ]
        edge = polygon[1] - polygon[0]
        direction = float(math.degrees(math.atan2(edge[1], edge[0])) % 180.)
    payload = {
        "source_method": source_method, "model_version": model_version,
        "frame_id": frame_id, "view_id": view.view_id,
        "polygon_native": polygon_native, "raw_text": raw_text,
        "source_observation_ids": list(source_observation_ids),
    }
    return {
        "observation_id": _observation_id(payload),
        "source_method": source_method,
        "model_version": model_version,
        "frame_id": frame_id,
        "coordinate_id": coordinate_id,
        "location_status": "OBSERVED" if polygon_native is not None else "UNAVAILABLE",
        "granularity": granularity,
        "polygon_native": polygon_native,
        "bbox_native_xyxy_edge": bbox_native,
        "raw_text": raw_text,
        "normalized_text": normalized,
        "numeric_value_without_unit": numeric,
        "text_direction_degrees": direction,
        "score": float(score) if score is not None else None,
        "score_semantics": score_semantics,
        "view": {
            "view_id": view.view_id, "method": view.method,
            "native_to_view": np.asarray(view.native_to_view).tolist(),
            "metadata": view.metadata,
        },
        "source_observation_ids": list(source_observation_ids),
        "raw_output": raw_output,
    }


def _bbox_iou(left, right):
    if left is None or right is None:
        return 0.
    ax1, ay1, ax2, ay2 = left
    bx1, by1, bx2, by2 = right
    intersection = max(0., min(ax2, bx2) - max(ax1, bx1)) * max(
        0., min(ay2, by2) - max(ay1, by1))
    union = ((ax2 - ax1) * (ay2 - ay1) +
             (bx2 - bx1) * (by2 - by1) - intersection)
    return intersection / union if union > 0 else 0.


def link_duplicate_observations(observations, *, minimum_iou=0.5):
    if not 0. < minimum_iou <= 1.:
        raise ValueError("Duplicate-link IoU must be in (0, 1].")
    parents = list(range(len(observations)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left, right):
        first, second = find(left), find(right)
        if first != second:
            parents[max(first, second)] = min(first, second)

    for left_index, left in enumerate(observations):
        if left.get("location_status") != "OBSERVED":
            continue
        for right_index in range(left_index + 1, len(observations)):
            right = observations[right_index]
            if (left.get("frame_id") == right.get("frame_id") and
                    right.get("location_status") == "OBSERVED" and
                    _bbox_iou(left.get("bbox_native_xyxy_edge"),
                              right.get("bbox_native_xyxy_edge")) >= minimum_iou):
                union(left_index, right_index)

    groups = {}
    for index, observation in enumerate(observations):
        groups.setdefault(find(index), []).append(observation)
    links = []
    for members in groups.values():
        if len(members) < 2:
            continue
        member_ids = sorted(item["observation_id"] for item in members)
        group_id = _observation_id({"duplicate_members": member_ids})
        texts = sorted({
            item["normalized_text"] for item in members
            if item.get("normalized_text") is not None
        })
        links.append({
            "duplicate_group_id": group_id,
            "observation_ids": member_ids,
            "normalized_texts": texts,
            "recognition_agreement": (
                "AGREED" if len(texts) == 1 else
                "CONFLICT" if len(texts) > 1 else "NO_TEXT"),
        })
    return links


def compose_stacked_code_candidates(observations):
    candidates = []
    for index, upper_or_lower in enumerate(observations):
        first_text = upper_or_lower.get("normalized_text")
        first_box = upper_or_lower.get("bbox_native_xyxy_edge")
        if not first_text or first_box is None:
            continue
        first_letters = re.fullmatch(r"[A-Za-z]{1,6}", first_text)
        first_digits = re.fullmatch(r"\d{1,3}", first_text)
        if not (first_letters or first_digits):
            continue
        ax1, ay1, ax2, ay2 = first_box
        for other in observations[index + 1:]:
            if (upper_or_lower.get("frame_id") != other.get("frame_id") or
                    other.get("bbox_native_xyxy_edge") is None):
                continue
            other_text = other.get("normalized_text")
            if not other_text:
                continue
            second_letters = re.fullmatch(r"[A-Za-z]{1,6}", other_text)
            second_digits = re.fullmatch(r"\d{1,3}", other_text)
            if not ((first_letters and second_digits) or
                    (first_digits and second_letters)):
                continue
            bx1, by1, bx2, by2 = other["bbox_native_xyxy_edge"]
            x_overlap = max(0., min(ax2, bx2) - max(ax1, bx1))
            min_width = min(ax2 - ax1, bx2 - bx1)
            center_delta = abs((ax1 + ax2) / 2 - (bx1 + bx2) / 2)
            if x_overlap < .5 * min_width and center_delta > .5 * max(
                    ax2 - ax1, bx2 - bx1):
                continue
            vertical_gap = max(0., max(ay1, by1) - min(ay2, by2))
            max_height = max(ay2 - ay1, by2 - by1)
            if vertical_gap > max_height * 1.5:
                continue
            letters = first_text if first_letters else other_text
            digits = first_text if first_digits else other_text
            bbox = [min(ax1, bx1), min(ay1, by1),
                    max(ax2, bx2), max(ay2, by2)]
            sources = sorted([
                upper_or_lower["observation_id"], other["observation_id"]])
            candidate = {
                "observation_id": _observation_id({
                    "stacked_code_sources": sources, "text": f"{letters.upper()}/{digits}"}),
                "source_method": "SpatialStackedCodeComposition",
                "model_version": None,
                "frame_id": upper_or_lower["frame_id"],
                "coordinate_id": upper_or_lower["coordinate_id"],
                "location_status": "OBSERVED_REGION_ONLY",
                "granularity": "COMPOSITE_CANDIDATE",
                "polygon_native": None,
                "bbox_native_xyxy_edge": bbox,
                "raw_text": None,
                "normalized_text": f"{letters.upper()}/{digits}",
                "numeric_value_without_unit": None,
                "text_direction_degrees": None,
                "score": None,
                "score_semantics": "NOT_PROVIDED",
                "source_observation_ids": sources,
                "candidate_status": "REVIEW",
                "reason": "Position-based stacked-token hypothesis; not a direct model transcription.",
            }
            candidates.append(candidate)
    return candidates
