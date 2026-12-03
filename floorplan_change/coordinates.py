"""Affine transforms between explicitly identified coordinate frames."""
from dataclasses import dataclass
import hashlib
import json
import math

import cv2
import numpy as np

from .contracts import CoordinateFrame, CoordinateTransform, DrawingFrame


def validate_transform(matrix):
    """Return a float64 affine 3x3 matrix or reject an unstable transform."""
    try:
        result = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Transform must be a numeric affine matrix.") from exc
    if result.shape == (2, 3):
        result = np.vstack((result, [0., 0., 1.]))
    if result.shape != (3, 3) or not np.isfinite(result).all():
        raise ValueError("Transform must be a finite 2x3 or 3x3 matrix.")
    if not np.array_equal(result[2], [0., 0., 1.]):
        raise ValueError("Perspective transforms are not supported.")
    try:
        condition = np.linalg.cond(result[:2, :2])
        inverse = np.linalg.inv(result)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Transform is not invertible.") from exc
    if not np.isfinite(condition) or condition > 1e12 or not np.isfinite(inverse).all():
        raise ValueError("Transform is numerically unstable.")
    probes = np.array([[-1., -1.], [0., 0.], [1., 1.], [.37, -.41]])
    forward = probes @ result[:2, :2].T + result[:2, 2]
    restored = forward @ inverse[:2, :2].T + inverse[:2, 2]
    if not np.isfinite(restored).all() or np.max(np.abs(restored - probes)) > 1e-6:
        raise ValueError("Transform cannot maintain stable subpixel round trips.")
    return result.copy()


def _require_valid(transform):
    if not isinstance(transform, CoordinateTransform) or transform.status != "VALID" or transform.matrix is None:
        raise ValueError("A valid coordinate transform is required.")
    return validate_transform(transform.matrix)


def _id(prefix, parts):
    digest = hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()
    return f"{prefix}:{digest}"


def invert_transform(transform):
    matrix = _require_valid(transform)
    return CoordinateTransform(_id("inverse", [transform.transform_id]), transform.destination,
                               transform.source, np.linalg.inv(matrix), "inverse:" + transform.method)


def compose_transforms(*transforms):
    if not transforms:
        raise ValueError("At least one transform is required.")
    matrix = _require_valid(transforms[0])
    for previous, current in zip(transforms, transforms[1:]):
        if previous.destination != current.source:
            raise ValueError("Transform coordinate IDs or frame IDs do not connect.")
        matrix = _require_valid(current) @ matrix
    return CoordinateTransform(_id("composition", [t.transform_id for t in transforms]),
                               transforms[0].source, transforms[-1].destination, matrix, "composition")


def transform_points(points, transform, *, source=None, destination=None):
    matrix = _require_valid(transform)
    if source is not None and source != transform.source:
        raise ValueError("Point source coordinate or frame ID does not match.")
    if destination is not None and destination != transform.destination:
        raise ValueError("Point destination coordinate or frame ID does not match.")
    try:
        points = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Points must be finite xy pairs.") from exc
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Points must be finite xy pairs.")
    result = points @ matrix[:2, :2].T + matrix[:2, 2]
    if not np.isfinite(result).all():
        raise ValueError("Transformed coordinates are not finite.")
    return result


def transform_polygon(points, transform, *, source=None, destination=None):
    result = transform_points(points, transform, source=source, destination=destination)
    if len(result) < 3:
        raise ValueError("A polygon requires at least three points.")
    return result


@dataclass(frozen=True)
class TransformedBBox:
    polygon: tuple[tuple[float, float], ...]
    bbox: tuple[float, float, float, float]
    clipped_bbox: tuple[float, float, float, float] | None
    clipped_integer_bbox: tuple[int, int, int, int] | None
    reason: str | None = None
    clipped_polygon: tuple[tuple[float, float], ...] | None = None


def _clip_polygon(points, width, height):
    polygon = list(points)
    for axis, boundary, lower in ((0, 0., True), (0, float(width), False),
                                  (1, 0., True), (1, float(height), False)):
        if not polygon:
            break
        result = []
        previous = polygon[-1]
        previous_inside = previous[axis] >= boundary if lower else previous[axis] <= boundary
        for current in polygon:
            inside = current[axis] >= boundary if lower else current[axis] <= boundary
            if inside != previous_inside:
                ratio = (boundary - previous[axis]) / (current[axis] - previous[axis])
                intersection = previous + ratio * (current - previous)
                intersection[axis] = boundary
                result.append(intersection)
            if inside:
                result.append(current)
            previous, previous_inside = current, inside
        polygon = result
    return np.clip(np.asarray(polygon, dtype=np.float64).reshape(-1, 2), [0., 0.], [width, height])


def transform_bbox(bbox, transform, *, clip_size=None, source=None, destination=None, for_extraction=False):
    if for_extraction and clip_size is None:
        raise ValueError("An extraction requires explicit image bounds.")
    try:
        box = np.asarray(bbox, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Bounding box must be finite xyxy.") from exc
    if box.shape != (4,) or not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("Bounding box must be finite and nonempty xyxy.")
    x1, y1, x2, y2 = box
    polygon = transform_points([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], transform,
                               source=source, destination=destination)
    bounds = (float(polygon[:, 0].min()), float(polygon[:, 1].min()),
              float(polygon[:, 0].max()), float(polygon[:, 1].max()))
    clipped = integer = clipped_polygon = None
    reason = None
    if clip_size is not None:
        if (len(clip_size) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v <= 0
                                       for v in clip_size)):
            raise ValueError("Clip size must be positive integer width and height.")
        width, height = clip_size
        clipped_points = _clip_polygon(polygon, width, height)
        if len(clipped_points) >= 3:
            relative = clipped_points[1:] - clipped_points[0]
            area = abs(np.sum(relative[:-1, 0] * relative[1:, 1] -
                              relative[:-1, 1] * relative[1:, 0])) / 2
        else:
            area = 0.
        if area == 0:
            reason = "OUTSIDE_IMAGE"
        else:
            clipped_polygon = tuple(map(tuple, clipped_points.tolist()))
            clipped = (float(clipped_points[:, 0].min()), float(clipped_points[:, 1].min()),
                       float(clipped_points[:, 0].max()), float(clipped_points[:, 1].max()))
            if for_extraction:
                integer = (math.floor(clipped[0]), math.floor(clipped[1]),
                           math.ceil(clipped[2]), math.ceil(clipped[3]))
    return TransformedBBox(tuple(map(tuple, polygon.tolist())), bounds, clipped, integer, reason, clipped_polygon)


def opencv_center_to_edge_transform(matrix):
    center = validate_transform(matrix)
    c = np.array([[1., 0., .5], [0., 1., .5], [0., 0., 1.]])
    return validate_transform(c @ center @ np.linalg.inv(c))


def edge_to_opencv_center_transform(matrix):
    edge = validate_transform(matrix)
    c = np.array([[1., 0., .5], [0., 1., .5], [0., 0., 1.]])
    return validate_transform(np.linalg.inv(c) @ edge @ c)


def transform_mask(mask, transform, *, source=None, destination=None, mask_kind="BOOLEAN"):
    if mask_kind != "BOOLEAN":
        raise ValueError("Support masks require interpolation-specific support handling; only boolean masks are supported.")
    matrix = _require_valid(transform)
    src, dst = transform.source, transform.destination
    if source is not None and source != src or destination is not None and destination != dst:
        raise ValueError("Mask coordinate or frame ID does not match the transform.")
    if (src.convention != "PIXEL_EDGE" or dst.convention != "PIXEL_EDGE" or
            src.unit != "PIXEL" or dst.unit != "PIXEL"):
        raise ValueError("Mask transforms require pixel-edge coordinates.")
    if any(v != int(v) for v in (src.width, src.height, dst.width, dst.height)):
        raise ValueError("Mask dimensions must be integer pixels.")
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != (int(src.height), int(src.width)):
        raise ValueError("Mask must be boolean and match the source frame dimensions.")
    center = edge_to_opencv_center_transform(matrix)
    result = cv2.warpAffine(mask.astype(np.uint8), center[:2], (int(dst.width), int(dst.height)),
                            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return result.astype(bool)


def native_to_normalized(points, native):
    if not isinstance(native, CoordinateFrame) or native.space_type != "NATIVE":
        raise ValueError("Native coordinate frame is required.")
    normalized = CoordinateFrame(native.frame_id + ":normalized", native.frame_id, "NORMALIZED",
                                 1., 1., "NORMALIZED", "PIXEL_EDGE")
    transform = CoordinateTransform(_id("normalize", [native.coordinate_id]), native, normalized,
                                    np.diag([1 / native.width, 1 / native.height, 1.]), "normalize")
    return transform_points(points, transform)


def normalized_to_native(points, native):
    if not isinstance(native, CoordinateFrame) or native.space_type != "NATIVE":
        raise ValueError("Native coordinate frame is required.")
    normalized = CoordinateFrame(native.frame_id + ":normalized", native.frame_id, "NORMALIZED",
                                 1., 1., "NORMALIZED", "PIXEL_EDGE")
    transform = CoordinateTransform(_id("denormalize", [native.coordinate_id]), normalized, native,
                                    np.diag([native.width, native.height, 1.]), "denormalize")
    return transform_points(points, transform)


def pdf_page_to_native(points, frame):
    if not isinstance(frame, DrawingFrame) or frame.pdf_metadata is None:
        raise ValueError("A PDF frame with rendering metadata is required.")
    return transform_points(points, frame.pdf_metadata.page_to_native, destination=frame.native_coordinate)


def native_to_pdf_page(points, frame):
    if not isinstance(frame, DrawingFrame) or frame.pdf_metadata is None:
        raise ValueError("A PDF frame with rendering metadata is required.")
    return transform_points(points, frame.pdf_metadata.native_to_page, source=frame.native_coordinate)
