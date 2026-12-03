"""Geometric frame crops shared by circular-symbol observation and matching."""

import math
from typing import Any

import cv2
import numpy as np

from floorplan_change.contracts import DrawingFrame
from floorplan_change.coordinates import transform_bbox, transform_points


def frame_crops(frame: DrawingFrame, circle: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Partition original pixels at the frame midline, never at the ink bounds."""
    if (circle["frame_id"] != frame.frame_id or
            circle["coordinate_id"] != frame.native_coordinate.coordinate_id):
        raise ValueError("Circle observation must belong to the same native drawing frame.")
    x1, y1, x2, y2 = circle["bbox_native"]
    cx, cy = circle["center_native"]
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2, cx, cy)):
        raise ValueError("Circle coordinates must be finite.")
    if not (0 <= x1 < cx < x2 <= frame.width and 0 <= y1 < cy < y2 <= frame.height):
        raise ValueError("Circle frame must be nonempty and fully inside the source image.")
    if not np.allclose([cx, cy], [(x1+x2)/2, (y1+y2)/2], rtol=0, atol=1e-6):
        raise ValueError("Existing circle center disagrees with its bounding frame.")
    left, top, right, bottom = math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)
    split = round(cy)
    if not top < split < bottom:
        raise ValueError("Circle frame is too small for nonempty upper and lower crops.")
    original = frame.image[top:bottom, left:right]
    upper = frame.image[top:split, left:right]
    lower = frame.image[split:bottom, left:right]
    rx, ry = (x2-x1)/2, (y2-y1)/2
    geometry = {
        "center_native": [cx, cy], "bbox_native": [x1, y1, x2, y2],
        "radius_native_px": (rx+ry)/2, "half_extents_native_px": [rx, ry],
        "radius_basis": "MEAN_HALF_BBOX_EXTENTS_OF_EXISTING_APPROXIMATE_CIRCLE",
        "crop_bbox_native": [left, top, right, bottom],
        "upper_bbox_native": [left, top, right, split],
        "lower_bbox_native": [left, split, right, bottom],
        "split_y_native": cy, "split_pixel_edge_native": split,
        "split_basis": "CIRCLE_FRAME_HORIZONTAL_MIDLINE_NOT_DETECTED_DIVIDER",
        "detected_divider": None,
    }
    if frame.pdf_metadata is not None:
        transform = frame.pdf_metadata.native_to_page
        center, x_end, y_end = transform_points(
            [[cx, cy], [cx+rx, cy], [cx, cy+ry]], transform)
        radii = [float(np.linalg.norm(np.array(point)-center)) for point in (x_end, y_end)]
        geometry["pdf_page"] = {
            "coordinate_id": transform.destination.coordinate_id,
            "center": center.tolist(), "radius_points": sum(radii)/2,
            "half_extent_lengths_points": radii,
            "frame_polygon": transform_bbox(circle["bbox_native"], transform).polygon,
            "native_to_page_transform_id": transform.transform_id,
        }
    return geometry, {
        "original": original, "upper": upper, "lower": lower,
        "upper_64x32": cv2.resize(upper, (64, 32), interpolation=cv2.INTER_NEAREST),
        "lower_64x32": cv2.resize(lower, (64, 32), interpolation=cv2.INTER_NEAREST),
    }
