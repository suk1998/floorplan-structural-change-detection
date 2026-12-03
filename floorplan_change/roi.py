"""Explicit subject regions in normalized original-Target coordinates."""
import math
import hashlib
import json
import cv2
import numpy as np

from .contracts import ComparisonROI


def validate_polygon(points):
    try:
        if not 3 <= len(points) <= 64 or any(len(p) != 2 for p in points):
            raise ValueError
        points = tuple(tuple(float(v) for v in p) for p in points)
        if any(not math.isfinite(v) or not 0 <= v <= 1 for p in points for v in p):
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ValueError("건축물 ROI는 0~1 범위의 [x,y] 꼭짓점 3~64개로 지정하세요.") from exc
    if points[0] == points[-1]:
        points = points[:-1]
    if len(set(points)) != len(points) or len(points) < 3:
        raise ValueError("ROI 꼭짓점이 중복되거나 부족합니다.")
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    def intersects(a, b, c, d):
        def on_segment(a, b, p):
            return (abs(cross(a, b, p)) < 1e-12 and
                    min(a[0], b[0])-1e-12 <= p[0] <= max(a[0], b[0])+1e-12 and
                    min(a[1], b[1])-1e-12 <= p[1] <= max(a[1], b[1])+1e-12)
        return (cross(a, b, c)*cross(a, b, d) < 0 and cross(c, d, a)*cross(c, d, b) < 0 or
                any((on_segment(a, b, c), on_segment(a, b, d), on_segment(c, d, a), on_segment(c, d, b))))
    n = len(points)
    for i in range(n):
        for j in range(i+1, n):
            if j == i+1 or (i == 0 and j == n-1):
                continue
            if intersects(points[i], points[(i+1) % n], points[j], points[(j+1) % n]):
                raise ValueError("ROI 외곽선이 교차합니다. 외곽을 따라 순서대로 선택하세요.")
    area = abs(sum(points[i][0]*points[(i+1) % n][1] -
                   points[(i+1) % n][0]*points[i][1] for i in range(n))) / 2
    if area < 1e-8:
        raise ValueError("ROI 면적이 너무 작습니다.")
    return points


def roi_mask(shape, roi=None, polygon=None):
    h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    if polygon is not None:
        points = validate_polygon(polygon)
        pixels = np.rint(np.array(points) * [w-1, h-1]).astype(np.int32)
        cv2.fillPoly(mask, [pixels], 255)
    elif roi is not None:
        x1, y1, x2, y2 = roi
        mask[int(y1*h):int(y2*h), int(x1*w):int(x2*w)] = 255
    else:
        raise ValueError("대상 건축물의 ROI를 먼저 선택하세요. 전체 도면은 자동으로 비교하지 않습니다.")
    if not mask.any():
        raise ValueError("비교할 건축물 영역이 너무 작습니다.")
    return mask


def comparison_roi(frame_id, mask, roi=None, polygon=None):
    """Bind the existing manual Target ROI to its source frame."""
    if polygon is not None:
        points = validate_polygon(polygon)
    elif roi is not None:
        height, width = mask.shape
        x, y, box_width, box_height = cv2.boundingRect(mask)
        if box_width == 1 or box_height == 1:
            x1, y1, x2, y2 = roi
        else:
            x1, y1 = x / (width - 1), y / (height - 1)
            x2, y2 = (x + box_width - 1) / (width - 1), (y + box_height - 1) / (height - 1)
        points = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
    else:
        raise ValueError("자동 ROI를 확인할 수 없습니다. Target 평면 ROI를 직접 선택하세요.")
    identity = json.dumps({"frame_id": frame_id, "roi": roi, "polygon": polygon},
                          sort_keys=True, separators=(",", ":"))
    roi_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    convention = ("LEGACY_NORMALIZED_RECTANGLE" if polygon is None and roi is not None and
                  (box_width == 1 or box_height == 1) else "LEGACY_NORMALIZED_CENTER_POLYGON")
    return ComparisonROI(roi_id, frame_id, "MANUAL", tuple(points), mask,
                         frame_id + ":native", convention)


def roi_file_settings(data):
    """Read either the existing polygon list or a normalized rectangle."""
    if isinstance(data, dict):
        if set(data) != {"roi"}:
            raise ValueError("ROI JSON은 다각형 목록 또는 roi 사각형을 포함해야 합니다.")
        rectangle = data["roi"]
        if (not isinstance(rectangle, list) or len(rectangle) != 4 or
                any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in rectangle)):
            raise ValueError("ROI 사각형은 숫자 네 개로 지정하세요.")
        return {"roi": tuple(rectangle)}
    return {"roi_polygon": data}


def preview_roi(image, mask):
    preview = image.copy()
    preview[mask == 0] = np.uint8(preview[mask == 0] * .3 + 140)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(preview, contours, -1, (70, 160, 20), 2)
    return preview
