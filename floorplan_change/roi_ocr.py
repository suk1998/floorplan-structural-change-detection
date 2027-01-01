"""Phase 1 shape-first OCR inside selected Ref/Target ROIs."""
from importlib import import_module
import json
import re
from pathlib import Path
import cv2
import numpy as np

try:
    pytesseract = import_module("pytesseract")
    Output = pytesseract.Output
except ImportError:
    pytesseract = None
    Output = None

from .roi import roi_mask, validate_polygon
from .image_io import image_write


ROOM_VOCABULARY = ("침실", "거실", "욕실", "주방", "식당", "주방/식당", "현관",
                   "발코니", "드레스룸", "팬트리", "bedroom", "living", "bath", "kitchen",
                   "dining", "entrance", "balcony", "pantry", "closet")
WINDOW_CODES = {"PW", "WD", "AW"}


class OCRBackendUnavailable(RuntimeError):
    """OCR backend or requested language data is unavailable."""


def _target_polygon(cfg):
    if cfg.roi_polygon is not None:
        return validate_polygon(cfg.roi_polygon)
    x1, y1, x2, y2 = cfg.roi
    return ((x1, y1), (x2, y1), (x2, y2), (x1, y2))


def _mapped_polygon(polygon, matrix, shape):
    height, width = shape[:2]
    target_points = np.asarray(polygon, np.float32) * [width - 1, height - 1]
    inverse = np.linalg.inv(np.asarray(matrix, float))
    homogeneous = np.column_stack([target_points, np.ones(len(target_points))])
    ref_points = homogeneous @ inverse.T
    ref_points = ref_points[:, :2] / ref_points[:, 2:3]
    return tuple((ref_points / [width - 1, height - 1]).tolist())


def _require_backend(lang):
    if pytesseract is None or Output is None:
        raise OCRBackendUnavailable("BACKEND_UNAVAILABLE: pytesseract is not installed")
    try:
        languages = set(pytesseract.get_languages(config=""))
    except Exception as exc:
        raise OCRBackendUnavailable(f"BACKEND_UNAVAILABLE: {type(exc).__name__}") from exc
    missing = sorted(set(lang.split("+")) - languages)
    if missing:
        raise OCRBackendUnavailable(f"BACKEND_UNAVAILABLE: missing language data {','.join(missing)}")


def _dedupe(shapes):
    result = []
    for shape in sorted(shapes, key=lambda item: item["area"], reverse=True):
        x1, y1, x2, y2 = shape["bbox"]
        duplicate = any(max(0, min(x2, other[2]) - max(x1, other[0])) *
                        max(0, min(y2, other[3]) - max(y1, other[1])) > .7 * min(shape["area"], area)
                        for other, area in ((item["bbox"], item["area"]) for item in result))
        if not duplicate:
            shape["id"] = f"{shape['type'][:2].upper()}{len(result)+1:04}"
            result.append(shape)
    return result


def _shape_anchors(image, mask):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    binary = np.uint8((gray < 210) & (mask > 0)) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    rectangles, circles = [], []
    image_area = image.shape[0] * image.shape[1]
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if area < 80 or area > image_area * .15 or perimeter <= 0:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        fill = area / max(width * height, 1)
        polygon = cv2.approxPolyDP(contour, .04 * perimeter, True)
        if len(polygon) == 4 and .2 < width / max(height, 1) < 5 and fill > .35:
            box = np.array([[x, y], [x + width, y], [x + width, y + height], [x, y + height]])
            if np.all(mask[box[:, 1].clip(0, mask.shape[0]-1), box[:, 0].clip(0, mask.shape[1]-1)] > 0):
                rectangles.append({"type": "rectangle_label_box", "bbox": [x, y, x + width, y + height],
                                   "center": [x + width / 2, y + height / 2], "area": area,
                                   "fill_ratio": fill})
        circularity = 4 * np.pi * area / max(perimeter * perimeter, 1e-6)
        if circularity > .65 and .7 < width / max(height, 1) < 1.3:
            circles.append({"type": "circle_window_symbol", "bbox": [x, y, x + width, y + height],
                            "circle": [x + width / 2, y + height / 2, (width + height) / 4],
                            "center": [x + width / 2, y + height / 2], "area": area,
                            "circularity": circularity})
    return _dedupe(rectangles), _dedupe(circles)


def _crop_ocr(image, anchor, mask, lang):
    x1, y1, x2, y2 = anchor["bbox"]
    pad = 8
    left, top = max(0, x1 - pad), max(0, y1 - pad)
    right, bottom = min(image.shape[1], x2 + pad), min(image.shape[0], y2 + pad)
    crop = image[top:bottom, left:right].copy()
    crop_mask = mask[top:bottom, left:right]
    crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    crop_mask = cv2.resize(crop_mask, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
    crop = cv2.detailEnhance(crop, sigma_s=10, sigma_r=.15)
    crop[crop_mask == 0] = 255
    try:
        data = pytesseract.image_to_data(crop, lang=lang, config="--psm 7", output_type=Output.DICT)
    except Exception as exc:
        raise OCRBackendUnavailable(f"OCR_BACKEND_ERROR: {type(exc).__name__}") from exc
    records = []
    for index, text in enumerate(data.get("text", [])):
        text = str(text).strip()
        try:
            confidence = float(data["conf"][index])
        except (KeyError, TypeError, ValueError):
            confidence = -1.
        width, height = int(data["width"][index]), int(data["height"][index])
        if not text or confidence < 0 or width <= 0 or height <= 0:
            continue
        x, y = left + int(data["left"][index] / 3), top + int(data["top"][index] / 3)
        width, height = max(1, int(width / 3)), max(1, int(height / 3))
        bbox = [x, y, x + width, y + height]
        if np.all(mask[bbox[1]:bbox[3], bbox[0]:bbox[2]] > 0):
            records.append({"text": text, "bbox": bbox,
                            "center": [x + width / 2, y + height / 2], "confidence": confidence})
    return records


def _roi_room_ocr(image, mask, lang):
    x, y, width, height = cv2.boundingRect(mask)
    roi_image = image[y:y + height, x:x + width].copy()
    roi_mask_local = mask[y:y + height, x:x + width]
    roi_image[roi_mask_local == 0] = 255
    roi_image = cv2.resize(roi_image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    try:
        data = pytesseract.image_to_data(roi_image, lang=lang, config="--psm 11",
                                         output_type=Output.DICT)
    except Exception as exc:
        raise OCRBackendUnavailable(f"OCR_BACKEND_ERROR: {type(exc).__name__}") from exc
    records = []
    for index, text in enumerate(data.get("text", [])):
        text = str(text).strip()
        try:
            confidence = float(data["conf"][index])
        except (KeyError, TypeError, ValueError):
            confidence = -1.
        box_x, box_y = int(data["left"][index] / 2), int(data["top"][index] / 2)
        box_width, box_height = int(data["width"][index] / 2), int(data["height"][index] / 2)
        box_x, box_y = x + box_x, y + box_y
        if not text or confidence < 0 or box_width <= 0 or box_height <= 0 or not _room_text_valid(text):
            continue
        box_mask = mask[box_y:box_y + box_height, box_x:box_x + box_width]
        if box_mask.shape != (box_height, box_width) or not np.all(box_mask > 0):
            continue
        records.append({"type": "room_label", "text": text,
                        "bbox": [box_x, box_y, box_x + box_width, box_y + box_height],
                        "center": [box_x + box_width / 2, box_y + box_height / 2],
                        "confidence": confidence, "source": "roi_text_box"})
    return records


def _room_text_valid(text):
    compact = re.sub(r"\s+", "", text).lower()
    return any(word in compact for word in ROOM_VOCABULARY)


def _window_text_valid(text):
    compact = re.sub(r"[^A-Z0-9]", "", text.upper())
    return compact in WINDOW_CODES


def _relative_rectangle_valid(anchor, mask):
    x1, y1, x2, y2 = anchor["bbox"]
    height, width = mask.shape
    box_width, box_height = x2 - x1, y2 - y1
    aspect = box_width / max(box_height, 1)
    return (.005 <= box_width / width <= .35 and .005 <= box_height / height <= .12 and
            .25 <= aspect <= 8.)


def _relative_circle_valid(anchor, mask):
    x1, y1, x2, y2 = anchor["bbox"]
    height, width = mask.shape
    diameter = max(x2 - x1, y2 - y1)
    return .003 <= diameter / max(height, width) <= .08


def _semantic_text(text, kind):
    compact = re.sub(r"\s+", "", text)
    if not compact or len(compact) > (12 if kind == "room_label" else 6):
        return False
    if not re.search(r"[A-Za-z가-힣]", compact):
        return False
    if kind == "window_symbol":
        return bool(re.fullmatch(r"[A-Za-z가-힣0-9]{1,6}", compact))
    return not bool(re.fullmatch(r"[0-9A-Za-z]{1,3}", compact)) or len(compact) >= 2


def _records_mask(records, shape):
    mask = np.zeros(shape[:2], np.uint8)
    for record in records:
        x1, y1, x2, y2 = record["bbox"]
        cv2.rectangle(mask, (x1, y1), (x2 - 1, y2 - 1), 255, -1)
    return mask


def _process_side(image, mask, lang):
    rectangles, circles = _shape_anchors(image, mask)
    diagnostics = []
    room_labels = _roi_room_ocr(image, mask, lang)
    window_symbols = []
    for anchor in rectangles:
        if not _relative_rectangle_valid(anchor, mask):
            diagnostics.append({"id": anchor["id"], "type": "rectangle", "stage": "relative_geometry"})
            continue
        diagnostics.append({"id": anchor["id"], "type": "rectangle", "stage": "not_used_for_room_ocr"})
    for anchor in circles:
        if not _relative_circle_valid(anchor, mask):
            diagnostics.append({"id": anchor["id"], "type": "circle", "stage": "relative_geometry"})
            continue
        records = _crop_ocr(image, anchor, mask, lang)
        valid = [record for record in records if _window_text_valid(record["text"])]
        diagnostics.append({"id": anchor["id"], "type": "circle",
                            "stage": "accepted" if valid else "window_code",
                            "ocr_texts": [record["text"] for record in records]})
        window_symbols.extend({"type": "window_symbol", "anchor_id": anchor["id"], **record} for record in valid)
    canvas = image.copy()
    canvas[mask == 0] = np.uint8(canvas[mask == 0] * .35 + 150)
    for anchor, color in [(item, (0, 180, 0)) for item in rectangles] + [(item, (255, 140, 0)) for item in circles]:
        x1, y1, x2, y2 = anchor["bbox"]
        cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), color, 2)
    for record in room_labels + window_symbols:
        x1, y1, x2, y2 = record["bbox"]
        color = (0, 180, 0) if record["type"] == "room_label" else (255, 140, 0)
        cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), color, 2)
        cv2.putText(canvas, record["text"], (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
    return {"mask": mask, "rectangle_candidates": rectangles, "circle_candidates": circles,
            "room_labels": room_labels, "window_symbols": window_symbols,
            "candidate_diagnostics": diagnostics,
            "text_mask": _records_mask(room_labels + window_symbols, image.shape),
            "overlay": canvas, "backend": "available"}


def run_roi_ocr(ref_image, target_image, config, lang="kor+eng", psm=11, output_dir=None):
    from .registration import align_reference
    _require_backend(lang)
    aligned, valid, requested, alignment = align_reference(ref_image, target_image, config)
    polygon = _target_polygon(config)
    target_mask = roi_mask(target_image.shape, polygon=polygon)
    ref_polygon = _mapped_polygon(polygon, alignment["matrix"], ref_image.shape)
    ref_mask = roi_mask(ref_image.shape, polygon=ref_polygon)
    result = {"alignment": alignment, "target": _process_side(target_image, target_mask, lang),
              "ref": _process_side(ref_image, ref_mask, lang), "status": "OK",
              "roi": {"target_polygon": [list(point) for point in polygon],
                      "ref_polygon": [list(point) for point in ref_polygon]}}
    if output_dir is not None:
        export_roi_ocr(output_dir, result)
    return result


def export_roi_ocr(output_dir, result):
    folder = Path(output_dir) / "roi_ocr"
    folder.mkdir(parents=True, exist_ok=True)
    for side in ("ref", "target"):
        item = result[side]
        image_write(folder / f"{side}_text_overlay.png", item["overlay"])
        image_write(folder / f"{side}_text_mask.png", item["text_mask"])
        (folder / f"{side}_shape_anchors.json").write_text(json.dumps(
            {"rectangles": item["rectangle_candidates"], "circles": item["circle_candidates"]}, ensure_ascii=False, indent=2), encoding="utf-8")
        (folder / f"{side}_room_labels.json").write_text(json.dumps(item["room_labels"], ensure_ascii=False, indent=2), encoding="utf-8")
        (folder / f"{side}_window_symbols.json").write_text(json.dumps(item["window_symbols"], ensure_ascii=False, indent=2), encoding="utf-8")
        (folder / f"{side}_candidate_diagnostics.json").write_text(json.dumps(item["candidate_diagnostics"], ensure_ascii=False, indent=2), encoding="utf-8")
    (folder / "roi.json").write_text(json.dumps(result["roi"], ensure_ascii=False, indent=2), encoding="utf-8")
    (folder / "status.json").write_text(json.dumps({"status": result["status"], "language": "kor+eng"}, indent=2), encoding="utf-8")
    (folder / "alignment.json").write_text(json.dumps(result["alignment"], ensure_ascii=False, indent=2), encoding="utf-8")
