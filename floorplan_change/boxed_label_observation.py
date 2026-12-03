"""Re-read observed label-frame interiors without inventing text locations."""

import hashlib
import math
import os
from pathlib import Path

import cv2

from ontology.vocabulary import resolve_space_term


KOREAN_MODEL = "korean_PP-OCRv5_mobile_rec"


def local_korean_recognizer():
    """Load only the already-installed Korean recognition model."""
    model_dir = Path.home() / ".paddlex" / "official_models" / KOREAN_MODEL
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Local Korean recognizer is missing: {model_dir}")
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    from paddleocr import TextRecognition

    reader = TextRecognition(model_name=KOREAN_MODEL, model_dir=str(model_dir),
                             device="cpu", enable_mkldnn=False)

    def recognize(image):
        results = reader.predict(image, batch_size=1)
        if len(results) != 1:
            raise ValueError("A label crop must yield exactly one recognition result.")
        payload = results[0].json["res"]
        return str(payload["rec_text"]), float(payload["rec_score"])

    return recognize


def label_frame_interior(frame, label_frame):
    """Return an observed frame's validated interior image and native bbox."""
    height, width = frame.image.shape[:2]
    if (label_frame["frame_id"] != frame.frame_id or label_frame["frame_role"] != frame.role or
            label_frame["coordinate_id"] != frame.native_coordinate.coordinate_id):
        raise ValueError("Label frame must belong to the native drawing frame.")
    box = label_frame["bbox"]
    if len(box) != 4 or not all(math.isfinite(value) for value in box):
        raise ValueError("Label frame requires finite xyxy coordinates.")
    x1, y1, x2, y2 = (math.floor(box[0]), math.floor(box[1]),
                      math.ceil(box[2]), math.ceil(box[3]))
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Label frame must be fully inside the source image.")
    inset = min(2, max(1, int(min(x2 - x1, y2 - y1) * .1)))
    crop_box = [x1 + inset, y1 + inset, x2 - inset, y2 - inset]
    if crop_box[0] >= crop_box[2] or crop_box[1] >= crop_box[3]:
        raise ValueError("Label frame interior is empty.")
    return frame.image[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]], crop_box


def recognize_label_frames(frame, label_frames, recognize):
    """Return one independent crop reading for every observed rectangle."""
    records = []
    for label_frame in label_frames:
        crop, crop_box = label_frame_interior(frame, label_frame)
        enlarged = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        text, score = recognize(enlarged)
        if not isinstance(text, str) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Recognizer returned an invalid text or confidence score.")
        term = resolve_space_term(text)
        source_id = label_frame["label_frame_observation_id"]
        identifier = hashlib.sha256((source_id + ":" + KOREAN_MODEL).encode("utf-8")).hexdigest()[:20]
        records.append({
            "observation_id": "label-reading:" + identifier,
            "frame_id": frame.frame_id, "frame_role": frame.role,
            "coordinate_id": frame.native_coordinate.coordinate_id,
            "label_frame_observation_id": source_id,
            "recognition_input_bbox_native": crop_box,
            "text_bbox_native": None, "geometry_status": "INPUT_CROP_NOT_TEXT_DETECTION",
            "model_version": KOREAN_MODEL, "preprocessing": "INTERIOR_CROP_CUBIC_4X",
            "raw_text": text, "engine_score": score,
            "canonical_space_candidate": term[0] if term else None,
            "status": "CANDIDATE" if term else "UNRESOLVED",
        })
    return records
