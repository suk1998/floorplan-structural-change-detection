"""Visualize the existing GLM-OCR common-crop results on the source drawings."""

import json
import sys
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_ocr.task05_2_2_probe import _load_common_frame

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "task05-2-2"
FONT_PATH = Path(r"C:\Windows\Fonts\malgun.ttf")
RED = (210, 45, 30)


def join_results(entries, results):
    by_id = {}
    for result in results:
        crop_id = result["crop_id"]
        if crop_id in by_id:
            raise ValueError(f"Duplicate GLM result: {crop_id}")
        by_id[crop_id] = result
    ids = [entry["crop_id"] for entry in entries]
    if len(set(ids)) != len(ids) or set(ids) != set(by_id):
        raise ValueError("Manifest and GLM results must have matching unique crop IDs")
    return [(entry, by_id[entry["crop_id"]]) for entry in entries]


def _intersects(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _label_positions(boxes, width, height):
    occupied = list(boxes)
    positions = []
    for x1, y1, x2, y2 in boxes:
        chosen = None
        for radius in range(0, max(width, height), 20):
            for dx in range(-radius, radius + 1, 20):
                for dy in (-radius, radius):
                    x = max(0, min(width - 36, x1 + dx))
                    y = max(0, min(height - 20, y1 + dy - 20))
                    candidate = (x, y, x + 36, y + 20)
                    if not any(_intersects(candidate, other) for other in occupied):
                        chosen = candidate
                        break
                if chosen:
                    break
            if chosen:
                break
        if chosen is None:
            raise ValueError(f"No label space near crop {(x1, y1, x2, y2)}")
        positions.append(chosen)
        occupied.append(chosen)
    return positions


def _wrap(draw, text, font, max_width):
    lines = []
    for paragraph in text.split("\n"):
        line = ""
        for char in paragraph:
            if line and draw.textlength(line + char, font=font) > max_width:
                lines.append(line)
                line = ""
            line += char
        lines.append(line)
    return lines


def build_visuals(output_dir=OUTPUT):
    manifest = json.loads((BASE / "task05-2_common_crop_manifest.json").read_text(
        encoding="utf-8"))
    evidence = json.loads((OUTPUT / "glm_ocr_evidence.json").read_text(
        encoding="utf-8"))
    if evidence["model_id"] != "zai-org/GLM-OCR":
        raise ValueError("Unexpected model in GLM evidence")
    joined = join_results(manifest["entries"], evidence["crops"])
    if not FONT_PATH.exists():
        raise FileNotFoundError(f"Korean-capable font not found: {FONT_PATH}")
    font = ImageFont.truetype(str(FONT_PATH), 21)
    small = ImageFont.truetype(str(FONT_PATH), 16)
    label_font = ImageFont.truetype(str(FONT_PATH), 14)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    for role, prefix in (("REFERENCE", "A"), ("TARGET", "B")):
        records = [(entry, result) for entry, result in joined
                   if entry["frame_role"] == role]
        if len(records) != 20:
            raise ValueError(f"Expected 20 {role} crops, found {len(records)}")
        frame = _load_common_frame(role)
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        width, height = image.size
        boxes = [tuple(map(int, entry["native_crop_bbox_xyxy_edge"]))
                 for entry, _ in records]
        if any(not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height)
               for x1, y1, x2, y2 in boxes):
            raise ValueError(f"Invalid native crop bbox in {role}")
        positions = _label_positions(boxes, width, height)
        drawing = ImageDraw.Draw(image)
        for box in boxes:
            drawing.rectangle(box, outline=RED, width=2)
        for index, (box, label) in enumerate(zip(boxes, positions), 1):
            x1, y1, _, _ = box
            lx1, ly1, lx2, ly2 = label
            drawing.line((x1, y1, (lx1 + lx2) // 2, (ly1 + ly2) // 2),
                         fill=RED, width=1)
            drawing.rectangle(label, fill="white", outline=RED, width=1)
            drawing.text((lx1 + 2, ly1), f"{prefix}{index:02}", font=label_font,
                         fill=RED)

        # Preserve the entire native drawing at 1:1; the comparison is outside it.
        canvas = Image.new("RGB", (width + 1440, height), "white")
        canvas.paste(image, (0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.text((width + 18, 12), f"{role} - GLM-OCR (zai-org/GLM-OCR)",
                  font=font, fill="black")
        draw.text((width + 18, 44),
                  "Red boxes = input crops, NOT detected text locations",
                  font=small, fill=RED)
        draw.text((width + 18, 68),
                  "Output is not verified correctness; see source crop and raw evidence.",
                  font=small, fill="black")

        for index, (entry, result) in enumerate(records):
            column, row = divmod(index, 10)
            x, y = width + 15 + column * 710, 105 + row * 155
            draw.rectangle((x, y, x + 695, y + 147), outline=(190, 190, 190))
            draw.text((x + 7, y + 5), f"{prefix}{index + 1:02}",
                      font=font, fill=RED)
            crop_path = Path(entry["crop_path"])
            if not crop_path.is_file():
                raise FileNotFoundError(f"Missing original crop: {crop_path}")
            with Image.open(crop_path) as source:
                crop = source.convert("RGB")
            scale = min(210 / crop.width, 110 / crop.height)
            crop = crop.resize((max(1, round(crop.width * scale)),
                                max(1, round(crop.height * scale))),
                               Image.Resampling.NEAREST)
            canvas.paste(crop, (x + 7, y + 31))
            status = result["status"]
            text = result.get("raw_output", "")
            if status != "SUCCEEDED":
                text = f"Execution {status}: {result.get('error', '')}"
            elif not text:
                text = "[Empty output]"
            draw.text((x + 225, y + 5), "GLM output:", font=small, fill="black")
            lines = _wrap(draw, text, font, 455)
            if len(lines) > 5:
                raise ValueError(f"Output too long for visual cell: {entry['crop_id']}")
            for line_index, line in enumerate(lines):
                draw.text((x + 225, y + 27 + line_index * 23), line,
                          font=font, fill="black")

        path = output_dir / f"{role.lower()}_glm_ocr_drawing_crop_comparison.png"
        canvas.save(path)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for output_path in build_visuals():
        print(output_path)
