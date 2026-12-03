"""One set of regions drives the original-Target overlay, CSV and JSON."""
import csv
import io
import json
from pathlib import Path
import cv2
import numpy as np


COLUMNS = ["변경_ID", "분류", "위치", "변경_유형", "x", "y", "너비", "높이", "추가_픽셀", "삭제_픽셀", "변경_요약"]
ADDED_COLOR = (0, 150, 240)
REMOVED_COLOR = (200, 40, 180)
BOTH_COLOR = (220, 100, 40)


def describe(changes, shape):
    h, w = shape[:2]
    rows = []
    for c in changes:
        x1, y1, x2, y2 = c["bbox"]
        x, y = (x1+x2)/2, (y1+y2)/2
        location = ["상단", "중앙", "하단"][min(2, int(y/h*3))] + " " + ["좌측", "중앙", "우측"][min(2, int(x/w*3))]
        kind = "추가·삭제" if len(c["change_types"]) == 2 else "추가" if c["added_pixels"] else "삭제"
        summary = f"{location}: {kind} (추가 {c['added_pixels']}px, 삭제 {c['removed_pixels']}px)"
        c.update(location=location, summary=summary)
        rows.append(dict(zip(COLUMNS, [c["change_id"], c.get("classification", ""), location, kind, x1, y1, x2-x1, y2-y1,
                                      c["added_pixels"], c["removed_pixels"], summary])))
    return rows


def render(target, added, removed, changes, comparison_mask=None):
    canvas = target.copy()
    canvas[added & ~removed] = ADDED_COLOR
    canvas[removed & ~added] = REMOVED_COLOR
    canvas[added & removed] = BOTH_COLOR
    numbered = canvas.copy()
    h, w = target.shape[:2]
    for c in changes:
        x1, y1, x2, y2 = c["bbox"]
        cv2.rectangle(numbered, (x1, y1), (x2-1, y2-1), (20, 100, 230), 1)
        size, baseline = cv2.getTextSize(c["change_id"], cv2.FONT_HERSHEY_SIMPLEX, .45, 1)
        tx = max(0, min(x1, w-size[0]-2))
        ty = min(h-baseline-1, max(size[1]+3, y1-3))
        cv2.rectangle(numbered, (tx, ty-size[1]-2), (min(w-1, tx+size[0]+1), ty+baseline), (255, 255, 255), -1)
        cv2.putText(numbered, c["change_id"], (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, .45, (20, 70, 200), 1, cv2.LINE_AA)
    if comparison_mask is not None:
        numbered[comparison_mask == 0] = target[comparison_mask == 0]
    return canvas, numbered


def csv_bytes(rows, columns=COLUMNS):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def export(output, result):
    output = Path(output)
    def image(name, array):
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, data = cv2.imencode(".png", array)
        if not ok:
            raise OSError(f"이미지 저장 실패: {path}")
        data.tofile(str(path))
    def document(name, data):
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    image("visual/target_change_regions.png", result["target_result"])
    image("visual/target_numbered_regions.png", result["target_numbered_result"])
    image("visual/structural_target_change_regions.png", result["structural_target_result"])
    image("visual/structural_target_numbered_regions.png", result["structural_target_numbered_result"])
    image("visual/aligned_reference.png", result["aligned_reference"])
    image("visual/target_roi.png", result["roi_preview"])
    for key in ("added_mask", "removed_mask", "subject_roi_mask", "support_mask",
                "reliable_mask", "comparison_mask", "uncompared_mask"):
        image(f"masks/{key}.png", result[key])
    document("data/change_report.json", result["changes"])
    document("data/structural_candidates.json", result.get("structural_candidates", []))
    document("data/non_structural_regions.json", result.get("non_structural_regions", []))
    document("data/review_regions.json", result.get("review_regions", []))
    for category, mask in result.get("classification_masks", {}).items():
        image(f"masks/{category.lower()}.png", mask)
    document("data/run_manifest.json", result["manifest"])
    document("data/suppressed_regions.json", result["rejected_candidates"])
    report = output / "report/change_report.csv"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_bytes(csv_bytes(result["rows"]))
    if "evaluation" in result:
        image("evaluation/overlay.png", result["evaluation"]["overlay"])
        document("evaluation/metrics.json", result["evaluation"]["metrics"])
        document("evaluation/matches.json", {k: v for k, v in result["evaluation"].items() if k not in ("overlay", "metrics")})
