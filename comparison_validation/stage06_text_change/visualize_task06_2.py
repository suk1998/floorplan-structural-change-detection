"""Draw frozen automatic candidates, never using GT windows."""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_geometry.stage06_geometry_probe import REFERENCE_PATH, TARGET_PATH
from comparison_validation.stage06_text_change.review_task06_1 import mark, project_box
from comparison_validation.stage06_text_change.run_experiment import read, validate_inputs
from floorplan_change.ui.pdf_loader import load_frame

HERE = Path(__file__).resolve().parent
OUT = HERE / "task06-2"


def save(name, image):
    if not cv2.imwrite(str(OUT / name), image):
        raise OSError(f"Could not write {name}")


def paired(name, items, objects, ref, tgt, inverse, title):
    left, right = ref.image.copy(), tgt.image.copy()
    for item in items:
        rid, tid = item.get("reference_object_id"), item.get("target_object_id")
        box = item["comparison_bbox"]
        rbox = objects[rid]["native_bbox"] if rid else project_box(box, inverse)
        tbox = objects[tid]["native_bbox"] if tid else box
        label = item["candidate_id"]
        mark(left, rbox, (255, 0, 0), label, not bool(rid))
        mark(right, tbox, (0, 0, 255), label, not bool(tid))
    header = np.full((62, left.shape[1] + right.shape[1], 3), 255, np.uint8)
    cv2.putText(header, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .62, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(header, "Blue=reference / Red=target | dashed ?=projected input, not character detection | REVIEW unless explicitly supported",
                (12, 49), cv2.FONT_HERSHEY_SIMPLEX, .53, (0, 0, 0), 1, cv2.LINE_AA)
    save(name, np.vstack([header, np.hstack([left, right])]))


def main():
    ref, tgt, raster, _, _, _ = validate_inputs()
    inverse = raster["alignment_result"].target_to_reference.matrix.tolist()
    objects = {o["object_id"]: o for o in read(HERE / "task06-1" / "logical_text_objects.json")["objects"]}
    candidates = read(OUT / "text_change_candidates.json")["candidates"]
    visual = read(HERE / "t2_local_visual_evidence.json")["candidates"]
    vitems = [{"candidate_id": v["candidate_id"], "comparison_bbox": v["comparison_bbox"]} for v in visual]
    paired("automatic_all_paired.png", candidates + vitems, objects, ref, tgt, inverse,
           "ALL AUTOMATIC T1 AND ORIGINAL T2 CANDIDATES")
    paired("automatic_supported_paired.png", [c for c in candidates if c["status"] == "CHANGE_SUPPORTED"],
           objects, ref, tgt, inverse, "SUPPORTED CHANGE CANDIDATES (none established if empty)")
    paired("automatic_review_paired.png", [c for c in candidates if c["status"] in ("REVIEW", "NOT_COMPARABLE")],
           objects, ref, tgt, inverse, "UNCERTAIN / NOT COMPARABLE CANDIDATES")
    paired("automatic_ocr_paired.png", candidates, objects, ref, tgt, inverse, "OCR CANDIDATES; ALSO RETAINS UNREADABLE")
    paired("automatic_visual_paired.png", vitems, objects, ref, tgt, inverse, "ORIGINAL T2 VISUAL CANDIDATES")
    moves = read(OUT / "text_movement_candidates.json")["candidates"]
    paired("automatic_movement_paired.png", moves, objects, ref, tgt, inverse, "MOVEMENT HYPOTHESES")
    symbols = read(OUT / "symbol_change_candidates.json")["candidates"]
    sitems = []
    for item in symbols:
        ref_ids = [oid for oid in item["object_ids"] if objects[oid]["frame_role"] == "REFERENCE"]
        tgt_ids = [oid for oid in item["object_ids"] if objects[oid]["frame_role"] == "TARGET"]
        sitems.append({"candidate_id": item["candidate_id"], "comparison_bbox": item["comparison_bbox"],
                       "reference_object_id": ref_ids[0] if ref_ids else None,
                       "target_object_id": tgt_ids[0] if tgt_ids else None})
    paired("automatic_symbol_paired.png", sitems, objects, ref, tgt, inverse, "PARTIAL SYMBOL HYPOTHESES")

    text_footprint = np.zeros(tgt.image.shape[:2], np.uint8)
    for item in candidates:
        x1, y1, x2, y2 = [int(round(v)) for v in item["comparison_bbox"]]
        cv2.rectangle(text_footprint, (x1, y1), (x2, y2), 1, -1)
    text_footprint = text_footprint.astype(bool) & np.asarray(raster["alignment_result"].comparable_mask, dtype=bool)
    retained = ((raster["added_mask"] | raster["removed_mask"]) > 0)
    for name, mask in (("raster_only", retained & ~text_footprint),
                       ("text_only", text_footprint & ~retained),
                       ("common", text_footprint & retained),
                       ("union", text_footprint | retained)):
        image = tgt.image.copy()
        color = np.zeros_like(image)
        color[:, :, 2] = 255
        image[mask] = ((image[mask].astype(np.uint16) + color[mask].astype(np.uint16)) // 2).astype(np.uint8)
        cv2.rectangle(image, (8, 8), (1450, 42), (255, 255, 255), -1)
        cv2.putText(image, f"{name.upper()}: RETAINED PIXELS vs TEXT BBOX FOOTPRINT; NOT EVENT COMPARISON",
                    (12, 31), cv2.FONT_HERSHEY_SIMPLEX, .52, (0, 0, 0), 1)
        save("raster_text_footprint_" + name + ".png", image)
    print("automatic overlays written; source candidates", len(candidates), "T2", len(visual))


if __name__ == "__main__":
    main()
