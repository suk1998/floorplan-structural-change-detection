"""Post-candidate generation review of two existing GT descriptions."""

import json
import math

import cv2
import numpy as np

from comparison_validation.stage06_text_change.run_experiment import (
    HERE, draw_box, read, save, validate_inputs, write,
)
from comparison_validation.stage06_text_change.text_change import local_visual_masks, observation_coverage
from floorplan_change.coordinates import transform_bbox
from floorplan_change.difference import difference_masks


def main():
    correspondence = read(HERE / "text_correspondence_evidence.json")
    candidates = read(HERE / "t1_ocr_change_evidence.json")["candidates"]
    groups = {g["anchor_observation_id"]: g for g in correspondence["groups"]}
    ref, target, raster, cfg, _, _ = validate_inputs()
    alignment = raster["alignment_result"]
    raw_add, raw_rem = difference_masks(
        alignment.aligned_reference, target.image, alignment.comparable_mask, cfg)
    retained = (raster["added_mask"] | raster["removed_mask"]) > 0
    coverage = observation_coverage(correspondence["groups"], target.image.shape[:2],
                                    alignment.comparable_mask)
    methods = local_visual_masks(alignment.aligned_reference, target.image, coverage)
    canvases = [ref.image.copy(), target.image.copy()]
    panels = []
    reviews = []
    for number, old, new in ((1, "1,220", "1,240"), (2, "1,600", "1,580")):
        found = [c for c in candidates if c.get("reference_raw_text") == old
                 and c.get("target_raw_text") == new]
        if not found:
            raise RuntimeError(f"No already-generated OCR candidate for review #{number}")
        candidate = found[0]
        link = candidate["correspondence"]
        r = groups[link["reference_id"]]["source_observations"][0]
        t = groups[link["target_id"]]["source_observations"][0]
        for canvas, observation, color in ((canvases[0], r, (255, 0, 0)),
                                            (canvases[1], t, (0, 0, 255))):
            box = observation["native_bbox_xyxy_edge"]
            draw_box(canvas, box, color)
            cv2.putText(canvas, str(number), (int(box[0]), max(15, int(box[1])-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1, cv2.LINE_AA)
        x1, y1, x2, y2 = candidate["comparison_bbox"]
        x1, y1 = max(0, math.floor(x1)-12), max(0, math.floor(y1)-12)
        x2, y2 = min(target.width, math.ceil(x2)+12), min(target.height, math.ceil(y2)+12)
        target_box = [x1, y1, x2, y2]
        transformed = transform_bbox(target_box, alignment.target_to_reference,
                                     clip_size=(ref.width, ref.height), for_extraction=True)
        if transformed.clipped_integer_bbox is None:
            raise ValueError("Reference crop is outside image")
        rx1, ry1, rx2, ry2 = transformed.clipped_integer_bbox
        ref_crop = ref.image[ry1:ry2, rx1:rx2]
        tgt_crop = target.image[y1:y2, x1:x2]
        diff = cv2.absdiff(alignment.aligned_reference[y1:y2, x1:x2], tgt_crop)
        parts = []
        for title, image in (("Reference native", ref_crop), ("Target native", tgt_crop),
                             ("Aligned absolute difference x3", np.minimum(diff.astype(np.uint16)*3, 255).astype(np.uint8))):
            image = cv2.resize(image, (320, 160), interpolation=cv2.INTER_NEAREST)
            header = np.full((32, 320, 3), 255, np.uint8)
            cv2.putText(header, title, (5, 23), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1)
            parts.append(np.vstack([header, image]))
        footer = np.full((38, 960, 3), 255, np.uint8)
        label = f"#{number}: {old} -> {new}; {candidate['candidate_id']}; correspondence ambiguous"
        cv2.putText(footer, label, (5, 25), cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 0, 0), 1)
        panels.append(np.vstack([np.hstack(parts), footer]))
        area = np.s_[y1:y2, x1:x2]
        reviews.append({
            "gt_number": number, "candidate_id": candidate["candidate_id"],
            "reference_observation_id": r["observation_id"],
            "target_observation_id": t["observation_id"],
            "reference_native_bbox": r["native_bbox_xyxy_edge"],
            "target_native_bbox": t["native_bbox_xyxy_edge"],
            "reference_crop_bbox": [rx1, ry1, rx2, ry2], "target_crop_bbox": target_box,
            "raw_ocr": [r["raw_text"], t["raw_text"]],
            "detectors": [r["engine_id"], t["engine_id"]],
            "correspondence_status": link["status"],
            "raster_raw_pixels_in_crop": int((raw_add | raw_rem)[area].sum()),
            "raster_retained_pixels_in_crop": int(retained[area].sum()),
            "visual_method_pixels_in_crop": {
                name: int((added | removed)[area].sum()) for name, (added, removed) in methods.items()},
            "visual_method_mask": "DETECTOR_POLYGON_UNION_INTERSECT_COMPARABLE",
            "review_status": "CROP_GENERATED_VISUAL_REVIEW_PENDING",
            "limitation": "Whole crop counts may contain adjacent geometry; not event attribution.",
        })
    cv2.putText(canvases[0], "REFERENCE - blue observed OCR boxes", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 0, 0), 1)
    cv2.putText(canvases[1], "TARGET - red observed OCR boxes", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 1)
    save(HERE / "post_gt_review_numbered_pair.png", np.hstack(canvases))
    save(HERE / "post_gt_review_crops.png", np.vstack(panels))
    write(HERE / "gt_review_crop_manifest.json", {
        "status": "CROPS_GENERATED_NOT_AUTOMATICALLY_REVIEWED", "crop_examples": reviews,
        "other_gt_events": "NOT_EVALUATED",
        "selection": "GT descriptions used only after preliminary candidate JSON generation",
        "metrics": "NOT_COMPUTED; GT has no native spatial binding",
    })
    print(json.dumps(reviews, ensure_ascii=False))


if __name__ == "__main__":
    main()
