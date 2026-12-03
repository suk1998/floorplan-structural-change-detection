"""Prepare bounded symbol preprocessing inputs from existing frozen crops."""

import math
import sys
import time
from pathlib import Path

import cv2
import fitz
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_ocr.ocr_runner import REFERENCE_PATH, TARGET_PATH
from comparison_validation.stage06_ocr.task05_3_probe import BASE, MANIFEST, OUTPUT, load_json, write_json


def local_pdf_render(pdf, bbox, zoom):
    """Render a native 2x bbox on an unrotated PDF page without rendering the page."""
    x1, y1, x2, y2 = bbox
    with fitz.open(str(pdf)) as doc:
        page = doc[3]
        if page.rotation != 0 or page.rect.x0 != 0 or page.rect.y0 != 0:
            raise ValueError("Local renderer requires an unrotated zero-origin page")
        clip = fitz.Rect(x1 / 2, y1 / 2, x2 / 2, y2 / 2)
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip,
                              colorspace=fitz.csRGB, alpha=False)
        rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        # Native -> zoomed page -> local pixmap pixel edges.
        transform = [[zoom / 2, 0, -pix.x], [0, zoom / 2, -pix.y], [0, 0, 1]]
        return bgr, transform, [pix.x, pix.y]


def match_geometry(entry, groups):
    x1, y1, x2, y2 = entry["native_crop_bbox_xyxy_edge"]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    matches = []
    for group in groups:
        gx, gy = group["native_center_xy"]
        distance = math.hypot(gx - cx, gy - cy)
        if (distance <= .1 * min(x2 - x1, y2 - y1)
                and {"HOUGH_CIRCLE", "CONTOUR_ELLIPSE"} <= set(group["source_methods"])):
            matches.append((distance, group))
    matches.sort(key=lambda item: item[0])
    return matches[0][1] if matches else None


def masking_inputs(image, bbox, geometry):
    """Restrict the outside of an existing observed ellipse, preserving original."""
    x1, y1, _, _ = bbox
    center = tuple(int(round(v - offset)) for v, offset in
                   zip(geometry["native_center_xy"], (x1, y1)))
    axes = tuple(max(1, int(round(v / 2))) for v in geometry["native_axes_xy"])
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.ellipse(mask, center, axes, geometry["native_angle_degrees"],
                0, 360, 255, -1)
    restricted = image.copy()
    restricted[mask == 0] = 255
    removed = np.any(image != restricted, axis=2)
    return restricted, (removed.astype(np.uint8) * 255)


def projection_components(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    components = [[int(v) for v in stats[i, :5]]
                  for i in range(1, count)]
    return {
        "threshold": "Otsu binary inverse",
        "components_xywh_area": components,
        "horizontal_projection": np.count_nonzero(ink, axis=1).tolist(),
        "vertical_projection": np.count_nonzero(ink, axis=0).tolist(),
        "separation_status": "NOT_EVALUATED_NO_VERIFIED_COMPONENT_ASSOCIATION",
    }


def boundary_removal_assessment(image, bbox, geometry):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    center = tuple(int(round(v - offset)) for v, offset in
                   zip(geometry["native_center_xy"], bbox[:2]))
    axes = tuple(max(1, int(round(v / 2))) for v in geometry["native_axes_xy"])
    band = np.zeros_like(ink)
    cv2.ellipse(band, center, axes, geometry["native_angle_degrees"], 0, 360, 255, 5)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    candidates = []
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < 15:
            continue
        pixels = labels == index
        fraction = float(np.count_nonzero(pixels & (band > 0)) / area)
        if fraction > .95:
            candidates.append({"component_area": area, "fraction_in_boundary_band": fraction})
    return {
        "status": "NOT_APPLIED",
        "reason": "No component can be asserted to be only boundary without human verification.",
        "boundary_band_width_native_px": 5,
        "minimum_component_area": 15,
        "minimum_fraction_in_band": .95,
        "boundary_only_component_candidates": candidates,
        "observed_possible_dividers": len(geometry.get("internal_dividers", [])),
        "pixels_removed": 0,
    }


def prepare_symbol_inputs():
    started = time.perf_counter()
    manifest = load_json(MANIFEST)
    geometry = load_json(BASE / "symbol_ppocr_recognition_evidence.json")
    selected = [entry for entry in manifest["entries"] if entry["category"] == "SYMBOL"]
    if len(selected) != 4:
        raise ValueError("Expected the four frozen common-crop symbol entries")
    output_dir = OUTPUT / "symbol_preprocessing"
    output_dir.mkdir(parents=True, exist_ok=True)
    records, samples = [], []
    for entry in selected:
        role = entry["frame_role"]
        frame_meta = geometry["frames"][role]
        source = cv2.imread(entry["crop_path"])
        if source is None:
            raise FileNotFoundError(entry["crop_path"])
        bbox = entry["native_crop_bbox_xyxy_edge"]
        if source.shape[:2] != (bbox[3] - bbox[1], bbox[2] - bbox[0]):
            raise ValueError(f"Original crop dimensions disagree: {entry['crop_id']}")
        candidate = match_geometry(entry, frame_meta["recognition_crop_groups"])
        if candidate is None:
            raise ValueError(f"No corroborated existing boundary for {entry['crop_id']}")
        gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
        otsu_threshold, otsu = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        variants = [
            ("P0_original", source, {"source": "native 2x raster"}),
            ("P2_grayscale", gray, {}),
            ("P2_contrast", cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX),
             {"method": "min-max", "output_range": [0, 255]}),
            ("P2_otsu", otsu, {"threshold": "Otsu", "threshold_value": otsu_threshold}),
            ("P2_adaptive", cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 5),
             {"method": "gaussian", "block_size": 15, "C": 5}),
        ]
        pdf = REFERENCE_PATH if role == "REFERENCE" else TARGET_PATH
        rerender2, _, _ = local_pdf_render(pdf, bbox, 2)
        if rerender2.shape != source.shape:
            raise ValueError("2x local PDF rendering does not match crop dimensions")
        comparison_diff = int(np.max(np.abs(rerender2.astype(np.int16) -
                                            source.astype(np.int16))))
        for zoom in (4, 6):
            image, transform, origin = local_pdf_render(pdf, bbox, zoom)
            variants.append((f"P1_pdf_{zoom}x", image, {
                "render_scale": zoom, "native_to_variant": transform,
                "pixmap_origin": origin, "local_clip_only": True,
                "native_2x_local_max_channel_difference": comparison_diff,
            }))
        restricted, removed = masking_inputs(source, bbox, candidate)
        variants.append(("P3_ellipse_mask", restricted, {
            "geometry_group_id": candidate["crop_group_id"],
            "geometry_observation_ids": candidate["source_symbol_observation_ids"],
            "geometry_is_hypothesis": True,
            "changed_pixel_count": int(np.count_nonzero(removed)),
            "mask_semantics": "all pixels whose RGB values changed",
            "stroke_loss_status": "REQUIRES_VISUAL_REVIEW",
        }))
        mask_path = output_dir / f"{entry['crop_id']}_P3_removed_mask.png"
        if not cv2.imwrite(str(mask_path), removed):
            raise OSError(f"Could not save removed pixel mask: {mask_path}")
        projection = projection_components(source)
        item = {
            "crop_id": entry["crop_id"], "frame_role": role,
            "frame_id": frame_meta["frame_id"],
            "coordinate_id": frame_meta["coordinate_id"],
            "native_crop_bbox_xyxy_edge": bbox,
            "source_crop_path": entry["crop_path"],
            "geometry_group_id": candidate["crop_group_id"],
            "geometry_observation_ids": candidate["source_symbol_observation_ids"],
            "P3_removed_mask_path": str(mask_path),
            "P4_boundary_removal_assessment": boundary_removal_assessment(source, bbox, candidate),
            "P5_component_and_projection_analysis": projection,
            "P6_status": "NOT_EVALUATED: no reliable digit/code separation",
            "variants": [],
        }
        for method, image, parameters in variants:
            path = output_dir / f"{entry['crop_id']}_{method}.png"
            if not cv2.imwrite(str(path), image):
                raise OSError(f"Could not save preprocessing image: {path}")
            transform = parameters.get("native_to_variant",
                                       [[1, 0, -bbox[0]], [0, 1, -bbox[1]], [0, 0, 1]])
            variant = {
                "method": method, "image_path": str(path), "parameters": parameters,
                "native_to_variant": transform,
                "source_lineage": [entry["crop_id"]],
                "recognition_status": "NOT_YET_RUN",
            }
            item["variants"].append(variant)
            samples.append({
                "sample_id": f"{entry['crop_id']}__{method}",
                "source_observation_id": entry["crop_id"],
                "frame_role": role, "frame_id": frame_meta["frame_id"],
                "coordinate_id": frame_meta["coordinate_id"],
                "native_crop_bbox_xyxy_edge": bbox,
                "detector_id": "existing_symbol_crop",
                "crop_path": str(path), "preprocessing_method": method,
            })
        records.append(item)
    report = {
        "selection_rule": "All four frozen Task 05-2 symbol crops, selected before preprocessing OCR.",
        "source_count": len(records), "variants_per_crop": 8,
        "gt_used_for_selection": False, "records": records, "recognition_samples": samples,
        "preprocessing_runtime_seconds": time.perf_counter() - started,
        "limitations": "P3 boundary is a geometry hypothesis, not proof; P4/P6 were not applied without safe separation evidence.",
    }
    write_json(OUTPUT / "symbol_preprocessing_evidence.json", report)
    return report


if __name__ == "__main__":
    result = prepare_symbol_inputs()
    print("prepared", result["source_count"], "symbol crops and",
          len(result["recognition_samples"]), "variants")
