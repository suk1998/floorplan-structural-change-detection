"""GT-independent, CPU-only native PDF feasibility experiment."""

import collections
import ctypes
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_geometry.stage06_geometry_probe import REFERENCE_PATH, TARGET_PATH
from comparison_validation.stage06_native_pdf.native_pdf import (
    clip_segment, components, flatten_curve, line_correspondences, map_points, support_difference,
)
from comparison_validation.stage06_text_change.review_task06_1 import mark, project_box
from comparison_validation.stage06_text_change.run_experiment import validate_inputs, write
from floorplan_change.coordinates import transform_mask

OUT = Path(__file__).resolve().parent
PRIOR = ROOT / "comparison_validation" / "stage06_text_change"


def serial(value):
    if isinstance(value, (pymupdf.Point, pymupdf.Rect, pymupdf.Quad)):
        if isinstance(value, pymupdf.Quad):
            return [list(value.ul), list(value.ur), list(value.lr), list(value.ll)]
        return list(value)
    if isinstance(value, tuple):
        return [serial(x) for x in value]
    return value


def bbox_overlap(a, b):
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def box(points):
    p = np.asarray(points)
    return [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]


def edges(item):
    if item[0] == "l":
        return [[list(item[1]), list(item[2])]]
    if item[0] == "c":
        return None
    if item[0] == "re":
        r = item[1]
        points = [list(r.tl), list(r.tr), list(r.br), list(r.bl)]
    elif item[0] == "qu":
        q = item[1]
        points = [list(q.ul), list(q.ur), list(q.lr), list(q.ll)]
    else:
        return []
    return [[points[i], points[(i + 1) % 4]] for i in range(4)]


def extract(frame, path, roi_polygon, alignment, shape):
    start = time.perf_counter()
    pdf_matrix = frame.pdf_metadata.page_to_native.matrix
    comp_matrix = alignment.reference_to_target.matrix @ pdf_matrix if frame.role == "REFERENCE" else pdf_matrix
    inverse_alignment = alignment.target_to_reference.matrix if frame.role == "REFERENCE" else np.eye(3)
    roi_bounds = box(roi_polygon)
    masks = {kind: np.zeros(shape, np.uint8) for kind in ("line", "curve", "region")}
    observations, paths = [], []
    with pymupdf.open(path) as doc:
        page = doc[frame.page_index]
        base = page.get_drawings()
        extended = page.get_drawings(extended=True)
        item_counts = collections.Counter(item[0] for p in base for item in p["items"])
        metadata = {
            "source_sha256": frame.source_sha256, "frame_id": frame.frame_id,
            "page_index_zero_based": frame.page_index, "page_rect": list(page.rect),
            "mediabox": list(page.mediabox), "cropbox": list(page.cropbox),
            "rotation": page.rotation, "pdf_metadata": frame.pdf_metadata.metadata(),
            "ordinary_path_count": len(base), "ordinary_item_counts": dict(item_counts),
            "extended_types": dict(collections.Counter(p["type"] for p in extended)),
            "words": len(page.get_text("words")), "fonts": len(page.get_fonts()),
            "embedded_images": len(page.get_images()), "displayed_image_info": len(page.get_image_info()),
            "visibility": "VISIBILITY_UNVERIFIED",
            "clipping": "Extended clip and group entries counted; effective clip hierarchy not reconstructed.",
            "layers": dict(collections.Counter(str(p.get("layer", "")) for p in base)),
        }
        for path_index, drawing in enumerate(base):
            r = drawing["rect"]
            points = map_points([[r.x0, r.y0], [r.x1, r.y0], [r.x1, r.y1], [r.x0, r.y1]], comp_matrix)
            if not bbox_overlap(box(points), roi_bounds):
                continue
            path_id = f"{frame.role}:path:{path_index}"
            attributes = {key: serial(drawing.get(key)) for key in
                          ("type", "closePath", "color", "fill", "width", "dashes",
                           "stroke_opacity", "fill_opacity", "lineCap", "lineJoin",
                           "even_odd", "layer", "seqno")}
            path_observations = []
            for item_index, item in enumerate(drawing["items"]):
                kind = item[0]
                pieces = edges(item)
                raw = [serial(x) for x in item[1:]]
                if pieces is None:
                    comp_control = map_points(raw, comp_matrix)
                    polyline = flatten_curve(comp_control)
                    segments = list(zip(polyline, polyline[1:]))
                    category = "curve"
                else:
                    segments = [map_points(edge, comp_matrix).tolist() for edge in pieces]
                    category = "line" if kind == "l" else "region"
                if not segments:
                    continue
                # The full source primitive and its ROI-clipped derived segments remain distinct.
                clipped = []
                for a, b in segments:
                    if bbox_overlap(box([a, b]), roi_bounds):
                        clipped.extend(clip_segment(a, b, roi_polygon))
                if not clipped:
                    continue
                oid = f"{path_id}:item:{item_index}"
                for a, b in clipped:
                    p1, p2 = (tuple(np.rint(np.asarray(p) - .5).astype(int)) for p in (a, b))
                    cv2.line(masks[category], p1, p2, 1, 1, cv2.LINE_8)
                path_observations.append({
                    "observation_id": oid, "path_id": path_id, "primitive_type": kind,
                    "source_pdf_page_geometry": raw,
                    "comparison_clipped_segments": clipped,
                    "native_clipped_segments": [map_points(seg, inverse_alignment).tolist() for seg in clipped],
                    "geometry_status": "DERIVED_CURVE_POLYLINE" if kind == "c" else "DERIVED_CLIPPED_EDGES",
                    "visibility_status": "VISIBILITY_UNVERIFIED",
                })
            if path_observations:
                paths.append({"path_id": path_id, "attributes": attributes,
                              "observation_ids": [o["observation_id"] for o in path_observations]})
                observations.extend(path_observations)

        text = []
        rawdict = page.get_text("rawdict")
        for bi, block in enumerate(rawdict["blocks"]):
            for li, line in enumerate(block.get("lines", [])):
                for si, span in enumerate(line["spans"]):
                    span_id = f"{frame.role}:text:{bi}:{li}:{si}"
                    chars = []
                    for ci, char in enumerate(span["chars"]):
                        chars.append({"observation_id": f"{span_id}:char:{ci}", "text": char["c"],
                                      "origin_pdf_page": list(char["origin"]), "bbox_pdf_page": list(char["bbox"])})
                    rect = span["bbox"]
                    corners = [[rect[0], rect[1]], [rect[2], rect[1]],
                               [rect[2], rect[3]], [rect[0], rect[3]]]
                    comparison = map_points(corners, comp_matrix)
                    if not bbox_overlap(box(comparison), roi_bounds):
                        continue
                    text.append({"observation_id": span_id, "role": frame.role,
                                 "original_text": "".join(c["text"] for c in chars),
                                 "bbox_pdf_page": list(rect), "bbox_native": box(map_points(corners, pdf_matrix)),
                                 "bbox_comparison": box(comparison), "direction_pdf_page": list(line["dir"]),
                                 "font": span.get("font"), "font_size_points": span.get("size"),
                                 "chars": chars, "visibility_status": "VISIBILITY_UNVERIFIED",
                                 "roi_status": "BOUNDING_BOX_OVERLAP_NOT_POLYGON_CLIPPED"})
        words = []
        for i, word in enumerate(page.get_text("words")):
            x1, y1, x2, y2, text_value, *rest = word
            corners = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            cp = box(map_points(corners, comp_matrix))
            if bbox_overlap(cp, roi_bounds):
                words.append({"observation_id": f"{frame.role}:word:{i}", "role": frame.role,
                              "text": text_value, "bbox_pdf_page": [x1, y1, x2, y2],
                              "bbox_native": box(map_points(corners, pdf_matrix)),
                              "bbox_comparison": cp, "source_indices": rest})
    return metadata, {"role": frame.role, "source_sha256": frame.source_sha256,
                      "page_index": frame.page_index, "coordinate_system": "PyMuPDF unrotated page",
                      "frame_id": frame.frame_id, "paths": paths, "observations": observations,
                      "curve_flattening_tolerance_comparison_px": .25,
                      "scope": "Primitives intersecting Target ROI polygon; fill interiors not modeled."}, \
        {"spans": text, "words": words}, masks, time.perf_counter() - start


def text_links(texts, ocr):
    links, candidates, unmatched_words = [], [], []
    linked_ocr = set()
    for role, data in texts.items():
        for word in data["words"]:
            same_side_matches = 0
            for obs in ocr:
                if obs["frame_role"] != role or not bbox_overlap(word["bbox_native"], obs["native_bbox_xyxy_edge"]):
                    continue
                same_side_matches += 1
                linked_ocr.add(obs["observation_id"])
                relation = ("NATIVE_OCR_AGREEMENT" if word["text"].strip() == obs["raw_text"].strip()
                            else "NATIVE_OCR_DISAGREEMENT")
                links.append({"native_word_id": word["observation_id"], "ocr_id": obs["observation_id"],
                              "relation": relation, "basis": "bbox overlap; not verified correspondence"})
            if not same_side_matches:
                unmatched_words.append({"native_word_id": word["observation_id"], "role": role,
                                        "relation": "NATIVE_TEXT_ONLY", "basis": "no existing OCR bbox overlap"})
            other = "TARGET" if role == "REFERENCE" else "REFERENCE"
            opposite = []
            for obs in ocr:
                if obs["frame_role"] != other:
                    continue
                # OCR comparison bboxes are derived separately using the frozen alignment.
                if bbox_overlap(word["bbox_comparison"], obs["comparison_bbox"]):
                    opposite.append(obs)
            for obs in opposite:
                if word["text"].strip() != obs["raw_text"].strip():
                    candidates.append({"candidate_id": f"V3-{len(candidates)+1:05d}",
                                       "status": "REVIEW", "source_path": "NATIVE_TEXT_AND_EXISTING_OCR",
                                       "native_word_id": word["observation_id"], "native_role": role,
                                       "native_text": word["text"], "opposite_ocr_id": obs["observation_id"],
                                       "opposite_ocr_text": obs["raw_text"],
                                       "native_word_bbox": word["bbox_native"],
                                       "opposite_ocr_native_bbox": obs["native_bbox_xyxy_edge"],
                                       "comparison_bbox": word["bbox_comparison"],
                                       "uncertainty_reason": "Bounding-box overlap does not establish text identity or correct recognition."})
    unlinked_ocr = [{"ocr_id": obs["observation_id"], "role": obs["frame_role"],
                     "relation": "NATIVE_TEXT_UNAVAILABLE" if not texts[obs["frame_role"]]["words"] else "OCR_ONLY"}
                    for obs in ocr if obs["observation_id"] not in linked_ocr]
    return links, candidates, unmatched_words, unlinked_ocr


def save_image(name, image):
    if not cv2.imwrite(str(OUT / name), image):
        raise OSError(f"Cannot write {name}")


def memory_peak():
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    query.restype = wintypes.BOOL
    if not query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise OSError("GetProcessMemoryInfo failed")
    return counters.PeakWorkingSetSize


def component_lineage(observations, labels):
    """Associate every source segment with the residual components it actually touches."""
    lineage = collections.defaultdict(set)
    height, width = labels.shape
    for obs in observations:
        for segment in obs["comparison_clipped_segments"]:
            points = np.rint(np.asarray(segment) - .5).astype(int)
            x1, y1 = np.maximum(points.min(axis=0), [0, 0])
            x2, y2 = np.minimum(points.max(axis=0) + 1, [width, height])
            if x1 >= x2 or y1 >= y2:
                continue
            nearby = labels[y1:y2, x1:x2]
            if not np.any(nearby):
                continue
            canvas = np.zeros(nearby.shape, np.uint8)
            shifted = points - [x1, y1]
            cv2.line(canvas, tuple(shifted[0]), tuple(shifted[1]), 1, 1, cv2.LINE_8)
            for label in np.unique(nearby[canvas != 0]):
                if label:
                    lineage[int(label)].add(obs["observation_id"])
    return lineage


def paired_candidates(name, candidates, ref, tgt, alignment):
    left, right = ref.image.copy(), tgt.image.copy()
    inverse = alignment.target_to_reference.matrix.tolist()
    for candidate in candidates:
        cb = candidate["comparison_bbox"]
        if candidate["source_path"] == "NATIVE_TEXT_AND_EXISTING_OCR":
            rb = candidate["native_word_bbox"] if candidate["native_role"] == "REFERENCE" else candidate["opposite_ocr_native_bbox"]
            tb = candidate["opposite_ocr_native_bbox"] if candidate["native_role"] == "REFERENCE" else candidate["native_word_bbox"]
            rp = tp = False
        else:
            rb, tb = project_box(cb, inverse), cb
            rp, tp = candidate["source_role"] != "REFERENCE", candidate["source_role"] != "TARGET"
        mark(left, rb, (255, 0, 0), candidate["candidate_id"], rp)
        mark(right, tb, (0, 0, 255), candidate["candidate_id"], tp)
    header = np.full((58, left.shape[1] + right.shape[1], 3), 255, np.uint8)
    cv2.putText(header, f"{name.upper()}: REFERENCE BLUE | TARGET RED | same ID is not a confirmed event",
                (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1)
    cv2.putText(header, "Solid=observed/derived support; dashed?=projection; all candidates REVIEW",
                (12, 48), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
    save_image(f"automatic_{name}_paired.png", np.vstack([header, np.hstack([left, right])]))


def main():
    start = time.perf_counter()
    ref, tgt, raster, cfg, prior, baseline = validate_inputs()
    common_seconds = time.perf_counter() - start
    alignment = raster["alignment_result"]
    if alignment.status == "FAILED" or alignment.validation_status != "VERIFIED":
        raise RuntimeError("Comparison requires verified alignment")
    poly = np.rint(np.asarray(cfg.roi_polygon) * [tgt.width - 1, tgt.height - 1]) + .5
    native_start = time.perf_counter()
    data, texts, masks, availability, extraction = {}, {}, {}, {}, {}
    for frame, path in ((ref, REFERENCE_PATH), (tgt, TARGET_PATH)):
        meta, observations, text, supports, elapsed = extract(frame, path, poly, alignment, tgt.image.shape[:2])
        availability[frame.role], data[frame.role], texts[frame.role], masks[frame.role] = meta, observations, text, supports
        extraction[frame.role] = elapsed
        write(OUT / f"{frame.role.lower()}_vector_observations.json", observations)
    ocr = prior["original_observations"]
    for item in ocr:
        if item["frame_role"] == "REFERENCE":
            x1, y1, x2, y2 = item["native_bbox_xyxy_edge"]
            item["comparison_bbox"] = box(map_points([[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                                                      alignment.reference_to_target.matrix))
        else:
            item["comparison_bbox"] = item["native_bbox_xyxy_edge"]
    link_start = time.perf_counter()
    links, v3, native_only, ocr_unlinked = text_links(texts, ocr)
    text_seconds = time.perf_counter() - link_start
    roi = raster["subject_roi_mask"].astype(bool)
    normalized = {role: np.logical_or.reduce([v.astype(bool) for v in role_masks.values()]) & roi
                  for role, role_masks in masks.items()}
    match_start = time.perf_counter()
    removed, added = support_difference(normalized["REFERENCE"], normalized["TARGET"], roi, 1)
    search_seconds = time.perf_counter() - match_start
    match_start = time.perf_counter()
    line_links = line_correspondences(data["REFERENCE"]["observations"], data["TARGET"]["observations"])
    line_search_seconds = time.perf_counter() - match_start
    for name, mask in (("reference", normalized["REFERENCE"]), ("target", normalized["TARGET"]),
                       ("removed", removed), ("added", added)):
        save_image(f"vector_support_{name}.png", mask.astype(np.uint8) * 255)
    comparison = tgt.image.copy()
    common = normalized["REFERENCE"] & normalized["TARGET"]
    comparison[common] = (0, 170, 0)
    comparison[removed] = (255, 0, 0)
    comparison[added] = (0, 0, 255)
    cv2.putText(comparison, "DERIVED CENTERLINE SUPPORT: green exact overlap; blue/red residual; not visible-event confirmation",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 180), 1)
    save_image("normalized_vector_comparison.png", comparison)
    generation_start = time.perf_counter()
    v1 = []
    for role, mask, change in (("REFERENCE", removed, "GEOMETRY_REMOVED_CANDIDATE"),
                               ("TARGET", added, "GEOMETRY_ADDED_CANDIDATE")):
        labels, regions = components(mask)
        lineage = component_lineage(data[role]["observations"], labels)
        for region in regions:
            source_ids = sorted(lineage[region["component"]])
            v1.append({"candidate_id": f"V1-{len(v1)+1:05d}", "source_path": "VECTOR_CENTERLINE_SUPPORT",
                       "comparison_bbox": region["bbox"], "support_pixels": region["pixels"],
                       "source_role": role, "change_type": change, "status": "REVIEW",
                       "source_observation_ids": source_ids,
                       "source_path_ids": sorted({x.rsplit(":item:", 1)[0] for x in source_ids}),
                       "observed_location_status": "DERIVED_SUPPORT_NOT_OBJECT",
                       "opposite_location_status": "PROJECTED_NOT_DETECTED",
                       "visibility": "VISIBILITY_UNVERIFIED",
                       "uncertainty_reason": "Centerline support mismatch may be PDF representation, clipping, fill, text outline, occlusion, or alignment."})
    generation_seconds = time.perf_counter() - generation_start
    write(OUT / "native_pdf_availability.json", {"pymupdf_version": pymupdf.VersionBind,
          "baseline": baseline, "alignment": alignment.metadata(), "drawings": availability})
    write(OUT / "native_text_observations.json", {"roles": texts, "note": "Spans, characters and words are separate source views; no OCR truth assumed."})
    write(OUT / "v3_text_complementary_evidence.json", {"status": "PARTIAL_BBOX_HYPOTHESES",
          "native_ocr_links": links, "native_words_without_ocr_overlap": native_only,
          "ocr_without_native_overlap": ocr_unlinked, "candidates": v3, "new_ocr_calls": 0,
          "limitation": "No cache-based opposite reread yet; no projected bbox is treated as an OCR detection."})
    write(OUT / "v1_geometry_change_evidence.json", {"status": "PARTIAL_SUPPORT_DIFFERENCE",
          "candidates": v1, "limitation": "Not primitive-level correspondence; IDs refer to support components, not verified objects."})
    write(OUT / "v2_representation_change_evidence.json", {
        "status": "PARTIAL_PIXEL_SUPPORT_ONLY", "candidates": [],
        "limitation": "A binary support union ignores path grouping, duplicate and endpoint direction, and represents region edges as segments; it does not prove curve split, fill, text-outline or visual equivalence."})
    write(OUT / "vector_normalization_evidence.json", {
        "method": "Rasterized clipped primitive centerline support union in Target Native pixel coordinates",
        "parameters": {"curve_flatness_px": .25, "line_width_px": 1, "matching_radius_px": 1},
        "source_preservation": ["reference_vector_observations.json", "target_vector_observations.json"],
        "limitation": "Pixel support is an approximate derived representation, not a vector merge and not final PDF rendering."})
    write(OUT / "vector_correspondence_evidence.json", {
        "status": "PARTIAL_LINE_ENDPOINT_HYPOTHESES", "support_search": "3x3 elliptical 1px neighborhood",
        "line_search": "cKDTree center radius 0.75px; both corresponding endpoints at most 0.75px",
        "line_correspondences": line_links,
        "limitation": "Only single-part clipped line primitives; no visibility or style test, split/merge, curve, movement or length-change correspondence. Missing pairs do not imply removed geometry.",
        "actual_geometry_change_tolerance": "NOT_ESTABLISHED"})
    write(OUT / "native_pdf_union_evidence.json", {"status": "PARTIAL_NO_EVENT_DEDUPLICATION",
          "v1_candidate_ids": [c["candidate_id"] for c in v1],
          "v2_candidate_ids": [], "v3_candidate_ids": [c["candidate_id"] for c in v3],
          "deduplication": "NOT_EVALUATED: support components and OCR hypotheses do not establish same event."})
    candidate_support = removed | added
    retained = (raster["added_mask"] | raster["removed_mask"]) > 0
    parts = {"raster_only": retained & ~candidate_support, "native_only": candidate_support & ~retained,
             "common": retained & candidate_support, "union": retained | candidate_support}
    for name, mask in parts.items():
        image = tgt.image.copy()
        image[mask] = ((image[mask].astype(np.uint16) + np.array([0, 0, 255], np.uint16)) // 2).astype(np.uint8)
        cv2.putText(image, f"{name}: raster retained pixels vs vector centerline residual; NOT events",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 180), 1)
        save_image(f"raster_native_footprint_{name}.png", image)
    write(OUT / "raster_native_incremental_report.json", {
        "status": "EVENT_LEVEL_NOT_EVALUATED",
        "footprint_pixel_counts": {k: int(v.sum()) for k, v in parts.items()},
        "limitation": "Different representations and visibility; overlap and difference are not events or recall."})
    for role, frame in (("REFERENCE", ref), ("TARGET", tgt)):
        image = frame.image.copy()
        for kind, color in (("line", (255, 0, 0)), ("curve", (0, 128, 255)), ("region", (255, 0, 255))):
            support = masks[role][kind].astype(bool)
            if role == "REFERENCE":
                support = transform_mask(support, alignment.target_to_reference,
                                         source=tgt.native_coordinate, destination=ref.native_coordinate)
            image[support] = color
        for word in texts[role]["words"]:
            x1, y1, x2, y2 = [int(round(x)) for x in word["bbox_native"]]
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 160, 0), 1)
        roi_points = map_points(poly, alignment.target_to_reference.matrix) if role == "REFERENCE" else poly
        cv2.polylines(image, [np.rint(roi_points - .5).astype(np.int32)], True, (0, 180, 0), 1)
        cv2.putText(image, f"{role} native frame: blue lines / orange curves / purple regions / green text; visibility unverified",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 180), 1)
        save_image(f"{role.lower()}_vector_observations.png", image)
    for name, items in (("v1", v1), ("v2", []), ("v3", v3), ("union", v1 + v3),
                        ("supported", []), ("review", v1 + v3)):
        image = tgt.image.copy()
        for c in items:
            x1, y1, x2, y2 = [int(round(x)) for x in c["comparison_bbox"]]
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 1)
        cv2.putText(image, f"{name.upper()} TARGET FRAME: review bounding boxes, no event confirmations",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 180), 1)
        save_image(f"automatic_{name}.png", image)
        paired_candidates(name, items, ref, tgt, alignment)
    total = time.perf_counter() - native_start
    sizes = {p.name: p.stat().st_size for p in OUT.iterdir() if p.is_file()}
    write(OUT / "execution_cost_report.json", {
        "cpu_only": True, "python": sys.version, "pymupdf": pymupdf.VersionBind,
        "common_load_render_alignment_raster_baseline_seconds": common_seconds,
        "extraction_seconds_including_text": extraction, "text_link_seconds": text_seconds,
        "support_search_seconds": search_seconds, "candidate_generation_seconds": generation_seconds,
        "line_index_and_correspondence_seconds": line_search_seconds,
        "total_native_path_seconds_including_serialization_visualization": total,
        "peak_process_working_set_bytes_including_common_pipeline": memory_peak(),
        "output_bytes_before_cost_report": sizes,
        "additional_ocr_seconds_this_process": 0,
        "integrated_ocr_separate_process": "See pymupdf_integrated_ocr.json",
        "normalization_seconds": "NOT_SEPARATELY_MEASURED",
        "spatial_index_seconds": "INCLUDED_IN_LINE_INDEX_AND_CORRESPONDENCE_SECONDS"})
    print(json.dumps({"baseline": baseline, "availability": {k: {"paths": v["ordinary_path_count"],
          "items": v["ordinary_item_counts"], "words": v["words"]} for k, v in availability.items()},
          "roi_observations": {k: len(v["observations"]) for k, v in data.items()},
          "v1_components": len(v1), "v3_candidates": len(v3), "native_seconds": total}, ensure_ascii=False))


if __name__ == "__main__":
    main()
