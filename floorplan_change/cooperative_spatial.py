"""Local geometry and native-PDF observations for cooperative research."""

import hashlib
import json
import math

import numpy as np
import pymupdf

from comparison_validation.stage06_native_pdf.native_pdf import clip_segment, flatten_curve
from comparison_validation.stage06_native_pdf.run_native_pdf import edges, serial
from floorplan_change.cooperative_fusion import ObservationNotComparable
from floorplan_change.cooperative_observation import bounds, spatial_overlap
from floorplan_change.coordinates import native_to_pdf_page, pdf_page_to_native, transform_points
from floorplan_change.lsd_change import extract_lsd_observations
from floorplan_change.region_geometry import extract_geometry_observations


def _id(prefix, value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return prefix + hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:20]


def _corners(box):
    x1, y1, x2, y2 = box
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def _box(points):
    p = np.asarray(points, dtype=float)
    return [float(p[:, 0].min()), float(p[:, 1].min()),
            float(p[:, 0].max()), float(p[:, 1].max())]


class LocalGeometry:
    """Re-extract line segments and connected ink regions on aligned crops."""

    def __init__(self, bundle, max_features=128):
        self.bundle = bundle
        self.max_features = max_features

    def __call__(self, request):
        mask = self.bundle["comparable_mask"]
        box = request["comparison_bbox"]
        x1, y1, x2, y2 = bounds(box, mask.shape[1], mask.shape[0])
        if x1 >= x2 or y1 >= y2:
            raise ObservationNotComparable("Geometry crop is outside comparison frame")
        local_mask = mask[y1:y2, x1:x2]
        if not local_mask.any():
            raise ObservationNotComparable("Geometry crop has no comparable coverage")
        inside = box[0] >= 0 and box[1] >= 0 and box[2] <= mask.shape[1] and box[3] <= mask.shape[0]
        coverage = "FULL" if local_mask.all() and inside else "PARTIAL"
        features = {}
        counts = {}
        for role, key in (("REFERENCE", "aligned_reference"), ("TARGET", "target_image")):
            image = self.bundle[key][y1:y2, x1:x2].copy()
            frame_id = self.bundle[role.lower() + "_frame_id"]
            source_hash = self.bundle["source_hashes"][role]
            lines = extract_lsd_observations(image, role, frame_id, frame_id + ":crop",
                                             source_hash)
            regions = extract_geometry_observations(image, role, frame_id, frame_id + ":crop",
                                                     source_hash, local_mask)["observations"]
            retained = []
            for line in lines:
                points = (np.asarray(line["points_native_edge"]) + [x1, y1]).tolist()
                # LSD has no mask input. Discard lines touching invalid coverage.
                length = np.linalg.norm(np.asarray(points[1]) - points[0])
                samples = np.linspace(points[0], points[1], max(2, math.ceil(length * 2) + 1))
                pixels = np.floor(samples).astype(int)
                if (np.any(pixels[:, 0] < x1) or np.any(pixels[:, 0] >= x2) or
                        np.any(pixels[:, 1] < y1) or np.any(pixels[:, 1] >= y2) or
                        not mask[pixels[:, 1], pixels[:, 0]].all()):
                    continue
                retained.append({"kind": "LINE_SEGMENT", "points_comparison": points,
                                 "length_px": line["length_native_px"]})
            for region in regions:
                b = region["bbox_xyxy_edge"]
                retained.append({"kind": "INK_REGION",
                                 "comparison_bbox": [b[0]+x1, b[1]+y1, b[2]+x1, b[3]+y1],
                                 "pixel_area_px2": region["measurements"]["pixel_area_px2"],
                                 "truncated_by_crop_or_mask": region["boundary"]["truncated_by_requested_roi"]})
            counts[role] = {"lines_total": len(lines), "regions_total": len(regions),
                            "valid_features": len(retained), "returned": min(len(retained), self.max_features)}
            features[role] = retained[:self.max_features]
            for index, feature in enumerate(features[role]):
                feature["feature_id"] = _id("geometry-feature:", [request["request_id"], role, index, feature])
        refs = [f for f in features["REFERENCE"] if f["kind"] == "INK_REGION"]
        targets = [f for f in features["TARGET"] if f["kind"] == "INK_REGION"]
        pairs = [{"reference_feature_id": a["feature_id"], "target_feature_id": b["feature_id"],
                  "relation": "SPATIAL_CANDIDATE_NOT_VERIFIED"}
                 for a in refs for b in targets
                 if spatial_overlap(a["comparison_bbox"], b["comparison_bbox"])]
        paired_ref = {pair["reference_feature_id"] for pair in pairs}
        paired_target = {pair["target_feature_id"] for pair in pairs}
        unmatched = {
            "REFERENCE": [f["feature_id"] for f in refs if f["feature_id"] not in paired_ref],
            "TARGET": [f["feature_id"] for f in targets if f["feature_id"] not in paired_target],
        }
        return {"coverage_status": coverage, "observation": {
            "observation_id": _id("geometry:", request["request_id"]),
            "source": "FRESH_LOCAL_LSD_AND_OTSU_REGIONS",
            "comparison_bbox": [x1, y1, x2, y2], "counts": counts, "features": features,
            "region_candidate_pairs": pairs, "unmatched_region_candidates": unmatched,
            "truncated": any(c["valid_features"] > c["returned"] for c in counts.values()),
            "interpretation": "GEOMETRY_OBSERVATIONS_NOT_CONFIRMED_CHANGE",
            "lineage": {"source_hashes": self.bundle["source_hashes"],
                        "transform_id": self.bundle["transform_id"],
                        "reference_geometry": "ALIGNED_REFERENCE_PROJECTED",
                        "target_geometry": "TARGET_OBSERVED",
                        "source_evidence_ids": request["source_evidence_ids"],
                        "dependence": "SAME_RENDER_AND_GLOBAL_ALIGNMENT_AS_RASTER"}}}


class LocalNativePDF:
    """Read PDF words and vector primitives within a requested comparison window."""

    def __init__(self, frames, paths, alignment, comparable_mask, max_features=128):
        self.frames, self.paths, self.alignment = frames, paths, alignment
        self.mask, self.max_features = comparable_mask, max_features
        self.drawings = {}
        for role, frame in frames.items():
            if frame.source_type == "PDF":
                digest = hashlib.sha256()
                with paths[role].open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != frame.source_sha256:
                    raise ValueError(f"{role} PDF source hash mismatch")

    def __call__(self, request):
        role = request["role"]
        frame = self.frames[role]
        if frame.source_type != "PDF" or frame.pdf_metadata is None:
            raise ObservationNotComparable("Native PDF representation unavailable")
        if frame.pdf_metadata.page_rotation != 0:
            raise ObservationNotComparable("Rotated PDF pages are not validated for native extraction")
        box = request["comparison_bbox"]
        x1, y1, x2, y2 = bounds(box, self.mask.shape[1], self.mask.shape[0])
        if x1 >= x2 or y1 >= y2 or not self.mask[y1:y2, x1:x2].any():
            raise ObservationNotComparable("Native request has no comparable coverage")
        inside = box[0] >= 0 and box[1] >= 0 and box[2] <= self.mask.shape[1] and box[3] <= self.mask.shape[0]
        coverage = "FULL" if inside and self.mask[y1:y2, x1:x2].all() else "PARTIAL"
        polygon = np.asarray(_corners(box), dtype=float)
        native_polygon = (transform_points(polygon, self.alignment.target_to_reference)
                          if role == "REFERENCE" else polygon)
        page_polygon = native_to_pdf_page(native_polygon, frame)
        page_box = _box(page_polygon)
        lineage = {"source_pdf": str(self.paths[role]), "source_sha256": frame.source_sha256,
                   "frame_id": frame.frame_id, "page_index": frame.page_index,
                   "transform_id": self.alignment.reference_to_target.transform_id,
                   "request_id": request["request_id"], "source_evidence_ids": request["source_evidence_ids"],
                   "visibility": "UNVERIFIED", "clip_hierarchy": "NOT_RECONSTRUCTED"}

        def comparison(points):
            native = pdf_page_to_native(points, frame)
            return (transform_points(native, self.alignment.reference_to_target)
                    if role == "REFERENCE" else native)

        records, vectors = [], []
        with pymupdf.open(self.paths[role]) as doc:
            page = doc[frame.page_index]
            for index, word in enumerate(page.get_text("words", clip=pymupdf.Rect(page_box))):
                native = pdf_page_to_native(_corners(word[:4]), frame)
                comp = comparison(_corners(word[:4]))
                if not spatial_overlap(_box(comp), box):
                    continue
                oid = _id("native-word:", [request["request_id"], index, word[:5]])
                records.append({"observation_id": oid, "role": role, "kind": "READING",
                                "geometry_status": "OBSERVED", "native_bbox": _box(native),
                                "comparison_bbox": _box(comp), "raw_text": word[4],
                                "detector_observation_id": oid, "lineage": {**lineage,
                                "representation": "PDF_NATIVE_WORD", "page_bbox": list(word[:4])}})
            if role not in self.drawings:
                self.drawings[role] = page.get_drawings()
            candidate_count = 0
            roi_polygon = np.asarray(_corners(box), dtype=float)
            for path_index, drawing in enumerate(self.drawings[role]):
                rect = drawing["rect"]
                r = [rect.x0, rect.y0, rect.x1, rect.y1]
                if r[2] < page_box[0] or r[0] > page_box[2] or r[3] < page_box[1] or r[1] > page_box[3]:
                    continue
                for item_index, item in enumerate(drawing["items"]):
                    pieces = edges(item)
                    if pieces is None:
                        poly = flatten_curve(comparison([serial(p) for p in item[1:]]))
                        segments = zip(poly, poly[1:])
                    else:
                        segments = [comparison(piece).tolist() for piece in pieces]
                    clipped = []
                    for a, b in segments:
                        clipped.extend(clip_segment(a, b, roi_polygon))
                    if not clipped:
                        continue
                    candidate_count += 1
                    if len(vectors) < self.max_features:
                        vectors.append({"observation_id": _id("native-primitive:",
                                                               [request["request_id"], path_index, item_index]),
                                        "path_index": path_index, "item_index": item_index,
                                        "primitive_type": item[0], "comparison_clipped_segments": clipped,
                                        "visibility_status": "UNVERIFIED"})
        return {"coverage_status": coverage, "observations": records[:self.max_features],
                "observation": {"observation_id": _id("native-vectors:", request["request_id"]),
                                "source": "FRESH_NATIVE_PDF_PATHS", "role": role,
                                "comparison_bbox": box, "vector_primitives": vectors,
                                "vector_count": candidate_count, "word_count": len(records),
                                "truncated": candidate_count > len(vectors) or len(records) > self.max_features,
                                "interpretation": "PDF_PRIMITIVES_VISIBILITY_UNVERIFIED",
                                "lineage": lineage}}
