"""Run cooperative fusion on the frozen 84A PDFs without changing prior outputs.

The Stage 07 input uses prior actual OCR observations; only adapter calls are
fresh inference. A callback either invokes exactly one model's predict once,
or raises before prediction / after a failed prediction.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
import sys
import time
import uuid
from pathlib import Path

# These are set before importing PaddleOCR. Explicit local model directories
# are mandatory; missing models must never trigger a download.
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DISABLE_MODEL_SOURCE_CHECK"] = "True"
sys.dont_write_bytecode = True

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparison_validation.stage06_geometry.stage06_geometry_probe import (
    DIAGNOSTICS_PATH, REFERENCE_PATH, TARGET_PATH,
)
from comparison_validation.stage06_ocr.task05_3_symbol import local_pdf_render
from comparison_validation.stage06_text_change.run_experiment import PRIOR as STAGE06_PRIOR
from comparison_validation.stage06_text_change.run_experiment import validate_inputs
from comparison_validation.stage07_evidence_fusion.integrated_runner import run_from_frames
from floorplan_change.change_verification import integrity_check
from floorplan_change.cooperative_fusion import ObservationNotComparable
from floorplan_change.coordinates import transform_mask, transform_points
from floorplan_change.cooperative_observation import bounds, spatial_overlap
from floorplan_change.text_observation import OCRView, map_view_polygon_to_native

HERE = Path(__file__).resolve().parent
STAGE07 = ROOT / "comparison_validation" / "stage07_evidence_fusion"
REPLAY = ROOT / "comparison_validation" / "stage08_supplement" / "task08-1" / "new_independent_ocr.json"
MODEL_NAMES = {
    "LOCAL_OCR_DETECT": "PP-OCRv5_server_det",
    "LOCAL_OCR_RECOGNIZE": "korean_PP-OCRv5_mobile_rec",
}
EXPECTED_REPLAY_MODELS = {
    "ppocrv5": "PP-OCRv5_server_det+korean_PP-OCRv5_mobile_rec",
    "ppocrv6": "PP-OCRv6_medium_det+PP-OCRv6_medium_rec",
}
POSTHOC_CASES = ROOT / "comparison_validation" / "stage06_native_pdf" / "gt_event_visual_review.json"


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), default=json_default).encode("utf-8")).hexdigest()


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def save(folder, name, value):
    with (folder / name).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, default=json_default,
                  allow_nan=False)


def read(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def box_points(box):
    box = np.asarray(box, dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("Expected finite nonempty xyxy pixel-edge bbox")
    x1, y1, x2, y2 = box
    return np.asarray([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])


def polygon_box(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite polygon")
    box = [float(points[:, 0].min()), float(points[:, 1].min()),
           float(points[:, 0].max()), float(points[:, 1].max())]
    box_points(box)
    return box


def save_reviews(out, result, bundle, alignment, reference, target):
    completed = [r for r in result["requests"]
                 if r["kind"].startswith("LOCAL_OCR") and r["status"] == "COMPLETED"]
    site_ids = list(dict.fromkeys(r["site_id"] for r in completed))[:8]
    sites = {s["site_id"]: s for s in result["sites"]}
    review_dir = out / "review"
    review_dir.mkdir()
    rows = []
    for index, sid in enumerate(site_ids, 1):
        site = sites[sid]
        target_box = bounds(site["seed_bbox"], target.width, target.height, 8)
        if target_box[0] >= target_box[2] or target_box[1] >= target_box[3]:
            continue
        native_polygon = transform_points(box_points(target_box), alignment.target_to_reference)
        ref_box = bounds(polygon_box(native_polygon), reference.width, reference.height)
        if ref_box[0] >= ref_box[2] or ref_box[1] >= ref_box[3]:
            continue
        x1, y1, x2, y2 = target_box
        rx1, ry1, rx2, ry2 = ref_box
        prefix = f"sample-{index:02d}"
        crops = {
            "reference_original": reference.image[ry1:ry2, rx1:rx2],
            "target_original": target.image[y1:y2, x1:x2],
            "reference_aligned": alignment.aligned_reference[y1:y2, x1:x2],
        }
        files = {}
        for label, image in crops.items():
            path = prefix + "-" + label + ".png"
            Image.fromarray(image[:, :, ::-1].copy()).save(review_dir / path)
            files[label] = path
        raw_a = bundle["raw_added"][y1:y2, x1:x2]
        raw_r = bundle["raw_removed"][y1:y2, x1:x2]
        valid = bundle["comparable_mask"][y1:y2, x1:x2]
        visual = np.full((y2-y1, x2-x1, 3), 255, dtype=np.uint8)
        visual[~valid] = [220, 220, 220]
        visual[raw_a] = [255, 0, 0]
        visual[raw_r] = [0, 0, 255]
        visual[raw_a & raw_r] = [180, 0, 180]
        image_name = prefix + "-raw-difference.png"
        Image.fromarray(visual).save(review_dir / image_name)
        files["raw_difference"] = image_name
        mask_name = prefix + "-masks.npz"
        with (review_dir / mask_name).open("xb") as stream:
            np.savez_compressed(
                stream, comparable=valid, raw_added=raw_a, raw_removed=raw_r,
                retained_added=bundle["retained_added"][y1:y2, x1:x2],
                retained_removed=bundle["retained_removed"][y1:y2, x1:x2])
        files["masks"] = mask_name
        rows.append({"site_id": sid, "target_crop_bbox": target_box,
                     "reference_crop_bbox": ref_box, "reference_crop_geometry": "PROJECTED_NOT_OBJECT",
                     "files": files, "source_evidence_ids": site["member_evidence_ids"],
                     "note": "Red/blue are raw residuals, not confirmed changes."})
    save(review_dir, "index.json", {"samples": rows})


def posthoc_cases(out, result, bundle):
    review = read(POSTHOC_CASES)
    evidence = bundle["evidence"]
    decisions = result["decision_revisions"]
    cases = []
    for case in review["cases"]:
        box = case["target_review_window"]
        nearby = [item for item in evidence
                  if item["comparison_geometry"]["status"] != "UNAVAILABLE" and
                  spatial_overlap(box, item["comparison_geometry"]["bbox"])]
        counts = {}
        for item in nearby:
            algorithm = item["source_algorithm"]
            counts[algorithm] = counts.get(algorithm, 0) + 1
        sites = [site for site in result["sites"] if spatial_overlap(box, site["comparison_bbox"])]
        site_ids = {site["site_id"] for site in sites}
        requests = [r for r in result["requests"] if r["site_id"] in site_ids]
        x1, y1, x2, y2 = bounds(box, bundle["comparable_mask"].shape[1],
                                bundle["comparable_mask"].shape[0])
        raw = bundle["raw_added"][y1:y2, x1:x2] | bundle["raw_removed"][y1:y2, x1:x2]
        retained = bundle["retained_added"][y1:y2, x1:x2] | bundle["retained_removed"][y1:y2, x1:x2]
        cases.append({
            "gt_number": case["gt_number"], "target_approximate_window": box,
            "roi_fraction_from_prior_review": case["target_review_window_fraction_in_requested_roi"],
            "spatial_overlap_counts_by_algorithm": counts, "site_ids": sorted(site_ids),
            "request_counts": dict(sorted(Counter(r["kind"] + ":" + r["status"]
                                                   for r in requests).items())),
            "candidate_pair_revision_count": sum(d["site_id"] in site_ids and
                                                  "candidate_pairs" in d["changed_fields"]
                                                  for d in decisions),
            "raw_pixels_in_window": int(raw.sum()), "retained_pixels_in_window": int(retained.sum()),
            "event_match": "NOT_EVALUATED", "incremental_detection": "NOT_EVALUATED",
            "limitation": "Approximate window overlap can include unrelated marks and is not event matching.",
        })
    save(out, "posthoc_cases.json", {"source_sha256": file_hash(POSTHOC_CASES),
                                    "generated_after_automatic_results": True, "cases": cases})


def coverage(mask, box):
    x1, y1, x2, y2 = box
    height, width = mask.shape
    ix1, iy1, ix2, iy2 = math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)
    total = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    left, top, right, bottom = max(0, ix1), max(0, iy1), min(width, ix2), min(height, iy2)
    count = int(mask[top:bottom, left:right].sum()) if right > left and bottom > top else 0
    return count / total if total else 0.0


class LocalOCR:
    """Local 4x PDF clips; one request produces one detector or recognizer call."""

    def __init__(self, frames, paths, raster, max_calls, margin=3):
        self.frames, self.paths = frames, paths
        self.alignment = raster["alignment_result"]
        self.comparable = np.asarray(self.alignment.comparable_mask, dtype=bool)
        target_roi = np.asarray(raster["subject_roi_mask"], dtype=bool)
        reference = frames["REFERENCE"]
        target = frames["TARGET"]
        self.rois = {
            "TARGET": target_roi,
            "REFERENCE": transform_mask(target_roi, self.alignment.target_to_reference,
                                        source=target.native_coordinate,
                                        destination=reference.native_coordinate),
        }
        self.native_comparable = {
            "TARGET": self.comparable,
            "REFERENCE": transform_mask(self.comparable, self.alignment.target_to_reference,
                                        source=target.native_coordinate,
                                        destination=reference.native_coordinate),
        }
        self.max_calls, self.margin = max_calls, margin
        self.models, self.model_hashes = {}, {}
        self.calls, self.audit, self.detectors = 0, [], {}

    def model(self, kind):
        if kind not in self.models:
            name = MODEL_NAMES[kind]
            path = Path.home() / ".paddlex" / "official_models" / name
            if not path.is_dir():
                raise FileNotFoundError(f"Local OCR model directory unavailable: {path}")
            required = ("inference.yml", "inference.pdiparams")
            if any(not (path / filename).is_file() for filename in required) or not any(
                    (path / filename).is_file() for filename in ("inference.json", "inference.pdmodel")):
                raise FileNotFoundError(f"Incomplete local OCR model, refusing download: {path}")
            files = sorted(p for p in path.rglob("*") if p.is_file())
            if not files:
                raise FileNotFoundError(f"Local OCR model directory is empty: {path}")
            self.model_hashes[name] = {str(p.relative_to(path)): file_hash(p) for p in files}
            try:
                from paddleocr import TextDetection, TextRecognition
                constructor = TextDetection if kind == "LOCAL_OCR_DETECT" else TextRecognition
                self.models[kind] = constructor(model_name=name, model_dir=str(path),
                                                device="cpu", enable_mkldnn=False)
            except Exception as exc:
                raise RuntimeError(f"Unable to load installed local CPU model {name}: {exc}") from exc
        return self.models[kind]

    def __call__(self, request):
        row = {"request": request, "predict_called": False}
        self.audit.append(row)
        try:
            result = self._run(request, row)
            row.update(status="COMPLETED", coverage_status=result["coverage_status"],
                       observation_ids=[o["observation_id"] for o in result["observations"]])
            return result
        except Exception as exc:
            row.update(status="FAILED", error_type=type(exc).__name__, error=str(exc))
            raise

    def _run(self, request, row):
        kind, role = request["kind"], request["role"]
        if kind not in MODEL_NAMES or role not in self.frames:
            raise ValueError("Unknown OCR request kind or frame role")
        for key in ("site_id", "source_evidence_ids"):
            if key not in request:
                raise ValueError(f"OCR request missing {key}")
        comp_box = list(request["comparison_bbox"])
        comp_polygon = box_points(comp_box)
        comp_fraction = coverage(self.comparable, comp_box)
        row["comparison_coverage_fraction"] = comp_fraction
        if comp_fraction == 0:
            row["coverage_status"] = "NONE"
            raise ObservationNotComparable("Requested comparison bbox has no comparable coverage")
        frame = self.frames[role]
        native_polygon = (transform_points(comp_polygon, self.alignment.target_to_reference)
                          if role == "REFERENCE" else comp_polygon)
        source_box = polygon_box(native_polygon)
        detector = request.get("detector_observation")
        if detector is not None:
            if kind != "LOCAL_OCR_RECOGNIZE":
                raise ValueError("Detector observation is only valid for recognition")
            oid = detector["observation_id"]
            saved = self.detectors.get(oid)
            keys = ("observation_id", "role", "geometry_status", "kind", "native_bbox", "comparison_bbox")
            if (saved is None or any(detector.get(key) != saved[key] for key in keys)
                    or saved["role"] != role):
                raise ValueError("Detector observation is not a previously returned local observation")
            detector = saved
            source_box = saved["native_bbox"]
            # Recognition can only refer to the detector associated with this request region.
            a, b = comp_box, detector["comparison_bbox"]
            if min(a[2], b[2]) <= max(a[0], b[0]) or min(a[3], b[3]) <= max(a[1], b[1]):
                raise ValueError("Detector observation does not overlap the request")
        x1 = math.floor(source_box[0]) - self.margin
        y1 = math.floor(source_box[1]) - self.margin
        x2 = math.ceil(source_box[2]) + self.margin
        y2 = math.ceil(source_box[3]) + self.margin
        unbounded = [x1, y1, x2, y2]
        native_roi = coverage(self.rois[role], unbounded)
        native_comp = coverage(self.native_comparable[role], unbounded)
        row.update(native_roi_fraction=native_roi, native_comparable_fraction=native_comp,
                   requested_native_bbox=unbounded)
        if not native_roi or not native_comp:
            row["coverage_status"] = "NONE"
            raise ObservationNotComparable("Native crop has no ROI or comparable coverage")
        crop = [max(0, x1), max(0, y1), min(frame.width, x2), min(frame.height, y2)]
        if crop[0] >= crop[2] or crop[1] >= crop[3]:
            raise ValueError("Native crop is outside its frame")
        meta = frame.pdf_metadata
        if (frame.source_type != "PDF" or meta is None or frame.page_index != 3 or
                meta.page_rotation != 0 or
                not np.allclose(meta.page_to_native.matrix, np.diag([2., 2., 1.]), rtol=0, atol=1e-9)):
            raise ValueError("4x local renderer requires the verified zero-origin, unrotated page-4 2x frame")
        image, matrix, origin = local_pdf_render(self.paths[role], crop, 4)
        view = OCRView(f"{role}:pdf4x:{len(self.audit)}", "PDF_CLIP", image,
                       np.asarray(matrix, dtype=np.float64), {})
        status = "FULL" if min(comp_fraction, native_roi, native_comp) == 1.0 else "PARTIAL"
        row.update(coverage_status=status, comparison_coverage_fraction=comp_fraction,
                   native_roi_fraction=native_roi, native_comparable_fraction=native_comp,
                   requested_native_bbox=unbounded, native_crop_bbox=crop)
        if self.calls >= self.max_calls:
            raise RuntimeError("Local OCR model-call budget exhausted")
        model = self.model(kind)
        lineage = {
            "mode": "FRESH_LOCAL_PDF_OCR", "model": MODEL_NAMES[kind], "device": "cpu",
            "source_pdf": str(self.paths[role]), "source_sha256": frame.source_sha256,
            "frame_id": frame.frame_id, "page_index": frame.page_index,
            "transform_id": self.alignment.reference_to_target.transform_id,
            "native_to_view": matrix, "pdf_pixmap_origin": origin,
            "native_crop_bbox": crop, "requested_native_bbox": unbounded,
            "comparison_request_bbox": comp_box, "comparison_coverage_fraction": comp_fraction,
            "native_roi_fraction": native_roi, "native_comparable_fraction": native_comp,
            "coverage_status": status, "source_evidence_ids": list(request["source_evidence_ids"]),
            "site_id": request["site_id"], "image_sha256": array_hash(image),
        }
        self.calls += 1
        row["predict_called"], row["call_number"] = True, self.calls
        output = model.predict(image, batch_size=1)
        if len(output) != 1:
            raise ValueError("Expected exactly one model result")
        data = output[0].json["res"]
        observations = []
        if kind == "LOCAL_OCR_DETECT":
            polygons, scores = data["dt_polys"], data["dt_scores"]
            if len(polygons) != len(scores):
                raise ValueError("Detector polygon/score length mismatch")
            for index, (poly, score) in enumerate(zip(polygons, scores)):
                native = map_view_polygon_to_native(poly, view)
                native_box = polygon_box(native)
                comp = (transform_points(native, self.alignment.reference_to_target)
                        if role == "REFERENCE" else native)
                oid = f"fresh-det-{self.calls:05d}-{index:04d}"
                record = {
                    "observation_id": oid, "role": role, "geometry_status": "OBSERVED",
                    "comparison_bbox": polygon_box(comp), "native_bbox": native_box,
                    "raw_text": None, "kind": "DETECTOR",
                    "lineage": {**lineage, "view_polygon": np.asarray(poly).tolist(),
                                "native_polygon": native.tolist(), "comparison_polygon": comp.tolist(),
                                "detector_score": float(score)},
                }
                observations.append(record)
                self.detectors[oid] = record
        else:
            oid = f"fresh-rec-{self.calls:05d}"
            if detector is None:
                native_box = list(map(float, crop))
                native_corners = box_points(native_box)
                comp = (transform_points(native_corners, self.alignment.reference_to_target)
                        if role == "REFERENCE" else native_corners)
                comparison_box, geometry = polygon_box(comp), "INPUT_CROP"
            else:
                native_box, comparison_box, geometry = detector["native_bbox"], detector["comparison_bbox"], "OBSERVED"
            record = {
                "observation_id": oid, "role": role, "geometry_status": geometry,
                "comparison_bbox": comparison_box, "native_bbox": native_box,
                "raw_text": str(data["rec_text"]), "kind": "READING",
                "lineage": {**lineage, "recognition_score": float(data["rec_score"])},
            }
            if detector is not None:
                record["detector_observation_id"] = detector["observation_id"]
            observations.append(record)
        return {"observations": observations, "coverage_status": status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New output directory; its parent must exist")
    parser.add_argument("--max-calls", type=int, default=24, help="Maximum actual OCR predict calls")
    parser.add_argument("--spatial", action="store_true", help="Enable fresh local geometry and native PDF requests")
    parser.add_argument("--max-spatial-sites", type=int, default=12, help="Maximum sites per spatial adapter")
    args = parser.parse_args()
    if args.max_calls < 0 or args.max_spatial_sites < 0:
        parser.error("Call and spatial site limits must be nonnegative")
    out = args.output or HERE / ("run-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    out = out.resolve()
    out.mkdir(exist_ok=False)
    started = time.perf_counter()
    inputs = [REFERENCE_PATH, TARGET_PATH, DIAGNOSTICS_PATH,
              STAGE06_PRIOR / "multi_ocr_detection_union.json", REPLAY]
    before = {str(path): file_hash(path) for path in inputs}
    replay = read(REPLAY)
    expected_prior = {"unified_evidence.json", "change_events.json",
                      "ppocrv5_live_observations.json", "ppocrv6_live_observations.json"}
    if set(replay["prior_sha256"]) != expected_prior:
        raise ValueError("Unexpected Stage 07 replay provenance files")
    for name in sorted(expected_prior):
        path = STAGE07 / name
        inputs.append(path)
        before[str(path)] = file_hash(path)
    for name, digest in replay["prior_sha256"].items():
        if before[str(STAGE07 / name)] != digest:
            raise ValueError(f"OCR replay provenance mismatch: {name}")
    ref, target, raster, cfg, _, baseline = validate_inputs()
    frames = {"REFERENCE": ref, "TARGET": target}
    paths = {"REFERENCE": REFERENCE_PATH, "TARGET": TARGET_PATH}
    if replay["baseline"] != baseline or replay["new_detector_calls"] <= 0:
        raise ValueError("OCR replay is incompatible with verified baseline")
    for obs in replay["observations"]:
        frame = frames[obs["frame_role"]]
        if (obs["frame_id"] != frame.frame_id or
                obs["model_version"] != EXPECTED_REPLAY_MODELS.get(obs["engine_id"]) or
                not obs["source_lineage"] or obs["source_lineage"][0] != frame.source_sha256):
            raise ValueError("OCR replay frame, model, or source lineage mismatch")
    run = run_from_frames(ref, target, cfg, replay["observations"], raster_result=raster,
                          native_pdf_paths=(REFERENCE_PATH, TARGET_PATH))
    alignment = raster["alignment_result"]
    preserved_evidence = read(STAGE07 / "unified_evidence.json")["evidence"]
    preserved_events = read(STAGE07 / "change_events.json")["events"]
    native_ids = {word["observation_id"] for role in frames
                  for word in run["native_report"]["words"][role]["words"]}
    old_by_id = integrity_check(
        preserved_evidence, preserved_events, reference=ref, target=target,
        transform_id=alignment.reference_to_target.transform_id,
        inverse_transform_id=alignment.target_to_reference.transform_id,
        native_observation_ids=native_ids)
    regenerated = {item["evidence_id"]: item for item in run["fused"]["evidence"]}
    old_base = {item["evidence_id"] for item in preserved_evidence
                if item["source_algorithm"] != "PP_REOBSERVATION"}
    if set(regenerated) != old_base or any(regenerated[key] != old_by_id[key] for key in old_base):
        raise ValueError("Regenerated PDF evidence differs from the preserved baseline")
    old_events = {event["event_id"]: event for event in preserved_events}
    new_events = {event["event_id"]: event for event in run["fused"]["events"]}
    if old_events != new_events:
        raise ValueError("Regenerated events differ from the preserved baseline")
    bundle = {
        "evidence": preserved_evidence, "events": preserved_events,
        "reference_frame_id": ref.frame_id, "target_frame_id": target.frame_id,
        "transform_id": alignment.reference_to_target.transform_id,
        "source_hashes": {role: frame.source_sha256 for role, frame in frames.items()},
        "comparable_mask": np.asarray(alignment.comparable_mask, dtype=bool),
        "raw_added": np.asarray(run["raw_added"], dtype=bool),
        "raw_removed": np.asarray(run["raw_removed"], dtype=bool),
        "retained_added": np.asarray(raster["added_mask"], dtype=bool),
        "retained_removed": np.asarray(raster["removed_mask"], dtype=bool),
        "aligned_reference": alignment.aligned_reference, "target_image": target.image,
    }
    original = {key: json_hash(bundle[key]) for key in ("evidence", "events")}
    arrays = {key: array_hash(value) for key, value in bundle.items() if isinstance(value, np.ndarray)}
    adapter = LocalOCR(frames, paths, raster, args.max_calls)
    save(out, "baseline.json", {"raster_counts": baseline, "evidence": bundle["evidence"],
                                 "events": bundle["events"], "digests": original,
                                 "array_sha256": arrays, "regenerated_pdf_evidence_count": len(regenerated),
                                 "replayed_reobservation_count": len(preserved_evidence) - len(regenerated)})
    with (out / "raster_masks.npz").open("xb") as stream:
        np.savez_compressed(stream, comparable=bundle["comparable_mask"],
                            raw_added=bundle["raw_added"], raw_removed=bundle["raw_removed"],
                            retained_added=bundle["retained_added"], retained_removed=bundle["retained_removed"])
    result, failure = None, None
    try:
        from floorplan_change.cooperative_fusion import CooperativeSettings, run_cooperative_fusion
        settings = CooperativeSettings(max_ocr_calls=args.max_calls, max_spatial_sites=args.max_spatial_sites)
        adapters = {"ocr": adapter}
        if args.spatial:
            from floorplan_change.cooperative_spatial import LocalGeometry, LocalNativePDF
            adapters["geometry"] = LocalGeometry(bundle)
            adapters["native_pdf"] = LocalNativePDF(frames, paths, alignment, bundle["comparable_mask"])
        result = run_cooperative_fusion(bundle, adapters, settings=settings)
        if not isinstance(result, dict):
            raise TypeError("Cooperative fusion result must be a mapping")
        save(out, "engine_result.json", result)
        for key, filename in (
            ("sites", "sites.json"), ("hypotheses", "hypotheses.json"),
            ("capabilities", "capabilities.json"), ("requests", "requests.json"),
            ("observations", "reobservations.json"), ("decision_revisions", "decision_trace.json"),
            ("termination", "termination.json"), ("preservation_audit", "engine_preservation_audit.json"),
        ):
            if key in result:
                save(out, filename, {key: result[key]})
        save_reviews(out, result, bundle, alignment, ref, target)
        posthoc_cases(out, result, bundle)
    except Exception as exc:
        failure = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        after = {str(path): file_hash(path) for path in inputs}
        after_objects = {key: json_hash(bundle[key]) for key in original}
        after_arrays = {key: array_hash(bundle[key]) for key in arrays}
        model_after = {}
        for name, files in adapter.model_hashes.items():
            path = Path.home() / ".paddlex" / "official_models" / name
            model_after[name] = {relative: file_hash(path / relative) for relative in files}
        audit = {"input_hashes_before": before, "input_hashes_after": after,
                 "input_files_unchanged": before == after, "bundle_digests_before": original,
                 "bundle_digests_after": after_objects, "array_hashes_before": arrays,
                 "array_hashes_after": after_arrays, "model_hashes_before": adapter.model_hashes,
                 "model_hashes_after": model_after, "failure": failure}
        save(out, "preservation_audit.json", audit)
        save(out, "adapter_calls.json", {"calls": adapter.audit, "predict_calls": adapter.calls})
        save(out, "manifest.json", {
            "mode": ("VERIFIED_PDF_REPLAY_PLUS_FRESH_OCR_GEOMETRY_NATIVE" if args.spatial else
                     "VERIFIED_PDF_STAGE07_REPLAY_PLUS_FRESH_LOCAL_OCR"),
            "replay_path": str(REPLAY), "replay_observation_count": len(replay["observations"]),
            "replay_model_weights": "PRIOR_WEIGHT_HASH_NOT_AVAILABLE",
            "fresh_predict_calls": adapter.calls, "fresh_model_names": MODEL_NAMES,
            "model_hashes": adapter.model_hashes, "max_predict_calls": args.max_calls,
            "engine_settings": vars(CooperativeSettings(max_ocr_calls=args.max_calls,
                                                         max_spatial_sites=args.max_spatial_sites)),
            "native_margin_px": adapter.margin, "pdf_zoom": 4,
            "source_hashes": bundle["source_hashes"], "frame_ids": {r: f.frame_id for r, f in frames.items()},
            "reference_to_target_transform_id": alignment.reference_to_target.transform_id,
            "reference_to_target_matrix": alignment.reference_to_target.matrix,
            "target_to_reference_transform_id": alignment.target_to_reference.transform_id,
            "target_to_reference_matrix": alignment.target_to_reference.matrix,
            "input_hashes": before, "baseline": baseline, "elapsed_seconds": time.perf_counter() - started,
            "evaluation": "NOT_EVALUATED", "failure": failure,
        })
        if failure is None and (before != after or original != after_objects or arrays != after_arrays
                                or adapter.model_hashes != model_after):
            raise RuntimeError("Input, model, or bundle preservation audit failed")


if __name__ == "__main__":
    main()
