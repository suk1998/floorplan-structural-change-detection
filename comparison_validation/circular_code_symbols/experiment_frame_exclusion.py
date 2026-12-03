"""Separate, fixed-rule frame-exclusion experiment; production matching is read-only."""

import argparse
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf

from comparison_validation.circular_code_symbols.evaluate_drawings import (
    DRAWINGS, _distributions, _gallery, _image, _json, _review_by_path, _summary,
)
from floorplan_change.circular_symbol_library import DEFAULT_LIBRARY, _digest, match_circular_symbols
from floorplan_change.circular_symbol_observation import frame_crops
from floorplan_change.coordinates import transform_points
from floorplan_change.ui.pdf_loader import load_frame_bytes


DIRECTORY = Path(__file__).resolve().parent
RULE_PATH = DIRECTORY / "frame_exclusion_rule_v1.json"
BASELINE = DIRECTORY / "five_drawings_v1"
METHOD = "PDF_RENDERED_FRAME_EXCLUSION_MASKED_CCORR_V1"
DIAGNOSTIC_COLUMNS = (
    "common_pixels", "observed_common_pixels", "query_ink_sum", "template_ink_sum",
    "query_energy", "template_energy", "dot_product", "score",
)


def masked_ncc(query: np.ndarray, query_valid: np.ndarray, template: np.ndarray,
               template_valid: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    if any(a.shape != (32, 64) for a in (query, query_valid, template, template_valid)):
        raise ValueError("Experimental correlation requires the unchanged 64x32 coordinates.")
    if query_valid.dtype != bool or template_valid.dtype != bool:
        raise ValueError("Validity masks must be Boolean.")
    if (not np.isfinite(query).all() or not np.isfinite(template).all() or
            np.any(query < 0) or np.any(template < 0)):
        raise ValueError("Ink arrays must be finite and nonnegative.")
    q = np.pad(query.astype(np.float64), 3)
    keep = np.pad(query_valid, 3, constant_values=True)
    observed = np.pad(np.ones_like(query_valid), 3, constant_values=False)
    windows = np.lib.stride_tricks.sliding_window_view(q, (32, 64)).reshape(49, 2048)
    valid = np.lib.stride_tricks.sliding_window_view(keep, (32, 64)).reshape(49, 2048)
    observed_windows = np.lib.stride_tricks.sliding_window_view(
        observed, (32, 64)).reshape(49, 2048)
    common = valid & template_valid.reshape(1, 2048)
    a = np.where(common, windows, 0.)
    b = np.where(common, template.astype(np.float64).reshape(1, 2048), 0.)
    counts = common.sum(axis=1)
    observed_counts = (common & observed_windows).sum(axis=1)
    qa, tb = a.sum(axis=1), b.sum(axis=1)
    qe, te = np.einsum("ij,ij->i", a, a), np.einsum("ij,ij->i", b, b)
    dot = np.einsum("ij,ij->i", a, b)
    possible = (counts > 0) & (qe > 0) & (te > 0)
    scores = np.full(49, np.nan)
    scores[possible] = np.clip(dot[possible]/np.sqrt(qe[possible]*te[possible]), 0., 1.)
    diagnostics = np.stack((counts, observed_counts, qa, tb, qe, te, dot, scores), axis=-1)
    reasons = {
        "no_common_pixels": int(np.count_nonzero(counts == 0)),
        "zero_query_energy": int(np.count_nonzero(qe == 0)),
        "zero_template_energy": int(np.count_nonzero(te == 0)),
    }
    if not possible.any():
        return {"score": None, "status": "NO_VALID_CORRELATION",
                "valid_shift_count": 0, "invalid_shift_counts": reasons}, diagnostics
    best = int(np.argmax(np.where(possible, scores, -np.inf)))
    return {
        "score": float(scores[best]), "status": "SCORED",
        "shift_dx": best % 7-3, "shift_dy": best // 7-3,
        "valid_shift_count": int(possible.sum()), "invalid_shift_counts": reasons,
        **{key: int(diagnostics[best, i]) if i < 2 else float(diagnostics[best, i])
           for i, key in enumerate(DIAGNOSTIC_COLUMNS[:-1])},
    }, diagnostics


def _stroke(shape: Any, style: dict[str, Any], close: bool) -> None:
    if style["width"] is None or style["width"] <= 0 or style["color"] is None:
        raise ValueError("A frame stroke requires a positive PDF width and stroke color.")
    shape.finish(width=style["width"], color=style["color"], fill=None,
                 lineCap=max(style["lineCap"]), lineJoin=style["lineJoin"],
                 dashes=style["dashes"], closePath=close, stroke_opacity=style["stroke_opacity"])
    shape.commit()


def frame_masks(frame: Any, circle: dict[str, Any], paths: list[dict[str, Any]],
                segments: list[tuple[int, int, Any, dict[str, Any]]],
                rule: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    geometry, _ = frame_crops(frame, circle)
    index = int(circle["id"].split(":pdf_path:")[1].split(":")[0])
    path = paths[index]
    if len(path["items"]) != 4 or any(item[0] != "c" for item in path["items"]):
        raise ValueError("Original circle must still identify its four PDF curves.")
    if frame.pdf_metadata is None or frame.rotation != 0:
        raise ValueError("This experiment requires the observed unrotated PDF frames.")
    r = path["rect"]
    corners = transform_points([[r.x0, r.y0], [r.x1, r.y1]], frame.pdf_metadata.page_to_native)
    if not np.allclose(corners.reshape(4), geometry["bbox_native"], rtol=0, atol=1e-4):
        raise ValueError("PDF circle and preserved frame coordinates disagree.")
    tolerance = rule["coordinate_equality_tolerance_pdf_points"]
    cy = (r.y0+r.y1)/2
    candidates = []
    for pi, ii, item, style in segments:
        a, b = item[1:]
        left, right = sorted((a.x, b.x))
        tol = max(path["width"], style["width"])/2+tolerance
        if (abs(a.y-b.y) <= tolerance and abs((a.y+b.y)/2-cy) <= tol and
                left <= r.x0+tol and right >= r.x1-tol):
            candidates.append((abs(left-r.x0)+abs(right-r.x1), abs((a.y+b.y)/2-cy),
                               pi, ii, (a.y+b.y)/2, style))
    if candidates:
        selected = min(candidates, key=lambda row: row[:4])
        _, _, divider_path, divider_item, divider_y, divider_style = selected
        divider_basis = "PDF_CENTER_SPANNING_SEGMENT_CLIPPED_TO_DIAMETER"
    else:
        divider_path, divider_item, divider_y, divider_style = None, None, cy, path
        divider_basis = "HYPOTHETICAL_CENTER_DIAMETER_USING_CIRCLE_STROKE"
    left, top, right, bottom = geometry["crop_bbox_native"]
    scale = frame.render_scale
    if scale is None:
        raise ValueError("Native render scale is required.")
    with pymupdf.open() as document:
        page = document.new_page(width=frame.width/scale, height=frame.height/scale)
        shape = page.new_shape()
        for item in path["items"]:
            shape.draw_bezier(*item[1:])
        _stroke(shape, path, path["closePath"])
        shape = page.new_shape()
        shape.draw_line((r.x0, divider_y), (r.x1, divider_y))
        _stroke(shape, divider_style, False)
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale),
                                 clip=pymupdf.Rect(left/scale, top/scale, right/scale, bottom/scale),
                                 colorspace=pymupdf.csRGB, alpha=False)
        if (pixmap.x, pixmap.y, pixmap.width, pixmap.height) != (left, top, right-left, bottom-top):
            raise ValueError("Isolated stroke rendering changed the original native pixel grid.")
        rendered = np.frombuffer(pixmap.samples, np.uint8).reshape(pixmap.height, pixmap.width, 3)
        valid = np.all(rendered == 255, axis=2)
    split = geometry["split_pixel_edge_native"]-top
    masks = {"original": valid, "upper": valid[:split], "lower": valid[split:]}
    for half in ("upper", "lower"):
        masks[half+"_64x32"] = cv2.resize(
            masks[half].astype(np.uint8), (64, 32), interpolation=cv2.INTER_NEAREST).astype(bool)
    return masks, {
        "geometry": geometry, "circle_path_index": index, "circle_width_pdf_points": path["width"],
        "circle_width_native_px": path["width"]*scale,
        "divider_basis": divider_basis, "divider_path_index": divider_path,
        "divider_item_index": divider_item, "divider_y_pdf_page": divider_y,
        "divider_width_pdf_points": divider_style["width"],
        "excluded_fraction": {key: float(1-mask.mean()) for key, mask in masks.items()},
    }


def _page_paths(pdf: Path, page_index: int) -> tuple[list[dict[str, Any]], list[Any]]:
    with pymupdf.open(pdf) as document:
        paths = document[page_index].get_drawings()
    segments = [(i, j, item, path) for i, path in enumerate(paths)
                if path["color"] is not None and path["width"] is not None and path["width"] > 0
                for j, item in enumerate(path["items"]) if item[0] == "l"]
    return paths, segments


def _ink(crop: np.ndarray) -> np.ndarray:
    return cv2.resize((255-cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)).astype(np.float32)/255.,
                      (64, 32), interpolation=cv2.INTER_NEAREST)


def rank_component(query: np.ndarray, valid: np.ndarray, samples: list[dict[str, Any]],
                   kind: str) -> tuple[dict[str, Any], list[np.ndarray]]:
    ranked, rejected, diagnostics = [], [], []
    for sample in samples:
        if sample["kind"] != kind:
            continue
        scored, shifts = masked_ncc(query, valid, sample["image"], sample["valid"])
        diagnostics.append(shifts)
        entry = {"sample_id": sample["sample_id"], "value": sample["value"], **scored}
        (ranked if scored["score"] is not None else rejected).append(entry)
    ranked.sort(key=lambda s: (-s["score"], s["sample_id"]))
    best = {}
    for rank, sample in enumerate(ranked, 1):
        sample["rank"] = rank
        if sample["value"] not in best:
            best[sample["value"]] = {
                "value": sample["value"], "score": sample["score"], "sample_id": sample["sample_id"],
            }
    values = sorted(best.values(), key=lambda s: (-s["score"], s["value"]))
    for rank, value in enumerate(values, 1):
        value["rank"] = rank
    return {
        "sample_rankings": ranked, "unscored_samples": rejected, "value_rankings": values,
        "margin": values[0]["score"]-values[1]["score"] if len(values) > 1 else None,
    }, diagnostics


def combine(baseline: dict[str, Any], types: dict[str, Any], numbers: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(baseline)
    result["type_matching"], result["number_matching"] = types, numbers
    catalog = {c["code"]: c for c in baseline["ranked_code_candidates"]}
    candidates = []
    for family in types["value_rankings"]:
        for number in numbers["value_rankings"]:
            code = family["value"]+"/"+number["value"]
            original = catalog[code]
            candidates.append({
                "code": code, "score": min(family["score"], number["score"]),
                "type": deepcopy(family), "number": deepcopy(number),
                "catalog_entry_iri": original["catalog_entry_iri"], "catalog_status": original["catalog_status"],
            })
    candidates.sort(key=lambda c: (-c["score"], c["code"]))
    for rank, candidate in enumerate(candidates, 1):
        candidate["rank"] = rank
    best = candidates[0] if candidates else None
    result.update({
        "ranked_code_candidates": candidates, "top1_code_candidate": best["code"] if best else None,
        "top_score_tied_codes": [c["code"] for c in candidates if best and c["score"] == best["score"]],
        "independent_top1_components_code":
            types["value_rankings"][0]["value"]+"/"+numbers["value_rankings"][0]["value"] if best else None,
        "code_matching_margin": candidates[0]["score"]-candidates[1]["score"] if len(candidates) > 1 else None,
        "status": "RANKED_UNCLASSIFIED" if best else "NO_COMPLETE_COMPONENT_PAIR",
        "reason_codes": ["NO_PRESENCE_OR_ACCEPTANCE_THRESHOLD"] if best else
            [key for key, part in (("NO_VALID_TYPE_CORRELATION", types), ("NO_VALID_NUMBER_CORRELATION", numbers))
             if not part["value_rankings"]],
    })
    return result


def _row(name: str, match: dict[str, Any], truth: dict[str, Any]) -> dict[str, Any]:
    code = truth["expected_type"]+"/"+truth["expected_number"] if truth["review_group"] == "CODE" else None
    candidates = match["ranked_code_candidates"]
    row = {
        "drawing": name, "observation_id": match["symbol_observation_id"],
        "path_index": truth["path_index"], "review_group": truth["review_group"], "expected_code": code,
        "top1_code": match["top1_code_candidate"],
        "independent_components_code": match["independent_top1_components_code"],
        "code_similarity": candidates[0]["score"] if candidates else None,
        "code_margin": match["code_matching_margin"],
        "expected_code_rank": next((c["rank"] for c in candidates if c["code"] == code), None),
        "truth_in_top_tie": code in match["top_score_tied_codes"] if code else False,
        "code_ties": len(match["top_score_tied_codes"]),
        "top_tied_codes": ";".join(match["top_score_tied_codes"]), "candidate_status": match["status"],
    }
    for kind in ("type", "number"):
        part = match[kind+"_matching"]
        values = part["value_rankings"]
        row.update({
            "expected_"+kind: truth["expected_"+kind],
            "top1_"+kind: values[0]["value"] if values else None,
            kind+"_similarity": values[0]["score"] if values else None,
            kind+"_margin": part["margin"],
            "expected_"+kind+"_rank": next(
                (v["rank"] for v in values if v["value"] == truth["expected_"+kind]), None),
        })
    return row


def _transition(before: dict[str, Any], after: dict[str, Any], kind: str) -> str:
    if kind in ("type", "number"):
        old, new = before["expected_"+kind+"_rank"] == 1, after["expected_"+kind+"_rank"] == 1
        missing = after["top1_"+kind] is None
    elif kind == "independent":
        old = before["independent_components_code"] == before["expected_code"]
        new = after["independent_components_code"] == after["expected_code"]
        missing = after["independent_components_code"] is None
    else:
        old = before["expected_code_rank"] == 1 and before["code_ties"] == 1
        new = after["expected_code_rank"] == 1 and after["code_ties"] == 1
        missing = after["top1_code"] is None
    if missing:
        return "NEW_NO_CANDIDATE" if old else "STILL_UNRESOLVED_NO_CANDIDATE"
    return ("MAINTAINED_CORRECT" if new else "NEW_ERROR_OR_TIE") if old else (
        "RECOVERED" if new else "STILL_ERROR_OR_TIE")


def _save_masks(folder: Path, index: int, masks: dict[str, np.ndarray], crop: np.ndarray) -> None:
    for key, mask in masks.items():
        _image(folder / f"{index}-{key}-valid.png", mask.astype(np.uint8)*255)
    preview = crop.copy()
    preview[~masks["original"]] = (0, 0, 255)
    _image(folder / f"{index}-excluded-overlay.png", preview)


def export_focus(output: Path) -> None:
    """Visualize saved scores and supports without performing another recognition condition."""
    focus = output / "focus"
    focus.mkdir()
    samples = {s["sample_id"]: s for s in json.loads(
        DEFAULT_LIBRARY.read_text(encoding="utf-8"))["samples"]}
    transitions = json.loads((output / "transitions.json").read_text(encoding="utf-8"))
    documents = {name: {m["symbol_observation_id"]: m for m in json.loads(
        (output / name / "matches.json").read_text(encoding="utf-8"))["matches"]}
        for name, _, _ in DRAWINGS}
    records = []
    for transition in transitions:
        name, path = transition["drawing"], transition["path_index"]
        match = documents[name][transition["after"]["observation_id"]]
        for kind in ("type", "number"):
            before, after = transition["before"], transition["after"]
            if before["expected_"+kind+"_rank"] == 1 and after["expected_"+kind+"_rank"] == 1:
                continue
            half = "upper" if kind == "number" else "lower"
            original = cv2.imread(str(BASELINE / name / "crops" / f"{path}-original.png"))
            query = cv2.imread(str(BASELINE / name / "crops" / f"{path}-{half}_64x32.png"),
                               cv2.IMREAD_GRAYSCALE)
            valid = cv2.imread(str(output / name / "masks" / f"{path}-{half}_64x32-valid.png"),
                               cv2.IMREAD_GRAYSCALE)
            if original is None or query is None or valid is None:
                raise ValueError("A focus image requires the unchanged query and saved validity mask.")
            image = np.full((255, 7*205, 3), 255, np.uint8)
            views = [("Original", original), ("Query 64x32", cv2.cvtColor(query, cv2.COLOR_GRAY2BGR))]
            overlay = cv2.cvtColor(query, cv2.COLOR_GRAY2BGR)
            overlay[valid == 0] = (0, 0, 255)
            views.append(("Excluded pixels", overlay))
            part = match[kind+"_matching"]
            top = part["value_rankings"][0] if part["value_rankings"] else None
            correct = next((v for v in part["value_rankings"] if v["value"] == after["expected_"+kind]), None)
            for label, candidate in (("Top1", top), ("Truth", correct)):
                if candidate is None:
                    continue
                entry = next(s for s in part["sample_rankings"] if s["sample_id"] == candidate["sample_id"])
                sample = samples[entry["sample_id"]]
                template = cv2.resize(np.array(sample["frame_gray"], np.uint8), (64, 32),
                                      interpolation=cv2.INTER_NEAREST)
                source_path = int(sample["source"]["symbol_observation_id"].split(":pdf_path:")[1].split(":")[0])
                template_valid = cv2.imread(str(output / "library_masks" /
                    f"{source_path}-{half}_64x32-valid.png"), cv2.IMREAD_GRAYSCALE)
                if template_valid is None:
                    raise ValueError("Saved library mask is missing.")
                y, x = entry["shift_dy"]+3, entry["shift_dx"]+3
                q = np.pad(query, 3, constant_values=255)[y:y+32, x:x+64]
                use = np.pad(valid == 255, 3, constant_values=True)[y:y+32, x:x+64] & (template_valid == 255)
                if int(use.sum()) != entry["common_pixels"]:
                    raise ValueError("Focus display differs from the scored common support.")
                a, b = np.where(use, q, 255), np.where(use, template, 255)
                views.extend([
                    (f"{label} common query", cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_GRAY2BGR)),
                    (f"{label} {entry['value']} {entry['score']:.4f}",
                     cv2.cvtColor(b.astype(np.uint8), cv2.COLOR_GRAY2BGR)),
                ])
            for column, (heading, crop) in enumerate(views):
                scale = min(185/crop.shape[1], 125/crop.shape[0])
                preview = cv2.resize(crop, (round(crop.shape[1]*scale), round(crop.shape[0]*scale)),
                                     interpolation=cv2.INTER_NEAREST)
                image[50:50+preview.shape[0], column*205+5:column*205+5+preview.shape[1]] = preview
                cv2.putText(image, heading, (column*205+5, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            .4, (0, 0, 0), 1)
            text = (f"{name} path:{path} {kind} GT:{after['expected_'+kind]} "
                    f"{before['top1_'+kind]} -> {after['top1_'+kind]} {transition[kind]}")
            cv2.putText(image, text, (10, 225), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
            filename = f"{name}-{path}-{kind}.png"
            _image(focus / filename, image)
            records.append({"drawing": name, "path_index": path, "component": kind,
                            "transition": transition[kind], "file": filename,
                            "before": before, "after": after})
    _json(focus / "index.json", records)
    a = cv2.imread(str(output / "baseline_distributions.png"))
    b = cv2.imread(str(output / "masked_distributions.png"))
    if a is None or b is None:
        raise ValueError("Both distribution figures must exist.")
    figure = np.full((a.shape[0]+50, a.shape[1]+b.shape[1], 3), 255, np.uint8)
    figure[50:, :a.shape[1]], figure[50:, a.shape[1]:] = a, b
    for text, x in (("Baseline: codes 90; noncodes 130 scored", 10),
                    ("Frame excluded: codes 90; noncodes 15 scored, 115 unscored", a.shape[1]+10)):
        cv2.putText(figure, text, (x, 30), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1)
    _image(output / "distribution_comparison.png", figure)


def run(reference: Path, target: Path, output: Path) -> None:
    rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    if pymupdf.TOOLS.show_aa_level() != rule["antialiasing"]:
        raise ValueError("Renderer antialiasing differs from the predeclared rule.")
    library = json.loads(DEFAULT_LIBRARY.read_text(encoding="utf-8"))
    pdfs = {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in (reference, target)}
    source = library["source_frame"]
    pdf = pdfs[source["source_sha256"]]
    frame = load_frame_bytes(pdf.read_bytes(), pdf.name, source["role"], source["page_index"]+1, 2)
    if frame.frame_id != source["frame_id"]:
        raise ValueError("Library source frame changed.")
    output.mkdir(parents=True, exist_ok=False)
    _json(output / "fixed_rule.json", rule)
    library_folder = output / "library_masks"
    library_folder.mkdir()
    paths, segments = _page_paths(pdf, frame.page_index)
    prepared, provenance, source_masks = [], [], {}
    for sample in library["samples"]:
        observed = sample["source"]
        identifier = observed["symbol_observation_id"]
        circle = {"id": identifier, "frame_id": frame.frame_id,
                  "coordinate_id": frame.native_coordinate.coordinate_id,
                  "bbox_native": observed["geometry"]["bbox_native"],
                  "center_native": observed["geometry"]["center_native"]}
        geometry, crops = frame_crops(frame, circle)
        if json.loads(json.dumps(geometry)) != observed["geometry"]:
            raise ValueError("Library source geometry changed.")
        half = observed["half"]
        np.testing.assert_array_equal(np.array(sample["frame_gray"], np.uint8),
                                      cv2.cvtColor(crops[half], cv2.COLOR_BGR2GRAY))
        if identifier not in source_masks:
            masks, meta = frame_masks(frame, circle, paths, segments, rule)
            source_masks[identifier] = masks
            provenance.append(meta)
            _save_masks(library_folder, meta["circle_path_index"], masks, crops["original"])
        prepared.append({**sample, "image": _ink(crops[half]),
                         "valid": source_masks[identifier][half+"_64x32"]})
    _json(output / "library_mask_provenance.json", provenance)
    review_path = DIRECTORY / "five_drawings_visual_review.json"
    review = json.loads(review_path.read_text(encoding="utf-8"))["drawings"]
    before_rows, after_rows, transitions, panels = [], [], [], []
    summary_drawings = {}
    for name, role, page in DRAWINGS:
        original_folder = BASELINE / name
        baseline = json.loads((original_folder / "matches.json").read_text(encoding="utf-8"))
        inventory = json.loads((original_folder / "inventory.json").read_text(encoding="utf-8"))
        if baseline["library_digest"] != _digest(library):
            raise ValueError("Baseline and experiment must use the exact same library.")
        pdf = pdfs[inventory["source_sha256"]]
        frame = load_frame_bytes(pdf.read_bytes(), pdf.name, role, page, 2)
        if json.loads(json.dumps(match_circular_symbols(frame, inventory))) != baseline:
            raise ValueError("The fixed baseline no longer reproduces exactly.")
        paths, segments = _page_paths(pdf, frame.page_index)
        folder = output / name
        folder.mkdir()
        masks_folder = folder / "masks"
        masks_folder.mkdir()
        observed_paths = {int(m["symbol_observation_id"].split(":pdf_path:")[1].split(":")[0])
                          for m in baseline["matches"]}
        truths = _review_by_path(review[name], observed_paths)
        results, mask_meta, all_diagnostics = [], [], []
        local_before, local_after = [], []
        for original in baseline["matches"]:
            identifier = original["symbol_observation_id"]
            index = int(identifier.split(":pdf_path:")[1].split(":")[0])
            _, crops = frame_crops(frame, original["source_observation"])
            masks, meta = frame_masks(frame, original["source_observation"], paths, segments, rule)
            _save_masks(masks_folder, index, masks, crops["original"])
            mask_meta.append({"symbol_observation_id": identifier, **meta})
            types, td = rank_component(_ink(crops["lower"]), masks["lower_64x32"], prepared, "TYPE")
            numbers, nd = rank_component(_ink(crops["upper"]), masks["upper_64x32"], prepared, "NUMBER")
            all_diagnostics.append(np.stack(td+nd))
            result = combine(original, types, numbers)
            results.append(result)
            before, after = _row(name, original, truths[index]), _row(name, result, truths[index])
            local_before.append(before)
            local_after.append(after)
            if truths[index]["review_group"] == "CODE":
                transition = {
                    "drawing": name, "path_index": index, "expected_code": before["expected_code"],
                    **{kind: _transition(before, after, kind)
                       for kind in ("type", "number", "independent", "code")},
                    "before": before, "after": after,
                }
                transitions.append(transition)
                if any(transition[k] != "MAINTAINED_CORRECT" for k in ("type", "number", "independent", "code")):
                    overlay = crops["original"].copy()
                    overlay[~masks["original"]] = (0, 0, 255)
                    combined = np.concatenate((crops["original"], overlay), axis=1)
                    panels.append((combined, [
                        f"{name} path:{index}", f"GT {before['expected_code']}",
                        f"Type {before['top1_type']} -> {after['top1_type']}",
                        f"Number {before['top1_number']} -> {after['top1_number']}",
                        f"Code {before['top1_code']} -> {after['top1_code']}",
                        f"ties {before['code_ties']} -> {after['code_ties']}",
                    ]))
        result_document = {**deepcopy(baseline), "method": METHOD, "baseline_method": baseline["method"],
                           "representation": "INVERTED_GRAYSCALE_WITH_PDF_FRAME_VALIDITY_MASK",
                           "component_scoring": "EXPERIMENTAL_COMMON_SUPPORT_UNCENTERED_NCC_PAD_3",
                           "experiment_rule_sha256": hashlib.sha256(RULE_PATH.read_bytes()).hexdigest(),
                           "matches": results}
        _json(folder / "matches.json", result_document)
        _json(folder / "mask_provenance.json", mask_meta)
        np.savez_compressed(folder / "shift_diagnostics.npz",
                            values=np.stack(all_diagnostics),
                            columns=np.array(DIAGNOSTIC_COLUMNS),
                            observation_ids=np.array([r["symbol_observation_id"] for r in results]),
                            sample_ids=np.array([s["sample_id"] for k in ("TYPE", "NUMBER")
                                                 for s in prepared if s["kind"] == k]),
                            shift_dx=np.tile(np.arange(-3, 4), 7),
                            shift_dy=np.repeat(np.arange(-3, 4), 7))
        _distributions(local_after, folder / "masked_distributions.png")
        before_rows.extend(local_before)
        after_rows.extend(local_after)
        summary_drawings[name] = {"baseline": _summary(local_before), "masked": _summary(local_after)}
        print(name, "baseline/masked",
              summary_drawings[name]["baseline"]["code_unique_top1_correct"],
              summary_drawings[name]["masked"]["code_unique_top1_correct"], flush=True)
    for name, rows in (("baseline", before_rows), ("masked", after_rows)):
        with (output / f"{name}_observations.csv").open("x", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        _distributions(rows, output / f"{name}_distributions.png")
    _json(output / "transitions.json", transitions)
    _gallery(panels, output / "recovery_and_regression_crops.png")
    transition_counts = {
        kind: {state: sum(t[kind] == state for t in transitions)
               for state in sorted({t[kind] for t in transitions})}
        for kind in ("type", "number", "independent", "code")
    }
    _json(output / "summary.json", {
        "method": METHOD, "rule_sha256": hashlib.sha256(RULE_PATH.read_bytes()).hexdigest(),
        "library_digest": _digest(library), "drawings": summary_drawings,
        "pooled": {"baseline": _summary(before_rows), "masked": _summary(after_rows)},
        "transitions_on_90_codes": transition_counts,
        "limitations": [
            "Joint arc and central-divider exclusion, not arc-only causality.",
            "Other overlapping strokes and outside-circle corners remain unchanged.",
            "Same project; some 84C approval components duplicate library pixels.",
            "Masked scores use different supports and are not calibrated against baseline scores.",
        ],
    })
    export_focus(output)
    print(json.dumps(transition_counts, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_pdf", type=Path)
    parser.add_argument("target_pdf", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.reference_pdf, args.target_pdf, args.output)


if __name__ == "__main__":
    main()
