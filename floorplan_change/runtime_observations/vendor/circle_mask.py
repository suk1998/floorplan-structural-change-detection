from typing import Any
from copy import deepcopy
import cv2,numpy as np,pymupdf
from floorplan_change.coordinates import transform_points
from floorplan_change.circular_symbol_observation import frame_crops
DIAGNOSTIC_COLUMNS = ('common_pixels','observed_common_pixels','query_ink_sum','template_ink_sum','query_energy','template_energy','dot_product','score')
"""Unchanged existing algorithm functions; no source observations bundled."""
def masked_ncc(query: np.ndarray, query_valid: np.ndarray, template: np.ndarray, template_valid: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    if any((a.shape != (32, 64) for a in (query, query_valid, template, template_valid))):
        raise ValueError('Experimental correlation requires the unchanged 64x32 coordinates.')
    if query_valid.dtype != bool or template_valid.dtype != bool:
        raise ValueError('Validity masks must be Boolean.')
    if not np.isfinite(query).all() or not np.isfinite(template).all() or np.any(query < 0) or np.any(template < 0):
        raise ValueError('Ink arrays must be finite and nonnegative.')
    q = np.pad(query.astype(np.float64), 3)
    keep = np.pad(query_valid, 3, constant_values=True)
    observed = np.pad(np.ones_like(query_valid), 3, constant_values=False)
    windows = np.lib.stride_tricks.sliding_window_view(q, (32, 64)).reshape(49, 2048)
    valid = np.lib.stride_tricks.sliding_window_view(keep, (32, 64)).reshape(49, 2048)
    observed_windows = np.lib.stride_tricks.sliding_window_view(observed, (32, 64)).reshape(49, 2048)
    common = valid & template_valid.reshape(1, 2048)
    a = np.where(common, windows, 0.0)
    b = np.where(common, template.astype(np.float64).reshape(1, 2048), 0.0)
    counts = common.sum(axis=1)
    observed_counts = (common & observed_windows).sum(axis=1)
    qa, tb = (a.sum(axis=1), b.sum(axis=1))
    qe, te = (np.einsum('ij,ij->i', a, a), np.einsum('ij,ij->i', b, b))
    dot = np.einsum('ij,ij->i', a, b)
    possible = (counts > 0) & (qe > 0) & (te > 0)
    scores = np.full(49, np.nan)
    scores[possible] = np.clip(dot[possible] / np.sqrt(qe[possible] * te[possible]), 0.0, 1.0)
    diagnostics = np.stack((counts, observed_counts, qa, tb, qe, te, dot, scores), axis=-1)
    reasons = {'no_common_pixels': int(np.count_nonzero(counts == 0)), 'zero_query_energy': int(np.count_nonzero(qe == 0)), 'zero_template_energy': int(np.count_nonzero(te == 0))}
    if not possible.any():
        return ({'score': None, 'status': 'NO_VALID_CORRELATION', 'valid_shift_count': 0, 'invalid_shift_counts': reasons}, diagnostics)
    best = int(np.argmax(np.where(possible, scores, -np.inf)))
    return ({'score': float(scores[best]), 'status': 'SCORED', 'shift_dx': best % 7 - 3, 'shift_dy': best // 7 - 3, 'valid_shift_count': int(possible.sum()), 'invalid_shift_counts': reasons, **{key: int(diagnostics[best, i]) if i < 2 else float(diagnostics[best, i]) for i, key in enumerate(DIAGNOSTIC_COLUMNS[:-1])}}, diagnostics)

def _stroke(shape: Any, style: dict[str, Any], close: bool) -> None:
    if style['width'] is None or style['width'] <= 0 or style['color'] is None:
        raise ValueError('A frame stroke requires a positive PDF width and stroke color.')
    shape.finish(width=style['width'], color=style['color'], fill=None, lineCap=max(style['lineCap']), lineJoin=style['lineJoin'], dashes=style['dashes'], closePath=close, stroke_opacity=style['stroke_opacity'])
    shape.commit()

def frame_masks(frame: Any, circle: dict[str, Any], paths: list[dict[str, Any]], segments: list[tuple[int, int, Any, dict[str, Any]]], rule: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    geometry, _ = frame_crops(frame, circle)
    index = int(circle['id'].split(':pdf_path:')[1].split(':')[0])
    path = paths[index]
    if len(path['items']) != 4 or any((item[0] != 'c' for item in path['items'])):
        raise ValueError('Original circle must still identify its four PDF curves.')
    if frame.pdf_metadata is None or frame.rotation != 0:
        raise ValueError('This experiment requires the observed unrotated PDF frames.')
    r = path['rect']
    corners = transform_points([[r.x0, r.y0], [r.x1, r.y1]], frame.pdf_metadata.page_to_native)
    if not np.allclose(corners.reshape(4), geometry['bbox_native'], rtol=0, atol=0.0001):
        raise ValueError('PDF circle and preserved frame coordinates disagree.')
    tolerance = rule['coordinate_equality_tolerance_pdf_points']
    cy = (r.y0 + r.y1) / 2
    candidates = []
    for pi, ii, item, style in segments:
        a, b = item[1:]
        left, right = sorted((a.x, b.x))
        tol = max(path['width'], style['width']) / 2 + tolerance
        if abs(a.y - b.y) <= tolerance and abs((a.y + b.y) / 2 - cy) <= tol and (left <= r.x0 + tol) and (right >= r.x1 - tol):
            candidates.append((abs(left - r.x0) + abs(right - r.x1), abs((a.y + b.y) / 2 - cy), pi, ii, (a.y + b.y) / 2, style))
    if candidates:
        selected = min(candidates, key=lambda row: row[:4])
        _, _, divider_path, divider_item, divider_y, divider_style = selected
        divider_basis = 'PDF_CENTER_SPANNING_SEGMENT_CLIPPED_TO_DIAMETER'
    else:
        divider_path, divider_item, divider_y, divider_style = (None, None, cy, path)
        divider_basis = 'HYPOTHETICAL_CENTER_DIAMETER_USING_CIRCLE_STROKE'
    left, top, right, bottom = geometry['crop_bbox_native']
    scale = frame.render_scale
    if scale is None:
        raise ValueError('Native render scale is required.')
    with pymupdf.open() as document:
        page = document.new_page(width=frame.width / scale, height=frame.height / scale)
        shape = page.new_shape()
        for item in path['items']:
            shape.draw_bezier(*item[1:])
        _stroke(shape, path, path['closePath'])
        shape = page.new_shape()
        shape.draw_line((r.x0, divider_y), (r.x1, divider_y))
        _stroke(shape, divider_style, False)
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=pymupdf.Rect(left / scale, top / scale, right / scale, bottom / scale), colorspace=pymupdf.csRGB, alpha=False)
        if (pixmap.x, pixmap.y, pixmap.width, pixmap.height) != (left, top, right - left, bottom - top):
            raise ValueError('Isolated stroke rendering changed the original native pixel grid.')
        rendered = np.frombuffer(pixmap.samples, np.uint8).reshape(pixmap.height, pixmap.width, 3)
        valid = np.all(rendered == 255, axis=2)
    split = geometry['split_pixel_edge_native'] - top
    masks = {'original': valid, 'upper': valid[:split], 'lower': valid[split:]}
    for half in ('upper', 'lower'):
        masks[half + '_64x32'] = cv2.resize(masks[half].astype(np.uint8), (64, 32), interpolation=cv2.INTER_NEAREST).astype(bool)
    return (masks, {'geometry': geometry, 'circle_path_index': index, 'circle_width_pdf_points': path['width'], 'circle_width_native_px': path['width'] * scale, 'divider_basis': divider_basis, 'divider_path_index': divider_path, 'divider_item_index': divider_item, 'divider_y_pdf_page': divider_y, 'divider_width_pdf_points': divider_style['width'], 'excluded_fraction': {key: float(1 - mask.mean()) for key, mask in masks.items()}})

def _ink(crop: np.ndarray) -> np.ndarray:
    return cv2.resize((255 - cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)).astype(np.float32) / 255.0, (64, 32), interpolation=cv2.INTER_NEAREST)

def rank_component(query: np.ndarray, valid: np.ndarray, samples: list[dict[str, Any]], kind: str) -> tuple[dict[str, Any], list[np.ndarray]]:
    ranked, rejected, diagnostics = ([], [], [])
    for sample in samples:
        if sample['kind'] != kind:
            continue
        scored, shifts = masked_ncc(query, valid, sample['image'], sample['valid'])
        diagnostics.append(shifts)
        entry = {'sample_id': sample['sample_id'], 'value': sample['value'], **scored}
        (ranked if scored['score'] is not None else rejected).append(entry)
    ranked.sort(key=lambda s: (-s['score'], s['sample_id']))
    best = {}
    for rank, sample in enumerate(ranked, 1):
        sample['rank'] = rank
        if sample['value'] not in best:
            best[sample['value']] = {'value': sample['value'], 'score': sample['score'], 'sample_id': sample['sample_id']}
    values = sorted(best.values(), key=lambda s: (-s['score'], s['value']))
    for rank, value in enumerate(values, 1):
        value['rank'] = rank
    return ({'sample_rankings': ranked, 'unscored_samples': rejected, 'value_rankings': values, 'margin': values[0]['score'] - values[1]['score'] if len(values) > 1 else None}, diagnostics)

def combine(baseline: dict[str, Any], types: dict[str, Any], numbers: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(baseline)
    result['type_matching'], result['number_matching'] = (types, numbers)
    catalog = {c['code']: c for c in baseline['ranked_code_candidates']}
    candidates = []
    for family in types['value_rankings']:
        for number in numbers['value_rankings']:
            code = family['value'] + '/' + number['value']
            original = catalog[code]
            candidates.append({'code': code, 'score': min(family['score'], number['score']), 'type': deepcopy(family), 'number': deepcopy(number), 'catalog_entry_iri': original['catalog_entry_iri'], 'catalog_status': original['catalog_status']})
    candidates.sort(key=lambda c: (-c['score'], c['code']))
    for rank, candidate in enumerate(candidates, 1):
        candidate['rank'] = rank
    best = candidates[0] if candidates else None
    result.update({'ranked_code_candidates': candidates, 'top1_code_candidate': best['code'] if best else None, 'top_score_tied_codes': [c['code'] for c in candidates if best and c['score'] == best['score']], 'independent_top1_components_code': types['value_rankings'][0]['value'] + '/' + numbers['value_rankings'][0]['value'] if best else None, 'code_matching_margin': candidates[0]['score'] - candidates[1]['score'] if len(candidates) > 1 else None, 'status': 'RANKED_UNCLASSIFIED' if best else 'NO_COMPLETE_COMPONENT_PAIR', 'reason_codes': ['NO_PRESENCE_OR_ACCEPTANCE_THRESHOLD'] if best else [key for key, part in (('NO_VALID_TYPE_CORRELATION', types), ('NO_VALID_NUMBER_CORRELATION', numbers)) if not part['value_rankings']]})
    return result
