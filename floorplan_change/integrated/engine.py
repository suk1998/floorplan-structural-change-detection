"""Final integration: unchanged geometric detection with optional semantic evidence."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from shapely.geometry import box

from floorplan_change import Config, run_pipeline
from floorplan_change.ui.event_view import customer_rows, export_csv, raster_customer_events, render_events
from research_tools.object_relation_semantics.geometry_contract import annotate_geometry_events
from .assets import Understanding, map_for_frame
from .native import native_index as NativeIndex
from .text import observe_changes


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def default_config(target):
    unified, _ = map_for_frame(target)
    if unified:
        from research_tools.final_integration.baseline import subject_roi
        bounds = subject_roi(unified)
        return Config(roi=tuple(bounds[i]/(target.width if i % 2 == 0 else target.height) for i in range(4)))
    return Config(roi=(0., 0., 1., 1.))


def symbol_hits(unified, bounds):
    if not unified:
        return []
    query = box(*bounds)
    return [{'observation_id': s['observation_id'], 'kind': s['kind'], 'reading': s['candidate'],
             'native_bbox': s['geometry']['native']['bbox'], 'status': s['status']}
            for s in unified['observations'] if s['review_candidate'] and
            query.intersects(box(*s['geometry']['native']['bbox']))]


def _fallback(change, generic):
    return dict(generic, status='SEMANTIC_UNAVAILABLE', geometry_classification=change['classification'],
                reason_codes=['SEMANTIC_EVIDENCE_UNAVAILABLE'])


def compare(reference, target, sources, *, config=None, understanding=None, semantic_enabled=True, output_dir=None):
    """Geometry runs first. Asset or interpretation failures cannot remove its events.

    sources are authorized local PDF paths/bytes (PyMuPDF accepts either); no network.
    """
    start = time.perf_counter()
    cfg = config or default_config(target)
    geometry = run_pipeline(reference, target, config=cfg)
    events, generic = raster_customer_events(geometry, reference, target)
    errors, native = [], []
    text_changes, text_readings, text_report = [], [], {'status':'UNAVAILABLE'}
    try:
        text_changes, text_readings, text_report = observe_changes(reference, target, geometry)
    except Exception as exc:
        errors.append({'stage':'EXISTING_OCR', 'type':type(exc).__name__, 'message':str(exc)})
    events += text_changes
    generic += text_readings
    base_hash = digest(events)
    base_changes_hash = digest(geometry['changes'])
    u, target_map = None, None
    if semantic_enabled:
        try:
            u = understanding or Understanding(reference)
            target_map, _ = map_for_frame(target)
        except Exception as exc:
            errors.append({'stage': 'REFERENCE_ASSETS', 'type': type(exc).__name__, 'message': str(exc)})
    # Native observations support source inspection even if semantic assets fail.
    try:
        roi = geometry['requested_roi'].polygon
        # RequestedROI stores normalized polygon; convert to Native PIXEL_EDGE.
        polygon = np.asarray(roi, dtype=float)*[target.width-1, target.height-1]+.5
        native = [NativeIndex(f, s, geometry['alignment_result'], polygon) for f, s in zip((reference, target), sources)]
        if u:
            u.add_local_composites(native[0])
    except Exception as exc:
        native = []
        errors.append({'stage': 'NATIVE_SOURCE_LOOKUP', 'type': type(exc).__name__, 'message': str(exc)})
    text_regions = [{'classification':'TEXT_REVIEW', 'added_pixels':1, 'removed_pixels':1,
                     'location':'해당 문자 위치', 'bbox':e['target_geometry'][0]['bbox']} for e in text_changes]
    originals = {e['event_id']: (c, g) for e, c, g in zip(events, geometry['changes']+text_regions, generic)}

    def interpret(event):
        change, g = originals[event['event_id']]
        if not u:
            return _fallback(change, g)
        rb = event['reference_geometry'][0]['bbox']
        tb = event['target_geometry'][0]['bbox']
        candidates = u.object_candidates(box(*rb)) if rb else []
        cids = u.context_for_bbox(rb) if rb else []
        # A finite object trace restricts applicable contexts; no nearest-room rule.
        object_contexts = sorted({cid for o in candidates if o['role'] != 'COMPOSITION_ALTERNATIVE' for cid in o['context_ids']})
        spatial = object_contexts if object_contexts else cids
        names = u.names(spatial)
        codes = sorted({c['code'] for o in candidates for c in o['code_candidates'] if c.get('local_geometric_preference')})
        roles = sorted({o['role'] for o in candidates})
        hits = symbol_hits(target_map, tb)
        trace = [idx.local(b, u.h, tiles=True) for idx, b in zip(native, (rb, tb))] if native and rb else []
        reassessed = []
        if native:
            for candidate in candidates:
                recovered = [sid for sid in candidate['source_ids'] if sid.split(':edge:')[0] in native[0].native_shapes]
                reassessed.append({'object_id': candidate['object_id'], 'source_ids_recovered_in_current_roi': recovered,
                    'source_ids_not_recovered': sorted(set(candidate['source_ids'])-set(recovered)),
                    'ctx_relation_status': 'OBSERVED_CANDIDATE' if candidate['context_ids'] else 'UNRESOLVED',
                    'prior_assessment': candidate.get('assessment'), 'new_independent_evidence': False,
                    'physical_identity_confirmed': False, 'alternatives_retained': True})
        classification = change['classification']
        action = ('추가·삭제' if change['added_pixels'] and change['removed_pixels'] else
                  '추가' if change['added_pixels'] else '삭제')
        location = '·'.join(names) + ' 관련 영역' if names else '공간 미확정 영역'
        subject = ('/'.join(codes) + ' 객체 후보 부근') if codes else '기하'
        description = f"{location}({change['location']})에서 {subject}의 {action} 차이가 관측되었습니다."
        if event['change_type'] == 'TEXT_READING_DIFFERENCE':
            description = f"{location}: " + g['description_ko']
        if len(names) > 1:
            description += ' 복수 CTX/공간명 후보가 있어 개별 공간 귀속은 미확정입니다.'
        if candidates:
            description += ' 객체 구성 대안을 유지하며, 실제 객체의 이동·크기·종류 변경은 미확정입니다.'
        else:
            description += ' 객체 종류와 변경 원인은 미확정입니다.'
        if classification == 'NON_STRUCTURAL_CANDIDATE':
            description += ' 비구조 차이 후보이므로 구조 변경 여부를 검토해야 합니다.'
        return {'event_id': event['event_id'], 'status': 'PARTIAL_OBSERVED_INTERPRETATION',
            'description_ko': description, 'customer_description_ko': description,
            'before_value':g.get('before_value'), 'after_value':g.get('after_value'),
            'room_name': ' / '.join(names), 'element_type': ' / '.join(codes) or '미확정',
            'reference_context_ids': spatial, 'reference_space_names': names,
            'space_assignment_status': 'CANDIDATE' if names else 'UNRESOLVED',
            'object_candidates': candidates, 'object_roles': roles, 'geometry_classification': classification,
            'cooperative_reassessment': reassessed,
            'target_local_symbol_observations': hits, 'native_source_reassessment': trace,
            'target_space_relation_status': 'LOCAL_OBSERVATIONS_ONLY_NO_FULL_TARGET_CTX',
            'reason_codes': ['PHYSICAL_CHANGE_REQUIRES_REVIEW', 'SHARED_PDF_DERIVATIVES_NOT_INDEPENDENT_VOTES'],
            'fusion_effect': 'CTX_RESTRICTED_EXPLANATION_AND_FINITE_SOURCE_RECHECK_NO_NEW_CONFIRMATION'}

    annotated = annotate_geometry_events(events, interpret if semantic_enabled else None)
    interpretations = []
    for event, row in zip(events, annotated['semantic_annotations']):
        value = row['interpretation']
        if 'description_ko' not in value:
            change, g = originals[event['event_id']]
            value = _fallback(change, g) | {'status': value['status'], 'failure': value}
        interpretations.append(value)
    retained = annotated['geometric_events']
    assert digest(retained) == base_hash and digest(geometry['changes']) == base_changes_hash
    rows = customer_rows(retained, interpretations, (reference.page_index+1, target.page_index+1))
    payload = {'version': 'fscd-final-integration/1', 'reference_frame': reference.metadata(),
        'target_frame': target.metadata(), 'config': asdict(cfg), 'alignment': geometry['alignment_result'].metadata(),
        'changes': geometry['changes'], 'events': retained, 'interpretations': interpretations, 'rows': rows,
        'text_observation_evidence':text_report,
        'reference_understanding': u.summary() if u else {'status': 'UNAVAILABLE'},
        'native_diagnostics': native[0].diagnostic_difference(native[1], geometry['comparison_mask']) if native else None,
        'metrics': {'geometric_events': len(events), 'structural_candidates': len(geometry['structural_candidates']),
            'raster_regions':len(geometry['changes']), 'text_reading_changes':len(text_changes),
            'review_regions': len(geometry['review_regions']), 'non_structural_candidates': len(geometry['non_structural_regions']),
            'space_explained_events': sum(bool(v.get('room_name')) for v in interpretations),
            'object_explained_events': sum(bool(v.get('object_candidates')) for v in interpretations),
            'semantic_failed_events': sum(v['status'] == 'SEMANTIC_INTERPRETATION_FAILED' for v in interpretations),
            'physical_changes_confirmed': 0, 'elapsed_seconds': time.perf_counter()-start},
        'contract': annotated['contract'] | {'geometry_digest_before': base_hash, 'geometry_digest_after': digest(retained),
            'raw_change_digest': base_changes_hash, 'target_full_recognition_required': False, 'TBox_used': False,
            'semantic_enabled': semantic_enabled}, 'errors': errors,
        'limitations': ['INK_DIFFERENCE_IS_NOT_PHYSICAL_CHANGE', 'THIN_STROKES_AND_SMALL_REGIONS_MAY_BE_MISSED',
            'SAVED_SEMANTICS_MATCH_EXACT_FRAME_ONLY', 'MOVED_RESIZED_SHAPE_CONNECTION_CHANGES_NOT_AUTOMATICALLY_CONFIRMED',
            'NATIVE_PAINT_CLIP_OCCLUSION_UNVERIFIED', 'TARGET_LOCAL_RELATION_CONFIRMATION_MAY_BE_UNRESOLVED']}
    if output_dir:
        save_result(payload, geometry, reference, target, output_dir)
    return payload, geometry


def marked(image, payload, role, geometry=None):
    canvas = image.copy()
    if geometry is not None and role == 'target':
        canvas = geometry['target_result'].copy()
    color = (220, 80, 10) if role == 'reference' else (0, 0, 230)
    for event in payload['events']:
        for g in event[role+'_geometry']:
            if g['bbox'] is not None:
                a, b, c, d = map(lambda v: int(round(v)), g['bbox'])
                cv2.rectangle(canvas, (a, b), (c, d), color, 1)
    return render_events(canvas, payload['events'], payload['rows'], role)


def save_result(payload, geometry, reference, target, output_dir):
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=False)
    (path/'result.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    (path/'changes.csv').write_bytes(export_csv(payload['rows']))
    for frame, role in ((reference, 'reference'), (target, 'target')):
        ok, buf = cv2.imencode('.png', marked(frame.image, payload, role, geometry))
        if not ok:
            raise ValueError('PNG encoding failed')
        (path/f'{role}_changes.png').write_bytes(buf.tobytes())
    np.savez_compressed(path/'difference_masks.npz', added=geometry['added_mask'], removed=geometry['removed_mask'],
                        comparable=geometry['comparison_mask'])
