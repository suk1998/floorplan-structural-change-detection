import re
import numpy as np
from shapely.geometry import box
def strip_shapes(records):
    return [{k: v for k, v in row.items() if k != 'geometry'} for row in records]

def source_alias(frame_id, segment):
    match = re.fullmatch('pdf_path:(\\d+):(\\d+):(\\d+)', segment['id'])
    if not match:
        raise ValueError('Unrecognized legacy vector segment ID.')
    pi, ii, ei = map(int, match.groups())
    return f'{frame_id}:pdf_path:{pi}:item:{ii}:edge:{ei}'

def cad_candidates(drawings, matrix, frame, boundary, guides, rules, guide_rules):
    if not any((boundary.wall_source(d.get('layer'), rules['wall_source_layer_leaf_regex']) for d in drawings)):
        return {'status': 'UNSUPPORTED_NO_WALL_LAYER', 'selected': [], 'before_redundancy': [], 'guide_hypotheses': [], 'audit': {'reason': 'No CAD wall-layer evidence; zero is not zero walls.'}}
    if not any((d.get('color') is not None and (d.get('width') or 0) > 0 for d in drawings)):
        return {'status': 'UNSUPPORTED_NO_VISIBLE_STROKE_WIDTH', 'selected': [], 'before_redundancy': [], 'guide_hypotheses': [], 'audit': {'reason': 'Legacy selector cannot estimate a modal stroke.'}}
    selected, before, audit = boundary.extract(drawings, matrix, box(0, 0, frame.width, frame.height), frame.frame_id, rules)
    for s in selected:
        s['stroke_color'] = drawings[s['source_path_index']].get('color')
    grouped = {}
    for s in selected:
        if s['source_item_type'] in ('qu', 're'):
            grouped.setdefault((s['source_path_index'], s['source_item_index']), []).append(s)
    quads = []
    for (pi, ii), edges in grouped.items():
        if len(edges) != 4 or any((s['roi_clipped'] for s in edges)):
            continue
        quads.append({'source_path_index': pi, 'source_layer': edges[0]['source_layer'], 'stroke_width_native_px': edges[0]['stroke_width_native_px'], 'stroke_color': drawings[pi].get('color'), 'edges': edges, 'polygon_native': [s['points_native'][0] for s in edges]})
    hypotheses = guides.detect_guides(selected, quads, audit['modal_stroke_native_px'], guide_rules)
    for h in hypotheses:
        h['legacy_status'] = h['status']
        h['status'] = 'GUIDE_ROLE_HYPOTHESIS_PENDING_CONTEXT_REVIEW'
        h['ps_veto_available'] = False
        h['applied_to_barrier'] = False
    return {'status': 'CAD_METADATA_CANDIDATES_PHYSICAL_ROLE_UNVERIFIED', 'selected': strip_shapes(selected), 'before_redundancy': strip_shapes(before), 'guide_hypotheses': hypotheses, 'audit': audit}
