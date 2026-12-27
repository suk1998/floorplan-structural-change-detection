import math
from collections import defaultdict
from shapely.geometry import Polygon
def closed_outline_guards(raw, layer, label_height, endpoint_support_ids):
    """Retain observed heavy closed outlines as conservative route vetoes."""
    grouped = defaultdict(list)
    modal = layer['modal_stroke_native_px']
    geometry_sources = {r['source_id'] for r in layer['records'] if r['status'] != 'EXCLUDED_SYMBOL_FRAME'}
    geometry_sources.update(endpoint_support_ids)
    excluded = {r['source_id'] for r in layer['records'] if r['status'] == 'EXCLUDED_SYMBOL_FRAME' or r['evidence'].get('opening_role_family_ids') or r['evidence'].get('guide_hypothesis_ids')}
    for row in raw:
        if row['path_type'] in ('s', 'fs') and row['stroke_px'] >= modal * 3 and (row['stroke_color'] is not None):
            key = row['canonical_source_id'].rsplit(':edge:', 1)[0]
            grouped[key].append(row)
    guards = []
    for key, items in grouped.items():
        if len(items) != 4:
            continue
        ids = {s['canonical_source_id'] for s in items}
        if not ids & geometry_sources or ids & excluded:
            continue
        edges = sorted(items, key=lambda s: s['id'])
        lengths = [math.dist(*s['points']) for s in edges]
        if min(lengths) < modal * 4 or max(lengths) < label_height or max(lengths) < 2 * min(lengths) or any((math.dist(a['points'][1], b['points'][0]) > 1e-06 for a, b in zip(edges, edges[1:] + edges[:1]))):
            continue
        shape = Polygon([s['points'][0] for s in edges])
        if shape.is_valid and shape.area > 0:
            guards.append({'guard_id': key + ':closed_outline_guard', 'source_ids': sorted(ids), 'outline_native': list(map(list, shape.exterior.coords)), 'role': 'UNRESOLVED_CLOSED_OUTLINE_VETO_FOR_ROUTE_QUERIES'})
    return guards
