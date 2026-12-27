"""Unchanged existing algorithm functions; no source observations bundled."""
from itertools import combinations
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

def brightness(color):
    return float(np.mean(color)) if color else 0.0

def detect_guides(segments, wall_quads, modal, rules, ps_geometries=()):
    tolerance = modal * rules['geometry_tolerance_to_modal_stroke_ratio']
    thin = [s for s in segments if s['source_item_type'] == 'l' and s['stroke_width_native_px'] <= modal * rules['thin_to_modal_stroke_max_ratio']]
    result = []
    used = set()
    for a, b in combinations(thin, 2):
        if a['source_layer'] != b['source_layer']:
            continue
        pa = np.asarray(a['points_native'], float)
        pb = np.asarray(b['points_native'], float)
        la = np.linalg.norm(pa[-1] - pa[0])
        lb = np.linalg.norm(pb[-1] - pb[0])
        if min(la, lb) <= tolerance:
            continue
        u = (pa[-1] - pa[0]) / la
        v = (pb[-1] - pb[0]) / lb
        if abs(float(np.dot(u, v))) < 1 - 1e-07:
            continue
        if np.dot(u, v) < 0:
            pb = pb[::-1]
        if max((abs(float((pb[i] - pa[i]) @ u)) for i in (0, -1))) > tolerance:
            continue
        gap = abs(float(np.cross(u, pb[0] - pa[0])))
        if gap <= tolerance:
            continue
        band = Polygon([pa[0], pa[-1], pb[-1], pb[0]])
        if not band.is_valid or band.area <= tolerance ** 2:
            continue
        if any((band.intersection(g).area > tolerance ** 2 for g in ps_geometries)):
            continue
        cap_sets = []
        for endpoint in (0, -1):
            span = LineString([pa[endpoint], pb[endpoint]])
            matches = []
            for quad in wall_quads:
                if quad['source_layer'] != a['source_layer']:
                    continue
                if quad['stroke_width_native_px'] < max(a['stroke_width_native_px'], b['stroke_width_native_px']) * rules['cap_to_guide_min_stroke_ratio']:
                    continue
                if min(brightness(a['stroke_color']), brightness(b['stroke_color'])) - brightness(quad['stroke_color']) < rules['min_guide_to_cap_brightness_contrast']:
                    continue
                points = np.asarray(quad['polygon_native'])
                projection = (points - pa[0]) @ u
                if endpoint == 0 and float(projection.max()) > tolerance:
                    continue
                if endpoint == -1 and float(projection.min()) < la - tolerance:
                    continue
                for edge in quad['edges']:
                    line = LineString(edge['points_native'])
                    if span.difference(line.buffer(tolerance)).length <= tolerance:
                        matches.append({'source_path_index': quad['source_path_index'], 'source_segment_id': edge['source_segment_id'], 'points_native': edge['points_native']})
            cap_sets.append(matches)
        if not all(cap_sets):
            continue
        caps = next(((x, y) for x in cap_sets[0] for y in cap_sets[1] if x['source_path_index'] != y['source_path_index']), None)
        if caps is None:
            continue
        interior = band.buffer(-tolerance * 2)
        crossers = [s['source_segment_id'] for s in segments if s['source_segment_id'] not in (a['source_segment_id'], b['source_segment_id']) and s['stroke_width_native_px'] >= max(a['stroke_width_native_px'], b['stroke_width_native_px']) * rules['cap_to_guide_min_stroke_ratio'] and (not interior.is_empty) and (LineString(s['points_native']).intersection(interior).length > tolerance)]
        if crossers:
            continue
        ids = [a['source_segment_id'], b['source_segment_id']]
        if set(ids) & used:
            continue
        used.update(ids)
        result.append({'opening_guide_group_id': f'GUIDE_GROUP_{len(result) + 1:03d}', 'nonblocking_source_segment_ids': ids, 'source_layer': a['source_layer'], 'guide_points_native': [pa.tolist(), pb.tolist()], 'band_native': list(map(list, band.exterior.coords)), 'span_length_native_px': float(la), 'wall_band_width_native_px': float(gap), 'wall_cap_support': list(caps), 'status': 'GAP_SPANNING_GUIDES_NOT_BLOCKING_WALL_BOUNDARIES', 'evidence': ['THIN_LIGHT_SINGLE_LINES', 'PARALLEL_SAME_SOURCE_LAYER', 'DARKER_THICKER_DISTINCT_CLOSED_WALL_PIECES_END_AT_BOTH_SIDES', 'NO_THICK_WALL_INSIDE_GAP'], 'physical_passability_automatically_confirmed': False})
    return result

def refine_segments(segments, groups):
    ids = {x for g in groups for x in g['nonblocking_source_segment_ids']}
    retained = [s for s in segments if s['source_segment_id'] not in ids]
    guides = [{**s, 'barrier_role': 'NONBLOCKING_OPENING_GUIDE', 'original_observation_preserved': True} for s in segments if s['source_segment_id'] in ids]
    return (retained, guides)
