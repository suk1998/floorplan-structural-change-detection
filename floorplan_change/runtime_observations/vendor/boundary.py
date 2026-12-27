"""Unchanged existing algorithm functions; no source observations bundled."""
import math, re
from collections import Counter
import numpy as np
from shapely import set_precision
from shapely.affinity import translate
from shapely.geometry import LineString, Polygon, Point, box
from shapely.ops import unary_union, polygonize

def leaf(layer):
    return (layer or '').split('|')[-1].upper()

def wall_source(layer, pattern):
    return bool(re.search(pattern, leaf(layer), flags=re.I))

def points_native(points, matrix):
    p = np.c_[np.asarray(points, dtype=float), np.ones(len(points))] @ np.asarray(matrix).T
    return (p[:, :2] / p[:, 2, None]).tolist()

def original_edges(item):
    """Decode real source line/quad/rectangle edges; no bbox substitution."""
    if item[0] == 'l':
        return [[list(item[1]), list(item[2])]]
    if item[0] == 'qu':
        q = item[1]
        p = [list(q.ul), list(q.ur), list(q.lr), list(q.ll)]
    elif item[0] == 're':
        r = item[1]
        p = [list(r.tl), list(r.tr), list(r.br), list(r.bl)]
    else:
        return []
    return [[p[i], p[(i + 1) % 4]] for i in range(4)]

def line_parts(g):
    if g.is_empty:
        return []
    if g.geom_type == 'LineString':
        return [g] if g.length > 0 else []
    if hasattr(g, 'geoms'):
        return [x for p in g.geoms for x in line_parts(p)]
    return []

def source_scope(drawings, matrix, whole, rules):
    """Determine the source block from observed wall length inside the research ROI.

    The query halo must not import adjacent apartment blocks. No block name,
    plan type, coordinates or number of spaces is prescribed. Unprefixed edits
    are retained when they intersect the target ROI or touch its source walls.
    """
    weighted = Counter()
    paths = {}
    widths = []
    for pi, d in enumerate(drawings):
        if not wall_source(d.get('layer'), rules['wall_source_layer_leaf_regex']):
            continue
        lines = [LineString(points_native(edge, matrix)) for item in d['items'] for edge in original_edges(item)]
        if not lines:
            continue
        g = unary_union(lines)
        name = d.get('layer') or ''
        prefix = name.rsplit('|', 1)[0] if '|' in name else None
        paths[pi] = (g, prefix)
        if prefix is not None:
            weighted[prefix] += g.intersection(whole).length
        if d.get('width'):
            widths.append(float(d['width']) * np.linalg.norm(np.asarray(matrix)[:2, 0]))
    positive = [(v, k) for k, v in weighted.items() if v > 0]
    dominant = max(positive)[1] if positive else None
    primary = unary_union([g for g, p in paths.values() if dominant is not None and p == dominant])
    tolerance = min(widths) * 2 if widths else 0.0
    allowed = set()
    excluded = []
    for pi, (g, prefix) in paths.items():
        if dominant is None or prefix == dominant or (prefix is None and (g.intersects(whole) or g.distance(primary) <= tolerance)):
            allowed.add(pi)
        else:
            excluded.append({'source_path_index': pi, 'source_group': prefix, 'reason': 'OTHER_SOURCE_BLOCK_OR_UNATTACHED_OUTSIDE_CONTEXT_NOT_TARGET_UNIT_WALL'})
    return (allowed, {'dominant_source_group': dominant, 'observed_wall_length_inside_ROI_by_group': dict(weighted), 'excluded_wall_source_contexts': excluded, 'hardcoded_unit_name_or_coordinates': False})

def extract(drawings, matrix, domain, frame_id, rules, allowed_path_indices=None):
    """Select CAD wall observations, retaining source IDs even for duplicate lines."""
    scale = float(np.linalg.norm(np.asarray(matrix)[:2, 0]))
    epsilon = rules['numerical_source_epsilon_native_px']
    width_counts = Counter((round((d.get('width') or 0) * scale, 3) for d in drawings if d.get('color') is not None and (d.get('width') or 0) > 0))
    modal = width_counts.most_common(1)[0][0]
    selected = []
    excluded = Counter()
    layer_counts = Counter()
    unresolved = []
    for pi, d in enumerate(drawings):
        r = d['rect']
        corners = points_native([[r.x0, r.y0], [r.x1, r.y1]], matrix)
        bounds = box(*np.min(corners, axis=0), *np.max(corners, axis=0))
        if not bounds.intersects(domain):
            continue
        name = d.get('layer') or ''
        layer_counts[name] += 1
        if not wall_source(name, rules['wall_source_layer_leaf_regex']):
            excluded[name or 'NO_LAYER'] += 1
            continue
        if allowed_path_indices is not None and pi not in allowed_path_indices:
            continue
        if d.get('color') is None or float(d.get('stroke_opacity', 1) or 0) <= 0:
            unresolved.append({'source_path_id': f'{frame_id}:pdf_path:{pi}', 'source_layer': name, 'status': 'UNRESOLVED', 'reason': 'WALL_SOURCE_WITHOUT_VISIBLE_STROKE_NOT_AUTOMATICALLY_A_PHYSICAL_BOUNDARY'})
            continue
        for ii, item in enumerate(d['items']):
            edges = original_edges(item)
            if not edges:
                unresolved.append({'source_path_id': f'{frame_id}:pdf_path:{pi}', 'item_index': ii, 'source_layer': name, 'status': 'UNRESOLVED', 'reason': 'NONLINEAR_WALL_SOURCE_ITEM_NOT_APPROXIMATED_AS_BBOX'})
                continue
            for ei, raw in enumerate(edges):
                pts = points_native(raw, matrix)
                original = LineString(pts)
                if original.length < modal * rules['minimum_retained_length_to_modal_stroke']:
                    continue
                clipped = original.intersection(domain)
                for ci, line in enumerate(line_parts(clipped)):
                    if line.length < modal * rules['minimum_retained_length_to_modal_stroke']:
                        continue
                    sid = f'{frame_id}:pdf_path:{pi}:item:{ii}:edge:{ei}'
                    selected.append({'boundary_id': sid + f':roi_part:{ci}', 'source_segment_id': sid, 'source_path_id': f'{frame_id}:pdf_path:{pi}', 'source_path_index': pi, 'source_item_index': ii, 'source_edge_index': ei, 'source_item_type': item[0], 'source_layer': name, 'source_layer_leaf': leaf(name), 'source_seqno': d.get('seqno'), 'paint_type': d['type'], 'stroke_width_native_px': float((d.get('width') or 0) * scale), 'source_original_points_native': pts, 'points_native': list(map(list, line.coords)), 'roi_clipped': original.difference(domain).length > epsilon, 'status': 'OBSERVED_WALL_SOURCE_BOUNDARY_PHYSICAL_ROLE_NOT_INDEPENDENTLY_VERIFIED', 'source_evidence': 'ORIGINAL_PDF_CAD_WALL_LAYER_AND_STROKED_LINE_GEOMETRY', 'inferred_or_gap_closing_geometry': False, 'geometry': line})
    paths = {}
    for s in selected:
        if s['source_item_type'] != 'qu':
            continue
        key = (s['source_path_index'], s['source_item_index'])
        paths.setdefault(key, []).append(s)
    quads = []
    for key, ss in paths.items():
        raw = drawings[key[0]]['items'][key[1]]
        edges = original_edges(raw)
        p = Polygon([points_native(e, matrix)[0] for e in edges])
        if p.is_valid and p.area > epsilon:
            quads.append((key, p, ss[0]['stroke_width_native_px'], ss[0]['source_layer']))
    redundant = {}
    reasons = []
    for key, p, w, layer in quads:
        supporters = [(other, g, ww) for other, g, ww, ll in quads if other != key and ll == layer and (ww > w + epsilon) and (g.area > p.area + epsilon) and g.buffer(epsilon).covers(p)]
        if supporters:
            other, g, ww = min(supporters, key=lambda x: x[1].area)
            redundant[key] = other
            reasons.append({'source_path_index': key[0], 'source_item_index': key[1], 'supported_outer_source_path_index': other[0], 'supported_outer_source_item_index': other[1], 'reason': 'OBSERVED_REDUNDANT_INSET_OF_THICKER_SAME_LAYER_WALL_QUAD', 'original_observation_preserved': True})
    retained = [s for s in selected if (s['source_path_index'], s['source_item_index']) not in redundant]
    return (retained, selected, {'modal_stroke_native_px': modal, 'source_layer_path_counts': dict(layer_counts), 'non_wall_source_path_counts': dict(excluded), 'wall_observation_count_before_redundancy': len(selected), 'redundant_insets_omitted': reasons, 'unresolved_source_items': unresolved, 'source_layer_names_are_evidence_not_ground_truth': True})

def ps_enclosures(ps_words, segments, space_points, precision):
    """PS only: supported closed faces in wall-source geometry, never new closure."""
    raw = unary_union([s['geometry'] for s in segments])
    records = []
    for word in ps_words:
        b = word['bbox']
        seed = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
        lines = [translate(set_precision(translate(s['geometry'], xoff=-seed[0], yoff=-seed[1]), precision), xoff=seed[0], yoff=seed[1]) for s in segments]
        faces = list(polygonize(unary_union([g for g in lines if not g.is_empty])))
        possible = [f for f in faces if f.covers(Point(seed)) and f.buffer(precision).covers(box(*b)) and (not any((f.contains(Point(p)) for p in space_points)))]
        chosen = min(possible, key=lambda f: f.area) if possible else None
        unsupported = chosen.boundary.difference(raw.buffer(precision * 1.5)).length if chosen is not None else None
        if chosen is not None and unsupported > precision * 4:
            chosen = None
        support = [s['source_segment_id'] for s in segments if chosen is not None and s['geometry'].intersection(chosen.boundary.buffer(precision * 1.5)).length > precision]
        records.append({'ps_id': 'PS_WORD_' + word['source_word_id'].split(':')[-1], 'source_word': word, 'seed_native': seed, 'source_boundary_ids': support, 'geometry': chosen, 'status': 'CLOSED_OBSERVED_WALL_FACE_PS_CANDIDATE_UNVERIFIED' if chosen is not None else 'PS_BOUNDARY_NOT_FORMED', 'physical_ps_boundary_verified': False, 'numerical_precision_native_px': precision, 'unsupported_boundary_length_native_px': unsupported, 'synthetic_closure_added': False})
    return records

def supported_render_lines(segments):
    """Remove exact duplicates/overlaps without snapping, joining gaps or closing rooms."""
    raw = unary_union([s['geometry'] for s in segments])
    return [list(map(list, g.coords)) for g in line_parts(raw)]
