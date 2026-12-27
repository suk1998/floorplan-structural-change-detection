"""Unchanged existing algorithm functions; no source observations bundled."""
def transform(points, matrix):
    p = np.c_[np.asarray(points, float), np.ones(len(points))] @ np.asarray(matrix).T
    return p[:, :2] / p[:, 2, None]

def raw_edges(item):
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

def curve_polyline(item, matrix):
    if item[0] == 'c':
        p = transform([list(x) for x in item[1:]], matrix)
        length = sum((np.linalg.norm(b - a) for a, b in zip(p[:-1], p[1:])))
        t = np.linspace(0, 1, max(9, int(math.ceil(length / 1.5))))[:, None]
        return ((1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t ** 2 * p[2] + t ** 3 * p[3]).tolist()
    return None

def cad_geometry(drawings, matrix, domain, frame_id, pattern, source_group):
    output = []
    for pi, d in enumerate(drawings):
        name = d.get('layer') or ''
        leaf = name.split('|')[-1]
        if not re.search(pattern, leaf, re.I) or d.get('color') is None:
            continue
        if '|' in name and name.rsplit('|', 1)[0] != source_group:
            continue
        for ii, item in enumerate(d['items']):
            curves = [curve_polyline(item, matrix)] if item[0] == 'c' else [transform(e, matrix).tolist() for e in raw_edges(item)]
            for ei, points in enumerate(curves):
                if not points:
                    continue
                line = LineString(points)
                if line.length < 1e-06 or not line.intersects(domain):
                    continue
                output.append({'source_geometry_id': f'{frame_id}:pdf_path:{pi}:item:{ii}:edge:{ei}', 'source_path_index': pi, 'source_item_index': ii, 'source_item_type': item[0], 'source_layer': name, 'polyline_native': points, 'geometry': line, 'control_points_native': transform([list(x) for x in item[1:]], matrix).tolist() if item[0] == 'c' else None})
    return output

def pixel(point, grid):
    x, y = np.floor((np.asarray(point) - grid['origin_native']) / grid['cell_size_native_px']).astype(int)
    return (int(y), int(x))

def native(yx, grid):
    y, x = yx
    return (np.asarray(grid['origin_native']) + np.array([x + 0.5, y + 0.5]) * grid['cell_size_native_px']).tolist()

def inmask(point, mask, grid):
    y, x = pixel(point, grid)
    return 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and bool(mask[y, x])

def build_floor(layer, base, whole, quads, space_points, rules):
    cell = rules['grid_cell_native_px']
    x0, y0, x1, y1 = whole.bounds
    origin = np.floor(np.array([x0, y0]) / cell) * cell - cell * 2
    size = (int(math.ceil((x1 - origin[0]) / cell)) + 2, int(math.ceil((y1 - origin[1]) / cell)) + 2)
    xs = origin[0] + (np.arange(size[0]) + 0.5) * cell
    ys = origin[1] + (np.arange(size[1]) + 0.5) * cell
    xx, yy = np.meshgrid(xs, ys)
    inside = contains_xy(whole, xx, yy)
    wall = np.zeros(inside.shape, np.uint8)

    def fill(poly):
        if poly.is_empty:
            return
        if poly.geom_type == 'MultiPolygon':
            for g in poly.geoms:
                fill(g)
            return
        pts = np.rint((np.asarray(poly.exterior.coords) - origin) / cell - 0.5).astype(np.int32)
        cv2.fillPoly(wall, [pts], 1)
    for s in layer['source_segments']:
        pts = np.rint((np.asarray(s['points_native']) - origin) / cell - 0.5).astype(int)
        cv2.line(wall, tuple(pts[0]), tuple(pts[-1]), 1, max(1, int(math.ceil(s['stroke_width_native_px'] / cell))))
    thickness = []
    for q in quads:
        poly = Polygon(q['polygon_native'])
        fill(poly)
        sides = [np.linalg.norm(np.array(b) - a) for a, b in zip(q['polygon_native'], q['polygon_native'][1:] + q['polygon_native'][:1])]
        thickness.append(min(sides))
    lines = [set_precision(LineString(s['points_native']), rules['wall_numeric_tolerance_native_px']) for s in layer['source_segments']]
    faces = list(polygonize(unary_union([g for g in lines if not g.is_empty])))
    body_records = []
    max_thickness = max(thickness) if thickness else cell
    for f in faces:
        if any((f.contains(Point(p)) for p in space_points)):
            continue
        if any((f.contains(Point(p['seed_native'])) for p in layer['PS_candidates'])):
            continue
        mask = contains_xy(f, xx, yy)
        if not mask.any():
            continue
        radius = float(ndimage.distance_transform_edt(mask).max() * cell)
        if radius <= max_thickness * rules['wall_body_max_radius_to_largest_observed_quad_thickness']:
            fill(f)
            body_records.append({'geometry': f, 'maximum_inscribed_grid_radius_native_px': radius, 'basis': 'THIN_CLOSED_SOURCE_WALL_FACE_NOT_A_COMPLETED_ROOM'})
    raw = inside & ~wall.astype(bool)
    clearance = ndimage.distance_transform_edt(raw) * cell
    spans = [g['span_length_native_px'] for g in layer['guide_classification_groups']]
    radius = min(spans) * rules['minimum_clearance_to_smallest_supported_open_span'] if spans else max_thickness * 0.5
    usable = raw & (clearance >= radius)
    grid = {'origin_native': origin.tolist(), 'cell_size_native_px': cell, 'shape': list(inside.shape)}
    components, n = ndimage.label(usable, structure=ndimage.generate_binary_structure(2, 1))
    protected = {int(components[pixel(p, grid)]) for p in space_points if inmask(p, usable, grid)}
    ps_excluded = np.zeros_like(usable)
    ps_records = []
    for p in layer['PS_candidates']:
        seed = p['seed_native']
        y, x = pixel(seed, grid)
        cid = int(components[y, x]) if 0 <= y < usable.shape[0] and 0 <= x < usable.shape[1] else 0
        if cid and cid not in protected:
            footprint = components == cid
            ps_excluded |= footprint
            ps_records.append({'ps_id': p['ps_id'], 'status': 'EXCLUDED_PS_SEEDED_CLEARANCE_COMPONENT', 'component_id': cid, 'excluded_cells': int(footprint.sum()), 'physical_boundary_verified': False, 'source_word_id': p['source_word']['source_word_id']})
        else:
            refs = [r for r in base['previous_PS_records_preserved_reference'] if r['source_word']['source_word_id'] == p['source_word']['source_word_id'] and r.get('geometry')]
            geoms = [shape(r['geometry']) for r in refs]
            if p.get('geometry'):
                geoms.append(shape(p['geometry']))
            g = unary_union(geoms).buffer(radius) if geoms else Point(seed).buffer(radius)
            footprint = contains_xy(g, xx, yy)
            ps_excluded |= footprint
            ps_records.append({'ps_id': p['ps_id'], 'status': 'WITHHELD_UNCERTAIN_PS_FOOTPRINT_NOT_A_NEW_WALL', 'excluded_cells': int(footprint.sum()), 'physical_boundary_verified': False, 'source_word_id': p['source_word']['source_word_id']})
    usable &= ~ps_excluded
    return (usable, grid, {'inside': inside, 'observed_wall_material': wall.astype(bool), 'raw_free': raw, 'clearance_native_px': clearance, 'PS_excluded': ps_excluded, 'usable': usable}, {'minimum_route_clearance_native_px': radius, 'closed_wall_face_count': len(body_records), 'PS_exclusions': ps_records, 'raw_component_count_before_PS': n, 'whole_polygon_is_analysis_limit_not_new_physical_wall': True, 'wall_body_faces': body_records})

def wall_caps(segments, quads, modal, rules):
    """Short cross-wall caps with two longer faces extending to one side."""
    tolerance = rules['wall_numeric_tolerance_native_px'] * 2
    all_lines = [LineString(s['points_native']) for s in segments]
    caps = []
    for i, s in enumerate(segments):
        ps = np.array(s['points_native'])
        a, b = (ps[0], ps[-1])
        width = np.linalg.norm(b - a)
        if width < modal * 3:
            continue
        axis = (b - a) / width
        sides = []
        for endpoint in (a, b):
            directions = []
            for j, t in enumerate(segments):
                if i == j:
                    continue
                p = np.array(t['points_native'])
                u = p[-1] - p[0]
                length = np.linalg.norm(u)
                if length < width * rules['cap_min_face_length_to_cap_width']:
                    continue
                for end in (0, -1):
                    if np.linalg.norm(p[end] - endpoint) <= tolerance:
                        direction = p[1] - p[0] if end == 0 else p[0] - p[-1]
                        direction = direction / np.linalg.norm(direction)
                        if abs(float(direction @ axis)) < 0.03:
                            directions.append((direction, t['source_segment_id']))
            sides.append(directions)
        alternatives = []
        for u, uid in sides[0]:
            for v, vid in sides[1]:
                if float(u @ v) > 0.98:
                    alternatives.append((-(u + v) / np.linalg.norm(u + v), uid, vid))
        for outward, uid, vid in alternatives:
            caps.append({'cap_id': s['source_segment_id'], 'endpoints_native': [a.tolist(), b.tolist()], 'center_native': ((a + b) / 2).tolist(), 'width_native_px': float(width), 'gap_facing_direction': outward.tolist(), 'face_source_ids': [uid, vid]})
    unique = {tuple(np.round(c['center_native'], 4)) + tuple(np.round(c['gap_facing_direction'], 3)): c for c in caps}
    return list(unique.values())

def radial_openings(door_geometry, layer, code_radius, rules, usable, grid, clearance, whole):
    walls = unary_union([LineString(s['points_native']) for s in layer['source_segments']])
    records = []
    qualified = set()
    for g in door_geometry:
        if g['source_item_type'] != 'c':
            continue
        p = np.asarray(g['control_points_native'])
        t0 = p[1] - p[0]
        t1 = p[3] - p[2]
        if min(np.linalg.norm(t0), np.linalg.norm(t1)) < 1e-05:
            continue
        n0 = np.array([-t0[1], t0[0]])
        n1 = np.array([-t1[1], t1[0]])
        A = np.array([n0, -n1]).T
        if abs(np.linalg.det(A)) < 1e-06:
            continue
        hinge = p[0] + np.linalg.solve(A, p[3] - p[0])[0] * n0
        radii = np.linalg.norm(p[[0, 3]] - hinge, axis=1)
        radius = float(np.mean(radii))
        if not code_radius * rules['arc_radius_min_circle_radii'] <= radius <= code_radius * rules['arc_radius_max_circle_radii']:
            continue
        residual = float(np.max(np.abs(np.linalg.norm(np.array(g['polyline_native']) - hinge, axis=1) - radius)) / radius)
        if residual > rules['arc_relative_circle_fit_tolerance']:
            continue
        qualified.add(g['source_geometry_id'])
        for endpoint in (p[0], p[3]):
            support = radius * rules['arc_endpoint_wall_support_radius_fraction']
            if max(walls.distance(Point(hinge)), walls.distance(Point(endpoint))) > support:
                continue
            u = (endpoint - hinge) / np.linalg.norm(endpoint - hinge)
            normal = np.array([-u[1], u[0]])
            center = (hinge + endpoint) / 2
            sides = [center + normal * sign * clearance * 2 for sign in (-1, 1)]
            possible = [q.tolist() for q in sides if inmask(q, usable, grid)]
            center_ok = inmask(center, usable, grid)
            if not center_ok and (not possible):
                continue
            middle = LineString([hinge + u * clearance * 1.5, endpoint - u * clearance * 1.5])
            if middle.intersection(walls).length > 0.0001:
                continue
            if not center_ok and len(possible) < 1:
                continue
            exterior = not whole.covers(Point(center))
            status = 'INTERIOR_PASSAGE_CANDIDATE' if center_ok and len(possible) == 2 else 'EXTERIOR_DOOR_INDOOR_APPROACH_CANDIDATE' if exterior and possible else 'NOT_FORMED_OPEN_LEAF_OR_INCOMPLETE_PASSAGE_ALTERNATIVE'
            record = {'source_kind': 'CAD_DOOR_ARC_AND_WALL_ENDPOINT_SUPPORT', 'source_point_native': center.tolist(), 'span_endpoints_native': [hinge.tolist(), endpoint.tolist()], 'span_length_native_px': radius, 'transverse_direction_native': normal.tolist(), 'door_source_geometry_ids': [g['source_geometry_id']], 'arc_hinge_inferred_native': hinge.tolist(), 'relative_circle_fit_residual': residual, 'status': status, 'physical_portal_verified': False}
            if status == 'INTERIOR_PASSAGE_CANDIDATE':
                record['candidate_node_point_native'] = center.tolist()
            elif status == 'EXTERIOR_DOOR_INDOOR_APPROACH_CANDIDATE':
                record['candidate_node_point_native'] = min(possible, key=lambda q: math.dist(q, center))
            records.append(record)
    for g in door_geometry:
        rows = [r for r in records if g['source_geometry_id'] in r.get('door_source_geometry_ids', [])]
        active = [r for r in rows if 'candidate_node_point_native' in r]
        if len(active) > 1:
            for r in active:
                r.pop('candidate_node_point_native', None)
                r['status'] = 'NOT_FORMED_AMBIGUOUS_ARC_ENDPOINT_ROLE'
        for r in rows:
            r['geometric_alternative_group_id'] = 'ARC_ROLE_' + g['source_geometry_id']
    return (records, qualified)

def opening_candidates(caps, door_geometry, layer, code_radius, rules, usable, grid, clearance, whole):
    records, qualified_arcs = radial_openings(door_geometry, layer, code_radius, rules, usable, grid, clearance, whole)
    maximum = code_radius * rules['cap_gap_max_to_median_code_radius']
    door_union = unary_union([g['geometry'] for g in door_geometry])
    for i, a in enumerate(caps):
        ca = np.array(a['center_native'])
        fa = np.array(a['gap_facing_direction'])
        for b in caps[i + 1:]:
            cb = np.array(b['center_native'])
            fb = np.array(b['gap_facing_direction'])
            d = cb - ca
            length = np.linalg.norm(d)
            if not clearance * rules['cap_gap_min_to_clearance'] <= length <= maximum:
                continue
            u = d / length
            if float(u @ fa) < 0.97 or float(-u @ fb) < 0.97:
                continue
            offset = abs(float(fa[0] * d[1] - fa[1] * d[0]))
            if offset > abs(a['width_native_px'] - b['width_native_px']) * 0.5 + rules['wall_numeric_tolerance_native_px'] * 2:
                continue
            center = (ca + cb) / 2
            normal = np.array([-u[1], u[0]])
            width = max(a['width_native_px'], b['width_native_px'])
            gap = LineString([ca, cb])
            witness = [g['source_geometry_id'] for g in door_geometry if g['geometry'].distance(gap) <= width * rules['door_witness_max_distance_to_cap_width']]
            if not witness:
                continue
            center_free = inmask(center, usable, grid)
            sides = [center + normal * sign * (width * 0.5 + clearance * 1.5) for sign in (-1, 1)]
            possible = [p.tolist() for p in sides if inmask(p, usable, grid)]
            if not center_free or len(possible) != 2:
                continue
            interior_points = ca + u * np.linspace(clearance * 1.5, length - clearance * 1.5, max(3, int(length / grid['cell_size_native_px'])))[:, None]
            if not all((inmask(p, usable, grid) for p in interior_points)):
                continue
            record = {'source_kind': 'CAD_DOOR_SUPPORTED_FACING_WALL_CAPS', 'source_point_native': center.tolist(), 'span_endpoints_native': [ca.tolist(), cb.tolist()], 'span_length_native_px': float(length), 'transverse_direction_native': normal.tolist(), 'wall_cap_source_ids': [a['cap_id'], b['cap_id']], 'door_source_geometry_ids': witness, 'physical_portal_verified': False, 'candidate_node_point_native': center.tolist() if center_free else min(possible, key=lambda p: math.dist(p, center)), 'status': 'INTERIOR_PASSAGE_CANDIDATE' if center_free and len(possible) == 2 else 'INDOOR_APPROACH_OR_INCOMPLETE_TWO_SIDED_SUPPORT'}
            records.append(record)
    for group in layer['guide_classification_groups']:
        p = np.array(group['guide_points_native'])
        center = p.reshape(-1, 2).mean(axis=0)
        if not inmask(center, usable, grid):
            records.append({'source_kind': 'V1_1_RECLASSIFIED_OPEN_SPAN', 'source_point_native': center.tolist(), 'status': 'NOT_FORMED_SOURCE_SPAN_OUTSIDE_CLEARANCE_DOMAIN', 'source_group_id': group['opening_guide_group_id']})
            continue
        records.append({'source_kind': 'V1_1_RECLASSIFIED_OPEN_SPAN', 'source_point_native': center.tolist(), 'candidate_node_point_native': center.tolist(), 'source_group_id': group['opening_guide_group_id'], 'source_guide_ids': group['nonblocking_source_segment_ids'], 'wall_cap_source_ids': [x['source_segment_id'] for x in group['wall_cap_support']], 'span_length_native_px': group['span_length_native_px'], 'physical_portal_verified': False, 'status': 'INTERIOR_PASSAGE_CANDIDATE'})
    priority = {'V1_1_RECLASSIFIED_OPEN_SPAN': 0, 'CAD_DOOR_ARC_AND_WALL_ENDPOINT_SUPPORT': 1, 'CAD_DOOR_SUPPORTED_FACING_WALL_CAPS': 2}
    records.sort(key=lambda r: (priority[r['source_kind']], r['source_point_native']))
    dedup = []
    for r in records:
        match = next((x for x in dedup if 'candidate_node_point_native' in x and 'candidate_node_point_native' in r and (math.dist(x['source_point_native'], r['source_point_native']) < clearance)), None)
        if match:
            match.setdefault('geometric_alternatives', []).append(r)
        else:
            dedup.append(r)
    for i, r in enumerate(dedup, 1):
        r['access_id'] = f'OPENING_{i:03d}'
    return dedup

def window_accesses(window_geometry, window_symbols, usable, grid, modal, clearance, rules):
    join = modal * rules['source_component_join_to_modal_stroke_ratio']
    union = unary_union([g['geometry'].buffer(join) for g in window_geometry])
    parts = list(union.geoms) if union.geom_type == 'MultiPolygon' else [union]
    components = []
    for i, p in enumerate(parts, 1):
        members = [g for g in window_geometry if g['geometry'].distance(p) < 1e-06]
        if not members:
            continue
        points = np.array([q for g in members for q in g['polyline_native']])
        mean = points.mean(axis=0)
        eigenvalues, eigenvectors = np.linalg.eigh(np.cov((points - mean).T))
        axis = eigenvectors[:, -1]
        normal = np.array([-axis[1], axis[0]])
        component = {'component_id': f'WIN_COMPONENT_{i:03d}', 'geometry': unary_union([g['geometry'] for g in members]), 'axis': axis, 'normal': normal, 'normal_range': (float((points @ normal).min()), float((points @ normal).max())), 'source_geometry_ids': [g['source_geometry_id'] for g in members]}
        components.append(component)
    records = []
    for s in window_symbols:
        record = {'access_id': 'WINDOW_' + s['marker'], 'source_kind': 'CAD_WINDOW_INDOOR_APPROACH', 'symbol_marker': s['marker'], 'symbol_code': s['candidate'], 'source_symbol_observation_id': s['observation_id'], 'symbol_center_native': s['center'], 'status': 'NOT_FORMED_NO_LOCAL_WINDOW_GEOMETRY', 'window_is_not_a_space_to_space_portal': True, 'physical_object_grounding_verified': False}
        point = Point(s['center'])
        eligible = [c for c in components if c['geometry'].distance(point) <= s['radius'] * rules['window_component_search_circle_radii']]
        if not eligible:
            records.append(record)
            continue
        component = min(eligible, key=lambda c: (c['geometry'].distance(point), c['component_id']))
        q = nearest_points(component['geometry'], point)[0]
        source = np.array(q.coords[0])
        normal = component['normal']
        minimum, maximum = component['normal_range']
        max_search = max(s['radius'] * 2, maximum - minimum + clearance * 3)
        candidates = []
        for sign in (-1, 1):
            for delta in np.arange(grid['cell_size_native_px'], max_search + grid['cell_size_native_px'], grid['cell_size_native_px']):
                p = source + normal * sign * delta
                projection = float(p @ normal)
                if minimum - clearance < projection < maximum + clearance:
                    continue
                if inmask(p, usable, grid):
                    candidates.append((float(delta), p.tolist(), sign))
                    break
        record.update(window_component_id=component['component_id'], source_geometry_ids=component['source_geometry_ids'], observed_window_reference_point_native=source.tolist(), candidate_approaches=[p for _, p, _ in candidates])
        if candidates:
            _, p, sign = min(candidates, key=lambda x: (x[0], x[1]))
            record.update(candidate_node_point_native=p, status='INDOOR_WINDOW_APPROACH_CANDIDATE', approach_side_of_window_axis=sign)
        else:
            record['status'] = 'NOT_FORMED_NO_INDOOR_CLEARANCE_PATCH_AT_WINDOW'
        records.append(record)
    return (records, components)
