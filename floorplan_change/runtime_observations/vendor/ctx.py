"""Unchanged existing algorithm functions; no source observations bundled."""
def portal_span(access, layer):
    if access.get('span_endpoints_native'):
        return access['span_endpoints_native']
    group = next((g for g in layer['guide_classification_groups'] if g['opening_guide_group_id'] == access.get('source_group_id')), None)
    if group is None:
        return None
    p = np.array(group['guide_points_native'])
    return p.mean(axis=0).tolist()

def components_at_label(point, components, grid, radius):
    """Snap only locally, retaining equally near context alternatives."""
    y, x = pixel(point, grid)
    h, w = components.shape
    if 0 <= y < h and 0 <= x < w and components[y, x]:
        return [(int(components[y, x]), (y, x), 0.0)]
    n = int(math.ceil(radius / grid['cell_size_native_px']))
    possible = []
    for yy in range(max(0, y - n), min(h, y + n + 1)):
        for xx in range(max(0, x - n), min(w, x + n + 1)):
            if not components[yy, xx]:
                continue
            delta = math.dist(point, native((yy, xx), grid))
            if delta <= radius:
                possible.append((delta, int(components[yy, xx]), (yy, xx)))
    if not possible:
        return []
    minimum = min((v[0] for v in possible))
    best = {}
    for delta, cid, yx in sorted(possible):
        if delta <= minimum + grid['cell_size_native_px'] * 0.5 and cid not in best:
            best[cid] = (cid, yx, delta)
    return list(best.values())

def source_ids(a):
    return sorted(set(a.get('source_geometry_ids', []) + a.get('door_source_geometry_ids', []) + a.get('source_guide_ids', []) + a.get('wall_cap_source_ids', [])))

def analyze(data, layer, symbols, grid, masks, rules, access_geometry=None):
    usable = masks['usable'].astype(bool)
    cell = grid['cell_size_native_px']
    clearance = data['floor_policy']['minimum_route_clearance_native_px']
    space = [s for s in symbols if s['kind'] == 'SPACE_NAME' and s['review_candidate']]
    radii = [s['radius'] for s in symbols if s['review_candidate'] and s.get('radius')]
    median_radius = float(np.median(radii))
    cut = np.zeros(usable.shape, np.uint8)
    portals = []
    for a in data['opening_candidates']:
        if 'candidate_node_point_native' not in a:
            continue
        span = portal_span(a, layer)
        if span is None:
            continue
        pts = np.array(span)
        u = pts[1] - pts[0]
        length = np.linalg.norm(u)
        if length <= 1e-06:
            continue
        u = u / length
        normal = np.array([-u[1], u[0]])
        xy = [pixel(p, grid)[::-1] for p in span]
        cv2.line(cut, xy[0], xy[1], 1, rules['portal_cut_width_grid_cells'])
        portals.append({'access_id': a['access_id'], 'source_kind': a['source_kind'], 'source_status': a['status'], 'point_native': np.mean(pts, axis=0).tolist(), 'span_native': span, 'normal_native': normal.tolist(), 'source_ids': source_ids(a), 'node_id': a.get('node_id'), 'source_access_has_route_edges': bool(a.get('incident_edge_ids')), 'physical_portal_verified': False, 'door_code_proximity_candidates': [{'marker': s['marker'], 'code': s['candidate'], 'observation_id': s['observation_id'], 'distance_native_px': math.dist(s['center'], a['source_point_native'])} for s in symbols if s['review_candidate'] and s['category'] == 'D' and (math.dist(s['center'], a['source_point_native']) <= s['radius'] * rules['door_code_association_search_radii'])]})
    spans = unary_union([LineString(p['span_native']).buffer(clearance * 2 + cell) for p in portals])
    window_sources = (access_geometry or {}).get('windows', [])
    window_union = unary_union([LineString(g['polyline_native']) for g in window_sources])
    window_constraints = window_union.difference(spans)
    window_mask = np.zeros(usable.shape, np.uint8)

    def lines(g):
        if g.is_empty:
            return []
        if g.geom_type == 'LineString':
            return [g]
        return [p for q in getattr(g, 'geoms', []) for p in lines(q)]
    for line in lines(window_constraints):
        xy = np.array([pixel(p, grid)[::-1] for p in line.coords], dtype=np.int32)
        cv2.polylines(window_mask, [xy], False, 1, 1)
    edge_audit = []
    withheld = set()
    for e in data['edges']:
        line = LineString(e['polyline_native'])
        cross = line.intersection(window_union)
        unsupported = line.intersection(window_constraints)
        if cross.is_empty:
            continue
        hit_ids = [g['source_geometry_id'] for g in window_sources if line.intersects(LineString(g['polyline_native']))]
        status = 'WINDOW_STROKE_CROSSING_WITHOUT_PORTAL_SUPPORT_WITHHELD' if not unsupported.is_empty else 'WINDOW_STROKE_OVERLAP_NEAR_OBSERVED_PORTAL_REQUIRES_REVIEW'
        if not unsupported.is_empty:
            withheld.add(e['edge_id'])
        edge_audit.append({'edge_id': e['edge_id'], 'status': status, 'source_window_geometry_ids': hit_ids, 'intersection_wkt': cross.wkt, 'confirmed_window_or_door_role': False})
    context_mask = usable & ~cut.astype(bool) & ~window_mask.astype(bool)
    components, count = ndimage.label(context_mask, structure=ndimage.generate_binary_structure(2, 1))
    context_id = lambda cid: f'CTX{cid:03d}'
    contexts = {i: {'context_id': context_id(i), 'cell_count': int((components == i).sum()), 'space_observation_ids': [], 'space_markers': [], 'space_name_candidates': [], 'interpretation': 'PORTAL_QUERY_COMPONENT_NOT_EXACT_ROOM_OR_SEMANTIC_PARTITION'} for i in range(1, count + 1)}
    labels = []
    dfields = {}
    predecessors = {}
    for s in space:
        candidates = components_at_label(s['center'], components, grid, median_radius * rules['label_local_snap_max_median_code_radii'])
        row = {'space_marker': s['marker'], 'name_candidate': s['candidate'], 'source_observation_id': s['observation_id'], 'label_center_native': s['center'], 'context_candidates': [], 'status': 'LOCAL_CONTEXT_ASSOCIATED' if len(candidates) == 1 else 'AMBIGUOUS_LOCAL_CONTEXT' if candidates else 'NOT_FORMED_NO_LOCAL_FREE_SPACE_CONTEXT'}
        for cid, yx, delta in candidates:
            d, prev = distances(components == cid, yx, cell)
            key = (s['observation_id'], cid)
            dfields[key] = d
            predecessors[key] = prev
            row['context_candidates'].append({'context_id': context_id(cid), 'component_index': cid, 'seed_grid_yx': list(yx), 'snap_distance_native_px': delta})
            contexts[cid]['space_observation_ids'].append(s['observation_id'])
            contexts[cid]['space_markers'].append(s['marker'])
            contexts[cid]['space_name_candidates'].append(s['candidate'])
        labels.append(row)
    label_by_id = {s['source_observation_id']: s for s in labels}

    def probe(point, normal, sign):
        for delta in np.arange(cell * (rules['portal_cut_width_grid_cells'] + 1), clearance * rules['access_context_search_clearance_radii'] + cell, cell):
            p = np.asarray(point) + normal * sign * delta
            y, x = pixel(p, grid)
            if 0 <= y < components.shape[0] and 0 <= x < components.shape[1] and components[y, x]:
                ts = np.linspace(0, 1, max(2, int(math.ceil(delta / cell)) * 2))
                if all((inmask(np.asarray(point) + (p - np.asarray(point)) * t, usable, grid) for t in ts)):
                    return (int(components[y, x]), (y, x), p.tolist())
        return None

    def affiliations(cid, yx):
        rows = []
        for sid in contexts[cid]['space_observation_ids']:
            d = float(dfields[sid, cid][yx])
            if not math.isfinite(d):
                continue
            s = label_by_id[sid]
            rows.append({'space_observation_id': sid, 'space_marker': s['space_marker'], 'name_candidate': s['name_candidate'], 'within_context_geodesic_native_px': d})
        rows.sort(key=lambda r: (r['within_context_geodesic_native_px'], r['space_observation_id']))
        for rank, row in enumerate(rows, 1):
            row['proximity_rank_only'] = rank
        return rows
    context_graph = nx.MultiGraph()
    context_graph.add_nodes_from(contexts)
    sides_for_node = defaultdict(list)
    for p in portals:
        p['sides'] = []
        for sign in (-1, 1):
            answer = probe(p['point_native'], np.array(p['normal_native']), sign)
            if answer is None:
                p['sides'].append({'sign': sign, 'status': 'NOT_FORMED_NO_CLEAR_SIDE_CONTEXT'})
                continue
            cid, yx, point = answer
            side = {'sign': sign, 'status': 'CONTEXT_OBSERVED', 'component_index': cid, 'context_id': context_id(cid), 'probe_point_native': point, 'probe_grid_yx': list(yx), 'space_candidates': affiliations(cid, yx)}
            p['sides'].append(side)
            if p['node_id'] and p['source_access_has_route_edges']:
                sides_for_node[p['node_id'], cid].append(side)
        valid = [s for s in p['sides'] if s['status'] == 'CONTEXT_OBSERVED']
        if len(valid) == 2:
            left, right = valid
            if left['component_index'] != right['component_index']:
                p['topology_status'] = 'TWO_DISTINCT_QUERY_CONTEXTS'
                context_graph.add_edge(left['component_index'], right['component_index'], key=p['access_id'], access_id=p['access_id'])
            else:
                p['topology_status'] = 'NON_SEPARATING_OPENING_OR_ALTERNATE_ROUTE'
            counts = [len(s['space_candidates']) for s in valid]
            p['interpretation_status'] = 'NON_SEPARATING_PORTAL_UNRESOLVED_SPACE_CONNECTION' if left['component_index'] == right['component_index'] else 'SUPPORTED_IN_GEOMETRIC_MODEL' if counts == [1, 1] else 'AMBIGUOUS_SPACE_AFFILIATION' if all(counts) else 'UNLABELLED_SIDE_CONTEXT'
        else:
            p['topology_status'] = 'ONE_SIDED_OR_UNRESOLVED'
            p['interpretation_status'] = 'NOT_FORMED_TWO_SIDED_CONNECTION'
    graph = nx.MultiGraph()
    node_points = {n['node_id']: n['point_native'] for n in data['nodes']}
    graph.add_nodes_from(node_points)
    for e in data['edges']:
        if e['edge_id'] not in withheld:
            graph.add_edge(e['source'], e['target'], key=e['edge_id'], **e, weight=e['length_native_px'])
    for s in labels:
        options = []
        for c in s['context_candidates']:
            cid = c['component_index']
            sid = s['source_observation_id']
            d = dfields[sid, cid]
            for nid, point in node_points.items():
                if graph.degree(nid) == 0:
                    continue
                y, x = pixel(point, grid)
                if 0 <= y < components.shape[0] and 0 <= x < components.shape[1] and (components[y, x] == cid) and math.isfinite(d[y, x]):
                    options.append((float(d[y, x]), nid, cid, (y, x), 'WITHIN_CONTEXT_TO_EXISTING_ROUTE_VERTEX'))
                for side in sides_for_node.get((nid, cid), []):
                    yx = tuple(side['probe_grid_yx'])
                    distance = float(d[yx]) + math.dist(point, side['probe_point_native'])
                    if math.isfinite(distance):
                        options.append((distance, nid, cid, yx, 'WITHIN_CONTEXT_TO_OBSERVED_PORTAL_SIDE'))
        if options:
            distance, nid, cid, yx, basis = min(options)
            trace = [native(q, grid) for q in path_to(predecessors[s['source_observation_id'], cid], yx)]
            s['route_association'] = {'node_id': nid, 'context_id': context_id(cid), 'basis': basis, 'distance_native_px': distance, 'local_trace_native': trace, 'status': 'INTERPRETATION_CONNECTOR_NOT_ADDED_TO_COMMON_NETWORK', 'ambiguous_context_association': len(s['context_candidates']) != 1}
        else:
            s['route_association'] = {'status': 'NOT_FORMED_NO_EXISTING_ROUTE_IN_LOCAL_CONTEXT'}
    windows = []
    for w in data['window_accesses']:
        row = {'access_id': w['access_id'], 'symbol_marker': w['symbol_marker'], 'code_candidate': w['symbol_code'], 'source_observation_id': w['source_symbol_observation_id'], 'source_geometry_ids': w.get('source_geometry_ids', []), 'point_native': w.get('graph_point_native', w.get('candidate_node_point_native')), 'node_id': w.get('node_id'), 'space_candidates': [], 'window_is_not_passage': True, 'alternative_approach_context_candidates': []}
        for point in w.get('candidate_approaches', []):
            y, x = pixel(point, grid)
            if 0 <= y < components.shape[0] and 0 <= x < components.shape[1] and components[y, x]:
                cid = int(components[y, x])
                candidates = affiliations(cid, (y, x))
                row['alternative_approach_context_candidates'].append({'point_native': point, 'context_id': context_id(cid), 'space_candidates': candidates, 'status': 'EXISTING_APPROACH_ALTERNATIVE_NOT_NEW_ROUTE_OR_CONFIRMED_INDOOR_SIDE'})
        if row['point_native'] is not None:
            y, x = pixel(row['point_native'], grid)
            if 0 <= y < components.shape[0] and 0 <= x < components.shape[1] and components[y, x]:
                cid = int(components[y, x])
                row['context_id'] = context_id(cid)
                row['space_candidates'] = affiliations(cid, (y, x))
        row['status'] = 'SUPPORTED_IN_GEOMETRIC_MODEL' if len(row['space_candidates']) == 1 and w.get('incident_edge_ids') else 'AMBIGUOUS_FUNCTIONAL_AFFILIATION' if len(row['space_candidates']) > 1 else 'NOT_FORMED_OR_NO_COMMON_ROUTE_SUPPORT'
        if w.get('incident_edge_ids') and all((e in withheld for e in w['incident_edge_ids'])):
            row['status'] = 'NOT_FORMED_WINDOW_APPROACH_CONFLICTS_WITH_WINDOW_STROKES'
        if row['status'].startswith('NOT_FORMED') and any((a['space_candidates'] for a in row['alternative_approach_context_candidates'])):
            row['current_approach_failure'] = row['status']
            row['status'] = 'ALTERNATIVE_APPROACH_CONTEXT_SUPPORTED_COMMON_ROUTE_UNRESOLVED'
        if row['space_candidates']:
            nearest = row['space_candidates'][0]
            row['positionally_nearest_space_candidate'] = nearest['space_marker']
            cid = int(row['context_id'][3:])
            yx = pixel(row['point_native'], grid)
            row['nearest_candidate_trace_native'] = [native(q, grid) for q in path_to(predecessors[nearest['space_observation_id'], cid], yx)]
        windows.append(row)
    pairs = []
    edge_usage = defaultdict(list)
    edge_by_id = {e['edge_id']: e for e in data['edges']}

    def trace_contexts(points):
        seq = []
        for a, b in zip(points[:-1], points[1:]):
            a = np.array(a)
            b = np.array(b)
            for t in np.linspace(0, 1, max(2, int(math.ceil(np.linalg.norm(b - a) / cell)) * 2)):
                y, x = pixel(a + (b - a) * t, grid)
                cid = int(components[y, x]) if 0 <= y < components.shape[0] and 0 <= x < components.shape[1] else 0
                if cid and (not seq or seq[-1] != cid):
                    seq.append(cid)
        return seq
    for a, b in itertools.combinations(labels, 2):
        record = {'relation_id': f"PAIR_{a['space_marker']}_{b['space_marker']}", 'space_markers': [a['space_marker'], b['space_marker']], 'space_name_candidates': [a['name_candidate'], b['name_candidate']], 'source_observation_ids': [a['source_observation_id'], b['source_observation_id']], 'context_path_alternatives': [], 'route_edge_ids': [], 'physical_access_confirmed': False}
        for ca, cb in itertools.product(a['context_candidates'], b['context_candidates']):
            u, v = (ca['component_index'], cb['component_index'])
            if not nx.has_path(context_graph, u, v):
                continue
            ns = nx.shortest_path(context_graph, u, v)
            hops = []
            for p, q in zip(ns[:-1], ns[1:]):
                hops.append(sorted(context_graph[p][q]))
            record['context_path_alternatives'].append({'contexts': [context_id(n) for n in ns], 'portal_alternatives_per_hop': hops, 'minimum_portal_crossings': len(hops), 'intermediate_space_contexts': [{'context_id': context_id(n), 'space_markers': contexts[n]['space_markers'], 'status': 'UNLABELLED' if not contexts[n]['space_markers'] else 'FUNCTIONAL_MEMBERSHIP_AMBIGUOUS' if len(contexts[n]['space_markers']) > 1 else 'SINGLE_NAME_CONTEXT'} for n in ns[1:-1]], 'all_alternative_paths_enumerated': False})
        paths = record['context_path_alternatives']
        if paths:
            crossings = min((p['minimum_portal_crossings'] for p in paths))
            record['relation_kind'] = 'CONTINUOUS_CONTEXT_DIFFERENT_NAME_CANDIDATES' if crossings == 0 else 'DIRECT_PORTAL_CONTEXT_CONNECTION' if crossings == 1 else 'INDIRECT_MULTI_PORTAL_REACHABILITY'
            unique = len(a['context_candidates']) == len(b['context_candidates']) == 1
            if crossings == 1:
                unique = unique and all((len(contexts[c['component_index']]['space_markers']) == 1 for s in (a, b) for c in s['context_candidates']))
            record['status'] = 'SUPPORTED_IN_GEOMETRIC_MODEL' if unique else 'AMBIGUOUS_NAMED_SPACE_INTERPRETATION'
        else:
            record['relation_kind'] = 'UNRESOLVED_CONNECTIVITY'
            record['status'] = 'NOT_FORMED_NO_CONTEXT_PATH_NOT_PROOF_OF_NO_ACCESS'
        aa = a['route_association'].get('node_id')
        bb = b['route_association'].get('node_id')
        if aa and bb and nx.has_path(graph, aa, bb):
            ns = nx.shortest_path(graph, aa, bb, weight='weight')
            record['route_node_ids'] = ns
            sequence = [c['component_index'] for c in a['context_candidates'][:1]]
            for u, v in zip(ns[:-1], ns[1:]):
                eid = min(graph[u][v], key=lambda k: (graph[u][v][k]['weight'], k))
                record['route_edge_ids'].append(eid)
                edge_usage[eid].append(record['relation_id'])
                points = edge_by_id[eid]['polyline_native']
                if math.dist(points[0], node_points[u]) > math.dist(points[-1], node_points[u]):
                    points = points[::-1]
                for cid in trace_contexts(points):
                    if not sequence or sequence[-1] != cid:
                        sequence.append(cid)
            for c in b['context_candidates'][:1]:
                if not sequence or sequence[-1] != c['component_index']:
                    sequence.append(c['component_index'])
            record['route_context_trace'] = [context_id(cid) for cid in sequence]
            transitions = []
            for u, v in zip(sequence[:-1], sequence[1:]):
                candidates = sorted(context_graph[u][v]) if context_graph.has_edge(u, v) else []
                transitions.append({'from_context': context_id(u), 'to_context': context_id(v), 'observed_portal_candidates': candidates, 'status': 'OBSERVED_PORTAL_CONTEXT_TRANSITION' if candidates else 'UNRESOLVED_CONTEXT_TRANSITION'})
            record['route_context_transitions'] = transitions
            record['route_context_consistency'] = 'NO_UNEXPLAINED_CONTEXT_TRANSITIONS' if all((t['observed_portal_candidates'] for t in transitions)) else 'UNRESOLVED_TRANSITIONS_KEEP_CONDITIONAL'
            record['frozen_route_support'] = 'CONNECTED_PATH_WITNESS' if aa != bb else 'SAME_EXISTING_ROUTE_VERTEX_LOCAL_TRACES_ONLY'
        else:
            record['frozen_route_support'] = 'NOT_FORMED_DISCONNECTED_OR_UNATTACHED'
        if paths and record['frozen_route_support'] == 'NOT_FORMED_DISCONNECTED_OR_UNATTACHED':
            record['status'] = 'CONTEXT_PATH_ONLY_FROZEN_ROUTE_NOT_SUPPORTED'
        pairs.append(record)
    shared = [{'edge_id': e['edge_id'], 'space_pair_trace_ids': edge_usage.get(e['edge_id'], []), 'space_pair_trace_count': len(edge_usage.get(e['edge_id'], [])), 'shared': len(edge_usage.get(e['edge_id'], [])) >= 2, 'interpretation': 'REUSED_GEOMETRIC_ROUTE_WITNESS_NOT_OBSERVED_HUMAN_MOVEMENT'} for e in data['edges']]
    door_symbols = []
    for s in symbols:
        if not (s['review_candidate'] and s['category'] == 'D'):
            continue
        candidates = []
        for p in portals:
            codes = [c for c in p['door_code_proximity_candidates'] if c['observation_id'] == s['observation_id']]
            if codes:
                candidates.append({'access_id': p['access_id'], 'distance_native_px': codes[0]['distance_native_px'], 'portal_relation_status': p['interpretation_status'], 'source_geometry_ids': p['source_ids'], 'side_space_candidates': [[r['space_marker'] for r in q.get('space_candidates', [])] for q in p['sides']]})
        candidates.sort(key=lambda p: (p['distance_native_px'], p['access_id']))
        door_symbols.append({'symbol_marker': s['marker'], 'code_candidate': s['candidate'], 'source_observation_id': s['observation_id'], 'portal_candidates': candidates, 'symbol_object_grounding_verified': False, 'status': 'POSITIONAL_PORTAL_ASSOCIATION_CANDIDATE' if len(candidates) == 1 else 'AMBIGUOUS_MULTIPLE_PORTAL_CANDIDATES' if candidates else 'NOT_FORMED_NO_LOCAL_PORTAL'})
    summary = {'space_name_observations': len(space), 'labels_with_context': sum((bool(s['context_candidates']) for s in labels)), 'labels_attached_to_existing_route': sum((bool(s['route_association'].get('node_id')) for s in labels)), 'query_contexts_with_names': sum((bool(c['space_markers']) for c in contexts.values())), 'multi_name_continuous_contexts': sum((len(c['space_markers']) > 1 for c in contexts.values())), 'portal_records': len(portals), 'two_sided_portals': sum((p['topology_status'] == 'TWO_DISTINCT_QUERY_CONTEXTS' for p in portals)), 'uniquely_named_portals': sum((p['interpretation_status'] == 'SUPPORTED_IN_GEOMETRIC_MODEL' for p in portals)), 'ambiguous_named_portals': sum((p['interpretation_status'] == 'AMBIGUOUS_SPACE_AFFILIATION' for p in portals)), 'window_relation_status_counts': dict(Counter((w['status'] for w in windows))), 'space_pair_kind_counts': dict(Counter((p['relation_kind'] for p in pairs))), 'space_pair_status_counts': dict(Counter((p['status'] for p in pairs))), 'shared_frozen_edges': sum((s['shared'] for s in shared)), 'route_pairs_with_unresolved_context_transitions': sum((p.get('route_context_consistency') == 'UNRESOLVED_TRANSITIONS_KEEP_CONDITIONAL' for p in pairs)), 'door_symbol_status_counts': dict(Counter((d['status'] for d in door_symbols))), 'source_graph_components': nx.number_connected_components(nx.MultiGraph([(e['source'], e['target']) for e in data['edges']])), 'audited_route_components_with_edges': nx.number_connected_components(nx.edge_subgraph(graph, list(graph.edges(keys=True)))), 'window_stroke_conflict_edges_withheld': len(withheld), 'window_overlap_edges_with_portal_support': sum((e['edge_id'] not in withheld for e in edge_audit)), 'no_ontology_no_predefined_relationships': True, 'GT_accuracy_evaluated': False}
    output = {'version': rules['version'], 'frame': data['frame'], 'evidence_status': 'CONDITIONAL_SOURCE_GEOMETRY_MODEL_NOT_ARCHITECTURAL_FACT_OR_GT', 'context_policy': 'REMOVE_OBSERVED_PORTAL_SPANS_FOR_QUERY_ONLY_KEEP_MULTI_NAME_CONTEXTS_NO_ROOM_PARTITION', 'space_labels': labels, 'contexts': list(contexts.values()), 'portal_relations': portals, 'window_relations': windows, 'door_symbol_relations': door_symbols, 'space_pair_relations': pairs, 'shared_routes': shared, 'source_route_window_audit': edge_audit, 'withheld_source_edge_ids': sorted(withheld), 'conditional_window_constraint_policy': 'ACTUAL_CAD_WIN_STROKES_EXCEPT_OBSERVED_PORTAL_NEIGHBOURHOODS_NO_NEW_WALLS', 'unformed_source_opening_alternatives': [a for a in data['opening_candidates'] if 'candidate_node_point_native' not in a], 'summary': summary}
    return (output, components, cut)
