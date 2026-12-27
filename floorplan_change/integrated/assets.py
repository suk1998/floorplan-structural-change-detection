"""Resolve saved observations by exact frame identity, without floor-type rules."""
from collections import defaultdict
import json
from pathlib import Path

import networkx as nx
import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import unary_union
from shapely.strtree import STRtree


ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def map_for_frame(frame, root=ROOT):
    from floorplan_change.runtime_observations.registry import packet,current
    runtime=packet(frame)
    if current() is not None:return (runtime['unified'],None) if runtime else (None,None)
    for path in sorted((root/'comparison_validation/unified_symbol_map_v1').glob('*/unified_symbol_map.json')):
        doc = read(path)
        if doc['frame']['frame_id'] == frame.frame_id:
            return doc, path
    return None, None


def study_root(root=ROOT):
    path = root/'docs/technical_inventory_2026-12-24/inventory_protocol.json'
    if path.exists():
        value = Path(read(path)['study_root'])
        if value.exists():
            return value
    return None


def opening_for_frame(frame, root=ROOT):
    from floorplan_change.runtime_observations.registry import packet,current
    runtime=packet(frame)
    if current() is not None:return runtime['opening'] if runtime else None
    choices = []
    for path in sorted((root/'comparison_validation/opening_circulation_v1').glob('*/*/circulation_and_relations.json')):
        doc = read(path)
        if doc['frame']['frame_id'] == frame.frame_id:
            choices.append((len(doc['opening_families']), str(path), doc))
    return (sorted(choices, key=lambda v: (-v[0], v[1]))[0][2] if choices else None)


class Understanding:
    def __init__(self, frame, root=ROOT):
        self.frame, self.root = frame, root
        from floorplan_change.runtime_observations.registry import packet
        self.runtime_packet=packet(frame)
        self.unified, self.map_path = map_for_frame(frame, root)
        self.symbols = self.unified['observations'] if self.unified else []
        self.labels = [s for s in self.symbols if s['kind'] == 'SPACE_NAME' and s['review_candidate']]
        self.h = float(np.median([s['geometry']['native']['height'] for s in self.labels])) if self.labels else 17.
        self.contexts, self.objects, self.sources, self.auxiliaries = {}, [], {}, []
        self.components, self.grid, self.ctx_path = None, None, None
        self.direct, self.groups = [], []
        self.semantic_graph_path = None
        self.opening = opening_for_frame(frame, root)
        if self.runtime_packet is None:
            self._load_saved_context()
            self._load_compositions()
        else:
            self.composition_metadata={'status':'CURRENT_PDF_SOURCE_COMPOSITIONS','candidates':0}
        self._build_relations()
        self._shapes = [o['_shape'] for o in self.objects]
        self._tree = STRtree(self._shapes)

    def _load_saved_context(self):
        study = study_root(self.root)
        if not study:
            return
        base = study/'circulation_spatial_relations_v1/results'
        for path in sorted(base.glob('*/spatial_relations.json')):
            doc = read(path)
            if doc['frame']['frame_id'] != self.frame.frame_id:
                continue
            self.ctx_path = path.parent
            self.contexts = {int(r['context_id'][3:]): r for r in doc['contexts']}
            with np.load(path.parent/'interpretation_contexts.npz', allow_pickle=False) as z:
                self.components = z['components']
            # Historical CTX packages can reference a separate, frozen source
            # bundle. Resolve by exact frame identity, never by floor-type name.
            bundle = path.parent
            if not (bundle/'grid.json').exists():
                candidates = [study/'space_layer_circulation_v1/results']
                matches = [p for p in candidates if (p/'common_circulation_graph.json').exists() and
                    read(p/'common_circulation_graph.json')['frame']['frame_id'] == self.frame.frame_id]
                if len(matches) != 1:
                    raise ValueError('Saved CTX grid source cannot be resolved uniquely by frame.')
                bundle = matches[0]
            self.grid = read(bundle/'grid.json')
            access = read(bundle/'source_access_geometry.json')
            layer_path = bundle/'space_boundary_layer.json'
            if not layer_path.exists():
                layer_path = study/'space_boundary_layer_v1_1/results/space_boundary_layer_v1_1.json'
            layer = read(layer_path)
            if layer['frame']['frame_id'] != self.frame.frame_id:
                raise ValueError('CTX boundary source frame mismatch.')
            for row in access['doors']+access['windows']:
                self.sources[row['source_geometry_id']] = LineString(row['polyline_native'])
            for row in layer['source_segments']+layer.get('nonblocking_opening_guides', []):
                sid = row.get('source_segment_id') or row.get('source_geometry_id')
                if sid and row.get('points_native'):
                    self.sources[sid] = LineString(row['points_native'])
            codes = defaultdict(list)
            for door in doc['door_symbol_relations']:
                rows = door['portal_candidates']
                if not rows:
                    continue
                minimum = min(r['distance_native_px'] for r in rows)
                for r in rows:
                    codes[r['access_id']].append({'observation_id': door['source_observation_id'], 'code': door['code_candidate'],
                        'marker': door['symbol_marker'], 'distance': r['distance_native_px'],
                        'local_geometric_preference': r['distance_native_px'] <= minimum*1.30})
            for portal in doc['portal_relations']:
                sides = [s for s in portal['sides'] if s['status'] == 'CONTEXT_OBSERVED']
                cids = sorted({s['component_index'] for s in sides})
                ids = portal['source_ids']
                shapes = [self.sources[s] for s in ids if s in self.sources]
                shape = unary_union(shapes) if shapes else LineString(portal['span_native'])
                self.objects.append({'object_id': portal['access_id'], 'role': 'DOOR_CANDIDATE', 'source_ids': ids,
                    'code_candidates': codes[portal['access_id']], 'context_ids': cids,
                    'names': self.names(cids), 'native_bbox': list(shape.bounds), '_shape': shape,
                    'two_sided': len(sides) == 2 and len(cids) == 2, 'span_native': portal['span_native'],
                    'source_basis': 'SAVED_APERTURE_AND_ORIGINAL_CTX_SIDES'})
            geometry = read(bundle/'common_circulation_graph.json')
            for window in geometry['window_accesses']:
                ids = window['source_geometry_ids']
                shapes = [self.sources[s] for s in ids if s in self.sources]
                if not shapes:
                    continue
                shape = unary_union(shapes)
                cids = set()
                for point in window['candidate_approaches']:
                    cid = self.lookup(point)
                    if cid:
                        cids.add(cid)
                self.objects.append({'object_id': window['access_id'], 'role': 'WINDOW_CANDIDATE', 'source_ids': ids,
                    'code_candidates': [{'observation_id': window['source_symbol_observation_id'], 'code': window['symbol_code'],
                                         'marker': window['symbol_marker'], 'local_geometric_preference': True}],
                    'context_ids': sorted(cids), 'names': self.names(cids), 'native_bbox': list(shape.bounds), '_shape': shape,
                    'source_basis': 'SAVED_FINITE_WINDOW_COMPONENT_AND_ALL_APPROACH_ALTERNATIVES'})
            return

    def _load_compositions(self):
        for path in sorted((self.root/'comparison_validation/reference_ctx_semantics_v1').glob('*/semantic_layer_final.json')):
            graph = read(path)
            if graph['frame']['frame_id'] != self.frame.frame_id:
                continue
            self.semantic_graph_path = str(path)
            detail = graph['integrated_views']['ctx_and_object_correspondences']
            for window in detail['window_candidates']:
                obj = next((o for o in self.objects if o['object_id'] == window['candidate_id']), None)
                if obj:
                    obj['context_ids'] = sorted({c['component_index'] for c in window['boundary_contacts']})
                    obj['names'] = self.names(obj['context_ids'])
                    obj['boundary_contacts'] = window['boundary_contacts']
            self.auxiliaries = detail['auxiliary_observations']
            source_shapes = {n['source_id']: LineString(n['native_geometry']) for n in graph['nodes']
                             if n['kind'] == 'ORIGINAL_GEOMETRIC_OBSERVATION' and n.get('geometry_kind') == 'SEGMENT'}
            symbols = {s['observation_id']: s for s in self.symbols}
            assessments = {a['object_id']: a for a in graph['object_assessments']}
            for node in graph['nodes']:
                if not node.get('object_id') or 'source_ids' not in node:
                    continue
                parts = [source_shapes[s] for s in node['source_ids'] if s in source_shapes]
                if not parts:
                    continue
                shape = unary_union(parts)
                contacts = detail['object_boundary_contacts'].get(node['object_id'], [])
                cids = sorted({c['component_index'] for c in contacts})
                self.objects.append({'object_id': node['object_id'], 'role': 'COMPOSITION_ALTERNATIVE',
                    'source_ids': node['source_ids'], 'context_ids': cids, 'names': self.names(cids),
                    'code_candidates': [{'observation_id': sid, 'code': symbols[sid]['candidate'],
                        'marker': symbols[sid]['visualization_marker'], 'local_geometric_preference': False}
                        for sid in node['scope_anchor_ids'] if sid in symbols],
                    'native_bbox': list(shape.bounds), '_shape': shape,
                    'source_basis': 'SAVED_OBJECT_PARTS_FINITE_SEGMENTS_CURVE_ALTERNATIVES_IN_GRAPH',
                    'assessment': assessments.get(node['object_id']), 'boundary_contacts': contacts})
            self.composition_metadata = {'candidates': len(graph['object_assessments']),
                                         'symbol_summaries': graph['symbol_object_summaries'],
                                         'previous_fusion_comparison': graph['integrated_views']['quantitative_comparison']}
            return
        self.composition_metadata = {'candidates': 0, 'status': 'SAVED_LOCAL_COMPOSITES_ONLY'}

    def add_local_composites(self, native_index):
        """Reuse saved 2r composition supports when a full graph is absent."""
        if self.semantic_graph_path or not self.opening:
            return
        symbol_index = {s['observation_id']: s for s in self.symbols}
        for row in self.opening['code_context_relations']:
            for pattern in row.get('pattern_alternatives', []):
                ids = pattern['source_primitive_ids']
                shapes = [native_index.native_shapes[s] for s in ids if s in native_index.native_shapes]
                if not shapes:
                    continue
                shape = unary_union(shapes)
                if shape.is_empty:
                    continue
                sid = row['symbol_observation_id']
                self.objects.append({'object_id': pattern['composite_pattern_id'], 'role': 'PARALLEL_OBJECT_CANDIDATE',
                    'source_ids': ids, 'code_candidates': [{'observation_id': sid, 'code': row['symbol_candidate'],
                        'marker': symbol_index[sid]['visualization_marker'], 'local_geometric_preference': True}],
                    'context_ids': [], 'names': [], 'native_bbox': list(shape.bounds), '_shape': shape,
                    'source_basis': 'EXISTING_SOURCE_PART_COMPOSITION_CTX_UNAVAILABLE'})
        self._shapes = [o['_shape'] for o in self.objects]
        self._tree = STRtree(self._shapes)

    def names(self, cids):
        return sorted({n for cid in cids if cid in self.contexts for n in self.contexts[cid]['space_name_candidates']})

    def lookup(self, point):
        if self.components is None:
            return None
        x, y = np.floor((np.asarray(point)-self.grid['origin_native'])/self.grid['cell_size_native_px']).astype(int)
        return int(self.components[y, x]) if 0 <= y < self.components.shape[0] and 0 <= x < self.components.shape[1] else None

    def context_for_bbox(self, bbox):
        if self.components is None:
            return []
        a, b, c, d = bbox
        x0, y0 = np.floor((np.array([a, b])-self.grid['origin_native'])/self.grid['cell_size_native_px']).astype(int)
        x1, y1 = np.ceil((np.array([c, d])-self.grid['origin_native'])/self.grid['cell_size_native_px']).astype(int)
        crop = self.components[max(0, y0):max(0, min(self.components.shape[0], y1)),
                               max(0, x0):max(0, min(self.components.shape[1], x1))]
        return [int(cid) for cid in np.unique(crop) if cid]

    def object_candidates(self, polygon):
        rows = []
        for i in map(int, self._tree.query(polygon.buffer(self.h*.065*2.5), predicate='intersects')):
            obj = self.objects[i]
            rows.append({k: v for k, v in obj.items() if not k.startswith('_')} |
                        {'finite_trace_distance_native_px': obj['_shape'].distance(polygon)})
        return sorted(rows, key=lambda r: (r['finite_trace_distance_native_px'], r['object_id']))

    def _build_relations(self):
        graph = nx.Graph()
        for obj in self.objects:
            if obj['role'] != 'DOOR_CANDIDATE' or not obj.get('two_sided'):
                continue
            a, b = obj['context_ids']
            graph.add_edge(a, b)
            self.direct.append({'aperture_id': obj['object_id'], 'context_ids': [a, b],
                'space_names_by_side': [self.names([a]), self.names([b])],
                'code_candidates': obj['code_candidates'], 'kind': 'DIRECT_APERTURE_CTX_CONNECTION_CANDIDATE'})
        joint = {cid for cid, row in self.contexts.items() if len(row['space_observation_ids']) > 1}
        reduced = graph.copy()
        reduced.remove_nodes_from(joint)
        for members in nx.connected_components(reduced):
            gateways = [(a, b) for a in joint if a in graph for b in graph.neighbors(a) if b in members]
            self.groups.append({'member_context_ids': sorted(members), 'space_name_candidates': self.names(members),
                'gateway_context_pairs': gateways, 'single_observed_gateway': len(gateways) == 1,
                'functional_group_status': 'OBSERVED_ACCESS_DEPENDENCE_GROUP_NOT_ONTOLOGY_CLASS',
                'physical_group_function_confirmed': False})
        self._context_graph = graph

    def relation_between(self, left, right):
        starts = [cid for cid, row in self.contexts.items() if left in row['space_name_candidates']]
        ends = [cid for cid, row in self.contexts.items() if right in row['space_name_candidates']]
        result = []
        for a in starts:
            for b in ends:
                if a == b:
                    result.append({'kind': 'CONTINUOUS_MULTIPLE_NAME_CTX', 'context_ids': [a], 'portal_count': 0})
                elif a in self._context_graph and b in self._context_graph and nx.has_path(self._context_graph, a, b):
                    path = nx.shortest_path(self._context_graph, a, b)
                    result.append({'kind': 'DIRECT' if len(path) == 2 else 'INDIRECT', 'context_ids': path, 'portal_count': len(path)-1})
        return result

    def summary(self):
        return {'frame_id': self.frame.frame_id, 'unified_map': str(self.map_path) if self.map_path else None,
            'ctx_source': str(self.ctx_path) if self.ctx_path else None, 'ctx_count': len(self.contexts),
            'space_labels': len(self.labels), 'objects': len(self.objects),
            'composition': self.composition_metadata, 'direct_connections': self.direct,
            'access_dependence_groups': self.groups, 'semantic_graph': self.semantic_graph_path,
            'status': 'OBSERVED_CTX_AND_OBJECTS' if self.components is not None else 'PARTIAL_CTX_UNAVAILABLE',
            'target_ctx_generated': False, 'TBox_used': False,
            'observation_source':'CURRENT_UPLOADED_PDF' if self.runtime_packet is not None else 'EXISTING_FRAME_ASSETS',
            'runtime_errors':self.runtime_packet['errors'] if self.runtime_packet is not None else []}
