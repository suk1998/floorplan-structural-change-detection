"""Reuse native PDF observations and tile queries, without space segmentation."""
from collections import Counter
from floorplan_change.performance import measured

import numpy as np
from shapely.geometry import LineString, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

from comparison_validation.stage06_native_pdf.run_native_pdf import extract
from comparison_validation.stage06_native_pdf.native_pdf import support_difference
from research_tools.hex_tile_experiment.model import tile_geometry


class NativeIndex:
    @measured("native_geometry_index")
    def __init__(self, frame, source, alignment, roi_polygon):
        self.frame = frame
        metadata, doc, text, masks, seconds = extract(frame, source, roi_polygon, alignment, alignment.comparable_mask.shape)
        self.metadata, self.document, self.text, self.seconds = metadata, doc, text, seconds
        self.native_shapes, self.comparison_shapes = {}, {}
        self.observations = {}
        for row in doc['observations']:
            path_index = int(row['path_id'].split(':path:')[1])
            item_index = int(row['observation_id'].split(':item:')[1])
            sid = f'{frame.frame_id}:pdf_path:{path_index}:item:{item_index}'
            native = unary_union([LineString(s) for s in row['native_clipped_segments']])
            comparison = unary_union([LineString(s) for s in row['comparison_clipped_segments']])
            if native.is_empty or comparison.is_empty:
                continue
            self.native_shapes[sid], self.comparison_shapes[sid] = native, comparison
            self.observations[sid] = row
        self.ids = list(self.native_shapes)
        self.tree = STRtree([self.native_shapes[s] for s in self.ids])
        self.comparison_tree = STRtree([self.comparison_shapes[s] for s in self.ids])
        # This channel is diagnostic source support, not a substitute for paint.
        self.support_mask = masks['line'].astype(bool) | masks['curve'].astype(bool) | masks['region'].astype(bool)

    def local(self, bounds, h, *, tiles=False):
        query = box(*bounds)
        indices = list(map(int, self.tree.query(query, predicate='intersects')))
        ids = [self.ids[i] for i in indices]
        result = {'source_ids': ids, 'source_count': len(ids), 'native_query_bbox': list(bounds),
                  'frame_id': self.frame.frame_id, 'observed_in_target_not_projected': self.frame.role == 'TARGET'}
        if tiles:
            size = h*.5
            tiling = {}
            for kind in ('square', 'hex'):
                shapes, tile_ids = [], []
                for ij, center, polygon in tile_geometry(kind, [0., 0.], size, bounds):
                    clipped = polygon.intersection(query)
                    if clipped.area > 1e-7:
                        shapes.append(clipped); tile_ids.append(f'{kind}:{ij[0]}:{ij[1]}')
                hit = set()
                if shapes:
                    _, right = self.tree.query(shapes, predicate='intersects')
                    hit.update(self.ids[int(i)] for i in right)
                tiling[kind] = {'tile_count': len(shapes), 'source_ids': sorted(hit),
                                'equal_area_native_px2': size*size, 'origin_native': [0., 0.]}
            result['tile_lookup'] = tiling
            result['both_tile_shapes_are_dependent_source_indexes'] = True
        return result

    def diagnostic_difference(self, other, comparable, tolerance=2):
        removed, added = support_difference(self.support_mask, other.support_mask, comparable > 0, tolerance)
        return {'native_removed_support_pixels': int(removed.sum()), 'native_added_support_pixels': int(added.sum()),
                'status': 'SOURCE_SUPPORT_DIAGNOSTIC_VISIBILITY_UNVERIFIED',
                'native_only_support_is_not_automatically_a_structural_event': True}


def native_index(frame,source,alignment,roi_polygon):
    from floorplan_change.performance import request_cache,stage
    cache=request_cache()
    key=('native',frame.frame_id,alignment.reference_to_target.matrix.tobytes(),
        alignment.target_to_reference.matrix.tobytes(),np.asarray(roi_polygon).tobytes(),
        alignment.comparable_mask.shape)
    if cache is not None and key in cache:
        with stage('native_geometry_index_cache',hit=True,role=frame.role):return cache[key]
    value=NativeIndex(frame,source,alignment,roi_polygon)
    if cache is not None:cache[key]=value
    return value
