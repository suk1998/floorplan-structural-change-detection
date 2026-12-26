"""Frame-local source compositions and symbol anchors, without code-based identity."""
from collections import Counter

import numpy as np
from shapely.geometry import LineString, Point, box
from shapely.ops import unary_union

from floorplan_change.integrated.assets import Understanding, opening_for_frame, map_for_frame, read
from floorplan_change.integrated.native import NativeIndex
from .common import center,project_bbox,transform,union_bounds


def resolve_parts(index,source_ids,role):
    parts=[]
    for sid in sorted(set(source_ids)):
        base=sid.split(':edge:')[0]
        geom=index.native_shapes.get(base)
        if geom is None:continue
        observation=index.observations[base]
        parts.append({'source_id':sid,'native_primitive_id':base,'role':role,
            'resolution':'EXACT_PRIMITIVE' if ':edge:' not in sid or observation['primitive_type']=='l' else 'PRIMITIVE_CONTAINS_EDGE_ALTERNATIVE',
            'native_segments':observation['native_clipped_segments'],'_shape':geom})
    return parts


def build_anchors(frame,index,understanding=None):
    unified,_=map_for_frame(frame)
    opening=opening_for_frame(frame)
    symbols=[s for s in (unified or {}).get('observations',[]) if s['review_candidate']]
    families={f['family_id']:f for f in opening['opening_families']} if opening else {}
    code_rows=opening['code_context_relations'] if opening else []
    anchors=[]
    for s in symbols:
        parts,types,spans,compositions=[],set(),[],[]
        for relation in code_rows:
            if relation['symbol_observation_id']!=s['observation_id']:continue
            if relation.get('family_id') in families:
                family=families[relation['family_id']]
                types.add('RADIAL_ARC_LEAF')
                parts+=resolve_parts(index,family['arc_provenance']['source_primitive_ids'],'ARC')
                for leaf in family['observed_leaf_alternatives']:
                    parts+=resolve_parts(index,leaf['provenance']['source_primitive_ids'],'LEAF_BOUNDARY_ALTERNATIVE')
                spans+=family['spans']
                compositions.append({'source_id':family['family_id'],'kind':'SAVED_RADIAL_FAMILY','status':family['span_status']})
            for pattern in relation.get('pattern_alternatives',[]):
                types.add('PARALLEL_ASSEMBLY')
                parts+=resolve_parts(index,pattern['source_primitive_ids'],'PARALLEL_PART_ALTERNATIVE')
                compositions.append({'source_id':pattern['composite_pattern_id'],'kind':'SAVED_PARALLEL_COMPOSITION',
                                     'source_pointer':pattern['source_pointer']})
        unique={ (p['source_id'],p['role']):p for p in parts }
        parts=list(unique.values())
        shape=unary_union([p['_shape'] for p in parts])
        context_ids=set()
        if understanding:
            for obj in understanding.objects:
                if obj['role']=='COMPOSITION_ALTERNATIVE':continue
                if any(c['observation_id']==s['observation_id'] and c.get('local_geometric_preference') for c in obj['code_candidates']):
                    context_ids.update(obj['context_ids'])
            if s['kind']=='SPACE_NAME':context_ids.update(understanding.context_for_bbox(s['geometry']['native']['bbox']))
        geometry=s['geometry']['native']
        anchors.append({'anchor_id':s['observation_id'],'kind':s['kind'],'reading':s['candidate'],
            'reading_status':s['status'],'marker':s['visualization_marker'],'frame_id':frame.frame_id,
            'bbox':geometry['bbox'],'center':geometry['center'],'radius':geometry.get('radius'),
            'object_source_bbox':list(shape.bounds) if not shape.is_empty else None,
            'composition_types':sorted(types),'composition_candidates':compositions,'parts':parts,'_shape':shape,
            'spans':spans,'reference_context_ids':sorted(context_ids),
            'space_names':understanding.names(context_ids) if understanding else [],
            'physical_object_identity_confirmed':False})
    return anchors


def public_anchor(anchor):
    return {k:([{x:y for x,y in p.items() if not x.startswith('_')} for p in v] if k=='parts' else v)
            for k,v in anchor.items() if not k.startswith('_')}


def target_context_query(anchor,u,matrix_t2r,target_symbols):
    points=[anchor['center']]
    if not anchor['_shape'].is_empty:
        b=anchor['object_source_bbox'];points += [list(center(b))]
        for span in anchor['spans']:
            points+=span['side_points_native']
    p=transform(points,matrix_t2r)
    ids=sorted({u.lookup(point) for point in p}-{None,0})
    label_rows=[]
    for s in target_symbols:
        if s['kind']!='SPACE_NAME':continue
        projected=transform([s['center']],matrix_t2r)[0]
        cid=u.lookup(projected)
        if cid in ids:label_rows.append({'observation_id':s['anchor_id'],'reading':s['reading'],'reference_query_context_id':cid})
    return {'context_ids':ids,'observed_target_space_labels':label_rows,
            'status':'REFERENCE_CTX_QUERY_WITH_TARGET_LOCAL_OBSERVATIONS_NOT_TARGET_ROOM_SEGMENTATION',
            'space_membership_confirmed':False}
