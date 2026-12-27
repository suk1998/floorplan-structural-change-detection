"""Reuse the existing CTX function slice on frame-local saved observations."""
import ast
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pymupdf
from shapely.geometry import LineString, box, mapping

from floorplan_change.integrated.assets import ROOT, Understanding, read
from research_tools.ctx_region_projection.legacy import load, functions
from .common import uid


def source_protocol():
    from floorplan_change.runtime_observations.registry import current
    if current() is not None:
        from floorplan_change.runtime_observations import protocol
        return protocol()
    return read(ROOT/'comparison_validation/ctx_region_projection_v1/run_01/protocol.json')


def ensure_context(u,source,roi_bounds):
    if u.frame.role!='REFERENCE':raise ValueError('Only Reference CTX may be generated here.')
    if u.components is not None:
        return {'status':'EXISTING_CTX_REUSED','context_count':len(u.contexts),'path':str(u.ctx_path)}
    if not u.opening or not u.labels:
        return {'status':'CTX_UNAVAILABLE_NO_SAVED_OBSERVATIONS','context_count':0}
    boundary_path=Path(u.opening['inputs']['prior_boundary'])
    boundary=read(boundary_path)
    if boundary['frame']['frame_id']!=u.frame.frame_id:raise ValueError('CTX boundary frame mismatch')
    p=source_protocol();env,legacy=load(p)
    # Load the original CAD observation adapters unchanged as well.
    nodes=functions(p['legacy_geometry_code'])
    extra=[copy.deepcopy(nodes[n]) for n in ('transform','raw_edges','curve_polyline','cad_geometry')]
    env['re']=re
    exec(compile(ast.fix_missing_locations(ast.Module(body=extra,type_ignores=[])),'<existing-cad-adapters>','exec'),env)
    selected=[r for r in boundary['records'] if r['status']=='SELECTED']
    spans=[s for f in u.opening['opening_families'] for s in f['spans'] if s['span_id']==f.get('active_span_id')]
    guards=[{'polygon_native':g['outline_native'][:-1],'source_ids':g['source_ids']} for g in u.opening['closed_outline_query_guards']]
    layer={'source_segments':selected,'PS_candidates':[],
           'guide_classification_groups':[{'span_length_native_px':s['span_native_px']} for s in spans]}
    domain=box(*roi_bounds)
    _,grid,masks,policy=env['build_floor'](layer,{'previous_PS_records_preserved_reference':[]},domain,guards,
        [s['geometry']['native']['center'] for s in u.labels],p['floor_rules'])
    prefixes=[(r.get('source_layer_hint') or '').rsplit('|',1)[0] for r in selected if '|' in (r.get('source_layer_hint') or '')]
    source_group=Counter(prefixes).most_common(1)[0][0] if prefixes else ''
    with pymupdf.open(source) as doc:
        windows=env['cad_geometry'](doc[u.frame.page_index].get_drawings(),u.frame.pdf_metadata.page_to_native.matrix,
            domain,u.frame.frame_id,p['floor_rules']['window_source_layer_leaf_regex'],source_group)
    symbols=[{'observation_id':s['observation_id'],'kind':s['kind'],'candidate':s['candidate'],
        'review_candidate':s['review_candidate'],'center':s['geometry']['native']['center'],
        'radius':s['geometry']['native'].get('radius'),'marker':s['visualization_marker'],'category':None}
        for s in u.symbols]
    active=[{'access_id':s['span_id'],'span_endpoints_native':s['endpoints_native'],
        'source_point_native':s['midpoint_native'],'candidate_node_point_native':s['midpoint_native'],
        'source_kind':'EXISTING_SAVED_RADIAL_SPAN','status':s['status'],'source_geometry_ids':[],
        'node_id':None,'incident_edge_ids':[]} for s in spans]
    result=env['ctx_components_only']({'floor_policy':policy,'opening_candidates':active,'edges':[]},
        {'guide_classification_groups':[]},symbols,grid,{'usable':masks['usable']},p['ctx_rules'],{'windows':windows})
    components=result['components'];contexts=result['contexts']
    radii=[s['radius'] for s in symbols if s['review_candidate'] and s.get('radius')]
    snap=float(np.median(radii))*p['ctx_rules']['label_local_snap_max_median_code_radii']
    label_rows=[]
    for s in symbols:
        if s['kind']!='SPACE_NAME' or not s['review_candidate']:continue
        hits=env['components_at_label'](s['center'],components,grid,snap)
        for cid,yx,delta in hits:
            contexts[cid]['space_observation_ids'].append(s['observation_id'])
            contexts[cid]['space_markers'].append(s['marker'])
            contexts[cid]['space_name_candidates'].append(s['candidate'])
        label_rows.append({'observation_id':s['observation_id'],'name':s['candidate'],
            'context_ids':[int(cid) for cid,_,_ in hits],'ties_retained':len(hits)>1})
    u.components,u.grid,u.contexts=components,grid,contexts
    env.update(components=components,usable=masks['usable'],grid=grid,cell=grid['cell_size_native_px'],
        clearance=policy['minimum_route_clearance_native_px'],rules=p['ctx_rules'])
    portals=[]
    for s in spans:
        pts=np.asarray(s['endpoints_native']);axis=pts[1]-pts[0];axis/=np.linalg.norm(axis)
        normal=np.array([-axis[1],axis[0]]);mid=pts.mean(axis=0)
        sides=[env['probe'](mid,normal,sign) for sign in (-1,1)]
        cids=sorted({int(v[0]) for v in sides if v is not None})
        ids=sorted({v['source_id'] for end in s['end_support'] for v in end})
        shape=LineString(s['endpoints_native'])
        family=next(f for f in u.opening['opening_families'] if s in f['spans'])
        codes=[{'observation_id':r['symbol_observation_id'],'code':r['symbol_candidate'],
                'local_geometric_preference':True} for r in u.opening['code_context_relations'] if r.get('family_id')==family['family_id']]
        obj={'object_id':s['span_id'],'role':'DOOR_CANDIDATE','source_ids':ids,'context_ids':cids,
            'names':u.names(cids),'native_bbox':list(shape.bounds),'_shape':shape,'span_native':s['endpoints_native'],
            'two_sided':len(cids)==2 and all(v is not None for v in sides),'code_candidates':codes,
            'source_basis':'REUSED_CTX_PROBE_ON_SAVED_OPENING_NO_ENTRANCE_ROUTE'}
        u.objects.append(obj)
        portals.append({k:v for k,v in obj.items() if not k.startswith('_')})
    u.direct,u.groups=[],[];u._build_relations()
    from shapely.strtree import STRtree
    u._shapes=[o['_shape'] for o in u.objects];u._tree=STRtree(u._shapes)
    record={'status':'EXISTING_CTX_FUNCTIONS_GENERATED','frame_id':u.frame.frame_id,
        'context_count':len(contexts),'named_contexts':sum(bool(c['space_name_candidates']) for c in contexts.values()),
        'label_rows':label_rows,'portal_rows':portals,'legacy_reuse':legacy,
        'rules':{'ctx':p['ctx_rules'],'floor':p['floor_rules']},'boundary_source':str(boundary_path),
        'boundary_sha256':hashlib.sha256(boundary_path.read_bytes()).hexdigest(),
        'guards':len(guards),'selected_boundary_segments':len(selected),'window_source_segments':len(windows),
        'source_group_selected_from_observed_segments':source_group,'roi_native':list(roi_bounds),
        'CTX_is_conditional_query_layer':True,'route_generated':False,'target_CTX_generated':False,
        'exact_room_segmentation_confirmed':False,'PS_not_available_no_new_exclusion':True}
    record['legacy_code_sha256']={key:hashlib.sha256(Path(p[key]).read_bytes()).hexdigest()
                                  for key in ('legacy_geometry_code','legacy_ctx_code','existing_interface_code')}
    key=uid('ctx',[u.frame.frame_id,roi_bounds,record['boundary_sha256'],record['legacy_code_sha256'],record['rules']]).replace(':','_')
    cache=ROOT/'comparison_validation/cooperative_change_detection_v1/ctx_cache'/key
    if not cache.exists():
        cache.mkdir(parents=True)
        np.savez_compressed(cache/'contexts.npz',components=components)
        (cache/'grid.json').write_text(json.dumps(grid),encoding='utf-8')
        (cache/'generation.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    u.ctx_path=cache
    return record
