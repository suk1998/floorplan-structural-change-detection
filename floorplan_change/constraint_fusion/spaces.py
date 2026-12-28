"""Recheck original wall faces and portal sides using the existing CTX functions."""
from collections import Counter
from floorplan_change.performance import measured,stage

import copy
import math
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

from floorplan_change.cooperative.context import source_protocol
from floorplan_change.cooperative.common import uid
from floorplan_change.integrated.assets import Understanding, read
from research_tools.ctx_region_projection.legacy import load
from research_tools.final_integration.baseline import subject_roi
from .rules import RULES


def frame_sources(u):
    if getattr(u,'runtime_packet',None) is not None:
        p=u.runtime_packet
        if p['boundary'] is None:return None
        return source_data(p['boundary'],p['raw'],p['cad'],p['pairs'],'CURRENT_UPLOADED_PDF')
    if not u.opening:
        return None
    boundary=read(u.opening['inputs']['prior_boundary'])
    if boundary['frame']['frame_id']!=u.frame.frame_id:
        raise ValueError('Boundary frame mismatch')
    directory=Path(boundary['source_artifacts']['stage1_directory'])
    raw=read(boundary['source_artifacts']['raw_source_file'])
    if raw['frame']['frame_id']!=u.frame.frame_id:
        raise ValueError('Raw source frame mismatch')
    cad=read(directory/'cad_candidates.json')
    pairs=read(directory/'geometric_candidates.json')['pairs']
    return source_data(boundary,raw,cad,pairs,directory)


def source_data(boundary,raw,cad,pairs,directory):
    groups=Counter(r['source_layer_hint'].rsplit('|',1)[0] for r in boundary['records']
        if r['status']=='SELECTED' and '|' in (r.get('source_layer_hint') or ''))
    source_group=groups.most_common(1)[0][0] if groups else ''
    originals={r['canonical_source_id']:r for r in raw['segments']}
    records=[];excluded=[]
    for r in cad['selected']:
        if '|' in r['source_layer'] and r['source_layer'].rsplit('|',1)[0]!=source_group:
            excluded.append({'source_id':r['source_segment_id'],'reason':'DIFFERENT_OBSERVED_DRAWING_SOURCE_GROUP'});continue
        original=originals.get(r['source_segment_id'])
        shape=LineString(r['points_native'])
        if original is None or shape.difference(LineString(original['points']).buffer(.12)).length>.12:
            excluded.append({'source_id':r['source_segment_id'],'reason':'SOURCE_TRACE_NOT_RECOVERED'});continue
        records.append(dict(source_id=r['source_segment_id'],points_native=r['points_native'],
            source_segment_id=r['source_segment_id'],
            stroke_width_native_px=r['stroke_width_native_px'],basis='EXISTING_CAD_WALL_OBSERVATION_WITH_ORIGINAL_TRACE',
            source_layer_hint=r['source_layer'],physical_boundary_confirmed=False))
    # Already selected boundaries retain independent status; do not discard CAD alternatives.
    seen={r['source_id'] for r in records}
    for r in boundary['records']:
        if r['status']=='SELECTED' and r['source_id'] not in seen and ('|' not in (r.get('source_layer_hint') or '') or r['source_layer_hint'].rsplit('|',1)[0]==source_group):
            records.append(dict(r,source_segment_id=r['source_id']));seen.add(r['source_id'])
    return dict(boundary=boundary,raw=raw,originals=originals,records=records,pairs=pairs,
        source_path=str(directory),excluded=excluded,source_group=source_group)


def wall_sections(data, unit):
    """Split saved two-face hypotheses at observed junctions, preserving every source."""
    lines=[LineString(r['points_native']) for r in data['records']]
    tree=STRtree(lines);result=[];rejected=[]
    for pair in data['pairs']:
        a,b=np.asarray(pair['boundaries'],float)
        direction=a[1]-a[0];length=np.linalg.norm(direction)
        if length<1e-8:continue
        axis=direction/length;normal=np.array([-axis[1],axis[0]])
        start=(a[0]+b[0])/2;end=(a[1]+b[1])/2
        thickness=abs(float((b[0]-a[0])@normal))
        polygon=Polygon(pair['polygon']);cuts={0.,float(length)}
        # Noding uses observed intersections/end caps only. No gap completion.
        for j in map(int,tree.query(polygon.buffer(.12),predicate='intersects')):
            line=lines[j];v=np.asarray(line.coords[-1])-line.coords[0]
            if np.linalg.norm(v)<1e-8 or abs(float(v@axis))/np.linalg.norm(v)>.98:continue
            for point in line.intersection(polygon.buffer(.12)).boundary.geoms if line.intersection(polygon.buffer(.12)).geom_type=='MultiLineString' else []:
                cuts.add(float(np.clip((np.asarray(point.coords[0])-start)@axis,0,length)))
            for point in line.coords:
                t=float((np.asarray(point)-start)@axis)
                if .12<t<length-.12:cuts.add(t)
        bounds=sorted(cuts)
        for lo,hi in zip(bounds,bounds[1:]):
            if hi-lo<max(1.,thickness*.25):continue
            faces=[np.array([face[0]+axis*lo,face[0]+axis*hi]) for face in (a,b)]
            covers=[];source_ids=set()
            for face in faces:
                line=LineString(face);segments=[]
                for j in map(int,tree.query(line.buffer(.12),predicate='intersects')):
                    near=lines[j].intersection(line.buffer(.12))
                    if near.length>.12:
                        segments.append(near);source_ids.add(data['records'][j]['source_id'])
                covered=unary_union(segments).buffer(.12).intersection(line).length if segments else 0.
                covers.append(min(1.,covered/line.length))
            record={'wall_id':uid('wall-section',[pair['candidate_id'],lo,hi]),'parent_pair_id':pair['candidate_id'],
                'faces_native':[f.tolist() for f in faces], 'axis':axis.tolist(),'normal':normal.tolist(),
                'axis_native':[(start+axis*lo).tolist(),(start+axis*hi).tolist()],
                'thickness_native_px':thickness,'face_coverage':covers,'source_ids':sorted(source_ids),
                'original_geometry_not_completed':True,'physical_wall_confirmed':False}
            record['polygon_native']=[faces[0][0].tolist(),faces[0][1].tolist(),faces[1][1].tolist(),faces[1][0].tolist()]
            if min(covers)<RULES['wall_face_coverage']:
                record['excluded_reason']='BOTH_ORIGINAL_WALL_FACES_NOT_SUPPORTED';rejected.append(record)
            else:result.append(record)
    # Equivalent saved hypotheses are aliases, not extra physical wall votes.
    unique={}
    for r in result:
        key=tuple(np.round(np.sort(np.asarray(r['polygon_native']),axis=0).ravel(),1))
        if key in unique:unique[key].setdefault('alias_pair_ids',[]).append(r['parent_pair_id'])
        else:unique[key]=r
    return list(unique.values()),rejected


def portal_candidates(u,data):
    lines=[LineString(r['points_native']) for r in data['records']]
    tree=STRtree(lines);accepted=[];all_candidates=[]
    for family in u.opening['opening_families']:
        feasible=[]
        for span in family['spans']:
            shape=LineString(span['endpoints_native']);length=shape.length
            tolerance=length*RULES['endpoint_support_span_fraction']
            supports=[]
            for point in span['endpoints_native']:
                p=Point(point);hits=[]
                for i in map(int,tree.query(p.buffer(tolerance),predicate='intersects')):
                    hits.append(data['records'][i]['source_id'])
                supports.append(sorted(hits))
            # Thick source wall bodies inside a span contradict an opening hypothesis.
            inset=shape.interpolate(length*.15);inset2=shape.interpolate(length*.85)
            inner=LineString([inset,inset2]);crossings=[]
            for i in map(int,tree.query(inner,predicate='intersects')):
                line=lines[i]
                if inner.intersection(line).length>length*RULES['material_overlap_fraction']:
                    crossings.append(data['records'][i]['source_id'])
            candidate={'object_id':span['span_id'],'family_id':family['family_id'],'kind':'RADIAL',
                'span_native':span['endpoints_native'],'native_bbox':list(shape.bounds),'source_ids':sorted(set(sum(supports,[]))),
                'arc_source_ids':family['arc_provenance']['source_primitive_ids'],
                'leaf_source_ids':sorted({sid for leaf in family['observed_leaf_alternatives'] for sid in leaf['provenance']['source_primitive_ids']}),
                'endpoint_support':supports,'crossing_source_ids':crossings,
                'excluded_reasons':([] if all(supports) else ['MISSING_ORIGINAL_ENDPOINT_SUPPORT'])+(['SPAN_OVERLAPS_WALL_FACE'] if crossings else [])}
            candidate['status']='FEASIBLE_GEOMETRY' if not candidate['excluded_reasons'] else 'EXCLUDED_GEOMETRIC_CONTRADICTION'
            all_candidates.append(candidate)
            if candidate['status']=='FEASIBLE_GEOMETRY':feasible.append(candidate)
        if len(feasible)==1:
            feasible[0]['status']='UNIQUE_SOURCE_SUPPORTED_APERTURE';accepted.append(feasible[0])
        elif feasible:
            for row in feasible:row['status']='MULTIPLE_SPAN_ALTERNATIVES_RETAINED'
    return accepted,all_candidates


def lookup(model,point):
    grid=model['grid'];yx=np.floor((np.asarray(point)-grid['origin_native'])/grid['cell_size_native_px']).astype(int)[::-1]
    y,x=yx;mask=model['components']
    return int(mask[y,x]) if 0<=y<mask.shape[0] and 0<=x<mask.shape[1] else 0


def side_query(model,span,offset,material_start_offset=None):
    pts=np.asarray(span,float);axis=pts[1]-pts[0];axis/=max(np.linalg.norm(axis),1e-9);normal=np.array([-axis[1],axis[0]])
    sides=[]
    for sign in (-1,1):
        samples=[]
        for f in RULES['side_station_fractions']:
            mid=pts[0]+(pts[1]-pts[0])*f;cell=model['grid']['cell_size_native_px']
            choices=np.arange(offset,offset+model.get('policy',{}).get('minimum_route_clearance_native_px',0)*3+cell*.5,cell)
            cid=0;clear=False;point=mid+normal*sign*offset
            for distance in choices:
                point=mid+normal*sign*distance;hit=lookup(model,point)
                if not hit:continue
                # Clearance erosion is a query margin, not observed wall material.
                usable=model.get('masks',{}).get('raw_free',model.get('masks',{}).get('usable'))
                clear=True
                if usable is not None:
                    begin=0. if material_start_offset is None else material_start_offset
                    origin=np.asarray(model['grid']['origin_native'])
                    for t in np.linspace(begin,distance,max(2,int((distance-begin)/cell)*2)):
                        xy=np.floor((mid+normal*sign*t-origin)/cell).astype(int)
                        if not(0<=xy[1]<usable.shape[0] and 0<=xy[0]<usable.shape[1] and usable[xy[1],xy[0]]):
                            clear=False;break
                if clear:cid=hit;break
            samples.append({'point_native':point.tolist(),'context_id':cid,'original_material_path_clear':clear})
        counts=Counter(s['context_id'] for s in samples if s['context_id'])
        winner=counts.most_common(1)
        cid=winner[0][0] if winner and winner[0][1]>=RULES['side_min_agreement'] else 0
        sides.append({'context_id':cid,'samples':samples,'space_names':model['contexts'].get(cid,{}).get('space_name_candidates',[])})
    return sides


@measured('ctx_and_object_relations')
def _build_reference(u,local_only=False):
    """Reuse floor/CTX algorithms; supplement inputs only with source-verified observations."""
    data=frame_sources(u)
    if data is None:return u,{'status':'OBSERVATIONS_UNAVAILABLE'},None
    if getattr(u,'runtime_packet',None) is not None and (not u.labels or not any(s['review_candidate'] and s['geometry']['native'].get('radius') for s in u.symbols)):
        return u,{'status':'CTX_UNRESOLVED_MISSING_LABEL_OR_CIRCLE_SCALE'},None
    unit=float(np.median([s['geometry']['native']['radius'] for s in u.symbols if s['review_candidate'] and s['geometry']['native'].get('radius')]))
    walls,wall_rejected=wall_sections(data,unit)
    portals,alternatives=portal_candidates(u,data)
    protocol=source_protocol();env,reuse=load(protocol)
    guards=[{'polygon_native':g['outline_native'][:-1],'source_ids':g['source_ids']} for g in u.opening.get('closed_outline_query_guards',[])]
    domain=box(*subject_roi(u.unified))
    layer={'source_segments':data['records'],'PS_candidates':[], 'guide_classification_groups':[
        {'span_length_native_px':s['span_native_px']} for f in u.opening['opening_families'] for s in f['spans'] if s['status']=='SUPPORTED_SPAN_HYPOTHESIS']}
    _,grid,masks,policy=env['build_floor'](layer,{'previous_PS_records_preserved_reference':[]},domain,guards,
        [s['geometry']['native']['center'] for s in u.labels],protocol['floor_rules'])
    # Reuse saved frame-local window access strokes, including their original source pointers.
    import ast,re
    from research_tools.ctx_region_projection.legacy import functions
    import pymupdf
    nodes=functions(protocol['legacy_geometry_code'])
    more=[copy.deepcopy(nodes[n]) for n in ('transform','raw_edges','curve_polyline','cad_geometry','wall_caps','radial_openings','opening_candidates','window_accesses')]
    from shapely.ops import nearest_points
    env['nearest_points']=nearest_points
    env['re']=re;exec(compile(ast.fix_missing_locations(ast.Module(body=more,type_ignores=[])),'<existing-window-source-query>','exec'),env)
    with pymupdf.open(u._source_pdf) as pdf:
        drawings=pdf[u.frame.page_index].get_drawings()
        windows=env['cad_geometry'](drawings,u.frame.pdf_metadata.page_to_native.matrix,
            domain,u.frame.frame_id,protocol['floor_rules']['window_source_layer_leaf_regex'],data['source_group'])
        doors=env['cad_geometry'](drawings,u.frame.pdf_metadata.page_to_native.matrix,
            domain,u.frame.frame_id,protocol['floor_rules']['door_source_layer_leaf_regex'],data['source_group'])
    caps=env['wall_caps'](data['records'],guards,data['boundary']['modal_stroke_native_px'],protocol['floor_rules'])
    opening_layer=dict(layer,guide_classification_groups=[])
    access=env['opening_candidates'](caps,doors,opening_layer,unit,protocol['floor_rules'],masks['usable'],grid,
        policy['minimum_route_clearance_native_px'],domain)
    portals=[]
    for a in access:
        if 'candidate_node_point_native' not in a or not a.get('span_endpoints_native'):continue
        points=a['span_endpoints_native'];shape=LineString(points)
        portals.append(dict(object_id=uid('aperture',[u.frame.frame_id,a['access_id']]),family_id=a.get('geometric_alternative_group_id',a['access_id']),
            kind='RADIAL' if 'ARC' in a['source_kind'] else 'FACING_CAPS',span_native=points,native_bbox=list(shape.bounds),
            source_ids=sorted(set(a.get('wall_cap_source_ids',[])+a.get('door_source_geometry_ids',[]))),
            arc_source_ids=a.get('door_source_geometry_ids',[]),leaf_source_ids=[],status=a['status'],
            source_kind=a['source_kind'],excluded_reasons=[]))
    if not doors:
        # Layer-free Target PDFs already have saved, source-backed radial families.
        # Reuse their supported spans; do not infer CAD roles from symbol contents.
        family_map={f['family_id']:f for f in u.opening['opening_families']}
        for candidate in alternatives:
            family=family_map[candidate['family_id']]
            if candidate['object_id']==family.get('active_span_id') and not candidate['excluded_reasons']:
                candidate['status']='SAVED_SUPPORTED_SPAN_REVALIDATED';portals.append(candidate)
            elif candidate['status']=='UNIQUE_SOURCE_SUPPORTED_APERTURE':portals.append(candidate)
    if local_only:
        return dict(grid=grid,masks=masks,data=data,walls=walls,portals=portals,opening_alternatives=alternatives,
            window_sources=windows,door_sources=doors,access_candidates=access,env=env,policy=policy,
            unit=unit,full_CTX_generated=False)
    symbols=[{'observation_id':s['observation_id'],'kind':s['kind'],'candidate':s['candidate'],'review_candidate':s['review_candidate'],
        'center':s['geometry']['native']['center'],'radius':s['geometry']['native'].get('radius'),'marker':s['visualization_marker'],'category':None} for s in u.symbols]
    opening=[{'access_id':p['object_id'],'span_endpoints_native':p['span_native'],'candidate_node_point_native':np.mean(p['span_native'],axis=0).tolist(),
        'source_point_native':np.mean(p['span_native'],axis=0).tolist(),'source_kind':'REVALIDATED_ORIGINAL_APERTURE','status':p['status'],
        'source_geometry_ids':p['source_ids']+p['arc_source_ids']+p['leaf_source_ids'],'node_id':None,'incident_edge_ids':[]} for p in portals]
    result=env['ctx_components_only']({'floor_policy':policy,'opening_candidates':opening,'edges':[]},layer,symbols,grid,
        {'usable':masks['usable']},protocol['ctx_rules'],{'windows':windows})
    components,contexts=result['components'],result['contexts']
    for s in u.labels:
        for cid,_,_ in env['components_at_label'](s['geometry']['native']['center'],components,grid,unit):
            contexts[cid]['space_name_candidates'].append(s['candidate']);contexts[cid]['space_observation_ids'].append(s['observation_id'])
    model=dict(grid=grid,components=components,contexts=contexts,masks=masks,data=data,walls=walls,portals=portals,
        opening_alternatives=alternatives,window_sources=windows,door_sources=doors,access_candidates=access,env=env,policy=policy,unit=unit)
    # A component reaching the analysis limit is not an enclosed space observation.
    edge=masks['inside'] & ~ndimage.binary_erosion(masks['inside'])
    invalid={int(v) for v in np.unique(components[edge]) if v}
    for cid,c in contexts.items():
        c['quality_reasons']=['REACHES_ANALYSIS_LIMIT'] if cid in invalid else []
    for p in portals:
        p['sides']=side_query(model,p['span_native'],max(policy['minimum_route_clearance_native_px']+grid['cell_size_native_px']*2,unit*.5))
        cids=[s['context_id'] for s in p['sides']]
        if cids[0] and cids[0]==cids[1] and len(contexts[cids[0]]['space_name_candidates'])>1:
            invalid.add(cids[0]);contexts[cids[0]]['quality_reasons'].append('BYPASS_OF_SOURCE_SUPPORTED_PORTAL_QUERY_CUT')
    for cid,c in contexts.items():c['usable_for_hard_constraint']=cid not in invalid
    model['invalid_context_ids']=invalid
    for p in portals:
        p['reliable_sides']=all(s['context_id'] and s['context_id'] not in invalid for s in p['sides'])
        p['relation']='DIRECT_APERTURE_CONNECTION' if p['reliable_sides'] and p['sides'][0]['context_id']!=p['sides'][1]['context_id'] else 'LOCAL_RELATION_UNRESOLVED'
    for w in walls:
        w['sides']=side_query(model,w['axis_native'],w['thickness_native_px']/2+policy['minimum_route_clearance_native_px']+grid['cell_size_native_px']*2,
            material_start_offset=w['thickness_native_px']/2+grid['cell_size_native_px'])
        ids=[s['context_id'] for s in w['sides']]
        w['relation']='SHARED_BOUNDARY_ADJACENCY' if all(ids) and ids[0]!=ids[1] and not set(ids)&invalid else 'BOUNDARY_SIDES_UNRESOLVED'
        w['passability_asserted']=False
    old_count=len(u.contexts);old_names=[c['space_name_candidates'] for c in u.contexts.values() if c['space_name_candidates']]
    u.components,u.contexts,u.grid=components,contexts,grid
    u._constraint_model=model
    # Existing spatial query code receives only valid component names as evidence.
    u._invalid_context_ids=invalid
    record_objects(u,model)
    record=dict(status='SOURCE_REVALIDATED_CTX',old_context_count=old_count,old_named_contexts=old_names,
        context_count=len(contexts),contexts=list(contexts.values()),invalid_context_ids=sorted(invalid),
        original_boundary_selected_count=sum(r['status']=='SELECTED' for r in data['boundary']['records']),
        verified_original_boundary_inputs=len(data['records']),supported_apertures=portals,aperture_alternatives=alternatives,
        wall_sections=walls,excluded_wall_sections=wall_rejected,excluded_sources=data['excluded'],
        source_directory=data['source_path'],legacy_reuse={k:v for k,v in reuse.items() if k!='executed_slice_source'},
        no_new_physical_walls=True,portal_cuts_are_query_only=True,route_generated=False,target_full_CTX_generated=False)
    return u,record,model


def build_reference(u,local_only=False):
    from floorplan_change.performance import optimized,stage
    import hashlib
    packet=getattr(u,'runtime_packet',None)
    from floorplan_change.runtime_observations import observation_revision
    key=(u.frame.frame_id,observation_revision())
    excluded={'frame','runtime_packet','_source_pdf','_shapes','_tree','performance_profile'}
    memo={id(u.frame):u.frame}
    if packet is not None:
        memo[id(packet)]=packet
        for name in ('unified','opening','boundary','raw','cad','pairs'):
            if packet.get(name) is not None:memo[id(packet[name])]=packet[name]
    saved=packet.get('_reference_ctx_cache') if packet is not None else None
    for fields in (vars(u),saved['fields'] if saved else {}):
        env=fields.get('_constraint_model',{}).get('env')
        if env is not None:memo[id(env)]=env
    if optimized() and not local_only and saved is not None and saved['key']==key:
        with stage('ctx_and_object_relations_cache',hit=True,role=u.frame.role):
            u.__dict__.update(copy.deepcopy(saved['fields'],memo))
            u._shapes=[o['_shape'] for o in u.objects];u._tree=STRtree(u._shapes)
            return u,copy.deepcopy(saved['record']),u._constraint_model
    result=_build_reference(u,local_only)
    if optimized() and not local_only and packet is not None and isinstance(result,tuple) and result[2] is not None:
        if result[2].get('env') is not None:memo[id(result[2]['env'])]=result[2]['env']
        packet['_reference_ctx_cache']=dict(key=key,fields=copy.deepcopy({k:v for k,v in vars(u).items() if k not in excluded},memo),record=copy.deepcopy(result[1]))
    return result


def record_objects(u,model):
    """Direct sides belong to the actual aperture, never its nearby label."""
    objects=[]
    for portal in model['portals']:
        obj=dict(portal,role='DOOR_CANDIDATE',context_ids=sorted({s['context_id'] for s in portal.get('sides',[]) if s['context_id']}),
            code_candidates=[],_shape=LineString(portal['span_native']),two_sided=portal.get('relation')=='DIRECT_APERTURE_CONNECTION',
            source_basis='ORIGINAL_ARC_OR_FACING_CAP_APERTURE_WITH_DIRECT_SIDE_QUERY')
        obj['names']=u.names(obj['context_ids']);objects.append(obj)
    env=model['env'];symbols=[{'observation_id':s['observation_id'],'candidate':s['candidate'],
        'marker':s['visualization_marker'],'center':s['geometry']['native']['center'],
        'radius':s['geometry']['native']['radius']} for s in u.symbols if s['review_candidate'] and s['geometry']['native'].get('radius')]
    _,components=env['window_accesses'](model['window_sources'],symbols,model['masks']['usable'],model['grid'],
        model['data']['boundary']['modal_stroke_native_px'],model['policy']['minimum_route_clearance_native_px'],source_protocol()['floor_rules'])
    for component in components:
        shape=component['geometry'];axis=component['axis'];normal=component['normal'];points=[]
        for g in model['window_sources']:
            if g['source_geometry_id'] in component['source_geometry_ids']:points+=g['polyline_native']
        projection=np.asarray(points)@axis;low,high=component['normal_range'];middle=(low+high)/2
        span=[(axis*float(projection.min())+normal*middle).tolist(),(axis*float(projection.max())+normal*middle).tolist()]
        sides=side_query(model,span,(high-low)/2+model['policy']['minimum_route_clearance_native_px']+model['grid']['cell_size_native_px']*2,
            material_start_offset=(high-low)/2+model['grid']['cell_size_native_px']) if 'contexts' in model else []
        cids=sorted({s['context_id'] for s in sides if s['context_id'] and s['context_id'] not in model['invalid_context_ids']})
        obj=dict(object_id=uid('window-component',[u.frame.frame_id,component['source_geometry_ids']]),family_id=component['component_id'],
            role='WINDOW_CANDIDATE',kind='PARALLEL_FRAME',source_ids=component['source_geometry_ids'],
            native_bbox=list(shape.bounds),span_native=span,axis=axis.tolist(),sides=sides,context_ids=cids,names=u.names(cids),
            _shape=shape,code_candidates=[],source_basis='FINITE_ORIGINAL_WINDOW_COMPONENT_AND_BOUNDARY_SIDE_CONTACT',two_sided=False)
        objects.append(obj)
    u.objects=[o for o in u.objects if o['role'] not in ('DOOR_CANDIDATE','WINDOW_CANDIDATE')]+objects
    model['objects']=objects
    if getattr(u,'runtime_packet',None) is not None:
        u.composition_metadata={'status':'CURRENT_PDF_SOURCE_COMPOSITIONS','candidates':len(objects),
            'roles':dict(Counter(o['role'] for o in objects)),'saved_compositions_loaded':False}
    u.direct,u.groups=[],[];u._build_relations()
    u._shapes=[o['_shape'] for o in u.objects];u._tree=STRtree(u._shapes)


@measured('target_local_relations')
def target_model(u):
    model=build_reference(u,local_only=True)
    if model is None or isinstance(model,tuple):return None
    record_objects(u,model)
    cell=model['grid']['cell_size_native_px'];origin=np.array(model['grid']['origin_native'])
    # Rasterized source barriers are global observations; connected components are local only.
    blocked=np.zeros(model['masks']['usable'].shape,np.uint8)
    for g in model['window_sources']:
        pts=np.rint((np.asarray(g['polyline_native'])-origin)/cell-.5).astype(np.int32)
        cv2.polylines(blocked,[pts],False,1,3)
    for p in model['portals']:
        pts=np.rint((np.asarray(p['span_native'])-origin)/cell-.5).astype(np.int32)
        cv2.line(blocked,tuple(pts[0]),tuple(pts[1]),1,3)
    free=model['masks']['usable'] & ~blocked.astype(bool)
    queries=[]
    for obj in model['objects']:
        b=np.asarray(obj['native_bbox']);pad=model['unit']*8
        lo=np.maximum(0,np.floor((b[:2]-pad-origin)/cell).astype(int));hi=np.minimum(np.array(free.shape[::-1]),np.ceil((b[2:]+pad-origin)/cell).astype(int))
        if np.any(lo>=hi):continue
        crop=free[lo[1]:hi[1],lo[0]:hi[0]];components,_=ndimage.label(crop)
        local=dict(grid=dict(origin_native=(origin+lo*cell).tolist(),cell_size_native_px=cell),components=components,contexts={},
            masks={'usable':model['masks']['usable'][lo[1]:hi[1],lo[0]:hi[0]],
                'raw_free':model['masks']['raw_free'][lo[1]:hi[1],lo[0]:hi[0]]},policy=model['policy'])
        sides=side_query(local,obj['span_native'],model['policy']['minimum_route_clearance_native_px']+cell*2)
        border=set(map(int,np.r_[components[0],components[-1],components[:,0],components[:,-1]]))
        for s in sides:
            cid=s['context_id'];s['space_names']=[];s['space_observation_ids']=[]
            for label in u.labels:
                if cid and lookup(local,label['geometry']['native']['center'])==cid:
                    s['space_names'].append(label['candidate']);s['space_observation_ids'].append(label['observation_id'])
            s['complete_local_context']=bool(cid and cid not in border)
        obj['local_target_sides']=sides
        queries.append(dict(object_id=obj['object_id'],sides=sides,query_bbox_native=[*(origin+lo*cell),*(origin+hi*cell)],
            target_observations_independent_of_reference=True,full_target_CTX_generated=False))
    model['local_queries']=queries
    return model


class ReliableUnderstanding(Understanding):
    def lookup(self,point):
        cid=super().lookup(point)
        return None if cid in getattr(self,'_invalid_context_ids',set()) else cid

    def context_for_bbox(self,bbox):
        return [cid for cid in super().context_for_bbox(bbox) if cid not in getattr(self,'_invalid_context_ids',set())]

    def names(self,cids):
        good=[cid for cid in cids if cid not in getattr(self,'_invalid_context_ids',set())]
        return super().names(good)


def understand_reference(frame,source):
    u=ReliableUnderstanding(frame);u._source_pdf=str(source)
    if u.unified and u.opening:
        try:build_reference(u)
        except Exception as exc:
            if getattr(u,'runtime_packet',None) is None:raise
            u.runtime_packet['errors'].append(dict(stage='CTX_SOURCE_REVALIDATION',type=type(exc).__name__,error=str(exc)))
    return u
