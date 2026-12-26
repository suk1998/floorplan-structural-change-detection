"""Monotonic observed-contact constraints and global assignment with explicit nulls."""
from collections import defaultdict
import copy

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, unary_union
from shapely.strtree import STRtree

from floorplan_change.cooperative.common import uid
from floorplan_change.cooperative.observations import resolve_parts
from .spaces import lookup
from .rules import RULES

def augment_saved_objects(u,model,anchors,index):
    if not model:return
    seen={o['object_id'] for o in model['objects']}
    for a in anchors:
        for composition in a['composition_candidates']:
            if composition['kind']!='SAVED_PARALLEL_COMPOSITION':continue
            oid=composition['source_id']
            if oid in seen:continue
            source_ids=[sid for relation in u.opening['code_context_relations'] for pattern in relation.get('pattern_alternatives',[])
                if pattern['composite_pattern_id']==oid for sid in pattern['source_primitive_ids']]
            parts=resolve_parts(index,source_ids,'PARALLEL_PART_ALTERNATIVE')
            shape=unary_union([p['_shape'] for p in parts])
            if shape.is_empty:continue
            b=shape.bounds;axis=0 if b[2]-b[0]>=b[3]-b[1] else 1
            span=[[b[0],(b[1]+b[3])/2],[b[2],(b[1]+b[3])/2]] if axis==0 else [[(b[0]+b[2])/2,b[1]],[(b[0]+b[2])/2,b[3]]]
            obj=dict(object_id=oid,family_id=oid,role='WINDOW_CANDIDATE',kind='SAVED_PARALLEL_FRAME_ROLE_UNRESOLVED',
                source_ids=sorted({p['source_id'] for p in parts}),native_bbox=list(b),span_native=span,
                sides=[],context_ids=[],names=[],_shape=shape,code_candidates=[],two_sided=False,
                source_basis='EXISTING_SAVED_PARALLEL_COMPOSITION_NO_CAD_LAYER_REQUIRED')
            model['objects'].append(obj);u.objects.append(obj);seen.add(oid)
    # Missing saved 2r support is a query limitation, not absence of a window/door.
    # Reuse the existing 4r vector motif parser and equal-area tile source lookup.
    from floorplan_change.symbol_guided_geometry import line_relations
    wall_ids={r['source_id'].split(':edge:')[0] for r in model['data']['records']}
    queries=[]
    for anchor in anchors:
        if anchor['kind']!='CIRCULAR_CODE' or anchor['composition_candidates']:continue
        radius=anchor['radius'];x,y=anchor['center'];scope=[x-4*radius,y-4*radius,x+4*radius,y+4*radius]
        query=index.local(scope,u.h,tiles=True);lines=[];sources={}
        for sid in query['source_ids']:
            if sid in wall_ids:continue
            row=index.observations[sid]
            for edge,segment in enumerate(row['native_clipped_segments']):
                points=np.asarray(segment,float);v=points[-1]-points[0];length=np.linalg.norm(v)
                if length<radius:continue
                lid=sid+':observed-segment:'+str(edge)
                lines.append(dict(id=lid,points=points.tolist(),length_native_px=float(length),
                    direction_degrees_mod_180=float(np.degrees(np.arctan2(v[1],v[0]))%180)))
                sources[lid]=sid
        relation=line_relations(lines,anchor['center'],4*radius,radius)
        query['symbol_id']=anchor['anchor_id'];query['motifs']=relation;query['new_detector_used']=False;queries.append(query)
        for bundle in relation['parallel_bundles']:
            ids=sorted({sources[lid] for lid in bundle});oid=uid('source-parallel-bundle',ids)
            if oid in seen:continue
            parts=resolve_parts(index,ids,'PARALLEL_SOURCE_BUNDLE_ALTERNATIVE');shape=unary_union([p['_shape'] for p in parts])
            if shape.is_empty:continue
            b=shape.bounds
            span=[[b[0],(b[1]+b[3])/2],[b[2],(b[1]+b[3])/2]] if b[2]-b[0]>=b[3]-b[1] else [[(b[0]+b[2])/2,b[1]],[(b[0]+b[2])/2,b[3]]]
            obj=dict(object_id=oid,family_id=oid,role='WINDOW_CANDIDATE',kind='PARALLEL_BUNDLE_ROLE_UNRESOLVED',
                source_ids=ids,native_bbox=list(b),span_native=span,sides=[],context_ids=[],names=[],_shape=shape,code_candidates=[],two_sided=False,
                source_basis='REUSED_4R_LINE_RELATIONS_ON_TILE_QUERIED_ORIGINALS',physical_role_confirmed=False)
            model['objects'].append(obj);u.objects.append(obj);seen.add(oid)
    model['local_recovery_queries']=queries


def solve(cost):
    if cost.shape[0]==0:return {},0.
    rr,cc=linear_sum_assignment(cost)
    return dict(zip(map(int,rr),map(int,cc))),float(cost[rr,cc].sum())


def assign_objects(anchors,u,index,model,*,enabled=True):
    symbols=[a for a in anchors if a['kind']=='CIRCULAR_CODE'];objects=model['objects'] if model else []
    unit=model['unit'] if model else u.h;n,m=len(symbols),len(objects)
    rows=[];allowed={};large=1e6
    walls=[Polygon(w['polygon_native']) for w in model['walls']] if model else []
    walltree=STRtree(walls)
    for i,symbol in enumerate(symbols):
        center=Point(symbol['center']);radius=symbol.get('radius') or unit
        for j,obj in enumerate(objects):
            shape=obj['_shape'];distance=shape.distance(center)
            if distance>radius*RULES['symbol_object_search_radii']:continue
            closest=nearest_points(center,shape)[1];connector=LineString([center,closest]);conflicts=[]
            if model and enabled:
                for k in map(int,walltree.query(connector,predicate='intersects')):
                    # Contact with its own frame/wall end is expected; crossing another wall is not.
                    if walls[k].distance(shape)<=radius*.5:continue
                    if connector.intersection(walls[k]).length>model['grid']['cell_size_native_px']:
                        conflicts.append(model['walls'][k]['wall_id'])
            reasons=['SYMBOL_TO_OBJECT_CROSSES_OTHER_ORIGINAL_WALL_BODY'] if conflicts else []
            if obj['role']=='DOOR_CANDIDATE' and obj.get('excluded_reasons'):reasons+=obj['excluded_reasons']
            cost=distance/(radius*RULES['symbol_object_search_radii'])
            # Saved source composition support improves ranking without a code/type rule.
            member_ids=set(obj.get('arc_source_ids',[])+obj.get('leaf_source_ids',[])+obj['source_ids'])
            symbol_ids={p['native_primitive_id'] for p in symbol['parts']}
            shared=bool({s.split(':edge:')[0] for s in member_ids}&symbol_ids)
            if shared:cost*=.75
            elif symbol_ids:cost+=.4
            row={'candidate_id':uid('symbol-object',[symbol['anchor_id'],obj['object_id']]),'symbol_id':symbol['anchor_id'],
                'object_id':obj['object_id'],'distance_native_px':distance,'cost':float(cost),'excluded_reasons':reasons,
                'crossed_wall_ids':conflicts,'root_evidence_ids':sorted({symbol['anchor_id']}|member_ids),
                'same_source_independent_vote_count':0,'initial_status':'EXCLUDED' if enabled and reasons else 'FEASIBLE'}
            rows.append(row)
            if not (enabled and reasons):allowed[i,j]=row
    matrix=np.full((n,m+n),large)
    for (i,j),row in allowed.items():matrix[i,j]=row['cost']
    for i in range(n):matrix[i,m+i]=RULES['assignment_unmatched_cost']
    rounds=[];locked={};decisions={};excluded=[]
    while True:
        assignment,total=solve(matrix);new=[]
        for i,j in assignment.items():
            if j>=m or matrix[i,j]>=RULES['assignment_unmatched_cost']:continue
            trial=matrix.copy();trial[i,j]=large
            _,alternative=solve(trial);margin=alternative-total
            decisions[i]=(j,float(margin))
            if margin>=RULES['assignment_global_margin'] and i not in locked:new.append((i,j))
        changes=0
        for i,j in new:
            locked[i]=j
            # An established exclusive assignment removes incompatible capacity uses.
            for ii in range(n):
                if ii!=i and matrix[ii,j]<large:
                    row=allowed[ii,j];excluded.append({'candidate_id':row['candidate_id'],'round':len(rounds),
                        'reason':'EXCLUSIVE_OBJECT_ASSIGNED_BY_UNIQUE_GLOBAL_SOLUTION','parent_candidate_id':allowed[i,j]['candidate_id'],
                        'independent_new_evidence':False})
                    matrix[ii,j]=large;changes+=1
            for jj in range(m):
                if jj!=j and matrix[i,jj]<large:
                    row=allowed[i,jj];excluded.append({'candidate_id':row['candidate_id'],'round':len(rounds),
                        'reason':'UNIQUE_GLOBAL_SYMBOL_ASSIGNMENT','parent_candidate_id':allowed[i,j]['candidate_id'],
                        'independent_new_evidence':False})
                    matrix[i,jj]=large;changes+=1
        rounds.append({'round':len(rounds),'feasible_edges':int((matrix[:,:m]<large).sum()),'new_locked_assignments':len(new),
            'removed_edges':changes,'solution_cost':total,'new_independent_evidence_count':0})
        if not changes:break
        assert len(rounds)<=len(rows)+1
    bindings=[]
    for i,symbol in enumerate(symbols):
        j,margin=decisions.get(i,(None,0.))
        accepted=j is not None and i in locked
        status='UNIQUE_GLOBAL_OBJECT_CANDIDATE' if accepted else 'MULTIPLE_OR_UNMATCHED_OBJECT_CANDIDATES'
        feasible=[row['candidate_id'] for (ii,jj),row in allowed.items() if ii==i and matrix[ii,jj]<large]
        bind={'symbol_id':symbol['anchor_id'],'status':status,'object_id':objects[j]['object_id'] if accepted else None,
            'global_margin':margin,'remaining_candidate_ids':feasible,'physical_identity_confirmed':False}
        bindings.append(bind);symbol['constraint_binding']=bind
        if not enabled:continue
        symbol['parts']=[];symbol['_shape']=LineString();symbol['spans']=[];symbol['reference_context_ids']=[];symbol['space_names']=[]
        if accepted:
            obj=objects[j];ids=obj['source_ids']+obj.get('arc_source_ids',[])+obj.get('leaf_source_ids',[])
            symbol['parts']=resolve_parts(index,ids,'SOURCE_CONSTRAINED_OBJECT_PART')
            symbol['_shape']=unary_union([p['_shape'] for p in symbol['parts']])
            symbol['object_source_bbox']=list(symbol['_shape'].bounds) if not symbol['_shape'].is_empty else None
            symbol['composition_types']=['APERTURE_WITH_ARC_OR_FRAME' if obj['role']=='DOOR_CANDIDATE' else 'FINITE_WINDOW_FRAME']
            cids=[cid for cid in obj['context_ids'] if cid not in getattr(u,'_invalid_context_ids',set())]
            symbol['reference_context_ids']=cids;symbol['space_names']=u.names(cids)
            obj['code_candidates'].append({'observation_id':symbol['anchor_id'],'code':symbol['reading'],
                'local_geometric_preference':True,'source':'GLOBAL_CONTACT_CONSTRAINED_ASSIGNMENT'})
    if enabled:
        u.direct,u.groups=[],[];u._build_relations()
    return {'candidates':rows,'propagated_exclusions':excluded,'bindings':bindings,'rounds':rounds,
        'converged':True,'constraints_enabled':enabled,'content_used_as_identity_rule':False,
        'unmatched_allowed':True,'target_full_CTX_required':False},anchors


def constrain_cross_drawing(pairs,reference,target,models,visual):
    """Do not reject identity merely because size, appearance or relations changed."""
    ri={a['anchor_id']:a for a in reference};ti={a['anchor_id']:a for a in target}
    for pair in pairs:
        r,t=ri[pair['reference_anchor_id']],ti[pair['target_anchor_id']]
        bindings=[a.get('constraint_binding',{}) for a in (r,t)]
        supported=all(b.get('status')=='UNIQUE_GLOBAL_OBJECT_CANDIDATE' for b in bindings)
        pair['identity_level']='OBJECT_COMPOSITION_SUPPORTED' if supported and r['parts'] and t['parts'] else 'SYMBOL_ANCHOR_ONLY'
        pair['constraint_evidence']={'frame_local_bindings':bindings,'property_change_is_not_identity_rejection':True,
            'source_relation_change_requires_independent_target_local_evidence':True}
    return pairs
