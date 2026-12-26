"""Discover attribute changes from corresponding sources without a Raster region gate."""
from collections import defaultdict
import re
import cv2

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import LineString, Polygon

from floorplan_change.cooperative.common import uid,project_bbox,transform,union_bounds
from floorplan_change.cooperative.discovery import proposal
from .rules import RULES


def numeric_digits(value):
    value=str(value or '').strip()
    return ''.join(re.findall(r'\d',value)) if re.fullmatch(r'[+-]?\d[\d,.]*',value) else None


def digit_changes(reference,target,audits,indices,u,visual):
    result=[];ledger=[]
    for original in audits:
        before=original['native_before'];after=original['chosen_after']
        rd,td=numeric_digits(before),numeric_digits(after)
        if not rd or not td:continue
        item=dict(entity_id=original['entity_id'],before=before,after=after,digits_before=rd,digits_after=td,
            reason_codes=[],reference_bbox=original['reference_bbox'],target_bbox=original['target_bbox'])
        if len(rd)!=len(td):item['reason_codes'].append('INCOMPLETE_DIGIT_SEQUENCE')
        if rd==td:item['reason_codes'].append('UNCHANGED_DIGITS_SEPARATOR_DIFFERENCE_ONLY')
        reference_digits={numeric_digits(v['reading']) for v in original['reference_ocr_alternatives']}
        if reference_digits and rd not in reference_digits:item['reason_codes'].append('REFERENCE_DIGITS_CONFLICT')
        alternatives={numeric_digits(a['reading']) for a in original['alternatives'] if a['overlap']>=original['geometric_overlap']*.9}
        if len(alternatives-{None})!=1:item['reason_codes'].append('TARGET_DIGITS_CONFLICT')
        # Full word coverage is already required by the reused Native/OCR matcher.
        item['separator_interpretation_confirmed']=False
        item['source_audit']=original
        item['status']='DIGIT_CHANGE_SUPPORTED' if not item['reason_codes'] and original['local_shape_recheck']['geometry_supports_change'] else 'UNRESOLVED_OR_UNCHANGED'
        ledger.append(item)
        if item['status']!='DIGIT_CHANGE_SUPPORTED':continue
        ids=[reference.frame_id+':'+original['native_word_id']]+[a['observation_id'] for a in original['alternatives']]
        cids=u.context_for_bbox(original['reference_bbox'])
        result.append(proposal(original['entity_id'],['DIMENSION_DIGITS_CHANGED'],reference,target,original['reference_bbox'],original['target_bbox'],
            ids,kind='NATIVE_TEXT_ANCHOR',before_value=before,after_value=after,space_names=u.names(cids),reference_context_ids=cids,
            identity_level='SOURCE_WORD_AND_COMPLETE_OCR_DIGITS_WITH_LOCAL_SHAPE',original_reassessment=item,
            object_composition_types=[],source_anchor_ids=[],symbol_bboxes=None))
    return result,ledger


def wall_changes(reference,target,models,u,alignment,visual,anchors):
    if not all(models):return [],[]
    rw,tw=[m['walls'] for m in models];matrix=alignment.reference_to_target.matrix
    costs=np.full((len(rw),len(tw)+len(rw)),1e6);evidence={}
    for i,r in enumerate(rw):
        ra=transform(r['axis_native'],matrix);axis=ra[1]-ra[0];length=np.linalg.norm(axis);axis/=length
        mid=ra.mean(axis=0)
        for j,t in enumerate(tw):
            ta=np.array(t['axis_native']);direction=(ta[1]-ta[0]);tl=np.linalg.norm(direction);direction/=tl
            sine=abs(float(axis[0]*direction[1]-axis[1]*direction[0]))
            distance=float(np.linalg.norm(mid-ta.mean(axis=0)))
            if sine>RULES['wall_orientation_sine'] or distance>models[0]['unit']*RULES['wall_match_max_radii']:continue
            score=distance/(models[0]['unit']*RULES['wall_match_max_radii'])+abs(length-tl)/max(length,tl)
            normal=np.array([-axis[1],axis[0]])
            costs[i,j]=score;evidence[i,j]=dict(distance_native_px=distance,normal_displacement_native_px=abs(float((mid-ta.mean(axis=0))@normal)),length_before=length,length_after=tl,
                thickness_before=r['thickness_native_px'],thickness_after=t['thickness_native_px'])
        costs[i,len(tw)+i]=1.
    if not len(rw):return [],[]
    rr,cc=linear_sum_assignment(costs);proposals=[];ledger=[]
    exclude=np.zeros(visual.valid.shape,bool)
    for a in anchors[0]:exclude|=visual.mask(project_bbox(a['bbox'],matrix))
    for a in anchors[1]:exclude|=visual.mask(a['bbox'])
    for i,j in zip(map(int,rr),map(int,cc)):
        if (i,j) not in evidence:continue
        r,t=rw[i],tw[j];e=evidence[i,j]
        other=[costs[i,k] for k in range(len(tw)) if k!=j and costs[i,k]<1e5]
        margin=min(other or [1e6])-costs[i,j]
        rb=Polygon(r['polygon_native']).bounds;tb=Polygon(t['polygon_native']).bounds
        bounds=union_bounds([project_bbox(rb,matrix),tb])
        trace=np.zeros(visual.valid.shape,np.uint8)
        for faces,mat in ((r['faces_native'],matrix),(t['faces_native'],np.eye(3))):
            for face in faces:cv2.polylines(trace,[np.rint(transform(face,mat)-.5).astype(np.int32)],False,1,3)
        support=visual.inspect(bounds,exclude | ~(trace>0))
        attrs=[]
        if abs(e['thickness_before']-e['thickness_after'])>RULES['wall_change_tolerance_native_px']:attrs.append('WALL_THICKNESS_CHANGED')
        if e['normal_displacement_native_px']>RULES['wall_change_tolerance_native_px']:attrs.append('WALL_POSITION_CHANGED')
        # Interval length can change through junction noding alone; retain it in the ledger,
        # but do not label that fact as a physical wall extension.
        stable=margin>=RULES['assignment_global_margin'] and costs[i,j]<1.
        row=dict(reference_wall_id=r['wall_id'],target_wall_id=t['wall_id'],cost=float(costs[i,j]),margin=float(margin),
            geometry=e,change_types=attrs,shape_recheck=support,unique_candidate=stable,source_ids=r['source_ids']+t['source_ids'])
        ledger.append(row)
        if not (stable and attrs and support['geometry_supports_change']):continue
        names=sorted({name for side in r['sides'] for name in side['space_names']
            if side['context_id'] not in models[0]['invalid_context_ids']})
        cids=sorted({s['context_id'] for s in r['sides'] if s['context_id'] not in models[0]['invalid_context_ids'] and s['context_id']})
        proposals.append(proposal(uid('wall-pair',[r['wall_id'],t['wall_id']]),attrs,reference,target,rb,tb,row['source_ids'],
            kind='WALL_SECTION',before_value=f"벽체 구간 두께 {r['thickness_native_px']:.2f}px",after_value=f"벽체 구간 두께 {t['thickness_native_px']:.2f}px",
            space_names=names,reference_context_ids=cids,identity_level='TWO_ORIGINAL_FACES_AND_UNIQUE_INTERVAL_CORRESPONDENCE',
            original_reassessment=row,object_composition_types=['WALL_SECTION'],source_anchor_ids=[],symbol_bboxes=None))
    return proposals,ledger


def connection_changes(reference,target,pairs,anchors,models):
    if not all(models):return [],[]
    objects=[{o['object_id']:o for o in m['objects']} for m in models]
    lookup=[{a['anchor_id']:a for a in rows} for rows in anchors]
    label_map={p['target_anchor_id']:p['reference_anchor_id'] for p in pairs
        if p['status']=='ACCEPTED_CORRESPONDENCE_CANDIDATE' and lookup[0][p['reference_anchor_id']]['kind']=='SPACE_NAME'}
    proposals=[];ledger=[]
    for pair in pairs:
        ra,ta=lookup[0][pair['reference_anchor_id']],lookup[1][pair['target_anchor_id']]
        ro=objects[0].get(ra.get('constraint_binding',{}).get('object_id'));to=objects[1].get(ta.get('constraint_binding',{}).get('object_id'))
        if not ro or not to or ro['role']!='DOOR_CANDIDATE':continue
        sides=to.get('local_target_sides',[])
        complete=len(sides)==2 and all(s['complete_local_context'] and s['space_observation_ids'] for s in sides)
        before=[set(models[0]['contexts'].get(s['context_id'],{}).get('space_observation_ids',[])) for s in ro.get('sides',[])]
        after=[{label_map[sid] for sid in s['space_observation_ids'] if sid in label_map} for s in sides]
        reliable=complete and ro.get('relation')=='DIRECT_APERTURE_CONNECTION' and len(before)==2 and all(before) and all(after)
        changed=reliable and {frozenset(v) for v in before}!={frozenset(v) for v in after}
        item={'pair_id':pair['pair_id'],'reference_object_id':ro['object_id'],'target_object_id':to['object_id'],
            'reference_side_space_ids':[sorted(v) for v in before],'target_independent_local_side_space_ids':[sorted(v) for v in after],
            'status':'DIRECT_CONNECTION_CHANGED_CANDIDATE' if changed else 'SAME_DIRECT_CONNECTION_SUPPORTED' if reliable else 'TARGET_LOCAL_RELATION_INCOMPLETE',
            'independent_target_local_evidence':True,'reference_projection_used_as_target_membership':False}
        ledger.append(item)
        if changed:
            proposals.append(proposal(pair['pair_id'],['DIRECT_SPACE_CONNECTION_CHANGED'],reference,target,ro['native_bbox'],to['native_bbox'],
                ro['source_ids']+to['source_ids'],kind='PAIRED_SYMBOL_OBJECT',before_value=' · '.join(ro['names']),
                after_value=' / '.join(' · '.join(s['space_names']) for s in sides),space_names=ro['names'],reference_context_ids=ro['context_ids'],
                identity_level='INDEPENDENT_LOCAL_DIRECT_SIDE_QUERIES',original_reassessment=item,
                object_composition_types=['APERTURE'],source_anchor_ids=[ra['anchor_id'],ta['anchor_id']],symbol_bboxes=None))
    return proposals,ledger
