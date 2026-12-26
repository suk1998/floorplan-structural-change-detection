"""Discover changes from paired observations, independently of Raster regions."""
from collections import defaultdict
import re

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.affinity import translate

from floorplan_change.integrated.assets import read
from floorplan_change.circular_symbol_observation import frame_crops
from floorplan_change.space_symbol_library import _score, _tight
from comparison_validation.stage06_text_change.text_change import text_relation
from .common import RULES,canonical,center,overlap,project_bbox,transform,uid,union_bounds


def geometry(frame,bounds,status='OBSERVED'):
    return {'frame_id':frame.frame_id,'coordinate_id':frame.native_coordinate.coordinate_id,
            'bbox':list(bounds),'status':status,'reason_codes':[]}


def proposal(entity,types,reference,target,rb,tb,ids,**detail):
    return {'proposal_id':uid('change-proposal',[entity,types]),'entity_id':entity,'change_types':types,
        'reference_geometry':[geometry(reference,rb)],'target_geometry':[geometry(target,tb)],
        'source_evidence_ids':sorted(set(ids)),'verification_status':'REVIEW',
        'physical_object_identity_confirmed':False,**detail}


def trace_mask(anchor,matrix,shape):
    out=np.zeros(shape,np.uint8)
    for part in anchor['parts']:
        for seg in part['native_segments']:
            p=transform(seg,matrix)
            cv2.polylines(out,[np.rint(p-.5).astype(np.int32)],False,1,3)
    return out>0


def symbol_component_recheck(reference,target,r,t):
    """Reuse geometric half-frame crops and the existing visual component score.

    Mask the observed circle rim/divider so that an unchanged circle cannot
    outweigh a changed identifier. No new recognition model or label is fitted.
    """
    if not r.get('radius') or not t.get('radius'):return None
    masks=[]
    for frame,a in ((reference,r),(target,t)):
        circle={'frame_id':frame.frame_id,'coordinate_id':frame.native_coordinate.coordinate_id,
                'bbox_native':a['bbox'],'center_native':a['center']}
        g,crops=frame_crops(frame,circle)
        components={}
        for name in ('upper','lower'):
            crop=crops[name];b=g[name+'_bbox_native'];cx,cy=a['center'];radius=a['radius']
            yy,xx=np.indices(crop.shape[:2]);xx=xx+b[0]+.5;yy=yy+b[1]+.5
            inner=((xx-cx)**2+(yy-cy)**2)<(radius*.80)**2
            inner &= np.abs(yy-cy)>max(1.,radius*.08)
            ink=(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)<180)&inner
            trimmed=_tight(ink)
            components[name]=trimmed if trimmed is not None else ink
        masks.append(components)
    scores={k:_score(masks[0][k],masks[1][k],'IDENTIFIER' if k=='upper' else 'TYPE') for k in ('upper','lower')}
    rc=str(r['reading']).split('/');tc=str(t['reading']).split('/')
    changed=[]
    if len(rc)==2 and len(tc)==2:
        if rc[0]!=tc[0]:changed.append('lower')
        if rc[1]!=tc[1]:changed.append('upper')
    else:changed=['upper','lower']
    similar=bool(changed) and all(scores[k] is not None and scores[k]>=RULES['glyph_same_similarity'] for k in changed)
    return {'component_similarities':scores,'content_disagreement_components':changed,
        'disagreeing_components_visually_same':similar,'existing_crop_and_matcher_reused':True,
        'rim_removed_from_comparison':True,'new_reading_inferred':False}


def native_identifier_check(anchor,index):
    if not anchor.get('radius'):return {'values':[],'conflict':False}
    cx,cy=anchor['center'];radius=anchor['radius'];words=[]
    for w in index.text['words']:
        value=canonical(w['text']);point=center(w['bbox_native'])
        if not re.fullmatch(r'\d+(?::\d+)?',value):continue
        if point[1]<cy and np.linalg.norm(point-[cx,cy])<radius*.8:
            words.append({'source_id':index.frame.frame_id+':'+w['observation_id'],'value':value,'bbox':w['bbox_native']})
    values=sorted({w['value'] for w in words});parts=str(anchor['reading']).split('/')
    expected=parts[-1] if len(parts)==2 else None
    return {'values':values,'source_words':words,'map_identifier':expected,
            'conflict':bool(values and expected not in values),'Native_Text_is_observation_not_GT':True}


def anchor_changes(reference,target,pairs,ra,ta,u,alignment,visual,indices,ocr):
    ri={a['anchor_id']:a for a in ra};ti={a['anchor_id']:a for a in ta}
    r2t=alignment.reference_to_target.matrix;t2r=alignment.target_to_reference.matrix
    proposals=[];audits=[]
    excluded=np.zeros(visual.valid.shape,bool)
    for a in ra:excluded|=visual.mask(project_bbox(a['bbox'],r2t))
    for a in ta:excluded|=visual.mask(a['bbox'])
    for o in ocr:
        bb=project_bbox(o['native_bbox_xyxy_edge'],r2t) if o['frame_role']=='REFERENCE' else o['native_bbox_xyxy_edge']
        excluded|=visual.mask(bb)
    for pair in pairs:
        if pair['status']!='ACCEPTED_CORRESPONDENCE_CANDIDATE':continue
        r,t=ri[pair['reference_anchor_id']],ti[pair['target_anchor_id']]
        rb=project_bbox(r['bbox'],r2t);scope=union_bounds([rb,t['bbox']])
        symbol=visual.inspect(scope)
        components=symbol_component_recheck(reference,target,r,t)
        identifier_checks=[native_identifier_check(a,idx) for a,idx in zip((r,t),indices)]
        reading_conflict=any(c['conflict'] for c in identifier_checks)
        types=[]
        if canonical(r['reading'])!=canonical(t['reading']) and not reading_conflict and symbol['geometry_supports_change'] and not (
            components and components['disagreeing_components_visually_same']):
            types.append('SPACE_NAME_CHANGED' if r['kind']=='SPACE_NAME' else 'SYMBOL_CONTENT_CHANGED')
        local=None;source_ids=[p['source_id'] for a in (r,t) for p in a['parts']]
        if r['parts'] and t['parts']:
            support=trace_mask(r,r2t,visual.valid.shape)|trace_mask(t,np.eye(3),visual.valid.shape)
            unit=r.get('radius') or u.h
            c=center(scope);s=RULES['anchor_search_radii']*unit
            envelope=[c[0]-s,c[1]-s,c[0]+s,c[1]+s]
            local=visual.inspect(envelope,excluded|~support)
            if local['tolerant_changed_pixels']>=RULES['object_geometry_min_pixels']:
                types.append('COMPOSED_LOCAL_GEOMETRY_CHANGED')
        audit={'pair_id':pair['pair_id'],'symbol_shape_recheck':symbol,'part_shape_recheck':local,
            'component_glyph_recheck':components,
            'native_identifier_recheck':identifier_checks,'conflicting_symbol_reading_retained':reading_conflict,
            'reading_before':r['reading'],'reading_after':t['reading'],'change_types':types,
            'new_change_found_without_raster_gate':bool(types),'all_original_alternatives_retained':True}
        audits.append(audit)
        if not types:continue
        bounds_r=r['bbox'];bounds_t=t['bbox']
        if 'COMPOSED_LOCAL_GEOMETRY_CHANGED' in types:
            bounds_r=union_bounds([r['bbox'],project_bbox(envelope,t2r)])
            bounds_t=union_bounds([t['bbox'],envelope])
        lookups=[indices[i].local(b,u.h,tiles=True) for i,b in enumerate((bounds_r,bounds_t))]
        proposals.append(proposal(pair['pair_id'],types,reference,target,bounds_r,bounds_t,
            [r['anchor_id'],t['anchor_id']]+source_ids,kind='PAIRED_SYMBOL_OBJECT',
            before_value=r['reading'],after_value=t['reading'],space_names=r['space_names'],
            reference_context_ids=r['reference_context_ids'],identity_level=pair['identity_level'],
            object_composition_types=sorted(set(r['composition_types']+t['composition_types'])),
            source_anchor_ids=[r['anchor_id'],t['anchor_id']],symbol_bboxes=[r['bbox'],t['bbox']],
            source_composition_ids=[c['source_id'] for a in (r,t) for c in a['composition_candidates']],
            original_reassessment=audit,tile_source_recheck=lookups,
            relation_recheck={'reference_direct_context_ids':r['reference_context_ids'],
                'target_local_context':pair['evidence']['target_context_query'],
                'connection_change_status':'UNRESOLVED_WITHOUT_INDEPENDENT_TARGET_SIDE_PROOF'}))
    return proposals,audits


def word_overlap(a,b):
    x,y=box(*a),box(*b)
    return x.intersection(y).area/max(x.area,y.area,1e-8)


def native_text_changes(reference,target,indices,ocr,alignment,visual,u,ra,ta,pairs):
    """Compare original Native words to saved target OCR, retaining rival readings."""
    target_obs=[o for o in ocr if o['frame_role']=='TARGET' and o['frame_id']==target.frame_id and canonical(o['raw_text'])]
    reference_obs=[o for o in ocr if o['frame_role']=='REFERENCE' and o['frame_id']==reference.frame_id and canonical(o['raw_text'])]
    ri={a['anchor_id']:a for a in ra};ti={a['anchor_id']:a for a in ta}
    matrix=alignment.reference_to_target.matrix
    proposals=[];audit=[]
    for word in indices[0].text['words']:
        rb=word['bbox_native'];projected=project_bbox(rb,matrix)
        matches=[]
        source_box=box(*projected)
        for o in target_obs:
            intersection=source_box.intersection(box(*o['native_bbox_xyxy_edge'])).area
            if intersection/max(source_box.area,1e-8)<RULES['native_word_min_target_coverage']:continue
            matches.append((word_overlap(projected,o['native_bbox_xyxy_edge']),o))
        matches=[(v,o) for v,o in matches if v>=RULES['native_ocr_min_overlap_fraction']]
        if not matches:continue
        matches.sort(key=lambda v:(-v[0],v[1]['observation_id']))
        best,chosen=matches[0]
        alternatives=[(v,o) for v,o in matches if v>=best*RULES['native_ocr_near_best_ratio']]
        readings=sorted({canonical(o['raw_text']) for _,o in alternatives})
        before,after=word['text'],chosen['raw_text'];same=canonical(before)==canonical(after)
        rb_comp=union_bounds([projected,chosen['native_bbox_xyxy_edge']])
        support=visual.inspect(rb_comp)
        consistent=len(readings)==1
        relation=text_relation(canonical(before),canonical(after))
        own=[];word_shape=box(*rb)
        for o in reference_obs:
            b=box(*o['native_bbox_xyxy_edge'])
            coverage=word_shape.intersection(b).area/max(word_shape.area,1e-8)
            score=word_overlap(rb,o['native_bbox_xyxy_edge'])
            if coverage>=RULES['native_word_min_target_coverage'] and score>=RULES['native_ocr_min_overlap_fraction']:
                own.append({'observation_id':o['observation_id'],'reading':o['raw_text'],'overlap':score})
        own.sort(key=lambda v:-v['overlap'])
        own_best=[v for v in own if v['overlap']>=own[0]['overlap']*RULES['native_ocr_near_best_ratio']] if own else []
        own_values={canonical(v['reading']) for v in own_best}
        source_conflict=bool(own_values and canonical(before) not in own_values)
        known_same=[]
        for pair in pairs:
            if pair['status']!='ACCEPTED_CORRESPONDENCE_CANDIDATE':continue
            a,b=ri[pair['reference_anchor_id']],ti[pair['target_anchor_id']]
            if a['kind']=='SPACE_NAME' and overlap(rb,a['bbox'])>=.9 and overlap(chosen['native_bbox_xyxy_edge'],b['bbox'])>=.9 and canonical(a['reading'])==canonical(b['reading']):
                known_same.append(pair['pair_id'])
        status=('SAME_READING' if same else 'CHANGED_READING_WITH_LOCAL_SHAPE_SUPPORT'
                if support['geometry_supports_change'] and consistent else
                'CONFLICTING_READINGS_RETAINED' if not consistent else 'OCR_DISAGREEMENT_NO_LOCAL_SHAPE_SUPPORT')
        if known_same:status='SAME_READING_SUPPORTED_BY_PAIRED_LABEL_OBSERVATION'
        elif relation in ('PARTIAL_OR_CHANGED_REVIEW','AMBIGUOUS_SEPARATOR_REVIEW','RECOGNITION_UNAVAILABLE'):
            status='INCOMPLETE_OR_SEPARATOR_READING_RETAINED'
        elif source_conflict:status='REFERENCE_NATIVE_OCR_READING_CONFLICT_RETAINED'
        entity=uid('native-word',[reference.frame_id,word['observation_id']])
        item={'entity_id':entity,'native_word_id':word['observation_id'],'native_before':before,
            'chosen_after':after,'status':status,'reference_bbox':rb,'target_bbox':chosen['native_bbox_xyxy_edge'],
            'chosen_ocr_observation_id':chosen['observation_id'],'geometric_overlap':best,
            'alternatives':[{'observation_id':o['observation_id'],'reading':o['raw_text'],'overlap':v} for v,o in matches],
            'local_shape_recheck':support,'same_model_views_not_independent_votes':True}
        item.update(text_relation=relation,paired_unchanged_label_support=known_same)
        item.update(reference_ocr_alternatives=own,reference_native_ocr_conflict=source_conflict)
        audit.append(item)
        if status!='CHANGED_READING_WITH_LOCAL_SHAPE_SUPPORT':continue
        cids=u.context_for_bbox(rb);names=u.names(cids)
        proposals.append(proposal(entity,['NATIVE_OCR_TEXT_CHANGED'],reference,target,rb,chosen['native_bbox_xyxy_edge'],
            [reference.frame_id+':'+word['observation_id']]+[o['observation_id'] for _,o in matches],kind='NATIVE_TEXT_ANCHOR',
            before_value=before,after_value=after,space_names=names,reference_context_ids=cids,
            identity_level='NATIVE_WORD_AND_OCR_POSITION_WITH_LOCAL_GLYPH_SUPPORT',original_reassessment=item,
            object_composition_types=[],source_anchor_ids=[],symbol_bboxes=None))
    return proposals,audit


def recheck_raw_text(base,visual,text_audit):
    results=[]
    readings={r['event_id']:r for r in base['interpretations']}
    for e in base['events']:
        if e['change_type']!='TEXT_READING_DIFFERENCE':continue
        rb=e['reference_geometry'][0]['bbox'];tb=e['target_geometry'][0]['bbox']
        support=visual.inspect(tb)
        near=sorted([(word_overlap(rb,w['reference_bbox']),w) for w in text_audit],key=lambda x:-x[0])
        native=near[0][1] if near and near[0][0]>=RULES['native_ocr_min_overlap_fraction'] else None
        reasons=[]
        if not support['geometry_supports_change']:reasons.append('OCR_READING_DIFFERENCE_WITHOUT_LOCAL_SHAPE_CHANGE')
        if native and native['status']=='SAME_READING':reasons.append('NATIVE_WORD_AND_BEST_TARGET_READING_AGREE')
        same_format=canonical(readings[e['event_id']].get('before_value'))==canonical(readings[e['event_id']].get('after_value'))
        relation=text_relation(canonical(readings[e['event_id']].get('before_value')),canonical(readings[e['event_id']].get('after_value')))
        if relation in ('PARTIAL_OR_CHANGED_REVIEW','AMBIGUOUS_SEPARATOR_REVIEW') and not (native and native['status']=='CHANGED_READING_WITH_LOCAL_SHAPE_SUPPORT'):
            reasons.append('INCOMPLETE_OR_AMBIGUOUS_READING_WITHOUT_VERIFIED_CONTENT_CHANGE')
        if native and native['status']=='SAME_READING_SUPPORTED_BY_PAIRED_LABEL_OBSERVATION':reasons.append('PAIRED_LABEL_OBSERVATION_SUPPORTS_SAME_READING')
        if same_format:reasons.append('NORMALIZED_READING_EQUAL')
        status='READING_DISAGREEMENT_RETAINED_NOT_CHANGE_EVENT' if reasons else 'CHANGE_OR_READING_ERROR_UNRESOLVED'
        results.append({'raw_event_id':e['event_id'],'status':status,'reason_codes':reasons,'shape_recheck':support,
            'native_recheck_entity_id':native['entity_id'] if native else None,
            'original_raw_candidate_preserved':True})
    return results


def closed_guard_movements(reference,target,openings,u,alignment,visual,unit):
    """Test translated *saved* closed profiles, never create a new detector."""
    sets=[o.get('closed_outline_query_guards',[]) if o else [] for o in openings]
    polygons=[[Polygon(g['outline_native']) for g in rows] for rows in sets]
    proposals=[];audit=[];matrix=alignment.reference_to_target.matrix
    for i,(record,r) in enumerate(zip(sets[0],polygons[0])):
        points=transform(list(r.exterior.coords),matrix);projected=Polygon(points)
        options=[]
        for j,t in enumerate(polygons[1]):
            delta=np.asarray(t.centroid.coords[0])-projected.centroid.coords[0]
            length=float(np.linalg.norm(delta))
            if not RULES['movement_min_pixels']<length<RULES['movement_search_radii']*unit:continue
            shifted=translate(projected,xoff=delta[0],yoff=delta[1])
            shape_iou=shifted.intersection(t).area/max(shifted.union(t).area,1e-8)
            if shape_iou<RULES['movement_shape_iou']:continue
            a=visual.inspect(projected.bounds);b=visual.inspect(t.bounds)
            removed=max(v['removed'] for k,v in a['channels'].items() if k!='T2_B')
            added=max(v['added'] for k,v in b['channels'].items() if k!='T2_B')
            cid=u.lookup(r.centroid.coords[0]);target_ref=transform([t.centroid.coords[0]],alignment.target_to_reference.matrix)[0]
            target_cid=u.lookup(target_ref)
            options.append({'target_index':j,'shape_iou':shape_iou,'delta_native_px':delta.tolist(),
                'removed_pixels_at_old':removed,'added_pixels_at_new':added,'reference_context_id':cid,
                'target_reference_query_context_id':target_cid,'same_reference_context':cid==target_cid and bool(cid)})
        options.sort(key=lambda x:-x['shape_iou'])
        verified=False
        if options:
            best=options[0];unique=len(options)==1 or best['shape_iou']-options[1]['shape_iou']>=RULES['movement_uniqueness_margin']
            verified=unique and best['same_reference_context'] and min(best['removed_pixels_at_old'],best['added_pixels_at_new'])>=RULES['object_geometry_min_pixels']
        audit.append({'reference_guard_id':record['guard_id'],'matching_shape_alternatives':options,
            'status':'MOVEMENT_CANDIDATE_WITH_SOURCE_SHAPE_AND_ADD_REMOVE_SUPPORT' if verified else 'MOVEMENT_NOT_ESTABLISHED',
            'object_identity_physical_confirmation':False})
        if verified:
            j=options[0]['target_index'];t=polygons[1][j];g=sets[1][j]
            proposals.append(proposal(uid('closed-guard-pair',[record['guard_id'],g['guard_id']]),['TRANSLATED_CLOSED_PROFILE_CANDIDATE'],
                reference,target,r.bounds,t.bounds,record['source_ids']+g['source_ids'],kind='SAVED_CLOSED_PROFILE',
                before_value='원본 닫힌 윤곽',after_value='이동 대응 윤곽',space_names=u.names([options[0]['reference_context_id']]),
                reference_context_ids=[options[0]['reference_context_id']],identity_level='TRANSLATED_SHAPE_AND_ADD_REMOVE_SUPPORTED_CANDIDATE',
                original_reassessment=audit[-1],object_composition_types=['CLOSED_SOURCE_PROFILE'],source_anchor_ids=[],symbol_bboxes=None))
    # Mutual uniqueness: two source profiles cannot both establish movement
    # into one Target observation.
    targets=defaultdict(list)
    for p in proposals:targets[p['original_reassessment']['matching_shape_alternatives'][0]['target_index']].append(p)
    ambiguous={p['proposal_id'] for rows in targets.values() if len(rows)>1 for p in rows}
    for p in proposals:
        if p['proposal_id'] in ambiguous:p['original_reassessment']['status']='MOVEMENT_AMBIGUOUS_TARGET_REUSED'
    return [p for p in proposals if p['proposal_id'] not in ambiguous],audit


def unmatched_observations(reference,target,ra,ta,unmatched_ref,unmatched_target,u,alignment,visual):
    proposals=[]
    for anchors,ids,role in ((ra,set(unmatched_ref),'REFERENCE'),(ta,set(unmatched_target),'TARGET')):
        for a in anchors:
            if a['anchor_id'] not in ids:continue
            rb=a['bbox'] if role=='REFERENCE' else project_bbox(a['bbox'],alignment.target_to_reference.matrix)
            tb=a['bbox'] if role=='TARGET' else project_bbox(a['bbox'],alignment.reference_to_target.matrix)
            evidence=visual.inspect(tb)
            if not evidence['geometry_supports_change']:continue
            p=proposal(uid('unmatched',[a['anchor_id']]),['UNMATCHED_'+role+'_OBSERVATION'],reference,target,rb,tb,
                [a['anchor_id']]+[s['source_id'] for s in a['parts']],kind='UNMATCHED_OBSERVATION',
                before_value=a['reading'] if role=='REFERENCE' else None,after_value=a['reading'] if role=='TARGET' else None,
                space_names=a.get('space_names',[]),reference_context_ids=a.get('reference_context_ids',[]),
                identity_level='OPPOSITE_OBSERVATION_ABSENCE_NOT_PHYSICAL_ADDITION_OR_DELETION',
                original_reassessment=evidence,object_composition_types=a['composition_types'],source_anchor_ids=[a['anchor_id']],symbol_bboxes=None)
            p['target_geometry' if role=='REFERENCE' else 'reference_geometry'][0]['status']='PROJECTED'
            proposals.append(p)
    return proposals
