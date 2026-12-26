"""One representative event per supported entity; preserve every raw record."""
from collections import defaultdict
from copy import deepcopy

import numpy as np
from shapely.geometry import Point,box

from floorplan_change.ui.event_view import customer_rows
from .common import RULES,canonical,overlap,uid,union_bounds
from .discovery import trace_mask


def fuse_events(base,proposals,pairs,ra,ta,text_audit,raw_text_audit,geometry,reference,target,u,visual):
    ri={a['anchor_id']:a for a in ra};ti={a['anchor_id']:a for a in ta}
    accepted=[p for p in pairs if p['status']=='ACCEPTED_CORRESPONDENCE_CANDIDATE']
    # A Native/OCR word inside the same paired circular symbol is a facet of
    # that entity, not another numbered change.
    for proposal in proposals:
        if proposal['kind']!='NATIVE_TEXT_ANCHOR':continue
        rb=proposal['reference_geometry'][0]['bbox'];tb=proposal['target_geometry'][0]['bbox']
        owners=[p for p in accepted if ri[p['reference_anchor_id']]['radius'] and
            overlap(rb,ri[p['reference_anchor_id']]['bbox'])>=.9 and
            overlap(tb,ti[p['target_anchor_id']]['bbox'])>=.9]
        if len(owners)==1:proposal['entity_id']=owners[0]['pair_id']
    buckets=defaultdict(list)
    for proposal in proposals:buckets[proposal['entity_id']].append(proposal)
    native_to_entity={p['original_reassessment'].get('entity_id'):p['entity_id'] for p in proposals if p['kind']=='NATIVE_TEXT_ANCHOR'}
    raw_text={r['raw_event_id']:r for r in raw_text_audit}
    source_interpretations={r['event_id']:r for r in base['interpretations']}
    assignments=[];raw_by_entity=defaultdict(list)
    owners={}
    for entity,group in buckets.items():
        owner=np.zeros(visual.valid.shape,bool)
        for p in group:
            if p['kind']=='PAIRED_SYMBOL_OBJECT':
                for aid in p['source_anchor_ids']:
                    if aid in ti:
                        owner|=visual.mask(ti[aid]['bbox'])
                        if 'COMPOSED_LOCAL_GEOMETRY_CHANGED' in p['change_types']:
                            owner|=trace_mask(ti[aid],np.eye(3),visual.valid.shape)&visual.mask(p['target_geometry'][0]['bbox'])
            else:owner|=visual.mask(p['target_geometry'][0]['bbox'])
        owners[entity]=owner
    for raw in base['events']:
        chosen=None;reason='NO_UNIQUE_SOURCE_ENTITY_OWNER'
        if raw['change_type']=='TEXT_READING_DIFFERENCE':
            check=raw_text.get(raw['event_id'],{})
            if check.get('status')=='READING_DISAGREEMENT_RETAINED_NOT_CHANGE_EVENT':
                assignments.append({'raw_event_id':raw['event_id'],'entity_id':None,
                    'status':'RETAINED_READING_DISAGREEMENT','source_recheck':check})
                continue
            chosen=native_to_entity.get(check.get('native_recheck_entity_id'))
            if chosen:reason='SAME_NATIVE_WORD_ENTITY'
            if chosen is None:
                rb=raw['reference_geometry'][0]['bbox'];tb=raw['target_geometry'][0]['bbox']
                candidates=[p['pair_id'] for p in accepted if p['pair_id'] in buckets and
                    overlap(rb,ri[p['reference_anchor_id']]['bbox'])>=.9 and overlap(tb,ti[p['target_anchor_id']]['bbox'])>=.9]
                if len(candidates)==1:chosen=candidates[0];reason='BOTH_SIDES_INSIDE_SAME_MATCHED_SYMBOL'
        else:
            bounds=raw['target_geometry'][0]['bbox']
            mask=visual.mask(bounds)&((geometry['added_mask']>0)|(geometry['removed_mask']>0))
            n=int(mask.sum())
            candidates=[(float((owner&mask).sum()/max(n,1)),entity) for entity,owner in owners.items()]
            candidates=[(v,e) for v,e in candidates if v>=RULES['raw_geometry_owner_min_fraction']]
            if len(candidates)==1:chosen=candidates[0][1];reason='CHANGED_PIXELS_SUPPORTED_BY_UNIQUE_PAIRED_ENTITY'
        entity=chosen or uid('raw-entity',[raw['event_id']])
        raw_by_entity[entity].append(raw)
        assignments.append({'raw_event_id':raw['event_id'],'entity_id':entity,'status':'ASSIGNED_TO_REPRESENTATIVE',
                            'reason':reason,'original_raw_candidate_preserved':True})
    entities=sorted(set(buckets)|set(raw_by_entity))
    events=[];interpretations=[]
    for entity in entities:
        group=buckets[entity];raws=raw_by_entity[entity]
        # Prefer a full symbol/part composition to a word facet for description.
        preferred=next((p for p in group if p['kind']=='PAIRED_SYMBOL_OBJECT'),group[0] if group else None)
        locations={role:[] for role in ('reference','target')}
        for role in locations:
            for item in group+raws:locations[role]+=deepcopy(item[role+'_geometry'])
            geos=[g for g in locations[role] if g.get('bbox') is not None]
            if not geos:raise ValueError('Representative event lost its location.')
            envelope=union_bounds([g['bbox'] for g in geos]);frame=reference if role=='reference' else target
            first={'frame_id':frame.frame_id,'coordinate_id':frame.native_coordinate.coordinate_id,'bbox':envelope,
                'status':'DERIVED','reason_codes':['EVENT_ENVELOPE_NOT_OBJECT_EXTENT'],
                'geometry_kind':'ENVELOPE_OF_PRESERVED_SOURCE_LOCATIONS'}
            locations[role]=[first]+geos
        eid=uid('fusion-event',[entity]);types=sorted({t for p in group for t in p['change_types']}|{r['change_type'] for r in raws})
        source_ids=sorted({s for p in group for s in p['source_evidence_ids']}|{s for r in raws for s in r['source_evidence_ids']}|
                          {r['event_id'] for r in raws})
        if preferred:
            names=preferred.get('space_names',[]);before=preferred.get('before_value');after=preferred.get('after_value')
            kind=preferred['kind'];compositions=preferred.get('object_composition_types',[])
            space=' / '.join(names) or '공간 미확정'
            if 'SYMBOL_CONTENT_CHANGED' in types:
                detail=f"{space}: 대응 기호의 내용이 ‘{before}’에서 ‘{after}’로 변경 관측됐습니다."
                if preferred['identity_level']=='OBJECT_COMPOSITION_SUPPORTED':detail+=' 양쪽 원본 부품 구성이 대응 근거입니다.'
                detail+=' 실제 문·창 자체의 종류 교체를 뜻하는지는 미확정입니다.'
            elif 'SPACE_NAME_CHANGED' in types:detail=f"같은 위치·기하 문맥의 공간명 관측이 ‘{before}’에서 ‘{after}’로 바뀌었습니다."
            elif kind=='NATIVE_TEXT_ANCHOR':
                detail=f"{space}: 원본 문자 ‘{before}’와 Target 판독 ‘{after}’의 차이에 국소 형상 변화가 대응합니다. 치수 대상·실제 부재 변화는 별도 확인이 필요합니다."
            elif kind=='SAVED_CLOSED_PROFILE':detail=f"{space}: 원본 닫힌 윤곽의 이동 대응 후보입니다. 원본 형상·이전 위치 삭제·새 위치 추가를 대조했으며 객체 종류는 미확정입니다."
            elif kind=='UNMATCHED_OBSERVATION':detail=f"{space}: 한쪽 도면의 관측 ‘{before or after}’에 대응하는 반대쪽 관측을 확정하지 못했습니다. 추가·삭제·검출 누락 가능성을 보존합니다."
            else:detail=f"{space}: 대응 객체 구성의 원본 선분·원호 부근에서 기하 변화가 관측됐습니다. 전체 객체의 크기·종류 변화는 미확정입니다."
            if 'COMPOSED_LOCAL_GEOMETRY_CHANGED' in types and 'SYMBOL_CONTENT_CHANGED' in types:detail+=' 같은 객체 후보의 국소 기하 차이도 함께 관측됐습니다.'
            if len(names)>1:detail+=' 복수 공간 문맥 후보를 유지합니다.'
            semantic={'element_type':('/'.join(compositions) or kind),'room_name':' / '.join(names),
                'before_value':before,'after_value':after,'identity_level':preferred['identity_level']}
        else:
            first=source_interpretations.get(raws[0]['event_id'],{})
            detail=first.get('description_ko','기하 변화 후보입니다. 객체와 공간은 미확정입니다.')
            semantic={k:first.get(k) for k in ('element_type','room_name','before_value','after_value')}
        if len(raws)>1:detail+=f' 기존 원본 후보 {len(raws)}개를 이 대표 이벤트에 연결했습니다.'
        event={'event_id':eid,'change_type':' + '.join(types),'change_types':types,'verification_status':'REVIEW',
            'verification_reason_codes':['RAW_CANDIDATES_PRESERVED','PHYSICAL_IDENTITY_NOT_AUTOMATICALLY_CONFIRMED'],
            'reference_geometry':locations['reference'],'target_geometry':locations['target'],
            'source_evidence_ids':source_ids,'entity_id':entity,'raw_member_event_ids':[r['event_id'] for r in raws],
            'proposal_ids':[p['proposal_id'] for p in group]}
        events.append(event)
        interpretations.append({'event_id':eid,'description_ko':detail,'customer_description_ko':detail,
            'status':'COOPERATIVE_OBSERVATION_RESULT',**semantic,'facets':group,
            'raw_member_event_ids':event['raw_member_event_ids'],'physical_change_type_confirmed':False})
    # Stable numbering follows Target position, then identity (never case labels).
    order=sorted(range(len(events)),key=lambda i:(events[i]['target_geometry'][0]['bbox'][1],events[i]['target_geometry'][0]['bbox'][0],events[i]['event_id']))
    events=[events[i] for i in order];interpretations=[interpretations[i] for i in order]
    by_entity={e['entity_id']:e['event_id'] for e in events}
    for a in assignments:a['representative_event_id']=by_entity.get(a['entity_id'])
    raw_geo=[e['event_id'] for e in base['events'] if e['change_type']=='RASTER_DIFFERENCE']
    assert all(any(a['raw_event_id']==eid and a['representative_event_id'] for a in assignments) for eid in raw_geo)
    rows=customer_rows(events,interpretations,tuple(f.page_index+1 if f.page_index is not None else 1 for f in (reference,target)))
    return events,interpretations,rows,assignments
