"""Describe existing observations; never create/reject a change or match an object.

CTX queries use the existing Reference component array. Directions are drawing
directions, not a newly inferred geographic north. Candidate geometry is always
identified as such when its physical extent/identity is unresolved.
"""
import math
import numpy as np
from scipy import ndimage
from shapely.geometry import LineString,Point,box

from floorplan_change.cooperative.common import center,transform,RULES as OBSERVATION_RULES
from floorplan_change.constraint_fusion.spaces import lookup

VERSION='observed-context-explanation/1'


def cid(value):
    try:return int(str(value).replace('CTX',''))
    except (TypeError,ValueError):return 0


def direction(delta,tolerance=0.):
    x,y=map(float,delta)
    if math.hypot(x,y)<=tolerance:return None
    names=['동','남동','남','남서','서','북서','북','북동']
    return names[int(math.floor((math.atan2(y,x)+math.pi/8)/(math.pi/4)))%8]


def relative_position(point,bounds):
    b=np.asarray(bounds,float);size=b[2:]-b[:2]
    if min(size)<=0:return None
    normalized=(np.asarray(point)-center(b))/size
    if max(abs(normalized))<=1/6:return '중앙부'
    return direction(normalized)+'측'


def context_inventory(payload,model):
    contexts={cid(c['context_id']):dict(c) for c in payload.get('reference_context_revalidation',{}).get('contexts',[])}
    if model is not None and model.get('components') is not None:
        origin=np.asarray(model['grid']['origin_native']);cell=model['grid']['cell_size_native_px']
        for i,slices in enumerate(ndimage.find_objects(np.asarray(model['components'],np.int32)),1):
            if slices is None or i not in contexts:continue
            yy,xx=slices
            contexts[i]['bounds_native']=[*(origin+[xx.start*cell,yy.start*cell]),*(origin+[xx.stop*cell,yy.stop*cell])]
    return contexts


def names(context):return list(dict.fromkeys(context.get('space_name_candidates',[])))


def group(context):return '·'.join(names(context)) or '공간명 미확정 영역'


def usable(context):return context is not None and context.get('usable_for_hard_constraint',False)


def source_position(event,semantic,objects,walls,anchors):
    facets=semantic.get('facets',[])
    wall=next((walls.get(p.get('original_reassessment',{}).get('reference_wall_id')) for p in facets if p['kind']=='WALL_SECTION'),None)
    if wall:return np.mean(wall['axis_native'],axis=0),wall,None,'ORIGINAL_WALL_AXIS'
    obj=None
    for p in facets:
        for aid in p.get('source_anchor_ids',[]):
            a=anchors.get(aid)
            if not a:continue
            obj=objects.get(a.get('constraint_binding',{}).get('object_id'))
            if obj:return np.mean(obj['span_native'],axis=0),None,obj,'REFERENCE_BOUND_OBJECT_CANDIDATE_SPAN'
    for p in facets:
        for aid in p.get('source_anchor_ids',[]):
            if aid in anchors:return np.array(anchors[aid]['center']),None,None,'ORIGINAL_SYMBOL_POSITION'
    for geo in event.get('reference_geometry',[]):
        if geo.get('bbox') and geo.get('geometry_kind')!='ENVELOPE_OF_PRESERVED_SOURCE_LOCATIONS':
            return center(geo['bbox']),None,None,'REFERENCE_EVENT_LOCALIZATION_'+geo['status']
    return center(event['reference_geometry'][0]['bbox']),None,None,'EVENT_REGION_LOCALIZATION_ONLY'


def context_for_event(payload,event,semantic,model,inventory,point,wall,obj,walls,unit):
    contexts=[];basis=[];sources=[]
    subject=wall or obj
    if subject:
        for side in subject.get('sides',[]):
            key=cid(side.get('context_id'));c=inventory.get(key)
            if key and usable(c) and key not in contexts:contexts.append(key)
        basis.append('REFERENCE_OBJECT_OR_BOUNDARY_DIRECT_SIDES')
        sources+=subject.get('source_ids',[])
    for p in semantic.get('facets',[]):
        for key in map(cid,p.get('reference_context_ids',[])):
            if key and usable(inventory.get(key)) and key not in contexts:contexts.append(key)
    if contexts and not basis:basis.append('SAVED_REFERENCE_CTX_RELATION')
    if not contexts and model is not None:
        key=cid(lookup(model,point))
        if usable(inventory.get(key)):
            contexts.append(key);basis.append('EXISTING_REFERENCE_CTX_POINT_QUERY')
    nearby=[]
    vicinity_useful=not subject and (not semantic.get('facets') or any(p['kind']=='NATIVE_TEXT_ANCHOR' for p in semantic.get('facets',[])))
    if vicinity_useful or not contexts or not any(names(inventory[k]) for k in contexts):
        # This is a description of vicinity, never a new wall/object assignment.
        point_shape=Point(point);limit=unit*OBSERVATION_RULES['anchor_search_radii']
        options=sorted((LineString(w['axis_native']).distance(point_shape),w['wall_id']) for w in walls.values()
            if any(usable(inventory.get(cid(s['context_id']))) and names(inventory[cid(s['context_id'])]) for s in w.get('sides',[])))
        if options and options[0][0]<=limit:
            distance=options[0][0];cell=model['grid']['cell_size_native_px'] if model else 0.
            for dist,wid in options:
                if dist>min(limit,distance+cell):break
                w=walls[wid];found=[cid(s['context_id']) for s in w.get('sides',[]) if usable(inventory.get(cid(s['context_id'])))]
                if not found:continue
                nearby.append(wid);sources+=w['source_ids']
                contexts+= [key for key in found if key not in contexts]
            if contexts:basis.append('NEAR_SAVED_BOUNDARY_NOT_SPACE_MEMBERSHIP')
    return contexts,basis,sorted(set(sources)),nearby


def object_name(event,semantic,obj,wall,base,anchor_kinds):
    if wall:return '공유 벽체 후보' if wall.get('relation')=='SHARED_BOUNDARY_ADJACENCY' else '벽체 구간 후보'
    types=event.get('change_types',[event['change_type']])
    if 'SYMBOL_CONTENT_CHANGED' in types:
        role=obj.get('role') if obj else None
        return '문 기호' if role=='DOOR_CANDIDATE' else '창호 기호' if role=='WINDOW_CANDIDATE' else '문·창호 기호'
    if 'DIMENSION_DIGITS_CHANGED' in types:return '치수 표기'
    if any(t.startswith('UNMATCHED_') for t in types):
        kinds={anchor_kinds.get(i) for p in semantic.get('facets',[]) for i in p.get('source_anchor_ids',[])}
        return '공간명 표기' if 'SPACE_NAME' in kinds else '기호 관측'
    if obj:
        if obj['role']=='DOOR_CANDIDATE':return '문·개방부 구성 후보'
        if obj['role']=='WINDOW_CANDIDATE':return '창호 구성 후보'
    if 'TEXT_READING_DIFFERENCE' in types:return '치수·문자 판독'
    return base


def location_phrase(keys,inventory,point,basis,subject):
    if not keys:return None
    phrases=[]
    for key in keys:
        context=inventory[key];name=group(context);pos=relative_position(point,context['bounds_native']) if context.get('bounds_native') else None
        part=name+((' '+pos) if pos else '')
        phrases.append(part)
    named=[part for part,k in zip(phrases,keys) if names(inventory[k])]
    unnamed=[part for part,k in zip(phrases,keys) if not names(inventory[k])]
    if subject and subject.get('relation')=='SHARED_BOUNDARY_ADJACENCY' and len(keys)==2:
        return ' / '.join(named)+' 공유 경계'+(' (반대편 공간명 미확정)' if unnamed else '') if named else '공간명 미확정 두 영역 사이 공유 경계'
    if subject and subject.get('relation')=='DIRECT_APERTURE_CONNECTION' and len(keys)==2:
        return ' ↔ '.join(phrases)+' 연결부'
    suffix=' 경계 인근' if 'NEAR_SAVED_BOUNDARY_NOT_SPACE_MEMBERSHIP' in basis else ' 경계' if subject and subject.get('role')=='WINDOW_CANDIDATE' else ' 부근'
    return (' / '.join(named)+suffix+(' (주변 무명 영역 포함)' if unnamed else '')) if named else ' / '.join(phrases)+suffix


def movement_phrase(event,semantic,wall,matrix,tolerance,anchor_sets):
    facets=semantic.get('facets',[])
    if wall:
        p=next(p for p in facets if p['kind']=='WALL_SECTION');measurement=p['original_reassessment']['geometry']
        projected=transform(wall['axis_native'],matrix);axis=projected[1]-projected[0];axis/=max(np.linalg.norm(axis),1e-8)
        normal=np.array([-axis[1],axis[0]]);delta=center(p['target_geometry'][0]['bbox'])-projected.mean(axis=0)
        shift=normal*float(delta@normal);heading=direction(shift);parts=[]
        if heading and 'WALL_POSITION_CHANGED' in p['change_types']:parts.append(f'벽체 구간이 도면상 {heading}쪽으로 이동했을 가능성')
        diff=measurement['thickness_after']-measurement['thickness_before']
        if 'WALL_THICKNESS_CHANGED' in p['change_types']:parts.append('벽체 두께가 '+('증가' if diff>0 else '감소')+'했을 가능성')
        return '; '.join(parts) or '벽체 구간의 전후 위치·두께 차이 후보',{'kind':'TWO_FACE_WALL_CORRESPONDENCE','delta_normal_native_px':shift.tolist(),'heading':heading}
    props=[p.get('object_property_recheck') for p in facets if p.get('object_property_recheck')]
    if props:
        prop=props[0]
        if prop.get('status')=='INTERVAL_PROPERTIES_CHANGED':
            a,b=prop['reference_in_target'],prop['target_interval']
            orientation=lambda pts:'동서 방향' if abs(pts[1][0]-pts[0][0])>=abs(pts[1][1]-pts[0][1]) else '남북 방향'
            heading=direction(prop['delta_center_native_px'],tolerance)
            basis={'kind':prop.get('property_claim_level'),'heading':heading,'measurement':prop,'actual_object_movement_confirmed':False}
            if prop.get('orientation_sine',0)>.1:
                return f"대응 구성 구간의 표현이 {orientation(a)}에서 {orientation(b)}으로 달라진 후보; 문짝 방향·개폐 표현 또는 개방부 배치 변경 가능성(실제 이동 미확정)",basis
            if heading:
                return f'대응 구성 구간이 도면상 {heading}쪽으로 달라져 위치 조정 또는 표현 변경 가능성(실제 객체 이동 미확정)',basis
            if 'SOURCE_INTERVAL_LENGTH_CHANGED' in prop.get('change_types',[]):
                return '대응 구성 구간의 길이가 달라져 크기 또는 부품 표현 변경 가능성(실제 치수 미확정)',basis
    for p in facets:
        if p['kind']=='PAIRED_SYMBOL_OBJECT':
            aa=[next((a for i in p.get('source_anchor_ids',[]) if (a:=pool.get(i)) is not None),None) for pool in anchor_sets]
            if all(aa):
                delta=np.array(aa[1]['center'])-transform([aa[0]['center']],matrix)[0]
                h=direction(delta,tolerance)
                if h:return f'대응 기호의 관측 위치가 도면상 {h}쪽으로 달라짐; 문·창호 배치 변경 가능성(객체 이동 미확정)',{'kind':'PAIRED_SYMBOL_POSITION_ONLY','heading':h,'delta_native_px':delta.tolist(),'object_movement_confirmed':False}
        if p['kind']=='SAVED_CLOSED_PROFILE':
            m=p['original_reassessment']['matching_shape_alternatives'][0];h=direction(m['delta_native_px'],tolerance)
            return f"닫힌 윤곽이 도면상 {h}쪽으로 이동했을 가능성",{'kind':'EXISTING_TRANSLATED_PROFILE_CANDIDATE','heading':h}
        if p['kind']=='NATIVE_TEXT_ANCHOR':
            r=p['reference_geometry'][0];t=p['target_geometry'][0]
            if 'PROJECTED' in (r.get('status'),t.get('status')):continue
            delta=center(t['bbox'])-transform([center(r['bbox'])],matrix)[0];h=direction(delta,tolerance)
            if h:return f'표기 관측 영역이 도면상 {h}쪽으로 달라져 표기 배치 조정 가능성(판독 범위 차이 가능)',{'kind':'OBSERVED_WORD_POSITION_ONLY','heading':h,'delta_native_px':delta.tolist(),'text_anchor_movement_confirmed':False}
    return None,None


def apply(payload,rows,model=None):
    inventory=context_inventory(payload,model)
    objects={o['object_id']:o for o in payload.get('reference_object_relations',[])}
    walls={w['wall_id']:w for w in payload.get('reference_context_revalidation',{}).get('wall_sections',[])}
    anchors={a['anchor_id']:a for a in payload.get('observation_bundles',{}).get('reference',[])}
    anchor_sets=[anchors,{a['anchor_id']:a for a in payload.get('observation_bundles',{}).get('target',[])}]
    anchor_kinds={a['anchor_id']:a['kind'] for aa in payload.get('observation_bundles',{}).values() for a in aa}
    radii=[a['radius'] for a in anchors.values() if a.get('radius')];unit=float(np.median(radii)) if radii else 0.
    matrix=np.array(payload.get('alignment',{}).get('matrix_r2t',np.eye(3)),float)
    tolerance=max(float(payload.get('config',{}).get('pixel_tolerance',0)),float(payload.get('alignment',{}).get('fitting_metrics',{}).get('p95_px',0)))
    ledger=[]
    for event,semantic,row in zip(payload['events'],payload['interpretations'],rows):
        semantic.setdefault('prior_customer_description_ko',semantic['customer_description_ko'])
        semantic.setdefault('prior_room_name',semantic.get('room_name'))
        point,wall,obj,point_basis=source_position(event,semantic,objects,walls,anchors)
        keys,basis,sources,nearby=context_for_event(payload,event,semantic,model,inventory,point,wall,obj,walls,unit)
        direct_keys={cid(s['context_id']) for s in (wall or obj or {}).get('sides',[])}
        direct_keys.update(cid(k) for p in semantic.get('facets',[]) for k in p.get('reference_context_ids',[]))
        if model is not None:direct_keys.add(cid(lookup(model,point)))
        vicinity_only=[k for k in keys if k not in direct_keys]
        location=location_phrase(keys,inventory,point,basis,wall or obj)
        if location and any(names(inventory[k]) for k in keys) and all(k in vicinity_only for k in keys if names(inventory[k])):
            location+=' (공간 귀속 미확정)'
        if not location:
            frame=payload.get('reference_frame',{})
            if frame.get('width') and frame.get('height'):
                x,y=point/[frame['width'],frame['height']]
                vertical='상단' if y<1/3 else '하단' if y>2/3 else '중앙'
                horizontal='좌측' if x<1/3 else '우측' if x>2/3 else '중간'
                location=f'도면 {vertical} {horizontal} (공간 귀속 미확정)'
        role=object_name(event,semantic,obj,wall,row['변경 대상'],anchor_kinds)
        if nearby and role=='기하 요소':role='경계 주변 선·윤곽'
        if keys:
            named_keys=[k for k in keys if names(inventory[k])]
            space=' / '.join(group(inventory[k])+(' 인근(귀속 미확정)' if k in vicinity_only else '') for k in named_keys)+(' / 무명 영역' if len(named_keys)<len(keys) else '') if named_keys else '공간명 미확정 영역'
            row['공간']=space
            semantic['explanatory_space_names']=[group(inventory[k]) for k in keys]
        else:space=row['공간']
        subject=('Reference 기준 '+location+'의 ' if location else (space+' 인근의 ' if space!='미확정' else ''))+role
        types=event.get('change_types',[event['change_type']]);detail=row['변경 내용'];movement,measurement=movement_phrase(event,semantic,wall,matrix,tolerance,anchor_sets)
        if 'SYMBOL_CONTENT_CHANGED' in types:
            if semantic.get('has_verified_marking_change'):detail='표기가 '+detail.split(';')[0]
            else:detail='기호 내용 변화 가능성; 판독 미확정'
        elif 'DIMENSION_DIGITS_CHANGED' in types:detail=f"표기가 {semantic.get('before_value')} → {semantic.get('after_value')} (실제 부재 치수 미확정)"
        elif any(t.startswith('UNMATCHED_') for t in types):
            detail='Reference에서 '+str(semantic.get('before_value'))+' 관측; Target 대응·표기 이동·검출 누락 가능성' if semantic.get('before_value') else 'Target 관측의 Reference 대응 미확정; 추가 또는 관측 누락 가능성'
        elif wall:detail=movement;movement=None
        elif 'COMPOSED_LOCAL_GEOMETRY_CHANGED' in types:
            detail='원본 구성 선분·원호 부근에 차이 관측; '+('배치·크기·개폐 표현 변경 가능성' if obj else '형상 또는 배치 변경 가능성')
            if not movement:detail+='(대상 자체의 이동·크기 미확정)'
        elif 'TEXT_READING_DIFFERENCE' in types:
            before,after=semantic.get('before_value'),semantic.get('after_value')
            detail='문자 판독 차이; 표기 변경 가능성(판독·대응 미확정)'
            checks=[r for r in payload.get('fusion_reassessment',{}).get('native_text',[]) if r.get('native_before')==before and r.get('chosen_after')==after]
            if before and after and not any(r.get('reading_support_rejections') for r in checks):detail=f'판독 후보 {before} → {after}; 표기 변경 가능성(미확정)'
        elif 'RASTER_DIFFERENCE' in types:
            changes={r['change_id']:r for r in payload.get('changes',[])}
            members=[changes.get(i.removeprefix('raster:')) for i in event.get('raw_member_event_ids',[]) if i.startswith('raster:')]
            members=[r for r in members if r];added=sum(r['added_pixels'] for r in members);removed=sum(r['removed_pixels'] for r in members)
            detail=('선·윤곽 추가와 삭제' if added and removed else '선·윤곽 추가' if added else '선·윤곽 삭제' if removed else '원본 형상 차이')+' 관측; 형상·위치 조정 가능성(동일 객체 이동 미확정)'
        if movement:detail+='; '+movement
        row['변경 대상']=role;row['변경 내용']=('Reference 기준 '+location+': ' if location else '')+detail
        description=f"{subject}: {detail} [{row['검증 상태']}]"
        semantic['description_ko']=semantic['customer_description_ko']=description
        evidence=dict(event_id=event['event_id'],reference_context_ids=keys,context_basis=basis,reference_point_native=point.tolist(),
            reference_direct_or_point_context_ids=[k for k in keys if k in direct_keys],vicinity_only_context_ids=vicinity_only,
            localization_basis=point_basis,relative_location=location,reference_object_id=obj['object_id'] if obj else None,
            reference_wall_id=wall['wall_id'] if wall else None,nearby_boundary_ids=nearby,source_ids=sources,
            movement_explanation_evidence=measurement,direction_basis='DRAWING_UP_NORTH_RIGHT_EAST_NOT_VERIFIED_GEOGRAPHIC_NORTH',
            target_space_membership_inferred_from_reference=False,object_movement_confirmed=False,
            explanatory_vicinity_is_not_new_space_assignment=True,
            detection_class_and_number_unchanged=True)
        semantic['contextual_explanation_evidence']=evidence;ledger.append(evidence)
    payload['contextual_explanations']=dict(version=VERSION,reference_contexts=list(inventory.values()),events=ledger,
        changed_detection_or_correspondence=False,new_detector_or_CTX=False,unresolved_states_preserved=True)
    payload['explanation_version']=VERSION
    return payload
