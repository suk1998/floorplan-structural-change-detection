"""One public number with three explicit evidence levels; original facets stay intact."""
from floorplan_change.ui.event_view import customer_rows
from floorplan_change.comparison_report import csv_bytes

COLUMNS=['번호','공간','변경 대상','변경 유형','변경 내용','검증 상태']


def export_csv(rows):return csv_bytes(rows,COLUMNS)


def classify(event,semantic):
    types=event.get('change_types',[event['change_type']]);facets=semantic.get('facets',[])
    marking=any(('DIMENSION_DIGITS_CHANGED' in p['change_types']) or
        ('NATIVE_OCR_TEXT_CHANGED' in p['change_types'] and p.get('native_target_reading_supported')) or
        ('SYMBOL_CONTENT_CHANGED' in p['change_types'] and p.get('glyph_change_supported')) for p in facets)
    structural=any(p['kind']=='WALL_SECTION' or p.get('object_property_recheck',{}).get('physical_property_change_supported') or
        any(t in p['change_types'] for t in ('DIRECT_SPACE_CONNECTION_CHANGED','TRANSLATED_CLOSED_PROFILE_CANDIDATE')) for p in facets)
    structural |= 'RASTER_DIFFERENCE' in types
    return ('표기 변경 확인' if marking else '구조 변경 후보' if structural else '해석 미확정'),marking,structural


def present(payload,reference,target,semantic_enabled=True,context_model=None):
    rows=[];counts={k:0 for k in ('표기 변경 확인','구조 변경 후보','해석 미확정')}
    for number,(e,s) in enumerate(zip(payload['events'],payload['interpretations']),1):
        types=e.get('change_types',[e['change_type']]);before=s.get('before_value');after=s.get('after_value')
        facets=s.get('facets',[]);state,marking,structural=classify(e,s);counts[state]+=1
        prop=next((p['object_property_recheck'] for p in facets if p.get('object_property_recheck',{}).get('physical_property_change_supported')),None)
        wall=next((p['original_reassessment'] for p in facets if p['kind']=='WALL_SECTION'),None)
        if 'SYMBOL_CONTENT_CHANGED' in types:
            obj='문·창호 기호';kind='기호 표기';detail=f'{before} → {after}'
            number_only=next((p for p in facets if p.get('glyph_change_supported') and not p.get('glyph_reading_supported') and p.get('glyph_changed_components')==['NUMBER']),None)
            if number_only:
                detail=f"번호 {str(before).split('/')[-1]} → {str(after).split('/')[-1]} (유형 판독은 기존 후보 유지)"
            if not marking:detail+=' (판독 근거 부족)'
        elif 'DIMENSION_DIGITS_CHANGED' in types:
            obj='치수 표기';kind='숫자 변경';detail=f'{before} → {after} (실제 부재 치수는 별도 검증)'
        elif 'NATIVE_OCR_TEXT_CHANGED' in types or 'SPACE_NAME_CHANGED' in types:
            obj='공간명' if 'SPACE_NAME_CHANGED' in types else '문자·치수 표기';kind='표기 변경';detail=f'{before} → {after}'
            if not marking:detail='판독 차이 관측; 표기 변경 여부 미확정'
        elif wall:
            obj='공유 벽체 구간';kind='위치·두께 후보'
            g=wall['geometry'];detail=f"법선 이동 {g['normal_displacement_native_px']:.1f}px, 두께 {g['thickness_before']:.1f} → {g['thickness_after']:.1f}px"
        elif prop:
            obj='개방부·창호 구성';kind='원본 구간 변경 후보'
            detail=f"구간 길이 {prop['length_before_native_px']:.1f} → {prop['length_after_native_px']:.1f}px, 중심 이동 {sum(v*v for v in prop['delta_center_native_px'])**.5:.1f}px"
        elif 'COMPOSED_LOCAL_GEOMETRY_CHANGED' in types:
            obj='문·창호 주변';kind='주변 형상 차이';detail='주변 차이 관측; 대상 자체의 위치·크기 변경 미확정'
        elif 'TEXT_READING_DIFFERENCE' in types:
            obj='문자 판독';kind='판독 미확정';detail='판독 차이 관측; 표기 변경 여부 미확정'
        else:
            obj='기하 요소';kind='형상 변경 후보' if structural else '해석 미확정'
            detail='추가·삭제 또는 형상 차이 관측' if structural else '대응 및 변경 의미 미확정'
        if marking and prop:detail+='; 원본 구간 차이 후보 동반'
        if marking and 'COMPOSED_LOCAL_GEOMETRY_CHANGED' in types and not prop:detail+='; 주변 차이는 대상 크기 변경으로 확정하지 않음'
        space=s.get('room_name') or '미확정'
        if not semantic_enabled:space='설명 꺼짐';obj='관측 요소'
        s.setdefault('detailed_description_ko',s.get('description_ko'))
        s['customer_description_ko']=s['description_ko']=f'{space}: {obj} {detail} [{state}]'
        s['public_evidence_class']=e['public_evidence_class']=state
        s['has_verified_marking_change']=marking;s['has_structural_candidate']=structural
        rows.append(dict(zip(COLUMNS,[number,space,obj,kind,detail,state])))
    if semantic_enabled:
        from .contextual import apply
        semantic_fallback=[dict(s) for s in payload['interpretations']]
        row_fallback=[dict(r) for r in rows]
        try:
            payload=apply(payload,rows,context_model)
        except Exception as exc:
            payload['interpretations']=semantic_fallback;rows=row_fallback
            payload.pop('contextual_explanations',None)
            payload['explanation_failure']={'type':type(exc).__name__,'message':str(exc),'detection_and_matches_preserved':True}
    payload['viewer_rows']=customer_rows(payload['events'],payload['interpretations'],[f.page_index+1 for f in (reference,target)])
    payload['rows']=rows;payload['public_category_counts']=counts
    return payload
