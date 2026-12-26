"""A small customer contract; all source evidence remains in the internal JSON."""
from floorplan_change.ui.event_view import customer_rows
from floorplan_change.comparison_report import csv_bytes

COLUMNS=['번호','공간','변경 대상','변경 유형','변경 내용','검증 상태']

def export_csv(rows):
    return csv_bytes(rows,COLUMNS)


def present(payload,reference,target,semantic_enabled=True):
    rows=[]
    for number,(e,s) in enumerate(zip(payload['events'],payload['interpretations']),1):
        types=e.get('change_types',[e['change_type']]);before=s.get('before_value');after=s.get('after_value')
        facets=s.get('facets',[]);kinds={p['kind'] for p in facets}
        if 'SYMBOL_CONTENT_CHANGED' in types:
            obj='문·창호 기호';kind='기호 표기';detail=f'{before} → {after}'
        elif 'DIMENSION_DIGITS_CHANGED' in types:
            obj='치수 표기';kind='숫자 변경';detail=f'{before} → {after} (구분자 해석 미확정)'
        elif 'NATIVE_OCR_TEXT_CHANGED' in types:
            obj='문자·치수 표기';kind='표기 변경';detail=f'{before} → {after}'
        elif 'WALL_SECTION' in kinds:
            obj='공유 벽체 구간';kind='벽체 형상 후보';detail='원본 양면과 구간 형상 차이 관측'
        elif 'COMPOSED_LOCAL_GEOMETRY_CHANGED' in types:
            obj='문·창호 구성 후보';kind='국소 형상';detail='대응 부품 주변 형상 차이'
        elif 'TRANSLATED_CLOSED_PROFILE_CANDIDATE' in types:
            obj='닫힌 윤곽 후보';kind='이동 후보';detail='이전 위치 삭제·새 위치 추가와 형상 대응'
        elif 'TEXT_READING_DIFFERENCE' in types:
            obj='문자 표기';kind='판독 차이';detail=f'{before} → {after}'
        else:
            obj='기하 요소';kind='형상 변경 후보';detail='추가·삭제 또는 형상 차이 관측'
        space=s.get('room_name') or '미확정'
        if not semantic_enabled:space='설명 꺼짐';obj='관측 요소'
        description=f'{space}: {obj} {detail}'
        s.setdefault('detailed_description_ko',s.get('description_ko'))
        s['customer_description_ko']=description;s['description_ko']=description
        rows.append(dict(zip(COLUMNS,[number,space,obj,kind,detail,'검토 필요'])))
    payload['viewer_rows']=customer_rows(payload['events'],payload['interpretations'],[f.page_index+1 for f in (reference,target)])
    payload['rows']=rows
    return payload
