"""FSCD user review UI. Run: python -m streamlit run fscd_app.py"""
import hashlib,json,os
from threading import Lock
from contextlib import contextmanager
from collections import OrderedDict
from floorplan_change.cpu_runtime import configure_environment,configure_opencv
from floorplan_change.performance import Profile,stage
configure_environment();configure_opencv()
import cv2
import numpy as np
import streamlit as st
from floorplan_change.registration import AlignmentError
from floorplan_change.ui.pdf_loader import load_frame_bytes,pdf_count
from floorplan_change.ui.final_workflow import UI_VERSION,analyze,understand,sync_inputs,clear_inputs,reset_analysis,accept_roi,fingerprint
from floorplan_change.ui.final_roi import HTML as ROI_HTML,CSS as ROI_CSS,JS as ROI_JS,roi_picker
from floorplan_change.ui.event_component import HTML,CSS,JS,event_viewer,_encoded
from floorplan_change.quality_fusion.engine import marked
from floorplan_change.quality_fusion.presentation import export_csv
from floorplan_change.runtime_observations import observation_revision

st.set_page_config(page_title='FSCD · 도면 변경 비교',layout='wide')
st.title('FSCD 도면 변경 비교')
st.caption('승인도와 실시도를 올리고, 비교할 영역을 확인한 뒤 변경 내용을 검토하세요.')
if os.environ.get('FSCD_CLOUD_DEPLOYMENT')=='1':
    st.warning('공개 실험 앱입니다. 업로드한 PDF는 Streamlit 서버에서 처리됩니다. '
               '기밀·개인정보가 포함된 도면은 업로드하지 마세요. 파일당 최대 100 MB입니다.')
    st.caption('PP-OCRv6 영어·중국어 중심 모델을 사용하며 한글 인식은 보장하지 않습니다. '
               '동시에 한 건씩 비교하며 대형 도면의 메모리·처리 시간은 보장하지 않습니다.')
viewer=st.components.v2.component('fscd_final_viewer',html=HTML,css=CSS,js=JS)
picker=st.components.v2.component('fscd_final_roi',html=ROI_HTML,css=ROI_CSS,js=ROI_JS)

@st.cache_resource(show_spinner=False)
def cloud_analysis_lock():return Lock()

@st.cache_resource(show_spinner=False)
def prepare_cloud_models():
    from floorplan_change.cloud_deployment import ensure_cloud_models
    return ensure_cloud_models()


@contextmanager
def analysis_slot():
    lock=cloud_analysis_lock() if os.environ.get('FSCD_CLOUD_DEPLOYMENT')=='1' else None
    with stage('analysis_queue_wait'):
        if lock is not None:lock.acquire()
    try:yield
    finally:
        if lock is not None:lock.release()


def frame_bytes(data,name,role,page):
    key=(hashlib.sha256(data).hexdigest(),role,page,2.)
    cache=st.session_state.setdefault('_frame_cache',{})
    if role in cache and cache[role][0]==key:
        with stage('pdf_frame_cache',hit=True,role=role):return cache[role][1]
    frame=load_frame_bytes(data,name,role,page=page,zoom=2.)
    cache[role]=(key,frame)
    return frame


@st.cache_data(show_spinner=False,max_entries=4)
def page_count(data):return pdf_count(data)


def input_changed(reference=False):
    st.session_state.pop('_display_cache',None)
    st.session_state.setdefault('_frame_cache',{}).pop('REFERENCE' if reference else 'TARGET',None)
    if reference:clear_inputs(st.session_state)
    else:
        reset_analysis(st.session_state)
        for key in ('roi_scope','draft_roi','confirmed_roi','roi_event'):st.session_state.pop(key,None)


def record_error(stage,exc):
    st.session_state.setdefault('ui_errors',[]).append(dict(stage=stage,type=type(exc).__name__,message=str(exc),performance_profile=getattr(exc,'performance_profile',None)))


def load_input(file,role):
    if file is None:return None,None
    data=file.getvalue();sha=hashlib.sha256(data).hexdigest()
    try:
        count=page_count(data)
        page=int(st.number_input(role+' 페이지',min_value=1,max_value=count,value=1,step=1,key='page_'+role+'_'+sha))
        st.caption(f'{file.name} · {count}페이지 중 {page}페이지')
        with Profile('pdf_input_'+role) as profile:
            frame=frame_bytes(data,file.name,role.upper(),page)
        previous=st.session_state.setdefault('_input_profiles',{}).get(role,{})
        report=profile.report()
        st.session_state._input_profiles[role]=dict(latest=report,last_render=report if any(r['stage']=='pdf_render' for r in report['stages']) else previous.get('last_render'))
        return frame,(file.name,data)
    except Exception as exc:
        record_error(role+' PDF 입력',exc)
        st.error('PDF를 불러오지 못했습니다. 파일 상태와 암호 설정, 선택한 페이지를 확인해주세요.')
        return None,None


def display_asset(key,create):
    cache=st.session_state.setdefault('_display_cache',OrderedDict())
    if key not in cache:
        cache[key]=create()
        while len(cache)>6:cache.popitem(last=False)
    cache.move_to_end(key)
    return cache[key]


def ctx_preview(frame,u):
    canvas=frame.image.copy()
    if u.components is None:return canvas
    mask=u.components;x,y=np.rint(u.grid['origin_native']).astype(int);size=u.grid['cell_size_native_px']
    color=np.zeros((*mask.shape,3),np.uint8)
    for cid in np.unique(mask):
        if cid:color[mask==cid]=[(int(cid)*71)%190+50,(int(cid)*43)%190+50,(int(cid)*113)%190+50]
    color=cv2.resize(color,None,fx=size,fy=size,interpolation=cv2.INTER_NEAREST)
    valid=cv2.resize(np.uint8(mask>0),(color.shape[1],color.shape[0]),interpolation=cv2.INTER_NEAREST)>0
    h,w=min(color.shape[0],frame.height-y),min(color.shape[1],frame.width-x)
    if h>0 and w>0 and x>=0 and y>=0:
        crop=canvas[y:y+h,x:x+w];blend=cv2.addWeighted(crop,.68,color[:h,:w],.32,0);crop[valid[:h,:w]]=blend[valid[:h,:w]]
    return canvas


st.session_state.project_review_status='AWAITING_USER_REVIEW'
left,right=st.columns(2)
with left:
    st.subheader('Reference 승인도')
    ref_file=st.file_uploader('승인도 PDF',type=['pdf'],key='reference_pdf',on_change=input_changed,args=(True,))
    reference,ref_source=load_input(ref_file,'Reference')
with right:
    st.subheader('Target 실시도')
    target_file=st.file_uploader('실시도 PDF',type=['pdf'],key='target_pdf',on_change=input_changed,args=(False,))
    target,target_source=load_input(target_file,'Target')
both=reference is not None and target is not None
if reference is None:
    st.session_state.pop('understanding',None);st.session_state.pop('understanding_frame',None)
if reference is not None and st.session_state.get('understanding_frame') not in (None,reference.frame_id):
    st.session_state.pop('understanding',None);st.session_state.pop('understanding_frame',None)
if both:sync_inputs(st.session_state,reference,target)
else:reset_analysis(st.session_state)

actions=st.columns(2)
with actions[0]:
    if st.button('Reference 이해하기',disabled=reference is None,width='stretch',key='understand'):
        with st.spinner('승인도의 공간과 객체 정보를 읽고 있습니다.'):
            try:
                with Profile('reference_action') as action_profile:
                    key=(reference.frame_id,observation_revision())
                    prior=st.session_state.get('understanding')
                    cached=prior is not None and st.session_state.get('_understanding_key')==key and not prior.runtime_packet['errors']
                    if cached:
                        with stage('reference_understanding_cache',hit=True):pass
                    else:
                        with analysis_slot():st.session_state.understanding=understand(reference,ref_source)
                        st.session_state._understanding_key=key
                        st.session_state.pop('_reference_cache_profile',None)
                    st.session_state.understanding_frame=reference.frame_id
                if cached:st.session_state._reference_cache_profile=action_profile.report()
                else:st.session_state.understanding.performance_profile=action_profile.report()
            except Exception as exc:
                if 'action_profile' in globals() and hasattr(action_profile,'wall'):exc.performance_profile=action_profile.report()
                record_error('Reference 이해',exc);st.warning('공간 정보를 충분히 읽지 못했습니다. 도면의 기하 차이는 계속 비교할 수 있습니다.')
confirmed=st.session_state.get('confirmed_roi') if both else None
with actions[1]:
    if st.button('차이점 찾기',type='primary',disabled=not both or confirmed is None,width='stretch',key='analyze'):
        reset_analysis(st.session_state)
        with st.spinner('두 도면을 분석하고 변경 내용을 정리하고 있습니다.'):
            try:
                with Profile('analysis_action') as action_profile,analysis_slot():
                    if os.environ.get('FSCD_CLOUD_DEPLOYMENT')=='1':
                        try:
                            with stage('model_provision'):prepare_cloud_models()
                        except Exception as exc:
                            record_error('OCR 모델 준비',exc);st.warning('OCR 모델을 준비하지 못했습니다. 기하 비교는 계속하며 문자 해석은 제한될 수 있습니다.')
                    result,geometry=analyze(reference,target,[ref_source,target_source],confirmed,st.session_state.get('understanding'))
                result['performance_profile']=action_profile.report()
                st.session_state.comparison=result;st.session_state.geometry=geometry;st.session_state.analysis_fingerprint=fingerprint(reference,target,confirmed)
            except AlignmentError as exc:
                if 'action_profile' in globals() and hasattr(action_profile,'wall'):exc.performance_profile=action_profile.report()
                record_error('도면 정합',exc);st.error('두 도면의 대응 위치를 확인하지 못했습니다. 페이지와 비교 영역을 확인해주세요. 변경 없음으로 처리하지 않았습니다.')
            except Exception as exc:
                if 'action_profile' in globals() and hasattr(action_profile,'wall'):exc.performance_profile=action_profile.report()
                record_error('변경 분석',exc);st.error('분석을 마치지 못했습니다. 입력 PDF와 비교 영역을 확인한 뒤 다시 실행해주세요.')
u=st.session_state.get('understanding')
if u is not None:
    labels=list(dict.fromkeys(s['candidate'] for s in u.labels))
    if labels:st.caption('승인도에서 읽은 공간명: '+', '.join(labels))
    else:st.info('승인도의 공간명·객체 정보를 충분히 확인하지 못했습니다. 기하 차이 비교는 사용할 수 있습니다.')
    with st.expander('Reference 공간 영역 보기',expanded=False):
        st.image(display_asset(('ctx',reference.frame_id,id(u)),lambda:cv2.imencode('.png',ctx_preview(reference,u))[1].tobytes()),caption='관측된 공간 영역입니다. 열린 공간과 미확정 영역을 포함합니다.',width='stretch')
payload=st.session_state.get('comparison')
if payload is None:
    preview_left,preview_right=st.columns(2)
    with preview_left:
        st.markdown('**Reference 원본**')
        if reference is not None:st.image(cv2.cvtColor(reference.image,cv2.COLOR_BGR2RGB),width='stretch')
        else:st.info('승인도 PDF를 선택하세요.')
    with preview_right:
        st.markdown('**Target 원본 · ROI 지정**')
        if both:
            scope=st.session_state.roi_scope;component_key='roi_picker_'+scope
            def roi_changed():accept_roi(st.session_state,st.session_state[component_key].selection,scope)
            roi_picker(picker,target.image,scope,st.session_state.get('draft_roi'),roi_changed,encoded=display_asset(('original',target.frame_id),lambda:_encoded(target.image)))
            if st.session_state.get('confirmed_roi') is not None:st.success('비교 범위가 확인됐습니다. 차이점 찾기를 실행하세요.')
            else:st.caption('실시도에서 비교할 영역을 드래그하거나 기본 범위를 확인하세요. 승인도의 대응 영역을 함께 비교합니다.')
            if st.button('ROI 확인',disabled=st.session_state.get('draft_roi') is None,width='stretch',key='confirm_roi'):
                st.session_state.confirmed_roi=tuple(st.session_state.draft_roi);st.rerun()
        elif target is not None:st.image(cv2.cvtColor(target.image,cv2.COLOR_BGR2RGB),width='stretch')
        else:st.info('실시도 PDF를 선택하세요.')
    if not both:st.caption('두 PDF와 페이지를 선택하면 비교 영역을 지정할 수 있습니다.')
else:
    rows=payload['rows'];events=payload['events'];heading,edit=st.columns([4,1]);heading.subheader(f'변경 검토 · {len(events)}개 항목')
    if edit.button('ROI 수정',width='stretch',key='edit_roi'):
        reset_analysis(st.session_state);st.session_state.confirmed_roi=None;st.rerun()
    if payload.get('constraint_failure') or payload.get('cooperative_failure') or payload.get('explanation_failure') or payload.get('errors'):
        st.warning('일부 공간·객체 해석은 미확정입니다. 확인 가능한 변경과 설명을 표시했습니다.')
    st.caption('표기 변경 확인 · 구조 변경 후보 · 해석 미확정을 구분합니다. 방향은 도면상 방향이며, 미확정 이동은 가능성으로 설명합니다.')
    if rows:
        choices=[r['번호'] for r in rows]
        if st.session_state.get('selected_change') not in choices:st.session_state.selected_change=choices[0]
        selected=st.selectbox('변경 항목 선택',choices,key='selected_change',format_func=lambda n:f"{n}. {rows[n-1]['공간']} · {rows[n-1]['변경 대상']} · {rows[n-1]['검증 상태']}")
        st.write(payload['interpretations'][selected-1]['customer_description_ko']);view_key='viewer_'+st.session_state.analysis_fingerprint
        def choose_from_viewer():
            clicked=st.session_state[view_key].clicked
            if clicked in choices:st.session_state.selected_change=clicked
        event_viewer(viewer,reference.image,target.image,events,payload['viewer_rows'],selected,key=view_key,on_clicked_change=choose_from_viewer,
            encoded={role:display_asset(('original',frame.frame_id),lambda frame=frame:_encoded(frame.image)) for role,frame in (('reference',reference),('target',target))})
        st.markdown('**변경 목록**')
        def choose_from_table():
            selected_rows=st.session_state.result_table.selection.rows
            if selected_rows:st.session_state.selected_change=rows[selected_rows[0]]['번호']
        st.dataframe(rows,hide_index=True,width='stretch',height=320,key='result_table',on_select=choose_from_table,selection_mode='single-row')
    else:st.info('지정한 비교 영역에서 표시할 변경 항목을 찾지 못했습니다. 미세하거나 작은 차이는 누락될 수 있습니다.')
    downloads=st.columns(2);ok,png=cv2.imencode('.png',marked(target.image,payload,'target',st.session_state.geometry))
    if ok:downloads[0].download_button('Target PNG 내보내기',png.tobytes(),'target_changes.png','image/png',width='stretch')
    downloads[1].download_button('6열 CSV 내보내기',export_csv(rows),'changes.csv','text/csv',width='stretch')
with st.expander('상세 검토',expanded=False):
    st.caption('원본 관측, 내부 ID, 처리 정보와 상세 판단 근거를 보존합니다.')
    if both:st.json(dict(reference=reference.metadata(),target=target.metadata(),draft_ROI=st.session_state.get('draft_roi'),confirmed_ROI=st.session_state.get('confirmed_roi')),expanded=False)
    if u is not None:st.write('Reference 관측 자료');st.json(u.summary(),expanded=False)
    if payload is not None:
        st.write('실행·검증 정보');st.json(dict(user_workflow=payload.get('user_workflow'),execution=payload.get('baseline_replay'),metrics=payload.get('metrics'),errors=payload.get('errors')),expanded=False)
        if rows:st.write('선택 항목의 원본 근거와 대안');st.json(payload['interpretations'][st.session_state.selected_change-1],expanded=False)
        st.download_button('전체 상세 근거 JSON 내보내기',json.dumps(payload,ensure_ascii=False,indent=2).encode('utf8'),'change_evidence.json','application/json')
    reports=dict(pdf_inputs=st.session_state.get('_input_profiles',{}),reference=getattr(u,'performance_profile',None),reference_cache=st.session_state.get('_reference_cache_profile'),comparison=payload.get('performance_profile') if payload else None)
    if any(reports.values()):
        st.write('실행 단계별 CPU·메모리 계측')
        st.json(reports,expanded=False)
        st.download_button('성능 진단 JSON 내보내기',json.dumps(reports,ensure_ascii=False,indent=2).encode('utf8'),'performance.json','application/json')
    if st.session_state.get('ui_errors'):st.json(st.session_state.ui_errors,expanded=False)
    st.caption('이 UI는 사용자 검토 대기 상태입니다. 프로젝트 완료로 처리하지 않았습니다.')
