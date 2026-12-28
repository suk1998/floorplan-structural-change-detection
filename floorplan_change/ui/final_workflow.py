"""User workflow and live input adapter. Detection criteria are owned by the engine."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import hashlib,json,tempfile
from pathlib import Path

from floorplan_change.integrated.engine import compare as existing_live_baseline
from floorplan_change.quality_fusion.engine import compare,understand_reference,default_config
from floorplan_change.runtime_observations import prepare
from floorplan_change.runtime_observations.registry import scope
from floorplan_change.performance import Profile,current_profile,resources,optimized,stage

UI_VERSION='fscd-user-ui/1'


def identity(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode('utf8')).hexdigest()[:24]


def valid_bounds(bounds):
    try:
        a,b,c,d=map(float,bounds)
        return 0<=a<c<=1 and 0<=b<d<=1
    except (TypeError,ValueError):return False


def bounds_from_selection(selection):
    if not selection or selection.get('state')!='complete':return None
    points=selection.get('points')
    if not isinstance(points,list) or len(points)!=4:return None
    try:
        xs,ys=zip(*points);bounds=(min(xs),min(ys),max(xs),max(ys))
    except (TypeError,ValueError):return None
    return tuple(map(float,bounds)) if valid_bounds(bounds) else None


def roi_scope(reference_sha,target_frame):
    return identity([reference_sha,target_frame.frame_id])


def reset_analysis(state):
    for key in ('comparison','geometry','analysis_fingerprint','selected_change','result_table'):
        state.pop(key,None)
    for key in list(state.get('_display_cache',{})):
        if key[0] in ('target_png','evidence'):state['_display_cache'].pop(key,None)


def clear_inputs(state):
    reset_analysis(state)
    for key in ('understanding','understanding_frame','roi_scope','draft_roi','confirmed_roi','roi_event'):
        state.pop(key,None)


def sync_inputs(state,reference,target):
    if state.get('understanding_frame')!=reference.frame_id:
        state.pop('understanding',None);state.pop('understanding_frame',None)
    pair=identity([reference.frame_id,target.frame_id])
    if pair!=state.get('frame_pair'):
        reset_analysis(state);state['frame_pair']=pair
    state['reference_frame_id']=reference.frame_id
    scope=roi_scope(reference.source_sha256,target)
    if state.get('roi_scope')!=scope:
        state['roi_scope']=scope;state['draft_roi']=tuple(default_config(target).roi)
        state['confirmed_roi']=None;state.pop('roi_event',None)


def accept_roi(state,selection,scope):
    if not selection or selection.get('image_id')!=scope:return False
    token=selection.get('event_id')
    if not token or token==state.get('roi_event'):return False
    state['roi_event']=token
    if selection.get('state')=='cleared':
        state['draft_roi']=None;state['confirmed_roi']=None;reset_analysis(state);return True
    bounds=bounds_from_selection(selection)
    if bounds is None:return False
    if state.get('draft_roi')!=bounds:
        state['draft_roi']=bounds;state['confirmed_roi']=None;reset_analysis(state)
    return True


def fingerprint(reference,target,bounds):
    return identity([UI_VERSION,reference.frame_id,target.frame_id,bounds])


def live_baseline(reference,target,sources,config):
    # This is exactly the existing engine's live fallback. Completed experiment
    # results are not consulted; source-keyed raw OCR observations may be reused.
    value,geometry=existing_live_baseline(reference,target,sources,config=config)
    return value,geometry,dict(status='LIVE_CURRENT_PDF_EXECUTED',saved_change_result_used=False,
        raster_executed_on_current_frames=True,raw_OCR_execution=value.get('text_observation_evidence',{}).get('status'))


def compatible_packet(packet,frame,revision):
    return bool(packet and packet['frame_id']==frame.frame_id and packet.get('_observation_revision')==revision)


def _analyze(reference,target,sources,bounds,understanding=None):
    if not valid_bounds(bounds):raise ValueError('비교할 영역을 먼저 지정하고 확인해주세요.')
    if len(sources)!=2 or any(hashlib.sha256(source[1]).hexdigest()!=frame.source_sha256 for source,frame in zip(sources,(reference,target))):
        raise ValueError('PDF 입력이 변경되었습니다. 파일과 페이지를 다시 확인해주세요.')
    config=replace(default_config(target),roi=tuple(bounds))
    started=datetime.now(timezone.utc).isoformat()
    with tempfile.TemporaryDirectory(prefix='fscd_live_inputs_') as folder:
        paths=[]
        for role,(_,data) in zip(('reference','target'),sources):
            path=Path(folder)/(role+'.pdf');path.write_bytes(data);paths.append(path)
        prior=getattr(understanding,'runtime_packet',None)
        from floorplan_change.runtime_observations import observation_revision
        revision=observation_revision()
        rp=prior if compatible_packet(prior,reference,revision) else prepare(reference,sources[0][1])
        cached=rp.get('_target_packet_cache') if optimized() else None
        if cached and cached['key']==(target.frame_id,revision):
            with stage('unified_map_cache',hit=True,role=target.role):tp=cached['packet']
        else:
            tp=prepare(target,sources[1][1])
            if optimized() and not tp['errors']:rp['_target_packet_cache']=dict(key=(target.frame_id,revision),packet=tp)
        with resources(),scope([rp,tp]):
            value,geometry=compare(reference,target,paths,config=config,understanding=understanding,
                semantic_enabled=True,fusion_enabled=True,constraints_enabled=True,baseline_provider=live_baseline)
        value['runtime_observation_generation']=[dict(frame_id=p['frame_id'],counts=p['unified']['counts'],
            provenance=p['provenance'],errors=p['errors']) for p in (rp,tp)]
        for packet in (rp,tp):
            for error in packet['errors']:
                value.setdefault('errors',[]).append(dict(stage=error.get('stage','RUNTIME_OBSERVATION_GENERATION'),
                    type=error.get('type','ObservationUnavailable'),message=error.get('error',''),
                    frame_id=packet['frame_id'],geometric_detection_preserved=True))
    value['user_workflow']=dict(version=UI_VERSION,input_mode='UPLOADED_PDF_BYTES',started_utc=started,
        original_file_names=[s[0] for s in sources],page_numbers=[f.page_index+1 for f in (reference,target)],
        source_sha256=[f.source_sha256 for f in (reference,target)],confirmed_target_roi=list(bounds),
        saved_experiment_result_loaded=False,detection_parameters=asdict(config),
        project_status='AWAITING_USER_REVIEW',project_completed=False)
    return value,geometry


def _understand(frame,source):
    with tempfile.TemporaryDirectory(prefix='fscd_reference_input_') as folder:
        path=Path(folder)/'reference.pdf';path.write_bytes(source[1])
        packet=prepare(frame,source[1])
        with scope([packet]):return understand_reference(frame,path)


def analyze(reference,target,sources,bounds,understanding=None):
    if current_profile() is not None:return _analyze(reference,target,sources,bounds,understanding)
    try:
        with Profile('difference_analysis') as profile:
            value,geometry=_analyze(reference,target,sources,bounds,understanding)
    except Exception as exc:
        exc.performance_profile=profile.report();raise
    value['performance_profile']=profile.report()
    return value,geometry


def understand(frame,source):
    if current_profile() is not None:return _understand(frame,source)
    try:
        with Profile('reference_understanding') as profile:
            value=_understand(frame,source)
    except Exception as exc:
        exc.performance_profile=profile.report();raise
    value.performance_profile=profile.report()
    return value
