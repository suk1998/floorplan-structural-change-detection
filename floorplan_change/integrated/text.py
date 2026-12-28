"""Reuse existing local PP-OCR and T1 without ontology or geometric suppression."""
from floorplan_change.performance import measured,stage

import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from comparison_validation.stage07_evidence_fusion.run_live_ocr import MODELS, observe_independently
from comparison_validation.stage07_evidence_fusion.integrated_runner import text_evidence, projected_box
from .assets import ROOT


def observation_cache_key(reference,target,geometry,model_root):
    from floorplan_change.cpu_runtime import thread_limit
    from floorplan_change.performance import optimized
    runtime=Path(os.environ.get('FSCD_RUNTIME_DIR',str(ROOT/'comparison_validation/final_integration_v1')))
    stamps=[]
    for name in MODELS['ppocrv6']:
        path=runtime/'runtime_models'/name/'inference.pdiparams'
        if not path.exists():path=model_root/name/'inference.pdiparams'
        info=path.stat();stamps.append((name,info.st_size,info.st_mtime_ns))
    paths=[Path(__file__),ROOT/'comparison_validation/stage07_evidence_fusion/run_live_ocr.py',
        ROOT/'floorplan_change/text_observation.py',ROOT/'floorplan_change/cpu_runtime.py',ROOT/'floorplan_change/ocr_resource.py']
    key=[reference.frame_id,target.frame_id,hashlib.sha256(geometry['subject_roi_mask'].tobytes()).hexdigest(),
        geometry['alignment_result'].target_to_reference.matrix.tolist(),MODELS['ppocrv6'],stamps,
        thread_limit() if optimized() else None,[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]]
    return hashlib.sha256(repr(key).encode()).hexdigest()


@measured('ocr_inference')
def local_observations(reference, target, geometry, cache):
    """Same existing PP-OCR views/adapter; isolate model runtime writes locally.

    Paddle mutates inference.yml during loading. Original model and research
    directories remain read-only, so only runtime model copies are supplied.
    """
    from floorplan_change.coordinates import transform_mask
    from floorplan_change.text_observation import make_ocr_views, map_view_polygon_to_native
    models = Path(os.environ.get('FSCD_RUNTIME_DIR',str(ROOT/'comparison_validation/final_integration_v1')))/'runtime_models'
    for name in MODELS['ppocrv6']:
        dest = models/name
        if not dest.exists():
            shutil.copytree(Path.home()/'.paddlex/official_models'/name, dest)
    det, rec = MODELS['ppocrv6']
    target_roi = np.asarray(geometry['subject_roi_mask'], dtype=bool)
    reference_roi = transform_mask(target_roi, geometry['alignment_result'].target_to_reference,
        source=target.native_coordinate, destination=reference.native_coordinate)
    from floorplan_change.ocr_resource import reader_session
    with reader_session(det,rec,models) as reader:
        records, timing = [], []
        for frame, mask in ((reference, reference_roi), (target, target_roi)):
            for view in make_ocr_views(frame.image, mask):
                if view.method not in ('FULL_ROI', 'OVERLAPPING_TILE'):
                    continue
                start = time.perf_counter()
                with stage('ocr_view',role=frame.role,view=view.view_id):
                    pages=list(reader.predict(view.image))
                for page in pages:
                    payload = page.json['res']
                    for index, (polygon, text, score) in enumerate(zip(payload['rec_polys'], payload['rec_texts'], payload['rec_scores'], strict=True)):
                        native = map_view_polygon_to_native(polygon, view)
                        xs, ys = native[:, 0], native[:, 1]
                        identity = ['ppocrv6', frame.frame_id, view.view_id, index, native.tolist(), str(text)]
                        oid = 'stage07-ocr:'+hashlib.sha256(json.dumps(identity, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()[:20]
                        records.append({'observation_id':oid, 'engine_id':'ppocrv6', 'model_version':det+'+'+rec,
                            'frame_role':frame.role, 'frame_id':frame.frame_id, 'coordinate_id':frame.native_coordinate.coordinate_id,
                            'source_view':view.method, 'source_view_id':view.view_id, 'native_polygon':native.tolist(),
                            'native_bbox_xyxy_edge':[float(xs.min()),float(ys.min()),float(xs.max()),float(ys.max())],
                            'raw_text':str(text), 'engine_score':float(score), 'execution_status':'SUCCEEDED',
                            'source_lineage':[frame.source_sha256,view.view_id]})
                timing.append({'role':frame.role, 'view':view.view_id, 'seconds':time.perf_counter()-start})
                print('existing-ppocrv6', frame.role, view.view_id, 'observations',len(records),flush=True)
    doc = {'observations':records, 'timing':timing, 'original_models_modified':False,
           'adapter_basis':'stage07 observe_independently; same models, views, mapping and identity'}
    (cache/'ppocrv6_live_observations.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf-8')
    return records


@measured('ocr_and_text_comparison')
def observe_changes(reference, target, geometry):
    model_root = Path.home()/'.paddlex/official_models'
    if any(not (model_root/m).is_dir() for m in MODELS['ppocrv6']):
        return [], [], {'status':'LOCAL_MODEL_UNAVAILABLE', 'geometric_detection_preserved':True}
    key=observation_cache_key(reference,target,geometry,model_root)
    cache = Path(os.environ.get('FSCD_RUNTIME_DIR',str(ROOT/'comparison_validation/final_integration_v1')))/'ocr_cache'/key
    destination = cache/'ppocrv6_live_observations.json'
    if destination.exists():
        doc = json.loads(destination.read_text(encoding='utf-8'))
        observations = doc['observations']
        execution = 'EXACT_INPUT_CACHE'
    else:
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK', 'True')
        observations = local_observations(reference, target, geometry, cache)
        execution = 'LOCAL_CPU_INFERENCE'
    valid = {reference.frame_id, target.frame_id}
    if any(o['frame_id'] not in valid for o in observations):
        raise ValueError('OCR cache frame mismatch')
    items, _, groups, links, _ = text_evidence(reference, target, geometry, observations)
    # Preserve every text item separately; unmatched/ambiguous items stay in the
    # evidence file, not automatically declared a textual change in the UI.
    candidates = [i for i in items if i['observations'].get('correspondence', {}).get('status') == 'ONE_TO_ONE']
    events = [{'event_id':i['evidence_id'], 'source_evidence_ids':i['source_observation_ids'],
               'change_type':'TEXT_READING_DIFFERENCE', 'verification_status':'REVIEW',
               'verification_reason_codes':i['reason_codes']+['OCR_READING_NOT_PHYSICAL_CHANGE'],
               'reference_geometry':[i['reference_geometry']], 'target_geometry':[i['target_geometry']]}
              for i in candidates]
    readings = [{'event_id':i['evidence_id'], 'before_value':i['observations']['before'],
                 'after_value':i['observations']['after'],
                 'description_ko':f"문자 표기 후보가 ‘{i['observations']['before']}’에서 ‘{i['observations']['after']}’로 달리 판독됐습니다. 오인식·대응 오류 여부를 확인해야 합니다.",
                 'text_relation':i['observations']['text_relation']} for i in candidates]
    return events, readings, {'status':execution, 'cache_path':str(destination), 'observations':len(observations),
        'one_to_one_reading_changes':len(events), 'all_text_evidence':items,
        'unmatched_or_ambiguous_items':len(items)-len(events), 'physical_text_change_confirmed':False,
        'model':'ppocrv6', 'new_detector':False, 'TBox_used':False}
