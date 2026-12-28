"""Private actual-PDF benchmark. Never commit input PDFs or generated evidence."""
import argparse,hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from floorplan_change.cpu_runtime import configure_environment,configure_opencv
configure_environment();configure_opencv()
from floorplan_change.performance import Profile,stage
from floorplan_change.ui.pdf_loader import load_frame_bytes
from floorplan_change.ui.final_workflow import understand,analyze
from floorplan_change.quality_fusion.engine import marked,plain
from floorplan_change.quality_fusion.presentation import export_csv
import cv2
import numpy as np


def canonical(value):
    """Remove execution metadata only; keep all readings, scores and geometry."""
    omitted={'performance_profile','elapsed_seconds','seconds','started_utc','cache_path','timing',
        'raw_OCR_execution','status_cache','runtime_cache','source_pdf','_source_pdf'}
    if isinstance(value,dict):return {k:canonical(v) for k,v in value.items() if k not in omitted}
    if isinstance(value,(tuple,list)):return [canonical(v) for v in value]
    if isinstance(value,str) and value in ('EXACT_INPUT_CACHE','LOCAL_CPU_INFERENCE'):return 'OCR_OBSERVATIONS_AVAILABLE'
    return value


def sha(value):return hashlib.sha256(value).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--reference',type=Path,required=True);ap.add_argument('--target',type=Path,required=True)
    ap.add_argument('--page',type=int,required=True);ap.add_argument('--roi',nargs=4,type=float,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--warm',action='store_true');args=ap.parse_args()
    out=args.out.resolve()
    if out.is_relative_to(ROOT):raise ValueError('Actual-plan evidence must stay outside the public code tree')
    out.mkdir(parents=True,exist_ok=False)
    os.environ['FSCD_RUNTIME_DIR']=str(out/'runtime')
    sources=[(p.name,p.read_bytes()) for p in (args.reference,args.target)]
    with Profile('actual_pdf_cold_workflow') as profile:
        frames=[load_frame_bytes(data,name,role,page=args.page) for (name,data),role in zip(sources,('REFERENCE','TARGET'))]
        u=understand(frames[0],sources[0]);payload,g=analyze(*frames,sources,args.roi,u)
        with stage('outputs'):
            png=cv2.imencode('.png',marked(frames[1].image,payload,'target',g))[1].tobytes();csv=export_csv(payload['rows'])
    reports={'cold':profile.report()}
    (out/'cold_profile.json').write_text(json.dumps(reports['cold'],indent=2),encoding='utf8')
    (out/'result.json').write_text(json.dumps(payload,ensure_ascii=False),encoding='utf8')
    (out/'unified_reference.json').write_text(json.dumps(u.runtime_packet['unified'],ensure_ascii=False),encoding='utf8')
    (out/'target_changes.png').write_bytes(png);(out/'changes.csv').write_bytes(csv)
    np.savez_compressed(out/'masks.npz',added=g['added_mask'],removed=g['removed_mask'],comparable=g['comparison_mask'])
    evidence=canonical(plain(payload))
    (out/'semantic_result.json').write_text(json.dumps(evidence,ensure_ascii=False,sort_keys=True),encoding='utf8')
    hashes=dict(semantic=sha(json.dumps(evidence,ensure_ascii=False,sort_keys=True).encode()),csv=sha(csv),png=sha(png),
        added=sha(g['added_mask'].tobytes()),removed=sha(g['removed_mask'].tobytes()),
        alignment=sha(g['alignment_result'].reference_to_target.matrix.tobytes()),
        unified=sha(json.dumps(u.runtime_packet['unified'],sort_keys=True,ensure_ascii=False).encode()),
        ctx=sha(u.components.tobytes()) if u.components is not None else None)
    if args.warm:
        with Profile('actual_pdf_warm_comparison') as warm:
            repeat,rg=analyze(*frames,sources,args.roi,u)
        reports['warm']=warm.report()
        (out/'warm_profile.json').write_text(json.dumps(reports['warm'],indent=2),encoding='utf8')
        (out/'warm_semantic_result.json').write_text(json.dumps(canonical(plain(repeat)),ensure_ascii=False,sort_keys=True),encoding='utf8')
        assert canonical(plain(repeat))==evidence,'Warm semantic output differs'
        assert np.array_equal(g['added_mask'],rg['added_mask']) and np.array_equal(g['removed_mask'],rg['removed_mask'])
    failure={k:payload[k] for k in ('constraint_failure','cooperative_failure','explanation_failure') if payload.get(k)}
    errors=payload.get('errors',[])
    report=dict(profiles=reports,hashes=hashes,errors=errors,failures=failure,geometry_regions=len(payload['changes']),
        warm_semantic_and_masks_exact=bool(args.warm),
        events=len(payload['events']),runtime_observations=payload.get('runtime_observation_generation'),
        reference=u.summary(),project_completed=False)
    (out/'performance.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(dict(cold_seconds=reports['cold']['wall_seconds'],CPU_seconds=reports['cold']['cpu_seconds'],
        peak_MiB=reports['cold']['rss_peak_bytes']/2**20,events=report['events'],errors=errors,failures=failure)),flush=True)
    assert not failure and not errors


if __name__=='__main__':main()
