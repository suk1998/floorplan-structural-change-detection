"""Local real-PDF validation; inputs/results must remain outside the public repo."""
import argparse,ast,csv,io,json,sys
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,streamlit as st
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest
from streamlit.runtime.uploaded_file_manager import UploadedFile,UploadedFileRec
from streamlit.proto.Common_pb2 import FileURLs
from floorplan_change.ui.pdf_loader import load_frame_bytes
from floorplan_change.quality_fusion.engine import plain
from floorplan_change.integrated.engine import digest
from floorplan_change.integrated.assets import read as original_read
from floorplan_change.unified_symbol_map import draw_review_candidates
from floorplan_change.runtime_observations import prepare
from floorplan_change.runtime_observations.registry import scope
from floorplan_change.quality_fusion.engine import default_config

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--reference',type=Path,required=True);parser.add_argument('--target',type=Path,required=True)
    parser.add_argument('--reference-page',type=int,default=1);parser.add_argument('--target-page',type=int,default=1)
    parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();out=args.out.resolve()
    if out.is_relative_to(ROOT):raise ValueError('Keep real drawing evidence outside the public deployment tree')
    out.mkdir(parents=True,exist_ok=False)
    sources=[(p.name,p.read_bytes()) for p in (args.reference,args.target)]
    files=[UploadedFile(UploadedFileRec(str(i),n,'application/pdf',d),FileURLs()) for i,(n,d) in enumerate(sources)]
    outputs={};original=DeltaGenerator.download_button;original_top=st.download_button
    def download(self,label,data,file_name=None,mime=None,**kw):
        outputs[file_name]=bytes(data);return original(self,label,data,file_name,mime,**kw)
    def top_download(label,data,file_name=None,mime=None,**kw):
        outputs[file_name]=bytes(data);return original_top(label,data,file_name,mime,**kw)
    def read_guard(path):
        if 'ocr_cache' not in str(path):raise AssertionError('Stored research observation read forbidden: '+str(path))
        return original_read(path)
    with patch('streamlit.file_uploader',side_effect=lambda label,**kw:files[0] if label=='승인도 PDF' else files[1]),patch.object(DeltaGenerator,'download_button',new=download),patch('streamlit.download_button',side_effect=top_download),patch('floorplan_change.integrated.assets.read',side_effect=read_guard),patch('floorplan_change.quality_fusion.engine.load_baseline',side_effect=AssertionError('Saved change replay forbidden')):
        app=AppTest.from_file(str(ROOT/'deploy/streamlit_app.py'),default_timeout=900).run();assert not app.exception
        for role,page in zip(('Reference','Target'),(args.reference_page,args.target_page)):
            next(n for n in app.number_input if n.label==role+' 페이지').set_value(page).run()
        app.button(key='understand').click().run();assert not app.exception and not app.error
        u=app.session_state.understanding
        assert u.summary()['observation_source']=='CURRENT_UPLOADED_PDF'
        assert u.labels and u.objects and u.components is not None
        assert not u.runtime_packet['errors'],u.runtime_packet['errors']
        summary=u.summary();packet=u.runtime_packet
        frame=load_frame_bytes(sources[0][1],sources[0][0],'REFERENCE',page=args.reference_page)
        cv2.imwrite(str(out/'unified_map.png'),draw_review_candidates(frame.image,packet['unified']))
        tree=ast.parse((ROOT/'fscd_app.py').read_text(encoding='utf8'));node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='ctx_preview')
        env=dict(cv2=cv2,np=np);exec(compile(ast.Module(body=[node],type_ignores=[]),'<existing-ui-ctx-preview>','exec'),env)
        cv2.imwrite(str(out/'reference_ctx.png'),env['ctx_preview'](frame,u))
        (out/'understanding.json').write_text(json.dumps(plain(dict(summary=summary,counts=packet['unified']['counts'],contexts=list(u.contexts.values()),
            objects=[{k:v for k,v in o.items() if not k.startswith('_')} for o in u.objects],wall_sections=u._constraint_model['walls'])),ensure_ascii=False,indent=2),encoding='utf8')
        print('Runtime Reference:',summary['space_labels'],'labels,',summary['ctx_count'],'CTX,',summary['objects'],'objects',flush=True)
        # Use the unchanged data-scaled subject ROI from this Target's own
        # newly generated observations, rather than a fixed plan coordinate.
        target_frame=load_frame_bytes(sources[1][1],sources[1][0],'TARGET',page=args.target_page)
        target_packet=prepare(target_frame,sources[1][1])
        with scope([target_packet]):bounds=default_config(target_frame).roi
        app.session_state.draft_roi=tuple(bounds);app.button(key='confirm_roi').click().run();app.button(key='analyze').click().run()
        assert not app.exception and not app.error
        result=app.session_state.comparison
        (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
        print('Runtime generation:',[(r['counts'],r['provenance']['mode'],r['errors']) for r in result.get('runtime_observation_generation',[])],flush=True)
        assert not result.get('constraint_failure'),result.get('constraint_failure')
        assert not result.get('explanation_failure'),result.get('explanation_failure')
        assert all(p['provenance']['mode']=='CURRENT_UPLOADED_PDF' and not p['errors'] for p in result['runtime_observation_generation'])
        assert digest(app.session_state.geometry['changes'])==digest(result['changes'])
        for name in ('target_changes.png','changes.csv'):(out/name).write_bytes(outputs[name])
        (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
        rows=list(csv.reader(io.StringIO(outputs['changes.csv'].decode('utf-8-sig'))));assert len(rows[0])==6
        report=dict(passed=True,input='Actual PDF bytes; only upload widget boundary injected',saved_research_reads_forbidden=True,
            reference=summary,observations=result['runtime_observation_generation'],geometric_regions=len(result['changes']),events=len(result['events']),
            reference_object_relations=len(result['reference_object_relations']),target_objects=len(result['target_objects']),
            accepted_pairs=result['metrics']['accepted_anchor_pairs'],raw_geometry_preserved=True,CSV_columns=rows[0],
            browser_visual_review=False,project_completed=False)
        (out/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
        print({k:v for k,v in report.items() if k not in ('reference','observations')},flush=True)

if __name__=='__main__':main()
