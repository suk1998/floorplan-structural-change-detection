"""Real PDF -> CPU OCR/fusion -> user UI -> PNG/CSV; no private fixtures."""
import csv,io,json,os,sys
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK','True')
os.environ.setdefault('CUDA_VISIBLE_DEVICES','')
import cv2,numpy as np,pymupdf,streamlit as st
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest
from streamlit.runtime.uploaded_file_manager import UploadedFile,UploadedFileRec
from streamlit.proto.Common_pb2 import FileURLs

def pdf(changed):
    with pymupdf.open() as doc:
        page=doc.new_page(width=400,height=300);rng=np.random.default_rng(8426)
        for x,y in rng.integers([25,25],[365,270],size=(90,2)):
            page.draw_rect(pymupdf.Rect(int(x),int(y),int(x)+9,int(y)+6),width=1.5)
        page.draw_rect(pymupdf.Rect(15,15,385,285),width=2)
        page.insert_text((30,28),'Independent PDF input',fontsize=10)
        x=210 if changed else 190
        for a in (x,x+4):page.draw_line((a,100),(a,180),width=2)
        return doc.tobytes()

def main():
    inputs=[UploadedFile(UploadedFileRec(str(i),f'input_{i}.pdf','application/pdf',pdf(bool(i))),FileURLs()) for i in range(2)]
    outputs={};original=DeltaGenerator.download_button;original_top=st.download_button
    def download(self,label,data,file_name=None,mime=None,**kw):
        outputs[file_name]=bytes(data);return original(self,label,data,file_name,mime,**kw)
    def top_download(label,data,file_name=None,mime=None,**kw):
        outputs[file_name]=bytes(data);return original_top(label,data,file_name,mime,**kw)
    with patch('streamlit.file_uploader',side_effect=lambda label,**kw:inputs[0] if label=='승인도 PDF' else inputs[1]),patch.object(DeltaGenerator,'download_button',new=download),patch('streamlit.download_button',side_effect=top_download),patch('floorplan_change.quality_fusion.engine.load_baseline',side_effect=AssertionError('Saved detection replay forbidden')):
        app=AppTest.from_file(str(ROOT/'deploy/streamlit_app.py'),default_timeout=600).run();assert not app.exception
        app.button(key='understand').click().run();assert not app.exception
        app.session_state.draft_roi=(.05,.05,.95,.95)
        app.button(key='confirm_roi').click().run();app.button(key='analyze').click().run()
        assert not app.exception and not app.error
        result=app.session_state.comparison
        print('Execution diagnostics:',{k:v for k,v in result.items() if k.endswith('_failure') or k in ('errors','baseline_replay')},flush=True)
        assert result['changes'] and result['events']
        assert result['baseline_replay']['raw_OCR_execution'] in ('LOCAL_CPU_INFERENCE','EXACT_INPUT_CACHE'),result['baseline_replay']
        assert not result.get('constraint_failure') and not result.get('cooperative_failure')
        app.selectbox(key='selected_change').select(2).run();assert not app.exception
        assert app.session_state.selected_change==2
        png=cv2.imdecode(np.frombuffer(outputs['target_changes.png'],np.uint8),cv2.IMREAD_COLOR)
        assert png is not None and png.shape[:2]==(600,800)
        rows=list(csv.reader(io.StringIO(outputs['changes.csv'].decode('utf-8-sig'))))
        assert rows[0]==['번호','공간','변경 대상','변경 유형','변경 내용','검증 상태']
        assert len(rows)-1==len(result['events'])
        assert json.loads(outputs['change_evidence.json'])['events']==result['events']
        diagnostics=json.loads(outputs['performance.json'])
        assert diagnostics['comparison']['rss_peak_bytes']>0
        assert diagnostics['comparison']['cpu_threads'] in ('1','2')
        # A real shared predictor must retain no per-call reading state.
        from floorplan_change.ocr_resource import reader_session,cached_reader
        from floorplan_change.integrated.text import MODELS
        models=Path(os.environ.get('FSCD_RUNTIME_DIR',str(ROOT/'comparison_validation/final_integration_v1')))/'runtime_models'
        image=app.session_state._frame_cache['REFERENCE'][1].image
        def prediction(reader):
            return [(np.asarray(p.json['res']['rec_polys']).tolist(),list(p.json['res']['rec_texts']),
                np.asarray(p.json['res']['rec_scores']).tolist()) for p in reader.predict(image)]
        before=cached_reader.cache_info().hits
        with reader_session(*MODELS['ppocrv6'],models) as first:observed_first=prediction(first)
        with reader_session(*MODELS['ppocrv6'],models) as second:observed_second=prediction(second)
        assert first is second and observed_first==observed_second
        assert cached_reader.cache_info().hits>=before+2
        app.button(key='edit_roi').click().run();assert not app.exception
        assert app.button(key='analyze').disabled
        print(json.dumps(dict(platform=sys.platform,python=sys.version.split()[0],CPU_OCR=result['baseline_replay']['raw_OCR_execution'],geometry_regions=len(result['changes']),events=len(result['events']),PNG=True,CSV_6_columns=True,selection=True,ROI_invalidation=True,shared_CPU_reader_reused=True,repeat_prediction_identical=True,performance_export=True,saved_experiment_result_used=False),indent=2))

if __name__=='__main__':main()
