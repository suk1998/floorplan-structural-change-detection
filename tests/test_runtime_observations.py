"""Data-free runtime symbol generation and session isolation contracts."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,unittest
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np,pymupdf
from floorplan_change.runtime_observations import prepare
from floorplan_change.runtime_observations.registry import scope,packet
from floorplan_change.integrated.assets import Understanding,map_for_frame,opening_for_frame
from floorplan_change.ui.pdf_loader import load_frame_bytes
from floorplan_change.ui.final_workflow import understand

ROOT=Path(__file__).resolve().parents[1]

def symbol_pdf():
    space=json.loads((ROOT/'ontology/public/space_symbol_library.json').read_text(encoding='utf-8'))
    sample=next(s for s in space['samples'] if s['kind']=='SPACE_TYPE' and not s['numbered'])
    image=255-np.asarray(sample['ink_u8'],np.uint8)
    with pymupdf.open() as doc:
        p=doc.new_page(width=400,height=300)
        p.draw_rect((30,60,64,78),width=.5)
        p.insert_image((31,61,63,77),stream=cv2.imencode('.png',image)[1].tobytes())
        data=doc.tobytes()
    return data,sample['value']

class RuntimeObservationTests(unittest.TestCase):
    def test_frame_exclusion_reuses_visible_stroke_filter_for_fill_only_pdf_items(self):
        from floorplan_change.runtime_observations import divider_segments
        item=('l',(0,0),(1,0))
        paths=[dict(color=None,width=None,items=[item]),dict(color=(0,0,0),width=None,items=[item]),
            dict(color=(0,0,0),width=0.,items=[item]),dict(color=(0,0,0),width=1.,items=[item])]
        rows=divider_segments(paths)
        self.assertEqual(len(rows),1);self.assertEqual(rows[0][0],3)

    def test_live_library_map_never_reads_private_observations(self):
        data,_=symbol_pdf();frame=load_frame_bytes(data,'uploaded.pdf','REFERENCE')
        with patch('floorplan_change.integrated.assets.read',side_effect=AssertionError('Private read forbidden')):
            value=understand(frame,('uploaded.pdf',data))
        self.assertTrue(value.labels,value.runtime_packet['errors'])
        self.assertIsNotNone(value.unified)
        self.assertEqual(value.summary()['observation_source'],'CURRENT_UPLOADED_PDF')
        self.assertFalse(value.runtime_packet['provenance']['saved_observations_loaded'])
        self.assertEqual(value.frame.frame_id,value.runtime_packet['unified']['frame']['frame_id'])
        self.assertFalse(value.runtime_packet['errors'])

    def test_layer_free_arc_family_keeps_original_item_provenance_and_unresolved_status(self):
        from backend.geometry.space_grounding_geometry import vector_observations
        from floorplan_change.runtime_observations import _prepare
        data,_=symbol_pdf()
        with pymupdf.open(stream=data,filetype='pdf') as doc:
            doc[0].draw_bezier((100,100),(122,100),(140,118),(140,140),width=1)
            data=doc.tobytes()
        frame=load_frame_bytes(data,'new.pdf','TARGET')
        with pymupdf.open(stream=data,filetype='pdf') as doc:
            arc=vector_observations(doc[0],frame.pdf_metadata.page_to_native.matrix)['arcs'][0]
        gap=dict(id='source-gap',arc={'arc_id':arc['id']},axis='H',normal=200.,start=200.,end=280.,width_px=80.)
        with patch('floorplan_change.runtime_observations.geom.opening_observations',return_value=([gap],[arc])):
            result=_prepare(frame,data)
        family=result['opening']['opening_families'][0]
        expected=frame.frame_id+':'+arc['path_id']+':item:'+arc['id'].rsplit(':curve:',1)[1]
        self.assertEqual(family['arc_provenance']['source_primitive_ids'],[expected])
        self.assertIsNone(family['active_span_id'])
        self.assertEqual(family['spans'][0]['status'],'UNREVALIDATED_SOURCE_GAP_HYPOTHESIS')

    def test_context_scope_does_not_cross_sessions_or_fall_back_to_saved_files(self):
        data,_=symbol_pdf();frame=load_frame_bytes(data,'uploaded.pdf','REFERENCE')
        row=dict(frame_id=frame.frame_id,unified={'observations':[]},opening={'generated':True})
        def worker():return packet(frame)
        with patch('floorplan_change.integrated.assets.read',side_effect=AssertionError('Private read forbidden')):
            with scope([row]):
                self.assertIs(map_for_frame(frame)[0],row['unified'])
                self.assertIs(opening_for_frame(frame),row['opening'])
                with ThreadPoolExecutor(max_workers=1) as pool:self.assertIsNone(pool.submit(worker).result())
                with scope([]):self.assertEqual(map_for_frame(frame),(None,None))
            self.assertIsNone(packet(frame))

    def test_generation_failure_retains_explicit_unavailable_packet(self):
        data,_=symbol_pdf();frame=load_frame_bytes(data,'uploaded.pdf','REFERENCE')
        with patch('floorplan_change.runtime_observations._prepare',side_effect=ValueError('Unsupported source geometry')):
            result=prepare(frame,data)
        self.assertEqual(result['provenance']['mode'],'CURRENT_UPLOADED_PDF_FAILED')
        self.assertIsNone(result['boundary']);self.assertTrue(result['errors'])

    def test_source_mismatch_is_rejected_instead_of_reusing_another_map(self):
        data,_=symbol_pdf();frame=load_frame_bytes(data,'uploaded.pdf','REFERENCE')
        with self.assertRaises(ValueError):prepare(frame,b'changed input')

    def test_vendored_function_ast_matches_recorded_existing_implementation(self):
        import ast
        package=ROOT/'floorplan_change/runtime_observations'
        manifest=json.loads((package/'algorithm_manifest.json').read_text(encoding='utf-8'))
        for name,functions in manifest.items():
            nodes={n.name:n for n in ast.parse((package/'vendor'/name).read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef)}
            for function,expected in functions.items():
                self.assertEqual(hashlib.sha256(ast.dump(nodes[function],include_attributes=False).encode()).hexdigest(),expected)

    def test_observation_failure_does_not_erase_live_geometric_changes(self):
        from scripts.cloud_smoke import pdf
        from floorplan_change.ui.final_workflow import analyze
        sources=[('reference.pdf',pdf(False)),('target.pdf',pdf(True))]
        frames=[load_frame_bytes(data,name,role) for (name,data),role in zip(sources,('REFERENCE','TARGET'))]
        with patch('floorplan_change.runtime_observations._prepare',side_effect=ValueError('Observation channel unavailable')),patch(
            'floorplan_change.integrated.engine.observe_changes',return_value=([],[],{'status':'TEST_OCR_NOT_REQUIRED'})):
            result,geometry=analyze(*frames,sources,(.05,.05,.95,.95))
        self.assertTrue(result['changes']);self.assertTrue(result['events'])
        self.assertTrue(result['contract']['raw_geometry_preserved'])
        self.assertTrue(all(r['errors'] for r in result['runtime_observation_generation']))
        self.assertTrue(result['errors'])
        self.assertTrue(all(r['geometric_detection_preserved'] for r in result['errors']))

    def test_unavailable_ocr_runtime_preserves_live_geometric_changes(self):
        from scripts.cloud_smoke import pdf
        from floorplan_change.ui.final_workflow import analyze
        sources=[('reference.pdf',pdf(False)),('target.pdf',pdf(True))]
        frames=[load_frame_bytes(data,name,role) for (name,data),role in zip(sources,('REFERENCE','TARGET'))]
        with patch('floorplan_change.integrated.engine.observe_changes',
                   side_effect=ModuleNotFoundError("No module named 'paddleocr'")):
            result,geometry=analyze(*frames,sources,(.05,.05,.95,.95))
        self.assertTrue(result['changes']);self.assertTrue(result['events'])
        self.assertTrue(result['contract']['raw_geometry_preserved'])
        self.assertTrue(any(error['stage']=='EXISTING_OCR' and
                            error['type']=='ModuleNotFoundError' for error in result['errors']))
