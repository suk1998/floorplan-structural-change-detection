import os,tempfile,threading,time,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np

from floorplan_change.performance import Profile,stage,resources
from floorplan_change.integrated.native import native_index
from floorplan_change.constraint_fusion.spaces import build_reference
from floorplan_change.ocr_resource import cached_reader,reader_session


class PerformanceTests(unittest.TestCase):
    def test_reference_packet_reuse_rejects_old_algorithm_and_other_frame(self):
        from floorplan_change.ui.final_workflow import compatible_packet
        frame=NS(frame_id='same-pdf-page-role-scale')
        packet=dict(frame_id=frame.frame_id,_observation_revision='rules-and-library-v2')
        self.assertTrue(compatible_packet(packet,frame,'rules-and-library-v2'))
        self.assertFalse(compatible_packet(packet,frame,'rules-and-library-v3'))
        self.assertFalse(compatible_packet(packet,NS(frame_id='other-pdf'),'rules-and-library-v2'))
        self.assertFalse(compatible_packet(dict(frame_id=frame.frame_id),frame,'rules-and-library-v2'))

    def test_local_visual_queries_equal_original_full_page_reductions(self):
        from floorplan_change.cooperative.common import VisualEvidence,RULES
        rng=np.random.default_rng(409);v=object.__new__(VisualEvidence)
        v.valid=rng.random((97,131))>.2
        v.ink_reference=rng.random(v.valid.shape)>.5;v.ink_target=rng.random(v.valid.shape)>.5
        v.near_reference=rng.random(v.valid.shape)>.3;v.near_target=rng.random(v.valid.shape)>.3
        v.channels={name:(rng.random(v.valid.shape)>.7,rng.random(v.valid.shape)>.7) for name in ('T2_A','T2_B','T2_C')}
        original_valid=v.valid.copy()
        cases=[[-5,-9,15.3,29.8],[130,96,200,500],[150,120,170,140],[50,40,10,20],[-9,-8,-2,-1]]
        cases += [rng.uniform(-20,160,4).tolist() for _ in range(100)]
        for bounds in cases:
            for exclude in (None,rng.random(v.valid.shape)>.8):
                mask=v.mask(bounds)
                if exclude is not None:mask &= ~exclude
                counts={k:{'added':int((a&mask).sum()),'removed':int((r&mask).sum())} for k,(a,r) in v.channels.items()}
                result=v.inspect(bounds,exclude)
                self.assertEqual(result['channels'],counts);self.assertEqual(result['comparable_pixels'],int(mask.sum()))
                support=max(sum(counts[k].values()) for k in ('T2_A','T2_C'))
                self.assertEqual(result['tolerant_changed_pixels'],support)
                self.assertEqual(result['geometry_supports_change'],support>=RULES['changed_shape_min_pixels'])
                r=v.ink_reference&mask;t=v.ink_target&mask;denominator=int(r.sum()+t.sum())
                expected=float(((r&v.near_target).sum()+(t&v.near_reference).sum())/denominator) if denominator else None
                self.assertEqual(v.surrounding_similarity(bounds,exclude),expected)
                np.testing.assert_array_equal(v.valid,original_valid)

    def test_profile_keeps_failed_and_nested_stages_and_restores_context(self):
        with Profile('test') as p:
            with stage('outer'):
                with self.assertRaises(ValueError):
                    with stage('failed'):raise ValueError('test')
        report=p.report();self.assertGreater(report['wall_seconds'],0)
        self.assertGreater(report['rss_peak_bytes'],0)
        self.assertEqual(report['stages'][2]['parent_id'],report['stages'][1]['id'])
        self.assertTrue(report['stages'][2]['failed'])
        with Profile('next') as next_profile:pass
        self.assertIsNone(next_profile.report()['stages'][0]['parent_id'])

    def test_native_index_reuses_only_identical_request_geometry(self):
        f=NS(frame_id='source-page-scale-role',role='REFERENCE');a=NS(reference_to_target=NS(matrix=np.eye(3)),
            target_to_reference=NS(matrix=np.eye(3)),comparable_mask=np.zeros((10,10)))
        roi=np.array([[0,0],[10,0],[10,10]])
        with patch.dict(os.environ,FSCD_OPTIMIZATIONS='1'),patch('floorplan_change.integrated.native.NativeIndex') as create:
            with resources():
                first=native_index(f,'authorized.pdf',a,roi)
                self.assertIs(first,native_index(f,'authorized.pdf',a,roi))
                native_index(f,'authorized.pdf',a,roi+1)
                native_index(NS(frame_id='other-page'),'authorized.pdf',a,roi)
                self.assertEqual(create.call_count,3)
            native_index(f,'authorized.pdf',a,roi)
            self.assertEqual(create.call_count,4)

    def test_ctx_snapshot_reuses_build_and_isolates_mutable_relations(self):
        packet=dict(unified={},opening={},boundary={},raw={},cad={},pairs=[])
        frame=NS(frame_id='same-source-page-scale',role='REFERENCE')
        def new():return NS(frame=frame,runtime_packet=packet,objects=[],_source_pdf='current.pdf')
        def compute(u,local_only):
            u.objects=[dict(object_id='observed',value=[1],_shape=None)]
            from shapely.geometry import Point
            u.objects[0]['_shape']=Point(0,0)
            u._constraint_model=dict(components=np.ones((3,3)),objects=u.objects)
            return u,dict(status='SOURCE_REVALIDATED_CTX'),u._constraint_model
        with patch.dict(os.environ,FSCD_OPTIMIZATIONS='1'),patch('floorplan_change.constraint_fusion.spaces._build_reference',side_effect=compute) as calculate:
            first,_,_=build_reference(new());first.objects[0]['value'][0]=99
            again,_,_=build_reference(new())
            self.assertEqual(again.objects[0]['value'],[1]);self.assertEqual(calculate.call_count,1)
            other=new();other.frame=NS(frame_id='changed-page',role='REFERENCE');build_reference(other)
            self.assertEqual(calculate.call_count,2)

    def test_thread_limit_respects_container_quota(self):
        from floorplan_change.cpu_runtime import thread_limit
        with patch.dict(os.environ,FSCD_CPU_THREADS='2'),patch('pathlib.Path.read_text',return_value='100000 100000'):
            self.assertEqual(thread_limit(),1)
        with patch.dict(os.environ,FSCD_CPU_THREADS='8'),patch('pathlib.Path.read_text',return_value='max 100000'):
            self.assertEqual(thread_limit(),2)

    def test_already_imported_blas_pool_is_actually_limited(self):
        from threadpoolctl import threadpool_limits,threadpool_info
        from floorplan_change.cpu_runtime import configure_opencv
        with threadpool_limits(limits=5,user_api='blas'),patch.dict(os.environ,FSCD_OPTIMIZATIONS='1',FSCD_CPU_THREADS='2'):
            configure_opencv()
            pools=[row for row in threadpool_info() if row['user_api']=='blas']
            self.assertTrue(pools)
            self.assertTrue(all(row['num_threads']<=2 for row in pools),pools)

    def test_model_reuse_serializes_predictor_access(self):
        cached_reader.cache_clear()
        with tempfile.TemporaryDirectory() as directory:
            for name in ('det','rec'):
                p=Path(directory)/name;p.mkdir();(p/'inference.pdiparams').write_bytes(b'weights')
            active=[];peak=[]
            def run():
                with reader_session('det','rec',directory) as reader:
                    active.append(reader);peak.append(len(active));time.sleep(.01);active.pop()
            with patch.dict(os.environ,FSCD_OPTIMIZATIONS='1'),patch('floorplan_change.ocr_resource.create_reader',return_value=object()) as create:
                threads=[threading.Thread(target=run) for _ in range(3)]
                for t in threads:t.start()
                for t in threads:t.join()
                self.assertEqual(create.call_count,1);self.assertEqual(max(peak),1)
        cached_reader.cache_clear()

    def test_disabling_optimizations_keeps_original_unshared_execution(self):
        f=NS(frame_id='frame');a=NS(reference_to_target=NS(matrix=np.eye(3)),
            target_to_reference=NS(matrix=np.eye(3)),comparable_mask=np.zeros((10,10)))
        with patch.dict(os.environ,FSCD_OPTIMIZATIONS='0'),patch('floorplan_change.integrated.native.NativeIndex') as create:
            with resources():
                for _ in range(2):native_index(f,'source',a,np.zeros((4,2)))
            self.assertEqual(create.call_count,2)

    def test_ocr_cache_identity_covers_transform_roi_models_and_threads(self):
        from floorplan_change.integrated.text import observation_cache_key,MODELS
        with tempfile.TemporaryDirectory() as directory,patch.dict(os.environ,FSCD_OPTIMIZATIONS='1',FSCD_RUNTIME_DIR=directory):
            root=Path(directory)
            for model in MODELS['ppocrv6']:
                p=root/model;p.mkdir();(p/'inference.pdiparams').write_bytes(b'original-weights')
            frames=[NS(frame_id=role) for role in ('reference','target')]
            g=dict(subject_roi_mask=np.zeros((10,10),np.uint8),alignment_result=NS(target_to_reference=NS(matrix=np.eye(3))))
            with patch('floorplan_change.cpu_runtime.thread_limit',return_value=2):
                first=observation_cache_key(*frames,g,root)
                self.assertEqual(first,observation_cache_key(*frames,g,root))
                g['alignment_result'].target_to_reference.matrix[0,2]=1
                self.assertNotEqual(first,observation_cache_key(*frames,g,root))
                g['alignment_result'].target_to_reference.matrix[0,2]=0;g['subject_roi_mask'][0,0]=1
                self.assertNotEqual(first,observation_cache_key(*frames,g,root))
                g['subject_roi_mask'][0,0]=0
                (root/MODELS['ppocrv6'][0]/'inference.pdiparams').write_bytes(b'changed-weights')
                changed_model=observation_cache_key(*frames,g,root)
                self.assertNotEqual(first,changed_model)
            with patch('floorplan_change.cpu_runtime.thread_limit',return_value=1):
                self.assertNotEqual(changed_model,observation_cache_key(*frames,g,root))
