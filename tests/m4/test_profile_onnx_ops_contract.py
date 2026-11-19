"""Pure synthetic contracts: no sessions, experiments, models or persistent writes."""
import copy
import unittest
import json
from pathlib import Path
from unittest import mock
import numpy as np
from scripts.m4 import profile_onnx_ops as profile
from scripts.m4.profile_onnx_ops import aggregate_trace, compare_outputs, validate_identity


class Contracts(unittest.TestCase):
    def events(self):
        return [{'cat':'Session','name':'model_run','ts':0,'dur':100},
                {'cat':'Node','name':'x_kernel_time','ts':1,'dur':20}]

    def test_invalid_event_numbers(self):
        for index in (0,1):
            for key in ('ts','dur'):
                for value in (None,True,'1',-1,float('nan'),float('inf'),-float('inf')):
                    events=self.events(); events[index][key]=value
                    with self.subTest(index=index,key=key,value=value), self.assertRaises(ValueError):
                        aggregate_trace(events,0,1)
                events=self.events(); del events[index][key]
                with self.assertRaises(ValueError): aggregate_trace(events,0,1)

    def test_overlap_and_missing_kernels(self):
        events=self.events()+[{'cat':'Session','name':'model_run','ts':99,'dur':100}]
        with self.assertRaises(ValueError): aggregate_trace(events,1,1)
        with self.assertRaises(ValueError): aggregate_trace(self.events()[:1],0,1)
        for counts in ((-1,1),(0,0),(True,1)):
            with self.assertRaises(ValueError): aggregate_trace(self.events(),*counts)

    def test_span_units_and_warmup(self):
        events=self.events()+[
            {'cat':'Session','name':'model_run','ts':100,'dur':100},
            {'cat':'Node','name':'x_kernel_time','ts':100,'dur':100},
            {'cat':'Node','name':'cross_kernel_time','ts':199,'dur':2},
            {'cat':'Node','name':'initialization_kernel_time','ts':99,'dur':2}]
        result=aggregate_trace(events,1,1)
        self.assertEqual(result['total_kernel_us'],100)
        self.assertEqual(result['kernel_ms_per_inference'],.1)
        self.assertEqual(result['operators'][0]['invocations'],1)

    def baseline(self):
        return {'artifacts':{'model_sha256':'m','vocabulary_sha256':'v','mask_bitorder':'little'},
                'config':{'input_size':640,'vocabulary_size':7,'intra_op_threads':2,
                          'inter_op_threads':1,'warmup_iterations':5,'confidence_threshold':.1,
                          'nms_iou_threshold':.7,'max_detections':300,
                          'include_jpeg_decode_in_total':False,'image_count':45,
                          'provider':'CPUExecutionProvider'}}

    def test_identity_and_config(self):
        baseline=self.baseline(); graph={'model_sha256':'m'}
        validate_identity('m','v',graph,baseline)
        for model,vocab in (('bad','v'),('m','bad')):
            with self.assertRaises(ValueError): validate_identity(model,vocab,graph,baseline)
        with self.assertRaises(ValueError):
            validate_identity('m','v',{'model_sha256':'bad'},baseline)
        for key in baseline['config']:
            changed=copy.deepcopy(baseline); changed['config'][key]=None
            with self.assertRaises(ValueError): validate_identity('m','v',graph,changed)

    def test_parity_boundaries_and_exact_masks(self):
        masks=np.ones((1,2,2),dtype=bool)
        ref={'detections':[{'bbox_xyxy':[0.,100.,0.,100.],'confidence':0.,'class_id':2}],
             'mask_shape':[1,2,2]}
        def compare(boxes=None,scores=None,classes=None,actual=None):
            return compare_outputs(np.array([[.01,100.019,0.,100.]]) if boxes is None else boxes,
                                   np.array([2]) if classes is None else classes,
                                   np.array([.0001]) if scores is None else scores,
                                   masks if actual is None else actual,ref,masks)
        self.assertTrue(compare()['passed'])
        self.assertFalse(compare(boxes=np.array([[.010001,100.,0.,100.]]))['passed'])
        self.assertFalse(compare(scores=np.array([.000100001]))['passed'])
        with self.assertRaises(ValueError): compare(scores=np.array([np.nan]))
        with self.assertRaises(ValueError): compare(classes=np.array([3]))
        different=masks.copy(); different[0,0,0]=False
        result=compare(actual=different)
        self.assertFalse(result['passed']); self.assertFalse(result['masks_bit_identical'])
        self.assertEqual(result['minimum_mask_iou'],.75)

    def test_strict_shapes_finite_and_empty(self):
        ref={'detections':[{'bbox_xyxy':[0.,1.,2.,3.],'confidence':.5,'class_id':2}],
             'mask_shape':[1,2,2]}
        values=[np.zeros((1,4)),np.array([2]),np.array([.5]),
                np.ones((1,2,2),bool)]
        saved=values[3].copy()
        for index,bad in ((0,np.zeros((1,1))),(0,np.zeros(4)),
                          (1,np.array([[2]])),(2,np.array([[.5]])),
                          (3,np.ones((2,2),bool)),(0,np.zeros((2,4)))):
            changed=values.copy(); changed[index]=bad
            with self.subTest(index=index,shape=bad.shape), self.assertRaises(ValueError):
                compare_outputs(*changed,ref,saved)
        for index in (0,2):
            for bad in (np.nan,np.inf,-np.inf):
                changed=copy.deepcopy(values); changed[index].flat[0]=bad
                with self.assertRaises(ValueError): compare_outputs(*changed,ref,saved)
        empty={'detections':[],'mask_shape':[0,2,2]}
        result=compare_outputs(np.empty((0,4)),np.empty(0,int),np.empty(0),
                               np.empty((0,2,2),bool),empty,np.empty((0,2,2),bool))
        self.assertTrue(result['passed'])
        self.assertEqual(result['max_box_abs_difference'],0.)
        many=np.ones((1,40,40),bool); different=many.copy(); different[0,0,0]=False
        ref['mask_shape']=[1,40,40]
        result=compare_outputs(*values[:3],different,ref,many)
        self.assertGreater(result['minimum_mask_iou'],.999)
        self.assertLess(result['minimum_mask_iou'],1.)
        self.assertFalse(result['passed'])

    def test_changed_order(self):
        ref={'detections':[{'bbox_xyxy':[0.,1.,2.,3.],'confidence':.5,'class_id':c}
                           for c in (1,2)],'mask_shape':[2,2,2]}
        masks=np.ones((2,2,2),bool)
        with self.assertRaises(ValueError):
            compare_outputs(np.zeros((2,4)),np.array([2,1]),np.ones(2),masks,ref,masks)

    def test_main_identity_rejections_before_session_or_writes(self):
        # Fully mocked read-only preflight: no real files, model sessions or output dirs.
        paths=[Path('/images')/f'{i:02}.jpg' for i in range(45)]
        argv=['profile','--model','/model','--vocab','/vocab','--images','/images',
              '--baseline','/baseline','--graph-info','/graph','--output','/unused-output']
        for failure in ('archive','filename','hash','order'):
            baseline=self.baseline()
            baseline['artifacts']['masks_sha256']='mask'
            baseline['images']=[{'filename':p.name,'sha256':'image'} for p in paths]
            if failure=='filename': baseline['images'][0]['filename']='other.jpg'
            if failure=='hash': baseline['images'][0]['sha256']='different'
            if failure=='order': baseline['images'].reverse()
            def read_text(path,*args,**kwargs):
                return json.dumps({'model_sha256':'m'} if path==Path('/graph') else baseline)
            def digest(path):
                if path==Path('/model'): return 'm'
                if path==Path('/vocab'): return 'v'
                if path.name=='masks.npz': return 'bad' if failure=='archive' else 'mask'
                return 'image'
            with mock.patch.object(profile.sys,'argv',argv), \
                 mock.patch.object(Path,'read_text',read_text), \
                 mock.patch.object(Path,'iterdir',return_value=iter(paths)), \
                 mock.patch.object(profile,'digest',side_effect=digest), \
                 mock.patch.object(Path,'mkdir') as mkdir, \
                 mock.patch.object(profile.ort,'InferenceSession') as session:
                with self.subTest(failure=failure), self.assertRaisesRegex(
                        ValueError,'checksum mismatch' if failure=='archive' else 'Image mismatch'):
                    profile.main()
                mkdir.assert_not_called(); session.assert_not_called()
