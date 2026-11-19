#!/usr/bin/env python3
"""Profile executed ORT kernels and compare detections/masks against M4.1."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import json
import math
import platform
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
import onnxruntime as ort
from scripts.m2.validate_numpy_nms import preprocess
from scripts.m2.benchmark_masks_45 import nms_with_coefficients, masks_batched
from scripts.m4.profile_fp32 import Sampler, digest, summarize


def aggregate_trace(events, warmup, measured):
    if type(warmup) is not int or type(measured) is not int or warmup<0 or measured<1:
        raise ValueError('Invalid run counts')
    if not isinstance(events,list) or any(not isinstance(e,dict) for e in events):
        raise ValueError('Expected trace event objects')
    def relevant(e):
        return (e.get('name')=='model_run' and e.get('cat')=='Session') or (
            e.get('cat')=='Node' and isinstance(e.get('name'),str) and e['name'].endswith('_kernel_time'))
    for e in events:
        if not relevant(e): continue
        for key in ('ts','dur'):
            value=e.get(key)
            if type(value) not in (int,float) or not math.isfinite(value) or value<0:
                raise ValueError(f'Invalid or missing {key}: {e.get("name")}')
        if not math.isfinite(e['ts']+e['dur']):
            raise ValueError('Nonfinite event end')
        if e.get('cat')=='Node' and not isinstance(e.get('args',{}),dict):
            raise ValueError('Invalid kernel args')
    runs=sorted((e for e in events if e.get('name')=='model_run' and e.get('cat')=='Session'),key=lambda e:e['ts'])
    if len(runs)!=warmup+measured:
        raise ValueError(f'Expected {warmup+measured} model_run events, found {len(runs)}')
    if any(a['ts']+a['dur']>b['ts'] for a,b in zip(runs,runs[1:])):
        raise ValueError('Overlapping model_run spans')
    runs=runs[warmup:]
    starts=[r['ts'] for r in runs]
    operators=defaultdict(lambda:{'duration_us':0,'invocations':0})
    nodes=defaultdict(lambda:{'duration_us':0,'invocations':0})
    per_run=[0]*measured
    for e in events:
        if e.get('cat')!='Node' or not isinstance(e.get('name'),str) or not e['name'].endswith('_kernel_time'): continue
        i=bisect_right(starts,e['ts'])-1
        if i<0 or e['ts']+e['dur']>runs[i]['ts']+runs[i]['dur']: continue
        op=e.get('args',{}).get('op_name','unknown')
        provider=e.get('args',{}).get('provider','unknown')
        name=e['name'][:-len('_kernel_time')]
        duration=e['dur']
        for entry in (operators[(op,provider)],nodes[(name,op,provider)]):
            entry['duration_us']+=duration; entry['invocations']+=1
        per_run[i]+=duration
    total=sum(per_run)
    if not total or any(v==0 for v in per_run): raise ValueError('Missing profiled kernels in measured runs')
    ops=[{'operator':op,'provider':provider,**v,'percent':100*v['duration_us']/total,
          'mean_us_per_invocation':v['duration_us']/v['invocations']} for (op,provider),v in operators.items()]
    ranked=[{'node':name,'operator':op,'provider':provider,**v,
             'mean_us_per_invocation':v['duration_us']/v['invocations'],
             'mean_ms_per_inference':v['duration_us']/measured/1000} for (name,op,provider),v in nodes.items()]
    return {'measured_runs':measured,'excluded_warmups':warmup,'total_kernel_us':total,
            'kernel_ms_per_inference':total/measured/1000,
            'operators':sorted(ops,key=lambda x:x['duration_us'],reverse=True),
            'nodes':sorted(ranked,key=lambda x:x['duration_us'],reverse=True),
             'per_run_kernel_us':per_run}


def validate_identity(model_sha, vocabulary_sha, graph, baseline):
    if model_sha!=graph['model_sha256'] or model_sha!=baseline['artifacts']['model_sha256'] or vocabulary_sha!=baseline['artifacts']['vocabulary_sha256']:
        raise ValueError('Model or vocabulary identity mismatch with M4.1')
    expected={'input_size':640,'vocabulary_size':7,'intra_op_threads':2,
              'inter_op_threads':1,'warmup_iterations':5,'confidence_threshold':0.1,
              'nms_iou_threshold':0.7,'max_detections':300,
              'include_jpeg_decode_in_total':False,'image_count':45,
              'provider':'CPUExecutionProvider'}
    if any(baseline['config'].get(k)!=v for k,v in expected.items()):
        raise ValueError('Incompatible baseline configuration')
    if baseline['artifacts'].get('mask_bitorder')!='little':
        raise ValueError('Incompatible mask packing')


def compare_outputs(boxes, classes, scores, masks, ref, saved):
    expected=ref['detections']
    count=len(expected)
    boxes=np.asarray(boxes); classes=np.asarray(classes); scores=np.asarray(scores)
    masks=np.asarray(masks); saved=np.asarray(saved)
    shape=ref['mask_shape']
    if (boxes.shape!=(count,4) or scores.shape!=(count,) or classes.shape!=(count,)
            or len(shape)!=3 or shape[0]!=count or list(masks.shape)!=shape
            or saved.shape!=masks.shape or masks.dtype!=np.bool_ or saved.dtype!=np.bool_):
        raise ValueError('Invalid detection/mask shapes or mask dtype')
    target_boxes=np.asarray([e['bbox_xyxy'] for e in expected],dtype=float)
    if not count: target_boxes=np.empty((0,4),dtype=float)
    target_scores=np.asarray([e['confidence'] for e in expected],dtype=float)
    if target_boxes.shape!=(count,4) or target_scores.shape!=(count,):
        raise ValueError('Invalid reference detection shapes')
    if any(not np.isfinite(a).all() for a in (boxes,scores,target_boxes,target_scores)):
        raise ValueError('Nonfinite boxes or scores')
    if not np.array_equal(classes,np.asarray([e['class_id'] for e in expected])):
        raise ValueError('Class/order mismatch')
    box_close=np.isclose(boxes,target_boxes,atol=.01,rtol=.0001)
    score_close=np.isclose(scores,target_scores,atol=.0001,rtol=0.)
    exact=bool(np.array_equal(saved,masks))
    ious=[np.count_nonzero(a&b)/np.count_nonzero(a|b) if np.count_nonzero(a|b) else 1.
          for a,b in zip(saved,masks)]
    return {'max_box_abs_difference':float(np.max(np.abs(boxes-target_boxes))) if len(boxes) else 0.,
            'max_confidence_abs_difference':float(np.max(np.abs(scores-target_scores))) if len(boxes) else 0.,
            'minimum_mask_iou':min(ious,default=1.),'masks_bit_identical':exact,
            'passed':bool(box_close.all() and score_close.all() and exact)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','vocab','images','baseline','graph-info','output'):
        p.add_argument('--'+k,required=True,type=Path)
    args=p.parse_args()
    graph=json.loads(args.graph_info.read_text()); baseline=json.loads((args.baseline/'report.json').read_text())
    model_sha=digest(args.model)
    validate_identity(model_sha,digest(args.vocab),graph,baseline)
    if digest(args.baseline/'masks.npz')!=baseline['artifacts']['masks_sha256']:
        raise ValueError('M4.1 mask archive checksum mismatch')
    paths=sorted(x for x in args.images.iterdir() if x.suffix.lower() in ('.jpg','.jpeg','.png'))
    if len(paths)!=45 or len(baseline['images'])!=45: raise ValueError('Expected M4.1 45-image dataset')
    for path,row in zip(paths,baseline['images']):
        if path.name!=row['filename'] or digest(path)!=row['sha256']: raise ValueError(f'Image mismatch: {path}')
    with np.load(args.vocab,allow_pickle=False) as data:
        names=data['names'].tolist(); embeddings=data['embeddings'].copy()
    if len(names)!=7 or embeddings.shape!=(1,7,512) or embeddings.dtype!=np.float32 or names!=baseline['config']['names']:
        raise ValueError('Expected M4.1 seven-class FP32 vocabulary')
    args.output.mkdir(parents=True,exist_ok=False)
    opt=ort.SessionOptions(); opt.enable_profiling=True; opt.profile_file_prefix=str(args.output/'ort-trace')
    opt.intra_op_num_threads=2; opt.inter_op_num_threads=1
    opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    init=time.perf_counter(); session=ort.InferenceSession(str(args.model),sess_options=opt,providers=['CPUExecutionProvider']); init_ms=(time.perf_counter()-init)*1000
    if session.get_providers()!=['CPUExecutionProvider']: raise RuntimeError('Unexpected execution provider')
    frame=cv2.imread(str(paths[0]))
    if frame is None: raise ValueError(f'Failed to read {paths[0]}')
    warm=preprocess(frame)
    for _ in range(5): session.run(['predictions','prototypes'],{'images':warm,'text_embeddings':embeddings})
    rows=[]; max_box=0.; max_score=0.; min_iou=1.; mask_exact=True; total_det=0; parity=True
    with np.load(args.baseline/'masks.npz',allow_pickle=False) as reference_masks, Sampler(0.2) as samples:
        for path,ref in zip(paths,baseline['images']):
            frame=cv2.imread(str(path))
            if frame is None: raise ValueError(f'Failed to read {path}')
            tensor=preprocess(frame)
            t=time.perf_counter(); pred,proto=session.run(['predictions','prototypes'],{'images':tensor,'text_embeddings':embeddings}); ms=(time.perf_counter()-t)*1000
            if pred.shape!=(1,43,8400) or proto.shape!=(1,32,160,160) or not np.isfinite(pred).all() or not np.isfinite(proto).all(): raise ValueError('Invalid ORT output')
            boxes,coeff,classes,scores=nms_with_coefficients(pred,n=7); masks=masks_batched(coeff,proto[0],boxes)
            shape=tuple(ref['mask_shape']); size=int(np.prod(shape))
            saved=np.unpackbits(reference_masks[ref['mask_key']],bitorder='little',count=size).reshape(shape).astype(bool)
            quality=compare_outputs(boxes,classes,scores,masks,ref,saved)
            max_box=max(max_box,quality['max_box_abs_difference'])
            max_score=max(max_score,quality['max_confidence_abs_difference'])
            min_iou=min(min_iou,quality['minimum_mask_iou'])
            mask_exact &= quality['masks_bit_identical']; parity &= quality['passed']
            total_det+=len(boxes); rows.append({'filename':path.name,'sha256':ref['sha256'],'inference_ms':ms,'quality':quality})
    trace=Path(session.end_profiling())
    with trace.open(encoding='utf-8') as f: events=json.load(f)
    aggregate=aggregate_trace(events,5,len(paths))
    summary=summarize(rows,'inference_ms'); reference=baseline['stage_summary']['inference_ms']['mean_ms']
    temps=[x['temperature_c'] for x in samples.samples if x['temperature_c'] is not None]
    provenance={'argv':sys.argv,'working_directory':str(Path.cwd()),
        'git_revision':None,'git_dirty_state':None,
        'git_status_note':'Not collected: shell approval required; source hashes identify this implementation',
        'seed':None,'seed_note':'No stochastic sampling; sorted complete evaluation pass; no calibration',
        'environment':{'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,
                       'opencv':cv2.__version__,'onnxruntime':ort.__version__},
        'sha256':{'vocabulary':digest(args.vocab),'baseline_report':digest(args.baseline/'report.json'),
                  'baseline_masks':digest(args.baseline/'masks.npz'),'graph_info':digest(args.graph_info),
                  'trace':digest(trace)},
        'sources':{str(p.relative_to(ROOT)):digest(p) for p in (
            Path(__file__),ROOT/'scripts/m4/profile_fp32.py',
            ROOT/'scripts/m2/validate_numpy_nms.py',ROOT/'scripts/m2/benchmark_masks_45.py')}}
    provenance['baseline_optimization']='Unestablished: baseline did not explicitly record effective graph optimization; equivalence to ORT_ENABLE_ALL is not inferred'
    result={'provenance':provenance,'model_sha256':model_sha,'graph':graph,'config':{'n':7,'size':640,'warmup':5,'images':45,
              'confidence_threshold':.1,'nms_iou_threshold':.7,'max_detections':300,
              'parity_tolerances':{'box_atol':.01,'box_rtol':.0001,'score_atol':.0001,'score_rtol':0.,'mask_iou':1.},
             'intra_threads':2,'inter_threads':1,'graph_optimization':'ORT_ENABLE_ALL',
             'provider_requested':'CPUExecutionProvider','actual_providers':session.get_providers(),'ort_version':ort.__version__},
            'inputs':[{'name':x.name,'shape':x.shape,'type':x.type} for x in session.get_inputs()],
            'outputs':[{'name':x.name,'shape':x.shape,'type':x.type} for x in session.get_outputs()],
            'session_initialization_ms':init_ms,'inference_summary':summary,
            'baseline_inference_mean_ms':reference,'overhead_percent':100*(summary['mean_ms']/reference-1),
            'profile':aggregate,'quality':{'detections':total_det,'max_box_abs_difference':max_box,
               'max_confidence_abs_difference':max_score,'minimum_mask_iou':min_iou,'masks_bit_identical':bool(mask_exact)},
            'telemetry':samples.samples,'peak_temperature_c':max(temps) if temps else None,
            'thermal_flag':max(temps)>=85 if temps else None,'power_status':'unverified',
            'timings':rows,'trace_file':trace.name}
    with (args.output/'operator-profile.json').open('x',encoding='utf-8') as f: json.dump(result,f,indent=2); f.write('\n')
    if not parity: raise RuntimeError('Output parity outside tolerance; see operator-profile.json')
    print(json.dumps({'inference':summary,'overhead_percent':result['overhead_percent'],'quality':result['quality'],
                      'peak_temperature_c':result['peak_temperature_c'],'top_operators':aggregate['operators'][:10],
                      'top_nodes':aggregate['nodes'][:5]},indent=2))


if __name__=='__main__': main()
