#!/usr/bin/env python3
"""Inspect static ONNX graph locally; requires the optional onnx package."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import onnx


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args=p.parse_args()
    h=hashlib.sha256()
    with args.model.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''): h.update(chunk)
    model=onnx.load(str(args.model), load_external_data=False)
    def info(v):
        return {'name':v.name, 'element_type':v.type.tensor_type.elem_type,
                'shape':[d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]}
    graph={'model_sha256':h.hexdigest(), 'onnx_version':onnx.__version__,
           'opsets':[{'domain':x.domain, 'version':x.version} for x in model.opset_import],
           'inputs':[info(v) for v in model.graph.input], 'outputs':[info(v) for v in model.graph.output],
           'operator_counts':dict(sorted(Counter(n.op_type for n in model.graph.node).items())),
           'node_count':len(model.graph.node)}
    with args.output.open('x',encoding='utf-8') as f:
        json.dump(graph,f,indent=2); f.write('\n')
    print(json.dumps(graph,indent=2))

if __name__=='__main__': main()
