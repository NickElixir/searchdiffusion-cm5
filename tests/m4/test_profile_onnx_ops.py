import sys
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.m4.profile_onnx_ops import aggregate_trace


class TraceTests(unittest.TestCase):
    def test_only_measured_kernels_and_fused_names(self):
        events=[{'cat':'Session','name':'model_run','ts':0,'dur':90},
                {'cat':'Node','name':'warm_kernel_time','ts':10,'dur':20,'args':{'op_name':'Conv'}},
                {'cat':'Session','name':'model_run','ts':100,'dur':90},
                {'cat':'Node','name':'fused_kernel_time','ts':110,'dur':30,'args':{'op_name':'FusedConv','provider':'CPUExecutionProvider'}},
                {'cat':'Node','name':'fused_kernel_time','ts':150,'dur':20,'args':{'op_name':'FusedConv','provider':'CPUExecutionProvider'}},
                {'cat':'Node','name':'not_kernel','ts':120,'dur':100,'args':{'op_name':'Conv'}},
                {'cat':'Node','name':'outside_kernel_time','ts':500,'dur':20,'args':{'op_name':'Conv'}}]
        x=aggregate_trace(events,1,1)
        self.assertEqual(x['total_kernel_us'],50)
        self.assertEqual(x['operators'][0]['operator'],'FusedConv')
        self.assertEqual(x['nodes'][0]['invocations'],2)
        self.assertEqual(x['nodes'][0]['mean_us_per_invocation'],25)
    def test_missing_run_rejected(self):
        with self.assertRaises(ValueError): aggregate_trace([],5,45)


if __name__=='__main__': unittest.main()
