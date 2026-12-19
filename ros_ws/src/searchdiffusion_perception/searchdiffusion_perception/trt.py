"""Synchronous TensorRT execution for the fixed-size B2 engine."""
import ctypes as c
from pathlib import Path

import numpy as np
import tensorrt as trt


class TensorRTSession:
    def __init__(self, path, inputs, output_name, output_shape):
        self.cuda = c.CDLL('libcudart.so.12')
        self.cuda.cudaMalloc.argtypes = [c.POINTER(c.c_void_p), c.c_size_t]
        self.cuda.cudaFree.argtypes = [c.c_void_p]
        self.cuda.cudaMemcpy.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t, c.c_int]
        self.check(self.cuda.cudaFree(None))
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f'Cannot load TensorRT engine {path}')
        self.context = self.engine.create_execution_context()
        self.addresses = {}
        self.inputs = inputs
        self.output_name = output_name
        self.output = np.empty(output_shape, dtype=np.float32)
        try:
            for name, shape in inputs.items():
                if not self.context.set_input_shape(name, shape):
                    raise ValueError(f'Unexpected TensorRT input dimensions for {name}')
            for name, shape in {**inputs, output_name: output_shape}.items():
                if (tuple(self.context.get_tensor_shape(name)) != shape
                        or self.engine.get_tensor_dtype(name) != trt.float32):
                    raise ValueError(f'Unexpected TensorRT tensor contract for {name}')
                address = c.c_void_p()
                self.check(self.cuda.cudaMalloc(c.byref(address), int(np.prod(shape)) * 4))
                self.addresses[name] = address
            self.bindings = [self.addresses[self.engine.get_tensor_name(i)].value
                             for i in range(self.engine.num_io_tensors)]
        except Exception:
            self.close()
            raise

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f'CUDA runtime returned error {code}')

    def run(self, outputs, inputs):
        if outputs != [self.output_name] or inputs.keys() != self.inputs.keys():
            raise ValueError('Unexpected TensorRT input or output names')
        for name, shape in self.inputs.items():
            tensor = inputs[name]
            if tensor.shape != shape or tensor.dtype != np.float32 or not tensor.flags.c_contiguous:
                raise ValueError(f'Invalid input tensor {name}')
            self.check(self.cuda.cudaMemcpy(self.addresses[name], tensor.ctypes.data, tensor.nbytes, 1))
        if not self.context.execute_v2(self.bindings):
            raise RuntimeError('TensorRT execution failed')
        self.check(self.cuda.cudaMemcpy(self.output.ctypes.data, self.addresses[self.output_name],
                                        self.output.nbytes, 2))
        return [self.output]

    def close(self):
        for address in self.addresses.values():
            self.cuda.cudaFree(address)
        self.addresses.clear()
