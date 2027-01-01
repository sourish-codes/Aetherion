"""NVRTC -> PTX -> CUDA driver; PyTorch owns allocations and reference library calls."""
import ctypes as C
import os
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]

class Native:
    def __init__(self):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA-capable PyTorch is required; CPU fallback is not a GPU benchmark.")
        torch.cuda.init()
        torch.cuda.set_device(0)
        self.stream = torch.cuda.current_stream()
        lib = Path(torch.__file__).parent / "lib"
        if os.name == "nt":
            self.dll_dir = os.add_dll_directory(str(lib))
            self.driver = C.WinDLL("nvcuda.dll")
            candidates = sorted(lib.glob("nvrtc64_*_0.dll"))
            if not candidates:
                raise RuntimeError("NVRTC DLL not found in CUDA PyTorch installation.")
            self.rtc = C.CDLL(str(candidates[-1]))
        else:
            self.driver = C.CDLL("libcuda.so.1")
            self.rtc = C.CDLL(os.environ.get("AETHERION_NVRTC", "libnvrtc.so.13"))
        self.module = C.c_void_p()
        self.functions = {}
        self._compile()

    def call(self, lib, name, argtypes, *args):
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = C.c_int
        rc = fn(*args)
        if rc:
            raise RuntimeError(f"{name} failed: CUDA/NVRTC status {rc}")

    def _compile(self):
        p = C.c_void_p()
        V, S, I, P = C.c_void_p, C.c_char_p, C.c_int, C.POINTER
        self.call(self.rtc, "nvrtcCreateProgram", [P(V), S,S,I,V,V],
                  C.byref(p), (ROOT/"src/kernels.cu").read_bytes(), b"kernels.cu",0,None,None)
        try:
            major,minor = torch.cuda.get_device_capability()
            opts = (S*2)(f"--gpu-architecture=compute_{major}{minor}".encode(), b"--std=c++14")
            try:
                self.call(self.rtc,"nvrtcCompileProgram",[V,I,P(S)],p,2,opts)
            except RuntimeError as exc:
                length = C.c_size_t()
                self.call(self.rtc,"nvrtcGetProgramLogSize",[V,P(C.c_size_t)],p,C.byref(length))
                log=C.create_string_buffer(length.value)
                self.call(self.rtc,"nvrtcGetProgramLog",[V,V],p,log)
                raise RuntimeError(log.value.decode(errors="replace")) from exc
            length=C.c_size_t()
            self.call(self.rtc,"nvrtcGetPTXSize",[V,P(C.c_size_t)],p,C.byref(length))
            ptx=C.create_string_buffer(length.value)
            self.call(self.rtc,"nvrtcGetPTX",[V,V],p,ptx)
            self.call(self.driver,"cuModuleLoadData",[P(V),V],C.byref(self.module),ptx)
        finally:
            self.call(self.rtc,"nvrtcDestroyProgram",[P(V)],C.byref(p))

    def function(self,name):
        V,P = C.c_void_p,C.POINTER
        if name not in self.functions:
            f=V()
            self.call(self.driver,"cuModuleGetFunction",[P(V),V,C.c_char_p],C.byref(f),self.module,name.encode())
            self.functions[name]=f
        return self.functions[name]

    def launch(self,name,grid,block,args,shared=0):
        V,U,P = C.c_void_p,C.c_uint,C.POINTER
        self.function(name)
        params=[]
        for x in args:
            if isinstance(x,torch.Tensor): params.append(V(x.data_ptr()))
            elif isinstance(x,float): params.append(C.c_float(x))
            else: params.append(C.c_int(x))
        ptrs=(V*len(params))(*(C.cast(C.byref(x),V) for x in params))
        self.call(self.driver,"cuLaunchKernel",[V,U,U,U,U,U,U,U,V,P(V),V],
                  self.functions[name],*(tuple(grid)+(1,)*(3-len(grid))),*(tuple(block)+(1,)*(3-len(block))),
                  shared,V(torch.cuda.current_stream().cuda_stream),ptrs,None)

    def close(self):
        torch.cuda.synchronize()
        if self.module:
            self.call(self.driver,"cuModuleUnload",[C.c_void_p],self.module)
            self.module=C.c_void_p()

