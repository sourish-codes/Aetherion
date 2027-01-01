"""Bounded reproducible experiments with event timing and CPU correctness."""
from datetime import datetime, timezone
import math
import statistics
import time
import torch
from native import Native
from advanced import LABS as ADVANCED_LABS, run_advanced

LABS = {
"axpy": ("Vector arithmetic", ["native CUDA", "PyTorch reference"]),
"reduction": ("Parallel reduction", ["global atomics", "shared-memory reduction"]),
"transpose": ("Memory coalescing", ["naive transpose", "padded shared tile"]),
"gemm": ("Matrix multiplication", ["naive GEMM", "tiled GEMM", "PyTorch/cuBLAS reference"]),
"softmax": ("Stable softmax", ["serial rows", "block-parallel rows"]),
"histogram": ("Atomic contention", ["global atomics", "shared histogram"]),
}
LABS.update(ADVANCED_LABS)
SIZES={"small":127,"medium":511,"large":1023}
def ceil(n,d): return (n+d-1)//d

def device_info():
    if not torch.cuda.is_available(): return {"available":False}
    p=torch.cuda.get_device_properties(0)
    return {"available":True,"name":p.name,"memory_mib":p.total_memory//(1024**2),
            "compute_capability":f"{p.major}.{p.minor}","multiprocessors":p.multi_processor_count,
            "torch":torch.__version__,"cuda":torch.version.cuda}

@torch.inference_mode()
def run(native, lab, size="medium", repeats=15):
    if lab not in LABS or size not in SIZES or type(repeats) is not int or not 5<=repeats<=40:
        raise ValueError("Invalid experiment; choose a supported lab, size, and 5–40 repetitions.")
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    n=SIZES[size]
    if lab in ADVANCED_LABS:
        return run_advanced(native,lab,size,repeats,n,device_info())
    g=torch.Generator(device="cpu").manual_seed(20261231)
    rand=lambda *shape:torch.randn(*shape,generator=g,dtype=torch.float32)
    variants=[]; reset=lambda:None
    if lab=="axpy":
        x,y=rand(n*1024+3),rand(n*1024+3); expected=1.25*x+y
        X,Y=x.cuda(),y.cuda();out=torch.empty_like(X)
        variants=[("native CUDA",lambda:native.launch("axpy",(ceil(X.numel(),256),),(256,),(X,Y,out,X.numel(),1.25))),
                  ("PyTorch reference",lambda:torch.add(Y,X,alpha=1.25,out=out))]
        work=3*X.numel()*4; unit="bytes"
    elif lab=="reduction":
        x=rand(n*256+3); X=x.cuda();out=torch.zeros(1,device="cuda");expected=x.double().sum().float().reshape(1)
        reset=lambda:out.zero_()
        variants=[("global atomics",lambda:native.launch("reduce_atomic",(ceil(X.numel(),256),),(256,),(X,out,X.numel()))),
                  ("shared-memory reduction",lambda:native.launch("reduce_block",(ceil(X.numel(),256),),(256,),(X,out,X.numel()),1024))]
        work=X.numel()*4;unit="bytes"
    elif lab=="transpose":
        x=rand(n,n+9);X=x.cuda();out=torch.empty((n+9,n),device="cuda");expected=x.T.contiguous()
        grid=(ceil(n+9,16),ceil(n,16))
        variants=[(label,lambda name=name:native.launch(name,grid,(16,16),(X,out,n,n+9))) for label,name in zip(LABS[lab][1],("transpose_naive","transpose_tiled"))]
        work=2*X.numel()*4;unit="bytes"
    elif lab=="gemm":
        a,b=rand(n,n+5),rand(n+5,n+11);A,B=a.cuda(),b.cuda();out=torch.empty((n,n+11),device="cuda");expected=a@b
        grid=(ceil(n+11,16),ceil(n,16))
        variants=[(label,lambda name=name:native.launch(name,grid,(16,16),(A,B,out,n,n+11,n+5))) for label,name in zip(LABS[lab][1],("gemm_naive","gemm_tiled"))]
        variants.append(("PyTorch/cuBLAS reference",lambda:torch.mm(A,B,out=out)))
        work=2*n*(n+5)*(n+11);unit="flop"
    elif lab=="softmax":
        x=rand(n,n+5)*5;X=x.cuda();out=torch.empty_like(X);expected=x.softmax(-1)
        variants=[("serial rows",lambda:native.launch("softmax_serial",(ceil(n,128),),(128,),(X,out,n,n+5))),
                  ("block-parallel rows",lambda:native.launch("softmax_parallel",(n,),(256,),(X,out,n,n+5),1024))]
        work=2*X.numel()*4;unit="bytes"
    else:
        # Skewed distribution exercises atomic contention.
        x=torch.randint(0,32,(n*1024+3,),generator=g,dtype=torch.int32);X=x.cuda();out=torch.zeros(256,device="cuda",dtype=torch.int32)
        expected=torch.bincount(x.long(),minlength=256).int();reset=lambda:out.zero_()
        variants=[(label,lambda name=name:native.launch(name,(ceil(X.numel(),256),),(256,),(X,out,X.numel()))) for label,name in zip(LABS[lab][1],("histogram_atomic","histogram_shared"))]
        work=X.numel()*4;unit="bytes"
    results=[]
    for name,op in variants:
        for _ in range(3):reset();op()
        torch.cuda.synchronize()
        timings=[];valid=True;max_error=0.0
        for _ in range(repeats):
            reset()
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record();op();end.record();end.synchronize()
            timings.append(start.elapsed_time(end))
        # Validate final result plus three additional independent executions, including atomic paths.
        for trial in range(4):
            if trial:reset();op()
            actual=out.cpu()
            error=(actual.double()-expected.double()).abs().max().item()
            max_error=max(max_error,error)
            atol=0.10 if lab=="reduction" else 0.0005 if lab=="gemm" else 0.00002
            valid=valid and (bool(torch.equal(actual,expected)) if lab=="histogram" else bool(torch.allclose(actual.double(),expected.double(),rtol=0.0005 if lab=="gemm" else 0.00002,atol=atol)))
        med=statistics.median(timings);p95=sorted(timings)[math.ceil(.95*len(timings))-1]
        results.append({"variant":name,"median_ms":med,"p95_ms":p95,"samples_ms":timings,
            "verified":valid,"max_abs_error":max_error,"throughput":work/med/1e6 if med>0 else None,
            "throughput_unit":"GFLOP/s" if unit=="flop" else "effective GB/s"})
    baseline=results[0]["median_ms"]
    for r in results:r["speedup"]=baseline/r["median_ms"] if r["median_ms"]>0 else None
    return {"lab":lab,"size":size,"dimension":n,"repeats":repeats,"device":device_info(),"results":results,
            "timestamp":datetime.now(timezone.utc).isoformat(),"timing":"CUDA events; warm-up excluded; reset and host transfers excluded; effective bytes are algorithmic estimates.",
            "verified":all(r["verified"] for r in results)}

