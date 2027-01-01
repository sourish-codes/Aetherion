"""Advanced GPU labs: measured launch geometry, transfers, fusion and stream scheduling."""
import ctypes as C
import math
import statistics
from datetime import datetime, timezone
import torch

LABS = {
    "launch": ("Launch tuning", ["64 threads", "128 threads", "256 threads", "512 threads"]),
    "transfer": ("Host/device transfers", ["pageable H2D", "pinned H2D", "pinned D2H"]),
    "fusion": ("Kernel fusion", ["two native launches", "fused native kernel"]),
    "streams": ("CUDA streams", ["one stream", "two streams"]),
}

def measure(op, repeats, check, work, unit, stream=None):
    stream = stream or torch.cuda.current_stream()
    for _ in range(3):
        op()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(stream)
        op()
        b.record(stream)
        b.synchronize()
        samples.append(a.elapsed_time(b))
    errors = [check()]
    for _ in range(3):
        op()
        torch.cuda.synchronize()
        errors.append(check())
    median = statistics.median(samples)
    return {"median_ms": median, "p95_ms": sorted(samples)[math.ceil(.95*len(samples))-1],
            "samples_ms": samples, "verified": all(ok for ok, _ in errors),
            "max_abs_error": max(err for _, err in errors), "throughput": work/median/1e6 if median > 0 else None,
            "throughput_unit": unit}

def occupancy(native, name, threads, shared=0):
    V, I, P = C.c_void_p, C.c_int, C.POINTER
    f = native.function(name)
    attrs = {}
    for key, attr in (("max_threads_per_block", 0), ("static_shared_bytes", 1), ("local_bytes", 3), ("registers_per_thread", 4)):
        n = I()
        native.call(native.driver, "cuFuncGetAttribute", [P(I), I, V], C.byref(n), attr, f)
        attrs[key] = n.value
    blocks = I()
    native.call(native.driver, "cuOccupancyMaxActiveBlocksPerMultiprocessor", [P(I), V, I, C.c_size_t],
                C.byref(blocks), f, threads, shared)
    prop = torch.cuda.get_device_properties(0)
    attrs.update({"threads_per_block": threads, "active_blocks_per_sm": blocks.value,
                  "theoretical_occupancy": blocks.value * threads / prop.max_threads_per_multi_processor})
    return attrs

@torch.inference_mode()
def run_advanced(native, lab, size, repeats, n, device):
    gen = torch.Generator().manual_seed(20261231)
    x = torch.randn(n * 4096 + 3, generator=gen)
    y = torch.randn(x.shape, generator=gen)
    X, Y = x.cuda(), y.cuda()
    O = torch.empty_like(X)
    ceil = lambda a,b: (a+b-1)//b
    results = []
    details = []
    def check(output, expected):
        got = output.cpu()
        return bool(torch.allclose(got, expected, atol=2e-5, rtol=2e-5)), float((got-expected).abs().max())
    def add(name, op, chk, work, unit="effective GB/s"):
        row = measure(op, repeats, chk, work, unit)
        results.append(dict(variant=name, **row))
    if lab == "launch":
        expected = x*1.25+y
        for t in (64,128,256,512):
            add(f"{t} threads", lambda t=t: native.launch("axpy",(ceil(X.numel(),t),),(t,),(X,Y,O,X.numel(),1.25)),lambda:check(O,expected),3*X.numel()*4)
            details.append(occupancy(native, "axpy", t))
    elif lab == "transfer":
        pinned=x.pin_memory()
        host=torch.empty_like(x,pin_memory=True)
        for name, op, chk in [
            ("pageable H2D",lambda:O.copy_(x,non_blocking=True),lambda:check(O,x)),
            ("pinned H2D",lambda:O.copy_(pinned,non_blocking=True),lambda:check(O,x)),
            ("pinned D2H",lambda:host.copy_(X,non_blocking=True),lambda:check(host,x))]:
            add(name,op,chk,X.numel()*4,"transfer GB/s")
    elif lab == "fusion":
        tmp=torch.empty_like(X)
        expected=(x*1.25+y).clamp_min(0)
        args=(X,Y,tmp,X.numel(),1.25)
        grid=(ceil(X.numel(),256),); block=(256,)
        def unfused():
            native.launch("axpy",grid,block,args)
            native.launch("relu",grid,block,(tmp,O,X.numel()))
        add("two native launches",unfused,lambda:check(O,expected),5*X.numel()*4)
        add("fused native kernel",lambda:native.launch("axpy_relu",grid,block,(X,Y,O,X.numel(),1.25)),lambda:check(O,expected),3*X.numel()*4)
    elif lab == "streams":
        P=torch.empty_like(X)
        queue=torch.cuda.current_stream()
        s1,s2=torch.cuda.Stream(),torch.cuda.Stream()
        torch.cuda.synchronize()
        grid=(ceil(X.numel(),256),); block=(256,)
        def serial():
            native.launch("axpy",grid,block,(X,Y,O,X.numel(),1.25))
            native.launch("axpy",grid,block,(Y,X,P,X.numel(),0.75))
        def concurrent():
            ready=torch.cuda.Event(); ready.record(queue)
            s1.wait_event(ready); s2.wait_event(ready)
            with torch.cuda.stream(s1):
                native.launch("axpy",grid,block,(X,Y,O,X.numel(),1.25))
            with torch.cuda.stream(s2):
                native.launch("axpy",grid,block,(Y,X,P,X.numel(),0.75))
            queue.wait_stream(s1); queue.wait_stream(s2)
        def chk():
            a,b=check(O,x*1.25+y),check(P,y*.75+x)
            return a[0] and b[0],max(a[1],b[1])
        add("one stream",serial,chk,6*X.numel()*4)
        add("two streams",concurrent,chk,6*X.numel()*4)
    base=results[0]["median_ms"]
    for r in results:
        r["speedup"]=base/r["median_ms"] if r["median_ms"]>0 else None
    return {"lab":lab,"size":size,"dimension":n,"elements":X.numel(),"repeats":repeats,"device":device,
        "results":results,"occupancy":details,"timestamp":datetime.now(timezone.utc).isoformat(),
        "timing":"CUDA event elapsed time; transfer lab includes copy; stream lab includes event dependency joins. Occupancy is calculated by CUDA Driver API, not measured utilization.",
        "verified":all(r["verified"] for r in results)}
