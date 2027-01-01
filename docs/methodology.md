# Aetherion V1.0 methodology

## Execution
The Native wrapper calls nvrtcCreateProgram/nvrtcCompileProgram for the GPU compute capability, loads PTX through cuModuleLoadData and launches a fixed registered function via cuLaunchKernel. PyTorch owns allocations and streams so device pointers remain valid until completion. The source is in src/kernels.cu; advanced.py handles launch sweeps, transfer, fusion and independent streams.

## Benchmark protocol
Every path uses 3 warmup iterations, 5–40 CUDA event samples, a median and nearest-rank P95. Four numerical checks are performed; histograms require exact integer equality. A deterministic CPU generator is used and independent CPU references check output. Reduction tolerances account for floating-point atomic ordering; GEMM explicitly disables TF32. Off-tile sizes 127, 511 and 1023 exercise bounds checks. The independent suite records 2–5 repeated runs per lab/size. A100/H100-scale behavior should not be inferred from laptop measurements.

The occupancy lab reports registers, static shared bytes, max threads per block, and potential resident blocks per SM from the CUDA Driver API; calculated occupancy is resident threads divided by device max threads per SM. It does not imply utilization. Transfer comparison includes pinned versus pageable H2D and a separately labeled D2H reference. Stream timing joins both independent stream completions; scheduling overhead or bandwidth saturation may outweigh concurrency. Fusion logical bytes differ between the paths.

## Local HTTP API
- GET /api/device: capability, runtime, availability and native readiness
- GET /api/labs: registered lab identifiers
- GET /api/report: latest report per lab, with persistent local runs
- GET /api/repeatability: full independent lab/shape suite with each raw sample
- GET /api/history: at most 100 user-triggered measurements
- GET /api/source: native CUDA source
- GET /api/profilers: presence of optional tools on PATH, not profiling measurements
- POST /api/run: JSON object {"lab":"gemm","size":"medium","repeats":15}; bounded values, loopback only, local Host and Origin validation, cross-site API protection, and JSON content type validation. Returns device identity, raw samples, latency, correctness, throughput, timestamp and occupancy when applicable.

The static UI uses CSP, no external libraries or API keys, and record/export controls. The local server is intentionally single-threaded to avoid contaminating GPU timing. Runtime output is gitignored.
