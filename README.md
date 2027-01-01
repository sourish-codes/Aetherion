# Aetherion V1.0 — GPU Kernel Engineering Studio

A local-first CUDA research studio, built by Sourish Saha. Aetherion implements native CUDA C++ kernels and compares their numerical correctness and execution performance on real NVIDIA hardware. It is not an inference server or a language-model trainer.

## Research labs
| Lab | Measured comparison |
|---|---|
| Vector arithmetic | Native AXPY vs PyTorch |
| Parallel reduction | Global atomics vs shared reduction |
| Memory coalescing | Naive vs padded tiled transpose |
| Matrix multiplication | Naive vs tiled CUDA GEMM vs cuBLAS |
| Stable softmax | Serial vs block-parallel rows |
| Atomic contention | Global vs block-local histogram |
| Launch tuning | 64/128/256/512 threads, CUDA driver occupancy |
| Host/device transfers | Pageable H2D, pinned H2D, pinned D2H |
| Kernel fusion | Separate AXPY and ReLU vs fused kernel |
| CUDA streams | Sequential vs independent streams with event joins |

13 native kernels, 10 research labs, 5 interface pages. CUDA NVRTC compiles source to PTX at runtime; the CUDA Driver API launches the kernels directly. PyTorch supplies tensor memory, event timing and framework references.

## Run
Use Python with CUDA-enabled PyTorch and an NVIDIA driver. On Windows the included launcher prefers a project-local CUDA environment and can reuse the existing InferenceX CUDA interpreter without modifying it.

```powershell
.\start.ps1
python src/cli.py --lab all --size medium --repeats 10 --output reports/local.json
python src/suite.py --size all --trials 3 --repeats 10 --output reports/repeatability.json
python -m unittest discover -s tests -v
```

Open http://127.0.0.1:8012/. No internet or external AI API required. GPU unavailable? The web server can display recorded evidence, but disables live execution. The local API accepts only bounded registered experiments, stores up to 100 interactive results, and exports JSON.

## Evidence and boundaries
- `reports/first-measurements.json`: immutable MVP evidence; `reports/v1-measurements.json`: one set of measured results for all 10 labs; `reports/repeatability.json`: independent trials across three representative sizes.
- CUDA events measure elapsed stream time, excluding allocation, warmup and resets; transfer lab includes copy; the streams lab includes dependency joins. GB/s is estimated from logical bytes or transfer bytes, not a physical DRAM hardware counter. CPU references independently verify results. Timings vary with shape, power state and scheduling.
- Launch occupancy is a CUDA Driver API theoretical upper bound; it is not measured SM utilization. Pinned D2H and H2D are different operations. Fused kernel optimizes logical traffic; effective throughput uses each algorithm's logical bytes. No guaranteed speedup.
- The suite records each independent trial and median-of-medians rather than selecting the fastest run. Negative results are preserved. Nsight Systems/Compute and nvcc are optional; their PATH availability is shown in Architecture, but no profiler counters or native-toolchain builds are claimed without actually running them.
- Scope: single NVIDIA CUDA device, bounded synthetic data, local research. No claims of production-grade inference, multi-GPU scaling or universal speedup.

See `docs/methodology.md` for measurement details and API.

See docs/verification.md for final V1.0 validation and browser smoke test instructions.
