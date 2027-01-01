# Aetherion V1.0 - GPU Kernel Engineering Studio

[![CI](https://github.com/sourish-codes/Aetherion/actions/workflows/ci.yml/badge.svg)](https://github.com/sourish-codes/Aetherion/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/sourish-codes/Aetherion)](https://github.com/sourish-codes/Aetherion/releases)

A local-first GPU research studio built by **Sourish Saha**. Run native CUDA C++ kernels on NVIDIA hardware, compare implementation strategies, verify numerical correctness against independent CPU references, and analyze reproducible measurements in an interactive dashboard.

## At a glance

| Capability | Evidence |
|---|---|
| Native GPU execution | 13 CUDA C++ kernels compiled to PTX by NVRTC and launched through the CUDA Driver API |
| Research experiments | 10 labs, three bounded problem sizes and configurable repetitions |
| Repeatability | 90 independent lab runs across 30 lab/size groups; all passed numerical checks |
| Local dashboard | 5 pages with live execution, history, source inspection and JSON export |
| Hardware verification | NVIDIA GeForce RTX 3050 Laptop GPU, 6 GB; CUDA 13.0 PyTorch runtime |
| Automated validation | Real CUDA tests on the verified GPU and CPU-only API/evidence regression in GitHub Actions |

## Research labs

| Lab | Measured comparison |
|---|---|
| Vector arithmetic | Native AXPY vs PyTorch |
| Parallel reduction | Global atomics vs shared reduction |
| Memory coalescing | Naive vs padded tiled transpose |
| Matrix multiplication | Naive vs tiled CUDA GEMM vs cuBLAS |
| Stable softmax | Serial vs block-parallel rows |
| Atomic contention | Global vs block-local histogram |
| Launch tuning | 64/128/256/512 threads, theoretical CUDA driver occupancy |
| Host/device transfers | Pageable H2D, pinned H2D, pinned D2H |
| Kernel fusion | Separate AXPY and ReLU vs fused kernel |
| CUDA streams | Sequential vs independent streams with event joins |

## Quick start

Prerequisites: Python, a compatible NVIDIA driver and CUDA-enabled PyTorch. The verified environment uses PyTorch 2.14.1+cu130 on Windows. Select an appropriate wheel via the [official PyTorch installer](https://pytorch.org/get-started/locally/). On Linux the native wrapper also requires a compatible NVRTC library (default `libnvrtc.so.13`, override with `AETHERION_NVRTC`). CPU-only PyTorch can display archived results, but live GPU execution is disabled.

```powershell
git clone https://github.com/sourish-codes/Aetherion.git
cd Aetherion
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# Install the CUDA-enabled PyTorch wheel matching your driver.
python src/server.py
```

Open [http://127.0.0.1:8012/](http://127.0.0.1:8012/). On Windows, `start.ps1` also supports the project-local environment and the existing InferenceX CUDA environment. If the default port is occupied, set `$env:AETHERION_PORT = "8013"` before launching (use an available port). Linux/macOS shell users can activate their venv with `source .venv/bin/activate`; native CUDA execution requires compatible NVIDIA hardware and libraries.

### Reproduce results

```powershell
python src/cli.py --lab all --size medium --repeats 10 --output runtime/local.json
python src/suite.py --size all --trials 3 --repeats 10 --output runtime/repeatability.json
python -m unittest discover -s tests -v
```

Generated files belong under `runtime/` so the committed evidence stays intact. For browser verification, install Playwright, start the GPU-enabled server with Chrome installed, then run `python tests/browser_smoke.py` with the same port configuration.

## Architecture

```mermaid
flowchart TD
    UI["Research dashboard"] --> API["Loopback HTTP API"]
    CLI["CLI and repeatability suite"] --> Bench["Benchmark runner"]
    API --> Bench
    Bench --> CUDA["NVRTC and CUDA Driver API"]
    Bench --> Ref["PyTorch and CPU references"]
    CUDA --> GPU["NVIDIA GPU"]
    Bench --> Evidence["JSON evidence and local history"]
```

- `src/kernels.cu` - native CUDA C++ implementations.
- `src/native.py` - NVRTC compilation, module loading and kernel launch bindings.
- `src/benchmark.py`, `src/advanced.py` - bounded experiments, verification and timing.
- `src/server.py`, `web/` - loopback API and research interface.
- `reports/` - immutable recorded measurements and independent repeatability trials.
- `tests/` - API, GPU boundary and browser regression tests.

## Evaluation and reproducibility

- [Initial measurements](reports/first-measurements.json), [V1 results](reports/v1-measurements.json) and [repeatability data](reports/repeatability.json) include actual recorded evidence.
- CUDA events measure elapsed stream time, excluding allocation, warmup and resets. Transfer timings include copies; stream timings include dependency joins.
- Estimated GB/s is based on logical/transfer bytes, not a physical DRAM hardware counter. Driver occupancy is a theoretical upper bound, not measured SM utilization.
- Independent CPU references verify output. The suite records every trial and median-of-medians and preserves negative results. Timing varies with shape, power state and scheduling.
- Nsight Systems/Compute and nvcc discovery is optional. Hardware counters, standalone toolchain builds, multi-GPU scaling and universal speedups are outside the verified V1.0 scope.

Read the [benchmark methodology](docs/methodology.md), [verification record](docs/verification.md), and [future research roadmap](docs/next.md).

## Testing and security

GitHub Actions runs CPU-only API and archived evidence checks on Python 3.11 and 3.12. Real CUDA tests skip on CPU runners and must be run locally on compatible NVIDIA hardware. GPU and browser results are documented in the verification record.

Aetherion is designed for local use. It binds to loopback, validates Host and Origin on requests, accepts bounded registered experiments, and limits request bodies and history. No external API keys are required. Do not expose this unauthenticated service to the public internet or a shared network. See [SECURITY.md](SECURITY.md) for responsible disclosure.

## License

Released under the [MIT License](LICENSE).

Built by [Sourish Saha](https://github.com/sourish-codes).
