# V1.0 final verification

Verified on December 31, 2026 on the NVIDIA GeForce RTX 3050 Laptop GPU, 6 GB (CUDA 13.0).

- 13 native CUDA C++ kernels; 10 functional labs.
- 90 independent lab runs, grouped by 10 labs and 3 problem sizes with 3 trials per group. Every run passed numerical reference checks.
- 8 automated test methods passed, covering local HTTP routes, content-type/origin validation, history persistence/cap, unavailable GPU, archived evidence, 20 small/large lab boundary cases and invalid requests.
- 19 desktop/mobile route checks passed in Chrome. Actual launch tuning ran from the UI and returned four occupancy rows; archived suite export and history were verified.
- The final Home design includes the yellow code icon, orange performance icon and Launch studio button; the oversized footer is neutral black (#151515) and dark gray (#242424). No RTX badge on the hero, no overflow and zero JS errors in the smoke test.
- Measurements and raw trial data: reports/v1-measurements.json and reports/repeatability.json. Initial reports preserved.
- Nsight profiling and standalone nvcc builds remain optional future enhancements; no measured hardware counters claimed.

## Reproduce
Run the server first with a CUDA-enabled PyTorch Python environment. Install Playwright separately for optional browser testing, with Chrome installed:
```powershell
python -m unittest discover -s tests -v
python -m pip install playwright
python tests/browser_smoke.py
```

Runtime files are excluded by .gitignore. The source is public on GitHub; the application runs locally.

## January 1, 2027 release review

The initial source upload was downloaded and all 23 original files matched byte-for-byte. The RTX 3050 was used for a fresh 90-run suite and the automated and browser checks. All passed. A configurable local port and additional Host/Origin and cross-site API validation were subsequently added for the public repository. CPU-only CI skips the two live GPU test methods; local GPU verification remains separate.

The updated release-hardening build passed all 9 local test methods and the 19 browser checks, including a real CUDA launch-tuning request on a dynamically selected loopback port. The earlier complete 90-run GPU result remains valid for the unchanged benchmark engine.
