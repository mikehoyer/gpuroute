# gpuroute Status & Benchmarks

## Capabilities Implemented

| Area | Status | Key Modules & Tests |
|---|---|---|
| KiCad 7/8/9 export, import, DRC diff | Done | `kicad/export.py`, `kicad/import_solution.py`, `kicad/dru.py`, `kicad/drc_diff.py`, `tests/m0_roundtrip.py` |
| Native C++17 CPU core | Done | `csrc/cpu_core.cpp`, `gpuroute/core.py`, `tests/test_capsule.py`, `tests/test_stamp.py`, `tests/test_model_native.py` |
| Unified CUDA / HIP GPU search core | Done | `csrc/gpu_core.cu`, `csrc/gpu_runtime.h`, `gpuroute/gpu.py`, `tests/test_parity.py`, `tests/test_parity_dir.py` |
| Direction-aware polish & post-route optimizer | Done | `gpuroute/optimize.py`, `gpuroute/repath.py`, `gpuroute/busmetrics.py`, `gpuroute/viapad.py`, `tests/test_optimize.py`, `tests/test_repath.py` |
| Deterministic export & routing | Done | `tests/test_determinism.py` (byte-identical `problem.json` and `solution.json`) |
| Physics-aware routing, field solver, sheet solver & sign-off | Done | `gpuroute/physics.py`, `gpuroute/physroute.py`, `gpuroute/fieldsolve.py`, `gpuroute/sheet.py`, `gpuroute/signoff.py`, `csrc/gpu_sheet.cu`, `tests/test_physics.py`, `tests/test_sheet.py`, `tests/test_fieldsolve.py` |
| Placement checker, congestion-aware placer & fanout | Done | `gpuroute/placecheck.py`, `gpuroute/placer.py`, `gpuroute/fanout.py`, `csrc/gpu_place.cu`, `gpuroute/rules/*.json`, `tests/test_placecheck.py`, `tests/test_placer.py`, `tests/test_fanout.py` |
| 24-layer stackups & HDI blind/buried/microvias | Done | `csrc/gpu_core.cu`, `csrc/cpu_core.cpp`, `gpuroute/model.py`, `gpuroute/fanout.py`, `tests/test_hdi_multilayer.py` |
| Coupled diff pairs & serpentine length/skew tuning | Done | `gpuroute/diffpair.py`, `gpuroute/length_tune.py`, `tests/test_diffpair_tuning.py` |
| Routing aesthetics & PCBWorld-Bench harness | Done | `gpuroute/router.py`, `gpuroute/optimize.py`, `benchmarks/pcbworld_bench.py`, `tests/test_pcb_regressions.py` |

## PCBWorld-Bench (`D3-A` + `D3-B`, 109 Real KiCad Boards, Native KiCad 7 DRC)

Evaluated end-to-end across all 99 small (`D3-A`) and 10 medium (`D3-B`) boards from `LGAI-Research/PCBWorld` (`benchmarks/pcbworld_bench.py`, `polish=1, polish_passes=2, clean=1`):

| Metric | `D3-A` (99) CUDA | `D3-B` (10) CUDA | **ALL (109) CUDA** | **ALL (109) CPU (4T)** | Human Reference |
|---|---:|---:|---:|---:|---:|
| Routing Clean Pass | 99/99 (100.0%) | 10/10 (100.0%) | **109/109 (100.0%)** | 109/109 (100.0%) | — |
| Strict KiCad-7 Clean Pass | 96/99 (96.97%)† | 10/10 (100.0%) | **106/109 (97.25%)** | 106/109 (97.25%) | — |
| Mean Wirelength | 136.89 mm | 484.07 mm | **168.75 mm (−18.4%)** | 168.95 mm | 206.90 mm |
| Mean Vias / Board | 2.40 | 10.90 | **3.18** | 3.15 | 1.69 |
| Off-Center PTH Pads | — | — | **0 / 1,568 (0.0%)** | 0 / 1,568 (0.0%) | — |
| Mean / Median / Max Route Time | 1.18 / 0.95 / 7.05 s | 3.93 / 2.90 / 10.67 s | **1.44 / 0.96 / 10.67 s** | 6.25 / 2.59 / 48.90 s | — |

† The 3 non-strict `D3-A` boards (`0001`, `0002`, `0030`) carry pre-existing upstream `invalid_outline` errors (`0` routing DRC errors, `0` unconnected). CUDA timings measured sequentially on a single NVIDIA GeForce RTX 5060 Ti (`sm_120`, 156.6 s total wall time for all 109 boards).

## Representative Benchmarks (`tests/carrier24`, 4-layer board, 60 nets, 271 islands, 0.05 mm grid)

Measured on AMD RX 7900 XTX (`gfx1100`, ROCm/HIP) + AMD Threadripper 3960X CPU:

| Benchmark | Result |
|---|---|
| Native C++ model build (`test_model_native.py`) | **2.4 s** native C++ vs **6.2 s** NumPy reference (bit-identical) |
| Undirected search parity (`test_parity.py`, 133 jobs) | CPU **3.00 s** (1T) vs GPU **0.15 s** (**20×** GPU speedup; 0 failures, max rel diff `2.14e-07`) |
| Directional search parity (`test_parity_dir.py --via-head 1`, 116 jobs) | CPU **42.1 s** (1T) vs GPU **1.89 s** (**22×** GPU speedup; 0 failures, max rel diff `1.95e-07`) |
| Full `carrier24` route with 3-pass polish + geometry cleanup (HIP) | **60.1 s** wall (**884 tracks, 157 vias, 0 unrouted, 0 conflicts**, polish cost `5202`) |

### Release Optimization Summary (branch `release-prep` vs baseline)

- **GPU kernel & host-overhead optimizations** (`csrc/gpu_core.cu`, `csrc/gpu_sheet.cu`, `csrc/gpu_place.cu`):
  - Fixed `grc_init` / sheet / placer error-path VRAM leaks and added persistent device buffer pools.
  - Replaced per-search host initialization transfers with device kernels (`k_fill_u32` / `k_init_jobs`), shrank per-chunk counter zeroing from 256 KiB–1 MiB to 32 bytes, and removed mid-search `gpuDeviceSynchronize()`.
  - Reduced shared-memory footprint (`relax_tile_dir` LDS ~38.8 KB -> ~29.3 KB for 2× CU occupancy; `relax_tile` ~30.2 KB -> ~10.7 KB) and added per-cell active-wavefront dirty bitmasks.
  - Result: **1.53×–1.61×** faster GPU search kernels with exact parity (`<= 2.14e-07`).
- **C++ & Python hot-path optimizations** (`csrc/cpu_core.cpp`, `gpuroute/router.py`, `gpuroute/optimize.py`):
  - Parallelized `gr_stamp` and `gr_apply_spans`, rewrote `gr_label` with 2-pass scanline run-length union-find, added exact `gr_capsule_hit` for thermal-spoke checks, tightened static obstacle windows, and added lookup tables + cached stamp bounding boxes + incremental trial-segment conflict checking in `clean_net`.
  - Result: `stamp_s` **11.18 s -> 3.49 s** (**3.2×**), `clean-up geometry` **13.2 s -> 5.6 s** (**2.4×**), `polish_s` **46.18 s -> 26.78 s** (**1.72×**), full `carrier24` wall time **87.45 s -> 60.09 s** (**1.46×**).
