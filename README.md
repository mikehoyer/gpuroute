# gpuroute

[![CI](https://github.com/mikehoyer/gpuroute/actions/workflows/ci.yml/badge.svg)](https://github.com/mikehoyer/gpuroute/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Backends](https://img.shields.io/badge/backends-CUDA%20%7C%20ROCm%20HIP%20%7C%20CPU-76b900.svg)](#requirements)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/mikehoyer/gpuroute/blob/master/LICENSE)

**GPU-accelerated PCB autorouter, congestion-aware component placer, BGA/QFN/connector fanout generator, and physics-aware sign-off toolkit for KiCad (7 / 8 / 9 / 10 / 11).**

<p align="center">
  <img src="https://raw.githubusercontent.com/mikehoyer/gpuroute/master/docs/images/pcie5-20layer.jpg" alt="20-layer PCIe Gen5 x16 AI accelerator card routed with gpuroute" width="880">
  <br>
  <em>20-layer HHHL PCIe Gen5 &times;16 AI accelerator card (167.65 &times; 68.90 mm, 400-ball FPGA BGA, 4&times; DDR5, dual QSFP28, 4-phase VRM) routed with concentric <code>PCB_ARC</code> differential pairs, bank-aligned meanders, reference-plane antipads, GSSG twin return vias, and exact-span stub-free vias — <strong>0 KiCad post-repour DRC violations</strong> and <strong>100% PASS on 16 GHz Nyquist SI audit</strong> (<a href="https://github.com/mikehoyer/gpuroute/tree/master/examples/pcie5_20l_accelerator">KiCad board files</a> &middot; <a href="https://kicanvas.org/?github=https://github.com/mikehoyer/gpuroute/blob/master/examples/pcie5_20l_accelerator/pcie5_20l_accelerator.kicad_pcb">inspect in KiCanvas</a>). Validated to <strong>109/109 (100%) Routing Clean Pass</strong> on PCBWorld-Bench (0.81 s/board mean on RTX 5080).</em>
</p>

`gpuroute` compiles a single C++17 / CUDA / HIP native core on demand and pairs it with a pure-Python (`numpy`-only for core routing) driver. It enforces **exact-geometry clearances** (including KiCad `.kicad_dru` custom rules), guarantees **byte-identical deterministic output**, and produces clean 45-degree octilinear routing with direction-aware polish, staircase/jog removal, bus spacing, pour guards, and post-route physics sign-off.

---

## Showcase Gallery

All boards below were generated, routed, and rendered directly with `gpuroute` (zero unrouted islands, zero router conflicts, zero via-to-pad wicking violations):

| 2-Layer Dense MCU + Bus & Keepout | 4-Layer 3 A Buck + Physics Via Arrays |
| :---: | :---: |
| <img src="https://raw.githubusercontent.com/mikehoyer/gpuroute/master/docs/images/mcu-2layer.png" alt="2-layer MCU board" width="420"> | <img src="https://raw.githubusercontent.com/mikehoyer/gpuroute/master/docs/images/buck-physics-4layer.png" alt="4-layer high-current buck board" width="420"> |
| No inner planes; QFP, SOIC, headers, keepout, parallel bus spacing ([example](https://github.com/mikehoyer/gpuroute/blob/master/examples/02_python_api_2layer.py)) | 3 A power rail, 2&times;2 current via arrays, GND return vias, IR/thermal sign-off ([example](https://github.com/mikehoyer/gpuroute/blob/master/examples/05_physics_signoff.py)) |

| 6-Layer 0.5 mm BGA VIP Fanout (4 Signal Layers) | Non-Rectangular L-Shape with Milled Cutout |
| :---: | :---: |
| <img src="https://raw.githubusercontent.com/mikehoyer/gpuroute/master/docs/images/bga05-6layer.png" alt="6-layer 0.5 mm BGA VIP board" width="420"> | <img src="https://raw.githubusercontent.com/mikehoyer/gpuroute/master/docs/images/lshape-cutout.png" alt="L-shaped board with interior cutout" width="420"> |
| `jlc_vip` via-in-pad escape across `F.Cu`, `In2.Cu`, `In3.Cu`, `B.Cu` ([example](https://github.com/mikehoyer/gpuroute/blob/master/examples/03_bga_fanout_and_6layer.py)) | Concave board outline + interior milled slot routed cleanly around edges |

| Placement Optimization — Before (Scattered) | Placement Optimization — After (`placer` + `fanout` + `route`) |
| :---: | :---: |
| <img src="https://raw.githubusercontent.com/mikehoyer/gpuroute/master/docs/images/placement-before.png" alt="Before placement optimization" width="420"> | <img src="https://raw.githubusercontent.com/mikehoyer/gpuroute/master/docs/images/placement-after.png" alt="After placement optimization" width="420"> |
| Scattered decaps, courtyard overlaps, long Manhattan wirelength | 0 placement FAILs, shorter routed length, automatic plane fanout ([example](https://github.com/mikehoyer/gpuroute/blob/master/examples/04_placement_pipeline.py)) |

| 6-Layer 2 oz Cu 4-in-1 FOC Motor ESC | Front Power Stage (`F.Cu`) &amp; Back Control Side (`B.Cu`) |
| :---: | :---: |
| <img src="https://raw.githubusercontent.com/mikehoyer/gpuroute/master/docs/images/esc-6layer.png" alt="6-layer 2 oz Cu 4-in-1 FOC motor ESC routed with gpuroute" width="420"> | <img src="https://raw.githubusercontent.com/mikehoyer/gpuroute/master/docs/images/esc-6layer-front.png" alt="6-layer motor ESC front power stage" width="205"> <img src="https://raw.githubusercontent.com/mikehoyer/gpuroute/master/docs/images/esc-6layer-back.png" alt="6-layer motor ESC back MCU and brake chopper side" width="205"> |
| 65 &times; 65 mm, 278 parts, 217 nets, 1,381 pads, 4&times; QFN-48 + 25&times; MOSFETs; **3,231 tracks, 780 vias, 0 unconnected, 0 new KiCad DRC errors** ([example](https://github.com/mikehoyer/gpuroute/blob/master/examples/08_6layer_motor_esc.py)) | 24&times; `CSD18540Q5B` + 8&times; Kelvin shunts + direct-solder wire pads on `F.Cu`; 4&times; `STM32G431` QFN-48 + 12&times; gate drivers + 2&times; 20 W brake resistors on `B.Cu` |

---

## End-to-End Pipeline

```text
  .kicad_pcb + .kicad_pro + .kicad_dru (+ optional .physics.json / placement sidecar)
          │
          ▼  kicad/export.py
     problem.json
          │
          ├─► gpuroute-placecheck / gpuroute-placer   (DFM/thermal/congestion placement)
          ├─► gpuroute-fanout                         (BGA, QFN, connector, passive fanout)
          ▼
     gpuroute (gpuroute.route)                        (PathFinder + 45° polish + cleanup + bus spacing)
          │
          ├─► gpuroute-physroute                      (high-current via arrays + GND return vias)
          ├─► gpuroute-signoff                        (IR drop, ampacity, Z0/SI, 3-D thermal, DFM)
          ├─► gpuroute-render                         (layer & assembly PNG previews)
          ▼
     solution.json ──► kicad/import_solution.py ──► zone fill + KiCad DRC ──► kicad/drc_diff.py
```

---

## Key Features

- **GPU & CPU Autorouting (`gpuroute.route`)**
  - **Up to 24-layer PCB stackups** (up to 24 copper layers, 32-bit physical-layer plane/pour bitmasks, LDS-safe dual-path GPU kernels with automatic global-memory fallback for high-layer boards and zero overhead on 2–4 layer boards).
  - **Blind, buried, and laser microvia (HDI) routing** with per-span static legality, per-span drill/copper clearances, stacked vs. staggered microvia rules, and automatic KiCad `VIATYPE_MICROVIA` / `VIATYPE_BLIND_BURIED` / `VIATYPE_THROUGH` round-trip.
  - **Coupled differential-pair routing (`gpuroute.diffpair`) &amp; length/delay tuning (`gpuroute.length_tune`)** with pair-inflated centreline search, HDI fanout-via inner-stripline coupled launches, concentric circular-arc (`PCB_ARC`) differential curves &amp; rounded lockstep trombones (`gpuroute.optimize.fillet_diff_pairs_standalone`), bank-aligned longitudinal trombone bays (`align_bank=True`), optional off-axis glass-weave mitigation (`weave_deg`), symmetric via pairs at layer changes, outward intra-pair phase matching, and 3-D electrical flight-time (`ps`) delay matching across mixed microstrip/stripline buses.
  - **Reference-plane antipads, GSSG launches &amp; exact-span stub minimization (`gpuroute.antipad`)** with field-solved pad/via reference-plane void keepout zones, symmetric twin GND return-via stitching around differential via transitions, automatic via-span shrinking to eliminate unused stubs, and IPC-4761 backdrill table export.
  - Exact-geometry obstacle rasterization against pads (rect, roundrect, oval, circle, polygon), locked copper, board outlines, milled cutouts, rule areas/keepouts, mounting holes, and per-netclass / `.kicad_dru` clearance matrices.
  - PathFinder negotiated-congestion routing with direction-aware 45&deg; polish (`b45`, `b90`, `bexit`, via heading preservation), plane & pour fan-out, decap-first routing (`decap_first`), defect-group repathing (`repath`), staircase/jog/chamfer cleanup (`clean`), and parallel bus spreading (`bus_space`).
  - Single GPU kernel source (`csrc/gpu_core.cu`) compiled for **NVIDIA CUDA** (`nvcc`) or **AMD ROCm/HIP** (`hipcc`), plus a multi-threaded **C++17 CPU** backend (`csrc/cpu_core.cpp`) with verified CPU/GPU cost parity (`< 1e-6` relative difference).
  - Byte-identical deterministic `problem.json` exports and `solution.json` outputs (runtime timings separated into `*.timing.json`).
- **KiCad 7 / 8 / 9 / 10 / 11 Integration (`kicad/`)**
  - `kicad/export.py` exports `.kicad_pcb` + `.kicad_pro` + `.kicad_dru` (including KiCad 8/9/10 rule selectors, layer specs, and `property`-based footprints) into a self-contained `problem.json`, using either `pcbnew` or the built-in pure-Python S-expression backend (`--backend auto|pcbnew|sexpr`, with automatic fallback when `pcbnew` is not installed).
  - `kicad/import_solution.py` writes routed tracks, concentric `PCB_ARC` curves, vias, reference-plane antipad keepout zones, power copper pours, and optional `--teardrops` into the board via `pcbnew` or pure-Python S-expression (`--backend auto|pcbnew|sexpr`), refills zones safely, and runs DRC (`kicad-cli pcb drc` on KiCad 8/9/10/11, `pcbnew.WriteDRCReport` on KiCad 7).
  - `kicad/dfm_polish.py` places non-overlapping refdes silkscreen, Pin-1 silkscreen dots, global optical fiducials, and a stackup/impedance fabrication table on `User.Drawings`.
  - `kicad/drc_diff.py` diffs baseline vs. routed DRC reports so only router-introduced violations are flagged.
- **Rule-Driven Placement & Fanout (`gpuroute.placer`, `gpuroute.placecheck`, `gpuroute.fanout`)**
  - Data-driven placement and fanout rules in `gpuroute/rules/*.json` ([docs/placement-and-fanout.md](https://github.com/mikehoyer/gpuroute/blob/master/docs/placement-and-fanout.md)).
  - Congestion-aware placement with optional automatic top/bottom side assignment and courtyard/keepout/decap checking.
  - Automatic BGA (dog-bone & via-in-pad), QFN (exposed thermal pad arrays), fine-pitch row connectors, and passive fanout across fab profiles (`jlc_std`, `jlc_bga`, `jlc_vip`, etc.).
- **Physics-Aware Routing & Sign-Off (`gpuroute.physics`, `gpuroute.physroute`, `gpuroute.signoff`, `gpuroute.si_check`)**
  - IPC-2152 / IPC-2221 ampacity sizing, 2-D Laplace controlled-impedance and multi-conductor Maxwell $\mathbf{C}, \mathbf{L}$ crosstalk solver for microstrip, GCPW, and symmetric/asymmetric striplines (`gpuroute.fieldsolve`), GPU/CPU 2-D sheet solver (`csrc/gpu_sheet.cu`) for IR-drop-verified power polygons (`physroute.synthesize_power_polygon`), current density, and 3-D thermal spreading, post-route current via arrays and GND return vias, and standalone high-speed SI auditing (`gpuroute.si_check`: impedance, 2-D EM NEXT/FEXT dB crosstalk, segment-by-segment TDR impedance profiles, 3-D flight-time skew, via-stub quarter-wave resonance, return-via proximity, and Nyquist insertion loss) ([docs/physics-aware-routing.md](https://github.com/mikehoyer/gpuroute/blob/master/docs/physics-aware-routing.md)).

---

## Requirements

- **OS**: **Linux** (POSIX; native cores compile to shared `.so` libraries on demand).
- **Python** &ge; 3.10 with `numpy` and `scipy` (installed automatically by `pip install gpuroute`; `matplotlib` optional for congestion plots).
- **C++17 compiler** (`g++` or `$CXX`) when building from source (precompiled CPU wheels require no compiler).
- **Optional GPU toolchain** (auto-detected on first use and cached automatically):
  - **NVIDIA CUDA**: `nvcc` (`$NVCC` or on `PATH`; architecture auto-detected or override via `GPUROUTE_CUDA_ARCH=sm_89`).
  - **AMD ROCm / HIP**: `hipcc` (`$HIPCC`, `$ROCM_PATH/bin/hipcc`, `/opt/rocm/bin/hipcc`, or on `PATH`; architecture auto-detected or override via `GPUROUTE_HIP_ARCH=gfx1100`).
- **Optional KiCad** (KiCad 7 / 8 / 9 / 10 / 11): `gpuroute-kicad-export` and `gpuroute-kicad-import` support both KiCad's `pcbnew` Python bindings and a built-in pure-Python S-expression backend (`--backend sexpr` / automatic fallback when `pcbnew` is absent), with automatic `kicad-cli pcb drc` dispatch on KiCad 8/9/10/11. Core routing, placement, fanout, 2-D EM/thermal sign-off, rendering, and all Python examples run **without** KiCad installed.

---

## Installation

A single `pip install gpuroute` installs the complete routing, placement, fanout, 2-D EM signal-integrity, thermal/PDN sign-off, and KiCad bridge suite (`gpuroute`, `gpuroute-signoff`, `gpuroute-sicheck`, `gpuroute-physroute`, `gpuroute-kicad-export`, `gpuroute-kicad-import`, `gpuroute-dfm-polish`, `gpuroute-backannotate`, `gpuroute-drc-diff`):

```bash
# Install the full suite from PyPI
pip install gpuroute

# Or clone and install in editable mode for development / running examples & tests
git clone https://github.com/mikehoyer/gpuroute.git
cd gpuroute
pip install -e .

# Optional: add matplotlib for congestion plots
pip install "gpuroute[plot]"
```

Native shared libraries (`libgpuroute_cpu.so`, and `libgpuroute_cuda.so` / `libgpuroute_hip.so` when a GPU backend is used) compile automatically on first run and cache in `<repo>/build` for editable checkouts or `~/.cache/gpuroute/build` for wheel installs (override via `GPUROUTE_BUILD`).

---

## Quick Start

### Try It Immediately (No KiCad Required)

Run any of the self-contained examples in [`examples/`](https://github.com/mikehoyer/gpuroute/blob/master/examples/README.md) — every Python example runs in seconds on CPU (or GPU):

```bash
# 2-layer dense MCU board via Python API (routing + stats + PNG render)
python3 examples/02_python_api_2layer.py --backend cpu

# 6-layer 0.5 mm BGA via-in-pad fanout + 4-signal-layer autorouting
python3 examples/03_bga_fanout_and_6layer.py --backend cpu

# End-to-end placement check -> congestion placer -> fanout -> autoroute
python3 examples/04_placement_pipeline.py --backend cpu

# Controlled-impedance solve + 4-layer 3 A buck routing + physics sign-off
python3 examples/05_physics_signoff.py --backend cpu

# 12-layer HDI BGA microvia-in-pad fanout + blind/buried/microvia routing + DFM sign-off
python3 examples/06_hdi_12layer_microvias.py --backend cpu

# Coupled 90/100 Ohm differential pairs + 4-bit serpentine bus length tuning + SI/DFM sign-off
python3 examples/07_diffpair_and_length_tuning.py --backend cpu

# Real-world 6-layer 2 oz Cu 4-in-1 FOC Motor ESC (278 parts, 217 nets, 1,381 pads; GPU recommended)
python3 examples/08_6layer_motor_esc.py --backend auto --kicad --signoff
```

### KiCad End-to-End Workflow

```bash
# 1. Export KiCad board (+ optional --footprints and --physics)
python3 kicad/export.py my_board.kicad_pcb problem.json

# 2. Autoroute (--backend auto picks CUDA/HIP if available, else CPU)
gpuroute problem.json solution.json --backend auto \
  --param max_iter=200 --param hist_inc=2.0 \
  --param pref=-,v --param wrong_way=1.3 --param diag_cost=1.6 \
  --param via_cost=2.0 --param b45=0.8 --param b90=2.0 --param bexit=0.8 \
  --param polish=1 --param polish_passes=3 --param clean=1

# 3. Render a visual preview (optional, no KiCad required)
gpuroute-render problem.json preview.png --solution solution.json --px-per-mm 12

# 4. Import tracks & vias into a copy of the board, refill zones, and run KiCad DRC
python3 kicad/import_solution.py my_board.kicad_pcb solution.json out/routed

# 5. Diff DRC against an unrouted baseline (0 new violations = clean route)
python3 kicad/import_solution.py my_board.kicad_pcb /dev/null out/baseline --empty
python3 kicad/drc_diff.py out/baseline/drc.rpt out/routed/drc.rpt
```

See [`examples/01_kicad_workflow.sh`](https://github.com/mikehoyer/gpuroute/blob/master/examples/01_kicad_workflow.sh) for a ready-to-run shell script covering the entire KiCad round-trip.

### Python API Example

```python
import json
from gpuroute import Model, Params, Problem, Router
from gpuroute.core import CpuCore  # or: from gpuroute.gpu import GpuCore
from gpuroute.render import render, write_png

with open("problem.json") as f:
    prob = Problem(json.load(f))

model = Model(prob, pitch=0.05)
core = CpuCore(threads=8)          # or: GpuCore("hip") / GpuCore("cuda")
params = Params(
    max_iter=150,
    pref="-,v",
    wrong_way=1.3,
    diag_cost=1.6,
    via_cost=2.0,
    b45=0.8,
    b90=2.0,
    bexit=0.8,
    polish=1,
    polish_passes=2,
    clean=1,
    bus_space=1,
)

router = Router(model, core, params)
ok = router.run()
sol = router.solution()
print(f"ok={ok} tracks={len(sol['tracks'])} vias={len(sol['vias'])} unrouted={len(sol['unrouted'])}")

img, _ = render(prob, sol, ppm=16)
write_png("preview.png", img)
```

---

## Recommended Parameter Presets

`gpuroute` exposes router tuning via `--param name=value` (or `Params(...)` in Python). Start with one of these presets:

| Preset | Best For | Recommended Flags |
|---|---|---|
| **Fast Draft** | Quick feasibility / placement iteration | `--param max_iter=100 --param polish=0 --param clean=1` |
| **Balanced Production** | Most 2-, 4-, and 6-layer boards | `--param max_iter=200 --param hist_inc=2.0 --param pref=h,v --param wrong_way=1.25 --param diag_cost=1.5 --param via_cost=2.0 --param polish=1 --param polish_passes=2 --param clean=1` |
| **Hand-Routed Polish** | Final sign-off with decap-first, repathing, & pour guards | Balanced preset + `--pour-net /+5V --param polish_passes=3 --param polish_via_cost=10 --param decap_first=1 --param repath=1 --param via_pad_gap=0.15 --param pour_guard=1` |

*(Defaults already enable `neck_down=0` with trapped-pad fallback, `pth_as_via=1`, `via_head=1`, `pad_center=1`, `bus_space=1`, `b45=0.8`, `b90=2.0`, and `bexit=0.3`.)*

See [`docs/cli-reference.md`](https://github.com/mikehoyer/gpuroute/blob/master/docs/cli-reference.md) for the full parameter and CLI flag reference.

---

## Performance Benchmarks

### PCBWorld-Bench (`D3-A` + `D3-B`, 109 Real KiCad Boards, Native KiCad 7 DRC)

Evaluated end-to-end across all 99 small (`D3-A`) and 10 medium (`D3-B`) real-world boards from `LGAI-Research/PCBWorld` (`benchmarks/pcbworld_bench.py`, `polish=1, polish_passes=2, clean=1`):

| Metric (109 Boards) | RTX 5080 (`cuda`) | CPU 4-Thread (`cpu`) | Human Reference |
|---|---:|---:|---:|
| **Routing Clean Pass** | **109/109 (100.0%)** | 109/109 (100.0%) | &mdash; |
| **Strict KiCad-7 Clean Pass (`D3-B`)** | **106/109 (97.25%)**† (**10/10**) | 106/109 (10/10) | &mdash; |
| **Mean Wirelength** | **168.79 mm** (**&minus;18.4%** vs. ref) | 168.95 mm | 206.90 mm |
| **Mean Vias / Board** | **3.20** | 3.15 | 1.69 |
| **Off-Center PTH Pads** | **0 / 1,568 (0.0%)** | 0 / 1,568 | &mdash; |
| **Mean / Median / Max Route Time** | **0.81 s / 0.57 s / 5.21 s** (**7.7&times;**) | 6.25 s / 2.59 s / 48.90 s | &mdash; |

† The 3 non-strict `D3-A` boards have pre-existing upstream `invalid_outline` errors (`0` routing DRC errors, `0` unconnected).

### High-Density Fixtures &amp; Kernel Speedups

| Benchmark | Backend | Result |
|---|---|---|
| Undirected search parity (`carrier24`, `test_parity.py`) | RTX 5080 (`cuda`) / RX 7900 XTX (`hip`) | **13.0&times;&ndash;20&times;** GPU speedup (`0.08 s` on RTX 5080, `0` failures, max rel diff `2.14e-07`) |
| Directional polish parity (`carrier24`, `test_parity_dir.py --via-head 1`) | RTX 5080 (`cuda`) / RX 7900 XTX (`hip`) | **13.1&times;&ndash;22&times;** GPU speedup (`0.63 s` on RTX 5080, `0` failures, max rel diff `1.95e-07`) |
| 4-layer `carrier24` full 3-pass polish + pour guard (`tests/test_determinism.py`) | AMD RX 7900 XTX (`hip`) | **60.1 s** wall (0 unrouted, 0 conflicts, 0 new KiCad DRC errors) |
| 6-layer 4-in-1 FOC Motor ESC (278 parts, 217 nets, 1,381 pads) | CPU / GPU (`examples/08_6layer_motor_esc.py`) | **3,231 tracks, 780 vias**, 0 unconnected, 0 new KiCad DRC errors |

See [`STATUS.md`](https://github.com/mikehoyer/gpuroute/blob/master/STATUS.md) for detailed stage timings and kernel optimization breakdowns.

---

## CLI Tools

Every tool is installed as a console script and also runnable via `python3 -m <module>`:

| Command | Module | Purpose |
|---|---|---|
| `gpuroute` | `gpuroute.route` | Autoroute `problem.json` &rarr; `solution.json` (presets, unlocked reroute/optimize, selective routing, best-effort, arc fillets) |
| `gpuroute-dsn` | `gpuroute.dsn` | Route Specctra `.dsn` &rarr; `.ses` directly without `pcbnew` |
| `gpuroute-fanout` | `gpuroute.fanout` | Generate BGA / QFN / connector / passive fanout |
| `gpuroute-placer` | `gpuroute.placer` | Congestion-aware component placement |
| `gpuroute-placecheck` | `gpuroute.placecheck` | Courtyard / keepout / decap / DFM placement checker |
| `gpuroute-physroute` | `gpuroute.physroute` | Post-route high-current via arrays &amp; GND return vias |
| `gpuroute-signoff` | `gpuroute.signoff` | DC IR drop, ampacity, Z0/SI, 3-D thermal, &amp; DFM report |
| `gpuroute-render` | `gpuroute.render` | Render board copper and routed tracks to PNG |

### KiCad PCM Action Plugin

`kicad_plugin/` provides a native KiCad 7/8/9 Action Plugin (`Route with gpuroute`) with a GUI dialog for presets, layer enable/disable, locked vs. unlocked track handling, selective net filtering, live progress, **Stop &amp; Keep Best** cancellation, and in-place undoable board updates. Build a standalone PCM zip with:

```bash
python3 tools/build_kicad_pcm.py
```

---

## Environment Variables

| Variable | Description |
|---|---|
| `GPUROUTE_BUILD` | Directory for compiled native `.so` libraries (default: `<repo>/build` for editable checkouts, `~/.cache/gpuroute/build` for wheel installs) |
| `GPUROUTE_THREADS` | CPU worker threads for native C++ routines (default: `min(8, ncpu)`) |
| `GPUROUTE_DEVICE` | Default GPU device index (default: `0`) |
| `GPUROUTE_DEVICES` | Comma-separated GPU indices for multi-GPU runners, or `auto` |
| `CXX` | C++17 compiler binary (default: `g++`) |
| `NVCC` / `GPUROUTE_CUDA_ARCH` | Override CUDA compiler path / target arch (e.g. `sm_89`) |
| `HIPCC` / `ROCM_PATH` / `GPUROUTE_HIP_ARCH` | Override HIP compiler path / ROCm root / target arch (e.g. `gfx1100`) |

---

## Running Tests

```bash
# Run the full test suite (auto-detects HIP / CUDA / CPU; skips KiCad tests if pcbnew is absent)
bash tools/run_tests.sh

# Force CPU-only regression suite (17+ tests including multi-board PCB stress regressions)
BACKEND=cpu bash tools/run_tests.sh

# Run the KiCad 7 / 8 / 9 / 10 Docker compatibility matrix (11 suites x 4 major KiCad releases)
bash tools/test_kicad_matrix.sh

# Verify placement/fanout rule docs stay in sync with gpuroute/rules/*.json
python3 tools/rules_doc.py --check
```

---

## Documentation & Resources

- [**`examples/README.md`**](https://github.com/mikehoyer/gpuroute/blob/master/examples/README.md) — Runnable scripts & annotated sidecar JSON templates
- [**`docs/cli-reference.md`**](https://github.com/mikehoyer/gpuroute/blob/master/docs/cli-reference.md) — Complete CLI flags and router `--param` reference
- [**`DESIGN.md`**](https://github.com/mikehoyer/gpuroute/blob/master/DESIGN.md) — Core algorithm, obstacle rasterization, PathFinder negotiation, and GPU tile relaxation
- [**`docs/placement-and-fanout.md`**](https://github.com/mikehoyer/gpuroute/blob/master/docs/placement-and-fanout.md) — Placement &amp; fanout rules (generated from `gpuroute/rules/*.json`)
- [**`docs/physics-aware-routing.md`**](https://github.com/mikehoyer/gpuroute/blob/master/docs/physics-aware-routing.md) — Electrical, thermal, and DFM physics-aware routing &amp; sign-off
- [**`STATUS.md`**](https://github.com/mikehoyer/gpuroute/blob/master/STATUS.md) — Benchmark results and verification summary
- [**`CONTRIBUTING.md`**](https://github.com/mikehoyer/gpuroute/blob/master/CONTRIBUTING.md) — Development setup, testing, and contribution guide
- [**`CHANGELOG.md`**](https://github.com/mikehoyer/gpuroute/blob/master/CHANGELOG.md) — Release history

## License

MIT License — see [LICENSE](https://github.com/mikehoyer/gpuroute/blob/master/LICENSE).
