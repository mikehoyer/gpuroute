# gpuroute

GPU-accelerated PCB autorouter, congestion-aware component placer, BGA/QFN/connector fanout generator, and physics-aware sign-off toolkit for KiCad (7 / 8 / 9).

`gpuroute` compiles a single C++17 / CUDA / HIP native core on demand and pairs it with a pure-Python (`numpy`-only for core routing) driver. It enforces exact-geometry clearances (including `.kicad_dru` custom rules), preserves deterministic byte-identical outputs across CPU and GPU runs, and produces clean 45-degree octilinear routing with post-route polish, jog/staircase removal, bus spacing, and pour/thermal-spoke guards.

## Features

- **GPU & CPU Autorouting (`gpuroute.route`)**
  - Exact-geometry obstacle rasterization against pads, locked tracks/vias, board outlines, keepouts, holes, and full per-netclass / `.kicad_dru` clearance matrices.
  - PathFinder negotiated-congestion routing with direction-aware 45-degree polish (`b45`, `b90`, `bexit`, via heading preservation), plane & pour fan-out, decoupling-capacitor-first routing (`decap_first`), repathing of defect groups (`repath`), jog/staircase/chamfer cleanup (`optimize`), and bus spacing.
  - Single GPU kernel source (`csrc/gpu_core.cu`) compiled for **NVIDIA CUDA** (`nvcc`) or **AMD ROCm/HIP** (`hipcc`), plus a multi-threaded **C++17 CPU** backend (`csrc/cpu_core.cpp`) with verified CPU/GPU cost parity (`< 1e-6` relative difference).
  - Byte-identical deterministic `problem.json` export and `solution.json` routing.
- **KiCad 7 / 8 / 9 Integration (`kicad/`)**
  - `kicad/export.py` exports `.kicad_pcb` + `.kicad_pro` + `.kicad_dru` into a self-contained `problem.json`.
  - `kicad/import_solution.py` writes routed tracks and vias back into a copy of the board, fills zones, and runs DRC.
  - `kicad/drc_diff.py` compares pre-route and post-route DRC reports so only router-introduced issues are flagged.
- **Rule-Driven Placement & Fanout (`gpuroute.placer`, `gpuroute.placecheck`, `gpuroute.fanout`)**
  - Data-driven placement and fanout rules in `gpuroute/rules/*.json` (see [docs/placement-and-fanout.md](docs/placement-and-fanout.md)).
  - GPU-accelerated global-routing demand / congestion-aware placer and DFA placement checker.
  - Automatic BGA (dog-bone / via-in-pad), QFN (exposed thermal pad arrays), fine-pitch row connectors, and passive fanout.
- **Physics-Aware Routing & Sign-Off (`gpuroute.physics`, `gpuroute.physroute`, `gpuroute.signoff`)**
  - IPC-2152 / IPC-2221 ampacity sizing, 2-D Laplace controlled-impedance solver (`gpuroute.fieldsolve`), GPU/CPU 2-D sheet solver (`csrc/gpu_sheet.cu`) for IR drop, current density, and thermal spreading, plus post-route current via arrays and GND return vias (see [docs/physics-aware-routing.md](docs/physics-aware-routing.md)).

## Requirements

- **Python** >= 3.10 with `numpy` (`scipy` optional for physics sign-off / field solver, `matplotlib` optional for placement plots).
- **C++17 compiler** (`g++` or `$CXX`) for the CPU core (`csrc/cpu_core.cpp`).
- **Optional GPU toolchain** (auto-detected on first use and cached in `build/`):
  - **NVIDIA CUDA**: `nvcc` (`$NVCC` or on `PATH`; architecture auto-detected or override via `GPUROUTE_CUDA_ARCH=sm_89`).
  - **AMD ROCm / HIP**: `hipcc` (`$HIPCC`, `$ROCM_PATH/bin/hipcc`, `/opt/rocm/bin/hipcc`, or on `PATH`; architecture auto-detected or override via `GPUROUTE_HIP_ARCH=gfx1100`).
- **Optional KiCad** (`pcbnew` Python bindings, KiCad 7 / 8 / 9) for exporting `.kicad_pcb` boards and importing routed solutions. Routing itself does not require KiCad.

## Installation

```bash
git clone https://github.com/mikehoyer/gpuroute.git
cd gpuroute
pip install -e .
# With optional physics solver and plotting support:
pip install -e ".[physics,plot]"
```

Native shared libraries (`libgpuroute_cpu.so`, and `libgpuroute_cuda.so` / `libgpuroute_hip.so` when using a GPU backend) are built automatically on first invocation and cached in `build/` (override with `GPUROUTE_BUILD=/path/to/dir`).

## Quick Start

### 1. Export a KiCad board

```bash
python3 kicad/export.py my_board.kicad_pcb problem.json
```

Add `--footprints` for placement/fanout workflows, or `--physics [sidecar.physics.json]` for physics-aware routing and sign-off.

### 2. Route the board

```bash
# Auto-detect backend (HIP / CUDA / CPU) or specify explicitly: --backend hip|cuda|cpu
gpuroute problem.json solution.json --backend hip \
  --param max_iter=200 --param hist_inc=2.0 \
  --param pref=-,v --param wrong_way=1.3 --param diag_cost=1.6 \
  --param via_cost=2.0 --param b45=0.8 --param b90=2.0 --param bexit=0.8 \
  --param polish=1 --param polish_passes=3 --param clean=1
```

You can also invoke via `python3 -m gpuroute.route ...` without installing.

### 3. Import back into KiCad & check DRC

```bash
python3 kicad/import_solution.py my_board.kicad_pcb solution.json out/routed
python3 kicad/drc_diff.py out/baseline/drc.rpt out/routed/drc.rpt
```

### 4. Render a preview (no KiCad required)

```bash
gpuroute-render problem.json preview.png --solution solution.json --px-per-mm 12
```

## Other CLI Tools

| Command | Module | Purpose |
|---|---|---|
| `gpuroute` | `gpuroute.route` | Autoroute a `problem.json` -> `solution.json` |
| `gpuroute-fanout` | `gpuroute.fanout` | Generate BGA / QFN / connector / passive fanout |
| `gpuroute-placer` | `gpuroute.placer` | Congestion-aware component placement |
| `gpuroute-placecheck` | `gpuroute.placecheck` | DFA / thermal / decoupling placement sign-off |
| `gpuroute-physroute` | `gpuroute.physroute` | Post-route current via arrays & return vias |
| `gpuroute-signoff` | `gpuroute.signoff` | Full electrical, thermal, and DFM sign-off report |
| `gpuroute-render` | `gpuroute.render` | Render board copper and routed tracks to PNG |

## Environment Variables

| Variable | Description |
|---|---|
| `GPUROUTE_BUILD` | Directory for compiled `.so` artifacts (default: `<repo>/build`) |
| `GPUROUTE_THREADS` | CPU worker threads for native C++ routines (default: `min(8, ncpu)`) |
| `GPUROUTE_DEVICE` | GPU device ordinal (default: `0`) |
| `CXX` | C++17 compiler (default: `g++`) |
| `NVCC` / `GPUROUTE_CUDA_ARCH` | Override CUDA compiler path / target arch (e.g. `sm_89`) |
| `HIPCC` / `ROCM_PATH` / `GPUROUTE_HIP_ARCH` | Override HIP compiler path / ROCm root / target arch (e.g. `gfx1100`) |

## Running Tests

```bash
# Run the full test suite (auto-detects HIP / CUDA / CPU; skips KiCad tests if pcbnew is absent)
bash tools/run_tests.sh

# Force CPU-only test pass
BACKEND=cpu bash tools/run_tests.sh

# Verify placement/fanout rule docs match gpuroute/rules/*.json
python3 tools/rules_doc.py --check
```

## Architecture & Documentation

- [DESIGN.md](DESIGN.md) — Core algorithm, obstacle representation, PathFinder negotiation, and GPU tile-relaxation design
- [docs/placement-and-fanout.md](docs/placement-and-fanout.md) — Placement & fanout rules (generated from `gpuroute/rules/*.json`)
- [docs/physics-aware-routing.md](docs/physics-aware-routing.md) — Electrical, thermal, and DFM physics-aware routing & sign-off
- [STATUS.md](STATUS.md) — Benchmark summary and milestone status

## License

MIT License — see [LICENSE](LICENSE).
