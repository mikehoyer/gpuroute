# Changelog

All notable changes to `gpuroute` are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- **24-Layer PCB Stackup Support (CPU &amp; GPU)**:
  - Lifted `NSMAX` to `49` (supporting up to 24 copper layers / 24 routable layers) and widened `plane_site` to `uint32_t` physical-layer bitmasks across CPU/GPU kernels and Python model/router so `--pour-net` and multi-plane stackups work on all 24 copper layers.
  - Added dual-path GPU kernels (`k_relax_gmem`, `k_relax_dir_gmem`) with automatic `maxSharedMemoryPerBlock` fallback for high-layer boards (6–24 layers) while keeping zero-overhead shared-memory fast paths on 2–4 layer boards.
  - Extended `gpuroute.render` palette to all 24 copper layers (`F.Cu`, `In1.Cu`–`In22.Cu`, `B.Cu`) with span-filtered via rendering.
- **Blind, Buried, and Laser Microvia (HDI) Routing**:
  - Backward-compatible `via_types` schema in `problem.json` (up to 16 via types per board) with per-via-type exact-geometry legality, per-span drill/copper clearance, stacked vs. staggered microvia rules, and laser microvia-in-pad (`allow_in_pad`) support.
  - HDI-aware `gpuroute.fanout`, `gpuroute.viapad`, `gpuroute.signoff` (microvia aspect-ratio &amp; per-span drill checks), `kicad/export.py`, and `kicad/import_solution.py` (`VIATYPE_MICROVIA` / `VIATYPE_BLIND_BURIED` / `VIATYPE_THROUGH` + `--empty` baseline mode).
- **Coupled Differential-Pair Routing &amp; Serpentine Length/Skew Tuning**:
  - New `gpuroute.diffpair` module: pair-inflated centreline routing with constant intra-pair gap, 45&deg; mitered parallel P/N tracks, symmetric via pairs at layer changes, and auto-extraction of KiCad diff pairs in `kicad/export.py`.
  - New `gpuroute.length_tune` module: 45&deg;-chamfered trombone/serpentine meander synthesis for intra-pair skew and bus `length_groups` (including `.kicad_dru` `skew`/`length` rules), verified in `gpuroute.signoff`.
- **Tests &amp; Examples**:
  - Added `tests/test_hdi_multilayer.py`, `tests/test_diffpair_tuning.py` (including live 6-layer KiCad HDI + diff-pair + serpentine DRC round-trip), `examples/06_hdi_12layer_microvias.py`, and `examples/07_diffpair_and_length_tuning.py`.

## [0.1.0] - 2026-12-02

### Added
- **Core Autorouter (`gpuroute.route`, `gpuroute.router`, `gpuroute.model`)**:
  - Exact-geometry obstacle rasterization (pads, locked tracks/vias, board outlines with milled cutouts, keepouts, mounting holes, per-netclass and `.kicad_dru` clearance matrices).
  - PathFinder negotiated-congestion router with CUDA (`nvcc`), ROCm/HIP (`hipcc`), and multi-threaded C++17 CPU backends sharing `< 1e-6` cost parity.
  - Direction-aware 45&deg; polish (`b45`, `b90`, `bexit`, `via_head`, `pad_axis`), octilinear cleanup (`clean`), multi-net defect repathing (`repath`), parallel bus spacing (`bus_space`), decap-first routing (`decap_first`), pour guards (`pour_guard`), and via-to-pad solder-wicking guards (`via_pad_gap`).
  - Deterministic, byte-identical `problem.json` and `solution.json` output (`*.timing.json` split).
- **KiCad 7 / 8 / 9 Integration (`kicad/`)**:
  - `kicad/export.py` (`.kicad_pcb` + `.kicad_pro` + `.kicad_dru` including KiCad 8/9 selectors), `kicad/import_solution.py` (safe zone refill &amp; DRC), and `kicad/drc_diff.py`.
- **Placement &amp; Fanout (`gpuroute.placer`, `gpuroute.placecheck`, `gpuroute.fanout`)**:
  - Data-driven placement and fab rules in `gpuroute/rules/*.json` with auto-generated `docs/placement-and-fanout.md`.
  - Congestion-aware placement with optional double-sided assignment and courtyard/keepout/decap checks.
  - Automatic BGA (dog-bone &amp; VIP), QFN (thermal pad arrays), fine-pitch connector, and passive fanout.
- **Physics-Aware Routing &amp; Sign-Off (`gpuroute.physics`, `gpuroute.physroute`, `gpuroute.fieldsolve`, `gpuroute.signoff`)**:
  - IPC-2152 / IPC-2221 ampacity sizing, 2-D Laplace impedance solver, GPU/CPU 2-D sheet &amp; 3-D thermal PDE solver (`csrc/gpu_sheet.cu`), orthogonal high-current via arrays, and GND return-via insertion.
- **Visualization &amp; Examples (`gpuroute.render`, `examples/`)**:
  - Zero-KiCad PNG renderer supporting multi-layer (2/4/6+) copper and interior board cutouts.
  - Self-contained runnable examples (`examples/01`–`05`), sidecar templates, CLI reference, and GitHub Actions CPU CI.
