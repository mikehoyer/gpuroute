# Changelog

All notable changes to `gpuroute` are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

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
