# gpuroute Examples

Runnable, self-contained examples demonstrating every major workflow in `gpuroute`.
All Python examples (`02`–`05`) run directly on CPU or GPU **without KiCad installed** and complete in a few seconds on CPU.

| Example | What It Demonstrates | Requires KiCad? | Command |
|---|---|---:|---|
| [`01_kicad_workflow.sh`](01_kicad_workflow.sh) | Full KiCad 7/8/9 round-trip: `export.py` &rarr; `gpuroute` &rarr; `gpuroute-render` &rarr; `import_solution.py` &rarr; `drc_diff.py` | Yes (`pcbnew`) | `BACKEND=cpu bash examples/01_kicad_workflow.sh` |
| [`02_python_api_2layer.py`](02_python_api_2layer.py) | Pure-Python API: build a 2-layer MCU + parallel bus + keepout board, autoroute with polish &amp; bus spacing, check via-pad gaps, render PNG | No | `python3 examples/02_python_api_2layer.py --backend cpu` |
| [`03_bga_fanout_and_6layer.py`](03_bga_fanout_and_6layer.py) | 6-layer board (4 signal layers + 2 GND planes) with 0.5 mm BGA (`jlc_vip` via-in-pad) fanout and multi-layer autorouting | No | `python3 examples/03_bga_fanout_and_6layer.py --backend cpu` |
| [`04_placement_pipeline.py`](04_placement_pipeline.py) | Placement check (`placecheck`) &rarr; congestion-aware placement (`Placer`) &rarr; fanout (`Fanout`) &rarr; autoroute (`Router`) with before/after comparison | No | `python3 examples/04_placement_pipeline.py --backend cpu` |
| [`05_physics_signoff.py`](05_physics_signoff.py) | 2-D Laplace impedance solve (`fieldsolve`), 4-layer 3 A buck converter routing, high-current via arrays &amp; GND return vias (`physroute`), and full `signoff` report | No (`scipy` optional) | `python3 examples/05_physics_signoff.py --backend cpu` |

## Annotated Sidecar Templates

Copy and adapt these JSON templates for your own KiCad boards:

- [`sample_physics_sidecar.json`](sample_physics_sidecar.json) — Pass to `python3 kicad/export.py board.kicad_pcb problem.json --physics sample_physics_sidecar.json` to annotate rail currents, IR-drop sources/sinks, controlled impedance (`z0`), fast rise times, component dissipation, and switching hot loops.
- [`sample_placement_sidecar.json`](sample_placement_sidecar.json) — Pass to `gpuroute-placecheck` or `gpuroute-placer --sidecar sample_placement_sidecar.json` to declare assembly constraints, part heights/classes, height keepout zones, and signal flow order.

## Backend Selection

Every Python example accepts:

- `--backend auto|cpu|hip|cuda` (default: `auto`)
- `--threads N` (CPU worker threads, default: `4`)
- `--out DIR` (output directory for JSON solutions, reports, and rendered PNGs)

For GPU acceleration on NVIDIA (`cuda`) or AMD ROCm (`hip`), pass `--backend cuda` or `--backend hip` (or omit `--backend` to auto-detect).
