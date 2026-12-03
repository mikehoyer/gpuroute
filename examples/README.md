# gpuroute Examples

Runnable, self-contained examples demonstrating every major workflow in `gpuroute`.
All Python examples (`02`–`08`) run directly on CPU or GPU **without KiCad installed** (`02`–`07` complete in a few seconds on CPU; `08` is a dense 278-part 6-layer board where GPU acceleration shines).

| Example | What It Demonstrates | Requires KiCad? | Command |
|---|---|---:|---|
| [`01_kicad_workflow.sh`](01_kicad_workflow.sh) | Full KiCad 7/8/9 round-trip: `export.py` &rarr; `gpuroute` &rarr; `gpuroute-render` &rarr; `import_solution.py` &rarr; `drc_diff.py` | Yes (`pcbnew`) | `BACKEND=cpu bash examples/01_kicad_workflow.sh` |
| [`02_python_api_2layer.py`](02_python_api_2layer.py) | Pure-Python API: build a 2-layer MCU + parallel bus + keepout board, autoroute with polish &amp; bus spacing, check via-pad gaps, render PNG | No | `python3 examples/02_python_api_2layer.py --backend cpu` |
| [`03_bga_fanout_and_6layer.py`](03_bga_fanout_and_6layer.py) | 6-layer board (4 signal layers + 2 GND planes) with 0.5 mm BGA (`jlc_vip` via-in-pad) fanout and multi-layer autorouting | No | `python3 examples/03_bga_fanout_and_6layer.py --backend cpu` |
| [`04_placement_pipeline.py`](04_placement_pipeline.py) | Placement check (`placecheck`) &rarr; congestion-aware placement (`Placer`) &rarr; fanout (`Fanout`) &rarr; autoroute (`Router`) with before/after comparison | No | `python3 examples/04_placement_pipeline.py --backend cpu` |
| [`05_physics_signoff.py`](05_physics_signoff.py) | 2-D Laplace impedance solve (`fieldsolve`), 4-layer 3 A buck converter routing, high-current via arrays &amp; GND return vias (`physroute`), and full `signoff` report | No (`scipy` optional) | `python3 examples/05_physics_signoff.py --backend cpu` |
| [`06_hdi_12layer_microvias.py`](06_hdi_12layer_microvias.py) | 12-layer HDI stackup (6 signal + 6 planes) with laser microvia-in-pad BGA fanout, blind/buried/microvia routing, and DFM sign-off | No | `python3 examples/06_hdi_12layer_microvias.py --backend cpu` |
| [`07_diffpair_and_length_tuning.py`](07_diffpair_and_length_tuning.py) | Coupled 90 &Omega; USB &amp; 100 &Omega; LVDS differential pairs (with layer change &amp; symmetric via pairs + GND return vias) and 4-bit serpentine bus length tuning | No | `python3 examples/07_diffpair_and_length_tuning.py --backend cpu` |
| [`08_f450_silent4_esc.py`](08_f450_silent4_esc.py) | Real-world 6-layer `2 oz` Cu 4-in-1 Silent FOC Drone ESC (`F450-Silent4 Rev-A`, 65 &times; 65 mm, 278 parts, 217 nets, 1,385 pads, 4&times; QFN-48 + 25&times; MOSFETs + `VBAT_4S`/`+3V3` pours + 2&times; GND planes): GPU routing, pour-island bridging, GND return vias, optional KiCad DRC &amp; physics sign-off | Optional (`--kicad`) | `python3 examples/08_f450_silent4_esc.py --backend auto` |

## Real-World Board Fixture (`examples/f450_silent4/`)

The [`f450_silent4/`](f450_silent4/) folder ships the complete `F450-Silent4 Rev-A` 6-layer 4-in-1 FOC ESC fixture:

- `F450-Silent4.kicad_pcb` + `F450-Silent4.kicad_pro` — DRC-clean placed 6-layer `2 oz` Cu board (278 parts + 8 M3 mounting holes, 4 inner power/GND zones)
- `F450-Silent4.physics.json` — 6-layer `2 oz` Cu stackup, hover phase currents, IR drop sources/sinks, and thermal dissipation budget
- `problem_fanned.json.gz` + `fanout.json` — Pre-exported, QFN-48 thermal-fanned `problem.json` so Example 08 runs directly on GPU or CPU without KiCad installed (pass `--kicad` to run the full KiCad 7/8/9 export/import/DRC round-trip)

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
