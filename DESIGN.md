# gpuroute — GPU PCB Autorouter for KiCad (Architecture & Design)

Goal: route KiCad boards faster than Freerouting with equal or better DRC results, using CUDA or ROCm/HIP GPUs (with a full multi-threaded C++17 CPU backend), and with zero network dependencies. Primary regression target: a 4-layer Compute Module carrier board (`tests/carrier24`–`carrier26`: 60–71 nets, 0.4 mm DF40 fan-out, isolation rule areas, pre-routed controlled-impedance pairs).

## Decoupled KiCad / Router Split
```
KiCad host (pcbnew, KiCad 7/8/9)                 Compute host (CUDA / HIP / CPU)
  kicad/export.py  board -> problem.json   ───►  gpuroute  problem.json -> solution.json
  kicad/import_solution.py  solution -> board ◄──
  DRC (KiCad, with the board's .kicad_dru)
```
The router core has no KiCad dependency; `problem.json` carries all board geometry, rules, stack-up, and optional physics/placement metadata.

## problem.json
- outline polygon; copper layers with type (signal / plane); which layers are routable
- rules: per-netclass track width and clearance, via diameter/drill, copper-edge clearance, hole clearance
- pads: net, layers (SMD layer or all for THT), shape as polygon (rect/roundrect/circle/oval approximated), hole
- obstacles: rule areas (no tracks/vias), locked tracks and vias (fixed, part of their nets), board edge
- planes: nets that own a plane on an inner layer (pads of those nets connect by a short stub + via, not by routing)
- nets to route: pad lists (locked copper counts as already-connected islands)

## Architecture Overview

`gpuroute` routes KiCad PCBs on CUDA or ROCm/HIP GPUs (with a multi-threaded C++17 CPU backend) and zero runtime network dependencies.

### Implementation & Hygiene
- Native C++17 / CUDA / HIP kernels (`csrc/cpu_core.cpp`, `csrc/gpu_core.cu`, `csrc/gpu_sheet.cu`, `csrc/gpu_place.cu`) exposed via a C ABI.
- Python 3 driver (`numpy` only for core routing) handling I/O, island decomposition, PathFinder orchestration, and post-route optimization via `ctypes`.
- Every GPU kernel has a CPU reference implementation and parity tests (`tests/test_parity.py`, `tests/test_parity_dir.py`, `tests/test_sheet.py`).
- No network access in code (no telemetry, no update checks). CPU worker thread count defaults to `min(8, ncpu)` and is configurable via `GPUROUTE_THREADS`.

## Exact Geometry, Legality Maps & PathFinder Search
- **Exact obstacle legality**: Every grid point's legality is tested against exact geometry (no approximate raster EDT): pads are exported as `(convex polygon, radius)` (rect, inset roundrect + corner radius, oval segment, circle), tracks as capsules. Per routing class `rc` and layer, an int32 *owner map* encodes `-1` free, `n` = only net `n`'s copper is within `w/2 + clearance(rc, n)` (+ pad local clearance + `0.01 mm` margin), `-2` = blocked for all (two nets, netless copper, rule areas, board edge, NPTH holes). Via maps enforce via radius, hole clearance, hole-to-hole clearance, and SMD-pad wicking margins. The `0.01 mm` margin covers the sagitta of a grid segment passing a corner (`<= 0.009 mm` for `R >= 0.07 mm`).
- **Clearance matrices**: Two matrices over clearance signatures (netclass, or netclass + net name when a `.kicad_dru` rule names the net) — routed copper vs tracks/vias (`matrix`) and vs pads (`matrix_pad`) — computed as `max(netclass clearances, board minimum, every matching .kicad_dru clearance rule, either item order)`. Conditions the evaluator cannot decide conservatively match.
- **Routing classes & neck-down**: Each net has up to two width variants per layer: netclass width and a neck-down variant at the board minimum track width (`cost x 1.5`), so wider power nets can enter fine-pitch pads when enabled.
- **Geometric islands & planes**: Islands are computed geometrically (any overlap of same-net copper on a layer connects; through items join their layers; copper on a plane layer inside its net's zone joins the plane), so locked copper connects cleanly at T-junctions. Plane nets use a virtual state layer reachable only by a legal via (or pour touch) inside the net's plane zone.
- **Search contract (identical on CPU and GPU, parity-tested)**: States `(layer x width variant, cell) + plane`; 8-connected lateral step `len * factor * (1 + hist) * (1 + pres * cnt)` into a legal cell; via `via_cost * (1 + hist_via) * (1 + pres * cnt_via)`; width change `0.05`; optional own-stamp subtraction and via blocks (own vias, hole-to-hole). Admissible A* heuristic = octile distance to the targets' bounding box.
- **Count maps & PathFinder negotiation**: Each routed net is stamped into every routing class's occupancy maps as a union of capsules (`radius = w_rc/2 + clearance + w_net/2 + margin`), stored as row spans; conflicts occur where `cnt > 1` on a net's own cells. Gauss-Seidel negotiation rips up, routes, and stamps one net at a time (small nets first) for rapid convergence; ROI-disjoint nets and plane fan-out islands run in batched GPU waves.
- **GPU tile relaxation**: Per job, a packed `(dist, parent)` `uint64` state array is relaxed across `16x16` tiles to local convergence, pushing changed boundary keys `(d + h)` to neighboring tiles via bucketed delta-stepping (`4 mm` buckets), dropping tiles that cannot beat the best target, and walking parent pointers back to emit octilinear polylines split at same-net junctions.

## Direction Costs, Polish Pass & Pour Planes
- **Directional layer bias**: Direction factors `dirf[s][c]` (`c` = along x, along y, diagonal; all `>= 1` so A* remains admissible) multiply every lateral step on both CPU and GPU (`pref` per layer `h`/`v`/`-`, `wrong_way`, `diag_cost`).
- **Direction-aware polish (`polish=1`, CPU or GPU via `polish_gpu=1`)**: After clean-up and smoothing, each net is re-routed against all other copper as hard obstacles using `gr_search_dir` over `(state layer, cell, heading)`. This penalizes bends (`b45`, `b90`, forbidding `> 90` degrees), diagonal pad/via exits (`bexit`), and enforces perpendicular T-junctions via per-cell masks. New routes are accepted only when complete, conflict-free, and lower cost under `polish_metric`.
- **Pour planes (`--pour-net NAME`)**: Copper zones on routable layers count as plane targets (`plane_site` bits) so tracks terminate directly inside pours without vias. `pour_penalty` seeds history inside pours to keep them intact, and `pour_guard` rejects post-route edits that fragment pours.

## 24-Layer Stackups, HDI Vias, Diff Pairs & Length Tuning
- **24-layer scalability (CPU & GPU)**:
  - `NSMAX` lifted from `8` to `49` (up to 24 routable layers x 2 width variants + 1 plane state) across `csrc/gpu_core.cu`, `csrc/cpu_core.cpp`, `gpuroute/gpu.py`, and `gpuroute/router.py`; `plane_site` widened from `uint8_t` to `uint32_t` physical-layer bitmask (supporting planes and `--pour-net` zones on all 24 copper layers); 64-bit tile dirty masks (`uint64_t`).
  - Dual-path GPU tile relaxation: `k_relax` and `k_relax_dir` keep the fast LDS/shared-memory path for low layer counts (`shm <= device maxSharedMemoryPerBlock`, zero regression on 2–4 layer boards) and automatically dispatch to global-memory-backed `k_relax_gmem` / `k_relax_dir_gmem` (< 1 KB LDS) for high-layer boards (6–24 layers) without LDS overflow.
  - `gpuroute/render.py` provides distinct colors for all 24 copper layers (`F.Cu`, `In1.Cu`..`In22.Cu`, `B.Cu`) and filters vias by physical layer span.
- **Blind, buried, and laser microvias (HDI)**:
  - Backward-compatible `via_types` schema in `problem.json` (up to `MAX_VT = 16` via types per board; defaults to a single through-hole via `[first_layer, last_layer]` when absent).
  - Exact per-via-type legality and occupancy maps `own_via_vt[nrc, nvt, ny, nx]`, `cnt_via_vt`, `hist_via_vt` (with zero-copy `[:, 0]` legacy views for single-via-type boards): copper clearance, keepouts, SMD-pad wicking, and drill hole-to-hole checks are evaluated strictly on each via type's physical layer span (non-overlapping spans never block each other; laser microvias support `allow_in_pad=True` and optional `allow_stacked`).
  - `gr_search` / `gr_search_dir` (CPU & GPU) iterate over all legal `vt` connecting `(s_from, s_to)` or reaching a plane bit (`vt_plane_mask[vt] & plane_site[cell]`), picking the minimum-cost legal via type.
  - `kicad/export.py` exports `.kicad_pro`/`.kicad_pcb` microvia & blind/buried rules and via types; `kicad/import_solution.py` sets `VIATYPE_MICROVIA` / `VIATYPE_BLIND_BURIED` / `VIATYPE_THROUGH` before `SetLayerPair`; `gpuroute/fanout.py` emits minimal microvia/blind spans; `gpuroute/signoff.py` checks microvia aspect ratios (`<= 0.8:1` / `1.0:1`) and per-span drill clearances.
- **Coupled differential pairs (`gpuroute/diffpair.py`) & serpentine length/skew tuning (`gpuroute/length_tune.py`)**:
  - Differential pairs (`diff_pairs` in `problem.json`, auto-extracted by `kicad/export.py` from KiCad naming, netclasses, and `.kicad_dru`) route before single-ended PathFinder using a pair-inflated centreline legality map + `search_dir` with axis-aligned departure/arrival headings, exact 45-degree mitered parallel P/N offset tracks, symmetric via pairs at layer changes (HDI-aware), and outward-diagonal fan-in/fan-out stubs.
  - Post-route `length_tune.py` matches intra-pair skew and `length_groups` bus skew using exact-geometry 45-degree chamfered trombone/serpentine meanders (`>= 3W` self-spacing, arc-length-aware self-clearance & partner-gap verification, conflict/pour-guard rollback), verified by `signoff.py` SI checks and KiCad `.kicad_dru` skew rules.
- **Post-route via reduction, tangent-arc fillets, Specctra DSN/SES & KiCad PCM plugin**:
  - `optimize.reduce_vias` performs deterministic single-net high-via-cost squeezes and pairwise cooperative layer swaps to eliminate redundant via pairs with 0 conflicts and intact pours.
  - `optimize.fillet_solution` replaces degree-2 polyline corners with exact-clearance tangent circular arcs (`arc=True, mid=[mx, my]`) exported as native `pcbnew.PCB_ARC` segments in `kicad/import_solution.py`.
  - `kicad/export.py` exposes predefined `.kicad_pro` `via_dimensions` as prioritized through-via fallback entries in `via_types` alongside HDI vias, and supports `--reroute-unlocked` to separate locked copper from unlocked tracks/vias.
  - `gpuroute/dsn.py` (`gpuroute-dsn`) provides a clean-room Specctra `.dsn`/`.ses` parser and session emitter for KiCad (without `pcbnew`) and other EDA tools.
  - `kicad_plugin/` implements a KiCad 7/8/9 Action Plugin with live NDJSON progress, graceful `Stop & Keep Best` (`--best-effort`), and in-place undoable board updates.
