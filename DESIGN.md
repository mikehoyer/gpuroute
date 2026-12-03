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

## Router core (initial design)
1. Rasterise every routable layer at pitch g (default 0.05 mm): per layer, a static obstacle map labelled with the
   owning net (pads, locked copper, keepouts = net -1, outline). Euclidean distance transform per layer gives, for
   every cell, the distance to the nearest copper of *another* net — a track of half-width w/2 and clearance c may
   use a cell only if that distance >= w/2 + c (+ g/2 margin).
2. Net decomposition: each net is a set of islands (pads + locked copper). Connect them as a tree: repeatedly
   route from the current tree to the nearest unconnected island (multi-source / multi-target shortest path).
3. Shortest path: 8-connected grid per layer (45-degree geometry) plus via edges between routable layers where a via
   fits (via radius + clearance from the distance map, and no keepout). Cost = length + via penalty + PathFinder
   congestion terms. GPU: Delta-stepping / wavefront relaxation over the net's region of interest (bounding box of
   its islands, expanded), many nets per launch.
4. PathFinder negotiation: iteration k routes *all* nets against present-usage and history costs from iteration
   k-1 (Jacobi), so every net is independent within an iteration -> one batched GPU launch per wave. Overused cells
   (claimed by two nets' clearance footprints) raise history cost; repeat until no overuse, then a clean-up pass
   reroutes each net alone against final occupancy (Gauss-Seidel) to remove detours.
5. Plane nets: from each pad, the shortest stub to a via site that reaches the plane (fan-out), sharing the
   occupancy maps so stubs respect everything else.
6. Geometry out: grid paths -> polylines, collinear merge, 45-degree corners kept, track width per netclass;
   vias at layer changes. solution.json = tracks + vias per net + unrouted list.
7. Diff pairs: route the pair centre on a grid inflated by the pair's width + gap, then offset.

## Implementation
C++17 / CUDA / HIP core (`csrc/cpu_core.cpp`, `csrc/gpu_core.cu`, `csrc/gpu_sheet.cu`, `csrc/gpu_place.cu`) with a C ABI; Python 3 driver (`numpy` only for core routing) for I/O, decomposition and orchestration via `ctypes`. Every GPU kernel has a CPU reference implementation and parity tests (`tests/test_parity.py`, `tests/test_parity_dir.py`, `tests/test_sheet.py`).

## Milestones
- M0 export/import round trip (no routing): `problem.json` renders identically to KiCad
- M1 CPU reference router completes the carrier with 0 new KiCad DRC errors
- M2 CUDA/HIP kernels (batched wavefront tile relaxation) with exact CPU parity (`< 1e-6` relative cost diff)
- M3 PathFinder tuning, plane fan-out, clean-up pass, octilinear smoothing, direction-aware polish
- M4 Post-route optimization (jog/staircase removal, chamfers, repathing, bus spacing, via-to-pad gap, via heading)
- M5 Physics-aware routing, sheet solver, placement checker/placer, and fanout generator

## Hygiene
No network access in code (no telemetry, no update checks). CPU worker thread count defaults to `min(8, ncpu)` and is configurable via `GPUROUTE_THREADS`.

## Rev 1: as built (M0-M2), and what changed from rev 0
- Obstacles: no raster EDT. Every grid point's legality is tested against the exact geometry: pads are exported as
  (convex polygon, radius) = rect / inset roundrect + corner radius / oval segment / circle, tracks as capsules. Per
  routing class rc and layer an int32 *owner map*: -1 free, n = only net n's copper is within w/2 + clearance(rc, n)
  (+ pad local clearance, + 0.01 mm margin), -2 blocked for all (two nets, netless copper, rule areas, board edge,
  NPTH holes). Same for vias (via radius, hole clearance, hole-to-hole vs every hole, no via in SMD pads). The margin
  covers the sagitta of a grid segment passing a corner (<= 0.009 mm for R >= 0.07 mm).
- Clearances: matrix over clearance signatures (netclass, or netclass + net name when a rule names the net) =
  max(netclass clearances, board minimum, every matching .kicad_dru clearance rule, either item order). Conditions
  the evaluator cannot decide count as matching (conservative).
- Routing classes: each net has two width variants per layer: netclass width and a neck-down at the board minimum
  track width (fab rule 0.127 mm), cost x1.5, so Power/PoE nets can enter 0.4 mm pitch / 0402 pads.
- Islands are computed geometrically (any overlap of same-net copper on a layer connects; through items join their
  layers; an item on a plane layer inside its net's zone joins the plane). Locked copper therefore connects at
  T-junctions, unlike Specctra.
- Planes: a virtual state layer reachable only by a via inside the net's plane zone (0.25 mm inside the outline, outside
  no-pour rule areas); it is a target, never traversed.
- Search contract (identical on CPU and GPU, parity-tested): states (layer x width variant, cell) + plane; lateral step
  len * factor * (1 + hist) * (1 + pres * cnt) into a legal cell; via via_cost * (1 + hist_via) * (1 + pres * cnt_via);
  width change 0.05; optional own-stamp subtraction, via blocks (own vias, hole-to-hole). A* bound = octile distance
  to the targets' bounding box (admissible: every step costs >= its length).
- Count maps: each routed net is stamped into every routing class's maps as a union of capsules
  (radius = w_rc/2 + clearance + w_net/2 + margin), stored as row spans; conflict = cnt - 1 on the net's own cells.
- PathFinder: Gauss-Seidel by default (rip up, route, stamp one net at a time; small nets first). Jacobi (rev 0) was
  implemented faithfully and oscillates on the carrier (STATUS.md), so batching across nets is only used for
  ROI-disjoint nets; GPU parallelism comes from tiles within each search and from plane fan-out rounds (islands of a
  plane net with disjoint fan-out regions are searched together).
- GPU search: per job a packed (dist, parent) u64 state array; 16x16 tiles relaxed to local convergence in shared
  memory (pull updates), changed boundaries push a key (d + h) to the neighbour tiles; delta-stepping over tile keys
  (bucket 4 mm), tiles that cannot beat the best target are dropped; 8 steps per host check; one thread per job walks
  the parents. Stamps reach the device as span adds, history once per iteration.
- Output: grid paths -> octilinear polylines (collinear merge), split at same-net junctions (KiCad reports T-junction
  stubs as dangling), vias at layer changes, deduplicated per net.

## Rev 2 (24 Oct 2026): direction costs, polish pass, pour planes, pad clearance matrix
- Direction factors `dirf[s][c]` (c = along x, along y, diagonal; all >= 1 so the A* bound holds) multiply every
  lateral step, in both cores (CPU/GPU parity kept). Params `pref` (per routable layer `h` / `v` / `-`), `wrong_way`,
  `diag_cost`. With `diag_cost` above sqrt 2 (1.6 on the carrier) a diagonal costs more than the L it replaces, so
  45-degree runs only appear as short transitions.
- Polish (`polish=1`, CPU or GPU via `polish_gpu=1`, after clean-up and smoothing): every net is re-routed alone, against the others'
  copper as hard obstacles, by `gr_search_dir`, a Dijkstra/A* over (state layer, cell, heading). It adds bend costs
  (`b45`, `b90`, nothing beyond 90 degrees), `bexit` for a diagonal first step out of a pad / via or a diagonal entry
  into a target, and per-cell masks so T-junctions leave straight track runs only perpendicularly (no acute
  junctions; no branching at bends). The new route is kept when it is complete, conflict-free and not dearer in the
  same metric (`polish_metric`); `polish_passes` rounds.
- Pour planes (`--pour-net NAME`): that net's zones on a routing layer count as its plane. Islands touching the pour
  are plane-connected; a track ends inside it without a via (plane_site bit 1 + L; bit 0 = via into an inner plane).
  `pour_penalty` seeds the history map inside those pours (other nets pay to cross them, so the pour stays whole);
  clean-up resets history to that floor and the polish includes it.
- Clearance export: two matrices, routed copper vs tracks/vias (`matrix`) and vs pads (`matrix_pad`), so a rule that
  excludes pads (pair keep-outs from other signals' tracks) no longer keeps the router off fine-pitch pads.

## Rev 3: 24-layer stackups, HDI blind/buried/microvias, coupled diff pairs & serpentine length tuning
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
