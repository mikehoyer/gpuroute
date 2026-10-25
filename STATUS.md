# gpuroute status

Updated 23 Oct 2026. Fixture: `tests/carrier` = adsb-receiver hw/carrier, stage 2 (route_pcb.py `--no-route`, 23 Oct
19:16) with the netclasses re-applied (`apply_netclasses.py`, see "Fixture notes"). Routed on F.Cu/B.Cu, In1/In2 planes.
Net `GND` (mounting holes MH1-3, see notes) is skipped with `--skip-net GND`.

## Milestones
| | state | result on the carrier |
|---|---|---|
| M0 export/import | done | round trip nm-exact (40 tracks, 13 vias); copper renders match KiCad SVG on all 4 layers (0 px beyond 1 px of an edge) |
| M1 CPU reference | done | 100 % of routable islands, 0 conflicts, **0 new KiCad DRC errors/warnings** |
| M2 CUDA | done | CPU/GPU parity exact (750+ jobs incl. via blocks / own-stamp masks, cost diff < 1e-6) |
| M3 tuning/clean-up | done (first pass) | clean-up reroute (19 nets shorter), octilinear smoothing (1407 -> 761 segments), tuned PathFinder (5 iterations) |

## Numbers (carrier, 50 nets / 270 islands to connect; final = M3 defaults)
| router | machine | route | wall | unconnected (KiCad) | new DRC errors | segments / length / vias |
|---|---|---|---|---|---|---|
| Freerouting 2.5.0 `-mp 100` | trogdor, 8 threads | 257 s | 264 s | 81 | 62 (26 clearance, 21 track width, 9 hole clearance, 3 starved thermal, ...) | 536 / 1692 mm / 63 (incomplete) |
| gpuroute CPU Dijkstra (M1) | trogdor, 1 thread | 251-326 s | | 3 * | 0 | 1628 / - / 146 |
| gpuroute CPU A* (M3) | claudette, 8 threads | 67 s | 70 s | 3 * | 0 | 815 / 2006 mm / 155 |
| **gpuroute GPU (M3)** | claudette RTX 5060 Ti | **6.7 s** | **9.6 s** | 3 * | **0** | 775 / 1992 mm / 154 |

\* the 3 are not routable by design: D4.2 (the locked GPS_RF stub runs over the D4.2 GND pad, pre-route defect) and
the skipped `GND` mounting-hole net (2 connections).
"new DRC errors" = violations not present on the unrouted board (`kicad/drc_diff.py`); the fixture itself has 285 DRC
items before routing (pre-routes, footprints, silkscreen). Freerouting's lower via count: it treats the F/B GND pours
as planes and does not fan GND SMD pads out; gpuroute gives every GND pad its own via to In1/In2.

GPU wall split (9.6 s): model build 2.6 s (numpy), search 2.8 s (GPU sweeps ~1.6 s, host job prep ~1 s), clean-up
1.1 s, smoothing 2.1 s, stamping ~0.7 s, rest Python. The GPU kernels are no longer the bottleneck; Python is.
CPU 8 threads ~= 1 thread: Gauss-Seidel gives one search at a time except plane fan-out rounds.

## Findings
- Pure Jacobi PathFinder (all nets per iteration against the previous iteration's routes of the others, own
  previous stamp subtracted per job, DESIGN rev 0) does **not** converge here: 28 nets still in conflict after 40
  iterations (~9000 conflict cells, oscillating). Gauss-Seidel (net by net) converges in 12-16 iterations. The GPU
  parallelism therefore comes from tiles inside each search and from plane fan-out rounds, not from routing many
  nets at once. ROI-disjoint batching ('disjoint') degenerates to Gauss-Seidel on this board (stamp reach 2 mm+).
- The GPU wins by ~15x over the same algorithm on the CPU (A*) and ~35x over Freerouting's wall time, with better
  results. Per-search GPU latency (~4 ms) is bounded by in-tile convergence, not by launches.

## Fixture notes (for the main session)
1. `route_pcb.py` writes the netclasses to carrier.kicad_pro, then runs gen_pcb.py whose SaveBoard rewrites the
   project with only `Default` (0.2 mm clearance): the live board has no Power/PoE/Diff classes, so every
   `A.NetClass == 'PoE'` isolation rule in carrier.kicad_dru never matches.
2. gen_pcb.py puts the mounting holes MH1-3 on a new net `GND` instead of `/GND` (`net('GND')`): they are not
   connected to the ground planes and form their own 3-island net.
3. Pre-route defects in the unrouted board: the GPS_RF stub from D4.1 runs straight through the D4.2 GND pad
   (clearance 0.000); LINE_D pair gap 0.063 mm; isolation 0.30 mm vs 2.0 mm required in 6 places; 0.45 mm vias vs
   the 0.5 mm fab rule (8); PTH annular 0.15 vs 0.25 (24).

## 24 Oct 2026: clean routing (adsb-receiver carrier, DESIGN rev 2)
New params (defaults keep the old behaviour): `pref` ('-'), `wrong_way` (1.0), `diag_cost` (1.0), `polish` (0),
`polish_passes` (2), `b45` (0.5), `b90` (1.5), `bexit` (0.5), `polish_margin` (3.0 mm), `pour_penalty` (0.0); CLI
`--pour-net NAME` (repeatable). Carrier settings (hw/carrier/tools/route_pcb.py): pref=-,v wrong_way=1.3
diag_cost=1.6 pour_penalty=3.0 --pour-net /+5V via_cost=2.0 b45=0.8 b90=2.0 bexit=0.8 polish=1 polish_passes=3.
Result on the 24 Oct carrier (different pre-routes, so not comparable 1:1 with the table above): 0 unrouted,
0 conflicts, KiCad DRC 0 / 0 after route_pcb; ~760 router tracks, ~185 vias, ~1300 mm. Polish takes ~4 min on
claudette's CPU (one thread, 1.4k searches, ~350 M states): now the wall-time bottleneck.
Tests: test_parity (direction factors on, pour net on) 0 failures, worst 8e-7; test_capsule, test_export_fp_clearance,
m0_roundtrip pass.
Known limits: no bend cost in the GPU negotiation (topology is set without it; the polish only improves one net at
a time against fixed others); polish is single-threaded CPU; pours are only seen as planes for `--pour-net` nets,
other signal-layer pours are invisible to the router (it can cut them); KiCad's diff-pair coupling test calls
segments parallel only within 1 nm, so exact 45-degree geometry can create false 'coupled' pairs far apart.

## Next
Move smoothing/stamping/bookkeeping to C++ (Python is ~2/3 of GPU wall time); in-tile directional sweeps on the GPU;
starved-thermal avoidance (keep spoke corridors of pour-connected pads free); diff pairs (M4); more boards
(hw/ant-fe, hw/fe-lna) as regression cases.

## How to run
trogdor: `python3 kicad/export.py tests/carrier/carrier.kicad_pcb tests/carrier/problem.json`
claudette: `GPUROUTE_BUILD=/var/tmp/gpuroute/build python3 -m gpuroute.route problem.json solution.json --backend cuda --skip-net GND`
trogdor: `python3 kicad/import_solution.py tests/carrier/carrier.kicad_pcb solution.json out/x` then
`python3 kicad/drc_diff.py out/baseline_unrouted/drc.rpt out/x/drc.rpt`.
Tests: `tests/m0_roundtrip.py`, `tests/test_capsule.py`, `tests/test_parity.py` (claudette), `tools/svg_compare.py`.

## 24 Oct 2026: branch rocm-optimizer (M5-M8)
Fixture `tests/carrier24` = the hw/carrier stage-2 board of 24 Oct 10:34 (unrouted, what route_pcb.py sends to
gpuroute) + its problem.json; settings = route_pcb.py's (`tools/bench_carrier.sh`, no `--skip-net`). Metrics:
`tools/sol_stats.py`; KiCad: `kicad/import_solution.py` + `kicad/drc_diff.py out/baseline24/drc.rpt ...` (baseline =
the unrouted board: 140 violations incl. 5 pre-route clearances, 146 unconnected); renders of the owner's two areas:
`tools/render_areas.py` (bottom: GPS can SH1 / TP1-TP10 / U3 / U4 / Q1, mirrored; top: between the DF40s).

### M5 ROCm/HIP backend (done)
One GPU source `csrc/gpu_core.cu` for nvcc and hipcc via `csrc/gpu_runtime.h` (openEMS-GPU scheme); binding
`gpuroute/gpu.py` (`--backend hip|cuda`, `--device`, `GPUROUTE_DEVICE`; `cuda.py` stays an alias). trogdor: hipcc of
the private ROCm 7.2.4 (~/opt/openEMS-gpu/rocm, rpath'd; Ubuntu's ROCm 5.7 fails on the non-display card), gfx1100,
`HIP_VISIBLE_DEVICES=1` = PCI 23:00 (never both HIP_ and ROCR_VISIBLE_DEVICES=1: that leaves 0 devices).
Parity (tests/test_parity.py --backend hip): 0 failures on carrier and carrier24, worst cost difference 8e-7.

| carrier24, full settings incl. polish | wall | route | polish | segments / vias / length | KiCad new errors / unconnected |
|---|---|---|---|---|---|
| CPU (trogdor, 1 thread) | 402 s | 396 s | 216 s | 813 / 189 / 1349 mm | 0 / 1 (+5V pour split once) |
| HIP 7900 XTX (M5) | 264 s | 257 s | 208 s (CPU) | 787 / 191 / 1386 mm | 0 / 0 |
| CUDA RTX 5060 Ti (claudette, 24 Oct 10:31 board, from route_pcb's log) | ~314 s | 305 s | 282 s (CPU) | 762 / 193 | 0 / 0 after route_pcb |
Without the polish: CPU 155 s, HIP 49 s (negotiation 83 iterations: two nets oscillate at pres_max for ~60).
(23 Oct numbers above: CUDA 9.6 s on the older fixture without polish.)

### M6 hot paths into the cores (done)
- stamping: `gr_stamp` (all classes in one call, rasterisation shared by classes with equal radii, one GPU launch);
  bit-identical (tests/test_stamp.py). 15 s -> 5 s.
- model: `gr_static_copper` / `gr_static_holes` / `gr_region_dist` (<= 8 threads, -ffp-contract=off): owner maps,
  plane sites, attach cells identical to numpy (tests/test_model_native.py). 5.7 s -> 2.3 s.
- smoothing `gr_smooth_run` (identical), conflicts / tree cells / polish mask lookups vectorised.
- CPU searches: thread-local epoch pools (no per-call allocation); A* bound per axis with diagonals no dearer than
  two straights; one box per target island.
- GPU: fused compaction + threshold (2 launches per step), and a real fix: A* pruning with a 1e-4 band (PRUNE_TOL).
  Before, equal-cost ties came out differently from run to run (float d + h of an optimal-path state rounding above
  the best cost made its survival schedule-dependent); now repeated, fused/unfused and K=8/16 runs are identical.
- **Polish on the GPU**: `grc_search_dir_batch` is the twin of gr_search_dir (heading states, bend costs, exits,
  masks, hard occupancy, plane/pour targets) on 8x8 tiles; tests/test_parity_dir.py 0 failures (both fixtures, plane
  rounds, masks, via blocks), 41 s CPU vs 2.6 s GPU on the same 63 jobs. `polish_gpu=0` = CPU reference.
- `--save-routes` / `--resume` checkpoints (restart at the polish).

| carrier24, HIP 7900 XTX | wall | model | negotiation+clean-up+smooth | polish | result |
|---|---|---|---|---|---|
| M5 | 264 s | 5.8 s | 49 s | 208 s | 787 seg / 191 vias / 1386 mm, 25 jogs, DRC 0 / 0 |
| M6 | **51 s** | 2.4 s | 29 s | 19 s | 771 seg / 189 vias / 1386 mm, 21 jogs, DRC 0 / 0 |
Polish costs per search are identical CPU vs GPU; equal-cost ties resolve differently, which ended slightly better
here (polish metric 2603 vs 2630). Images: out/img/m5_{bottom,top}.png (CPU | HIP), out/img/m6_*.png (M5 | M6).
Left in the GPU: in-tile convergence latency (~160 us per step, independent of launches: 13 s negotiation sweeps,
14 s polish sweeps); the 60 oscillation iterations of two nets (M8's rip-up should end them).

### M7 post-route optimizer (done, options; `tools/bench_m7.sh`)
Settings: `polish_via_cost=10 polish_wchange=1.0 clean=1` (+ guards and `keep_matched`, on by default);
`pad_axis=1 pad_approach=0.1` optional. What each does: DESIGN-level notes in the M7 commit (a906eda).
- via minimisation (polish prices vias at 10 mm), neck-down hysteresis, arm-based branch masks (no acute junctions
  at vias / path ends / width changes), jog removal + 45-degree chamfers on the grid paths (optimize.py), pad
  centre-line access (option), guards on every post-route edit (pour split, thermal spokes), length-matched / coupled
  nets untouched (export `nets[].matched`: ETH0-3, LINE_A-D, USB pairs are pre-routes and never edited).
- orthogonality: every routed segment is exactly 0/45/90 degrees (grid-octilinear; `off_axis` 0 throughout).

| carrier24 HIP | segments | vias | length (outside pads) | bends 45/90 | acute junct. | jogs (tiny < 0.15) | KiCad new / unconn. (route_pcb rule) |
|---|---|---|---|---|---|---|---|
| M6 | 771 | 189 | 1386 (1372) | 379 / 0 | 1 | 21 (4) | 0 / 0 |
| M7 | 773 | **161** | 1392 (1378) | 433 / 0 | 1 | 28 (6) | 0 / 0 (raw: 1 starved SMD R13.2) |
| M7 + pad_axis | 918 | 163 | 1625 (1453) | 558 / 0 | 3 | 26 (11) | 0 / 0 (raw 0 / 0) |
Via minimisation removes 28 signal vias for +0.4 % length; the extra 45-degree bends are the price of staying on one
layer. pad_axis gives clean centre-line pad entries but +6 % length outside pads and +30 % bends, so it is an
option, not the default. Most remaining jogs are forced by neighbouring copper (moving them is illegal; that needs
shoving). Images: out/img/m7_{bottom,top}.png (M6 | M7), out/img/m7_padaxis_*.png.

### M8 rip-up and push-and-shove (partly done)
Done: negotiation rip-up and retry (`ripup=1`: stuck nets + the nets in their way, stuck first; carrier 83 -> 47
iterations on HIP, 299 -> 126 on CPU); `local_negotiate` (rip-up and retry with a net held fixed); pour cuts and
through-hole thermal starvation as negotiation constraints (extra history rounds), `pour_repair` / `pour_bridge`;
KiCad-accurate fill models (pour connectivity like the ratsnest, thermal spokes along the pad's spoke angle with the
zones' gap / spoke / min width, higher-priority zones) validated against KiCad on 5 carrier results; own-via
hole-to-hole conflicts (fixed a latent master bug: two vias of one search too close, KiCad hole_near_hole on /PPS);
neighbour-aware acceptance of every edit; soft-occupancy mode of the direction-aware search (CPU + GPU, parity
tested) as the basis of shove trials.
Not done: the polish shove trials themselves (route a net through others with `pres > 0`, then `local_negotiate`
the pushed nets) and geometric push of single runs. Reason: the time went into making rip-up safe for the KiCad
result (it changed the negotiation so that the +5V pour split and thermals starved, which the old guards could not
see); the building blocks are in place.

| carrier24 HIP, route_pcb settings + M7 + `ripup=1` | wall | segments | vias | length | jogs (tiny) | KiCad new / unconn. |
|---|---|---|---|---|---|---|
| M8 | 70 s * | 836 | 163 | 1407 | 31 (6) | 0 / 0 after route_pcb's SMD rule (raw: C15.2 starved SMD) |
\* an openEMS job (fe_run.py) was on GPU 1 during this run; uncontended M6 wall was 51 s. Images:
out/img/m8_{bottom,top}.png (M6 | M8). M8 removes more layer hops on the top side; one thick +3V3 F.Cu run now
crosses the module area diagonally.
`tools/kicad_check.py`: import + DRC, then route_pcb.py's rule (SMD pads starved of spokes become solid) + DRC.

### Next
Polish shove trials (above); in-tile directional sweeps on the GPU (in-tile convergence is now the GPU cost);
smoothing produces jogs that the hard polish cannot always remove (a min-segment-length search would); diff pairs.

## 24 Oct 2026: deterministic export -> route -> import
Owner: "Make gpuroute's board export deterministic, so a re-route repeats exactly."
Cause of the run-to-run variation on hw/carrier: route_pcb.py regenerates the board on every invocation, KiCad gives
every item a new random UUID and saves (and loads) the item lists in an order that follows them. export.py wrote pads,
tracks, vias, zones and rule areas in board-list order, so the same board content gave a differently ordered
problem.json each time (measured: two regenerations, same content, 5 of the lists in another order); the router's
island / net / job order follows those lists, so every invocation routed a different problem. The router itself was
already repeatable for a given problem.json (two HIP runs on one problem: identical tracks and vias).
Fixed:
- kicad/export.py: every list sorted by a stable key (pads ref/num/pos, tracks net/layer/ends, vias net/pos, zones,
  rule areas, graphics; JSON tie-break); every polygon ring canonical (counter-clockwise, starts at its smallest
  point; regions and holes sorted): the board outline is chained from Edge.Cuts items in board order. Split into
  `build_problem(board, ...)` + `write_problem`. PYTHONHASHSEED had no effect before or after (checked).
- gpuroute/route.py: run-dependent numbers (wall times, GPU sweep / tile counters, which depend on tile scheduling,
  per-iteration seconds) moved from solution.json to `<solution>.timing.json`; solution.json gets `digest` (sha256 of
  tracks / vias / unrouted / conflicts), printed in the last log line. Same problem + parameters + backend ->
  byte-identical solution.json. tools/sol_stats.py reads the sidecar and reports the digest.
- kicad/import_solution.py: KiCad's UUID generator seeded from the input board + routed copper, so the same inputs give
  a byte-identical board (incl. zone fill).
- hw/carrier route_pcb.py (adsb-receiver, not committed here): best-of-N variants are the explicit hist_inc values
  (GPUROUTE_HIST, default 2.0,2.5,3.0,1.5,3.5), each run logs hist_inc + problem hash + solution digest;
  `GPUROUTE_HIST=3.0 GPUROUTE_RUNS=1` repeats run 3 exactly. gen_pcb.py / route_pcb.py seed KiCad's UUIDs (1 / 2), so
  the generated board itself repeats too.
Test: tests/test_determinism.py (carrier24): export x2 under PYTHONHASHSEED 0 / 4242, and of the board with every UUID
replaced and the items shuffled -> identical bytes; route x2 on HIP with the route_pcb settings -> identical
solution.json (848 tracks, 173 vias, digest c34c59af28a26f15, ~65 s per route). Fails on the old export (order /
UUID check). `--no-route` for the export part only.
Carrier demo (copy of hw/carrier, two full route_pcb.py invocations, PYTHONHASHSEED 11 / 22): problem.json identical
(sha256 073ccd67672f1baa...), all three runs byte-identical in both invocations: run 1 hist 2.0 score 3306 (842 seg,
160 vias, 1385.0 mm, 19 90-deg bends), run 2 hist 2.5 score 3459 (840 seg, 172 vias, 1 bend), run 3 hist 3.0 score
10010 (2 attempts, 1302 seg, 172 vias, 489 bends); run 1 kept. The 3 runs still differ from each other on purpose
(hist_inc); run 3's staircases are a property of hist_inc 3.0 on this board, not noise.
With the UUID seeds in gen_pcb / route_pcb (two more invocations) the final routed, filled, stitched carrier.kicad_pcb
is byte-identical too (sha256 76c32fbd...), and problem.json is the same 073ccd67... as with random UUIDs. (Without
the seeds route_pcb's own post-route stitching vias still moved between invocations: it walks the board in UUID order.)
Still not deterministic: the timing sidecar (by design); a different board path changes `source` / `rules.dru` in
problem.json (abs paths), not the routing; repeatability is per backend: CUDA / CPU runs were not re-checked, and
HIP vs CUDA vs CPU are only parity-tested (cost within 1e-6), not bit-identical to each other.

## 24 Oct 2026: routing review (owner: "this routing doesn't look great", the carrier's CM4 area)
Defects found on the routed carrier (sha 76c32fbd, board-level metrics in the adsb-receiver session scratchpad
route-quality/metrics.py): 46 one-cell (0.05 mm, 0.07 mm diagonal) chamfers that read as right angles (the polish's
b90 = 2.0 > 2 b45 turns every corner into two 45s one cell apart); staircases left by the negotiation (diag_cost 1.6
makes a Manhattan staircase cheaper than a diagonal; the polish rejects the straight replacement when it conflicts);
57 of 109 signal vias > 1.5 mm from their net's own copper ("lone vias") and F-B-F jumpers under the module
(negotiation via_cost 2.0 makes a layer hop the cheapest crossing); the clean-up reverted ALL edits of a net when any
one of them conflicted.
Changes (new parameters default off; with clean=1 the chamfer growth and the per-edit checks change results):
- optimize.py: chamfer() also grows an existing chamfer shorter than chamfer_mm (orth, diag < max, orth);
  destair() (new, `stair_mm`, default 0 = off) straightens >= 2 alternating short orthogonal steps (<= stair_mm) into
  one octilinear 2-segment path (the staircase proper, then the whole stretch); clean_net() checks every edit on its
  own (stamp + conflicts_near) and drops only that edit; edit finders are generators (next candidate on a reject).
- via surcharge: via_block byte b >= 2 = via allowed at + (b - 1) * 0.5 mm (1 = no via as before) in all four
  searches (cpu_core.cpp gr_search / gr_search_dir via_surcharge, gpu_core.cu twins). Router.near_vblock: cells more
  than `via_near_mm` from the net's own fixed copper (pads, locked tracks / vias) get `via_far_cost`; polish_metric
  charges the same. Used by the polish when via_near_mm > 0 (default 0), by the negotiation too with via_near_route=1
  (tried: worse convergence and no better result on the carrier; left off).
- tests: test_optimize.py (new, synthetic runs); test_parity / test_parity_dir draw surcharge bytes (2..25) in the
  via blocks, tree jobs included: 0 failures on carrier24 and the 24 Oct MH5/MH6 carrier (HIP); test_determinism PASS
  (digest b13666e2f6a97ed0, identical x2); stamp / model_native / capsule / export_fp_clearance / m0_roundtrip pass.
Carrier sweep (MH5/MH6 board, route_pcb settings, full routes, hist 2.0 / 2.5 / 3.0 / 3.5; many hist values do not
converge on this board: 3-6 nets in conflict at 200 iterations -> staircase garbage, route_pcb's retry handles it):
| variant (+ chamfer 0.5, stair 0.15) | converged runs: seg / vias / mm / jogs (tiny) | signal vias > 1.5 mm from own copper |
|---|---|---|
| old settings (no new params), kept run | 854 / 182 / 1472 / 37 (8), 43 micro-chamfers | 78 of 132 |
| A (clean-up only) | 841 / 182 / 1461 / 38 (8) | 78 of 132 |
| B near 0.8/6 + near_route | 799 / 159 / 1422 / 33 (10) | 52 of 108 |
| D via_cost 4 | 813 / 156 / 1400 / 28 (10); 794 / 154 / 1413 / 26 (6) | 48-54 of 102-104 |
| E via_cost 4 + polish near 0.8/6 (chosen) | 824 / 151 / 1410 / 34 (16); 797 / 154 / 1418 / 28 (7) | 47-48 of 99-102 |
| F via_cost 6 | 773 / 151 / 1410 / 22 (5) (1 of 3 converged) | 49 of 99 |
route_pcb (E): best of 3 = 793 seg / 154 vias / 1415 mm / 1 right angle / 28 jogs (7 tiny) / 0 micro-chamfers, KiCad
DRC 0 / 0, board byte-identical over two invocations.
Still open: F-B-F jumpers where the DF40 pin order forces crossings (a planned breakout, not the router, fixes that);
convergence on the tighter board (rip-up M8 not tried here).

## 24 Oct 2026: branch `physics` (physics-aware routing; design: docs/physics-aware-routing.md)
Owner: "board routing and layout should be a solved problem ... take into account trace current and speed, thermal
considerations and manufacturing constraints." Requirements come from the pcb-design-guides / rf-pcb-layout skills
(cited per check). What is done / not done: section 6 of the design doc.
- `kicad/export.py --physics [sidecar]` adds a `physics` section (stack-up from the board file, per-net kind / current /
  dT / Z / pair, part power, hot loops; sidecar `<board>.physics.json` over inference). `--fill` / `--refill` export
  the zone fills for an as-built sign-off. A problem without the section routes exactly as before (determinism
  digest b13666e2f6a97ed0 = master).
- `python3 -m gpuroute.signoff problem.json [solution.json] --md r.md --json r.json`: one table of current (IPC widths,
  necks, via arrays, IR drop / density / via currents by a GPU sheet solve, solid power pads, hot loops), SI
  (reference-plane margin, return vias, field-solved impedance as built, pair skew / vias / coupling, bends, RF vias,
  crosstalk runs, switch-node proximity, edge distance), thermal (GPU steady state with convection + radiation) and
  DFM (width, spacing, rings, aspect, drill-to-copper, hole-to-hole, edge, acid traps, slivers, floating pours,
  teardrops, mask expansion / dams, via-in-pad, copper balance). `tools/physics_bench.py` -> tests/metrics/.
- Router: IPC widths for current nets, cost profiles (extra history per net and width variant: reference-plane
  margin for fast / diff / rf nets, switch-node and pair keep-away for sensitive nets, neck limit for current
  nets; CPU pointers and GPU hist_off, no kernel change), via-array footprints for current nets, post-route GND
  return vias (`--param physics=0`, `return_vias=0`, `current_vias=0` switch them off).
- Tests: test_physics (synthetic boards: every check fires and clears, IR drop within 8 % of the analytic trace
  resistance, thermal energy balance, return-via pass, profiles, the router avoids a plane slot), test_sheet (numpy and
  HIP PCG vs scipy direct, <= 1e-12, GPU repeatable), test_fieldsolve (owner's carrier solve within 2 %, IPC tables);
  parity / parity_dir also on tests/carrier_phys (profiles active): 0 failures; all earlier tests pass.

Carrier (24 Oct 22:03 board, its stage-2 problem; route_pcb settings, hist_inc 3.5 = the kept run, HIP; currents and
losses in tests/carrier_phys/carrier.physics.json are README-derived ESTIMATES, ambient 50 C assumed). Both solutions
imported into the same unrouted board, zones filled; KiCad DRC vs the unrouted board: 0 new errors in both apart from
the SMD starved thermal C15 that route_pcb's SMD rule fixes. No route_pcb post-steps (stitching) in either, so the
thermal numbers are higher than on the finished board (136 C at BR1 there).
| | segments / vias / length | sign-off FAIL / WARN | current-width FAIL nets | via-transition FAIL nets | return vias ok (signal / fast / diff) | PPS run inside 2W | BR1 pads |
|---|---|---|---|---|---|---|---|
| no physics (master behaviour) | 793 / 154 / 1415 mm | 14 / 54 | 7 | 4 | 9/62, 1/10, 0/4 | 30.8 mm | 155 C |
| physics, no hot-part term | 919 / 230 / 1521 mm | 8 / 54 | 3 | 1 | 41/66, 6/10, 4/4 | 11.1 mm | 167 C |
| physics (defaults) | 914 / 231 / 1537 mm | 8 / 54 | 3 (+5V, +5V_PD necks ~13 / 7 mm; VIN- 2.3 mm) | 1 (+5V) | 40/61, 5/10, 3/4 | 12.7 mm | 154 C |
The hot-part term exists because the second row's routing cut the RTN pour under BR1 (B.Cu RTN copper within 6 mm:
67 -> 27 mm2) and BR1 ran 12 C hotter. Ablations (hist 3.5): widths only converges; cost profiles only converges;
+ hard 2W crosstalk spacing for PPS / SYNC does not (3-6 nets stuck), so that rule is opt-in. hist_inc 2.0 does not
converge with or without physics on this board. Physics routes repeat byte for byte (two HIP runs); route ~90 s vs
59 s.
Still open: +5V / +5V_PD neck over ~13 mm (1.68 mm IPC width for 3.48 A at dT 10 does not fit the CM4 area: a
higher dT for these nets, a pour or 2 oz is the owner's call), return vias that do not fit within 0.5 mm (~20 of 75),
SYNC_IN 0.4 mm over a plane void, coupled pairs / length tuning, thermal vias, CUDA run of the sheet solver.
