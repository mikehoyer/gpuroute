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

## 25 Oct 2026: branch `placement` (placement + fanout; design and rules: docs/placement-and-fanout.md)
Owner: gpuroute only routes; placement comes from project scripts. Two new capabilities with written rules behind them.
Rules are data (`gpuroute/rules/placement.json` 59 rules, `gpuroute/rules/fanout.json` 48 rules, each with value,
applies-when, source + page, tag owner / cited / derived / unsourced; doc tables generated by `tools/rules_doc.py`).
Sources: the owner's pcb-design-guides / rf-pcb-layout skills (precedence), the owner's Altium BGA fanout whitepaper,
Altium articles + AD docs, IPC TOCs + secondary, JLCPCB / PCBWay / AdvancedPCB / Wuerth / Sierra, AMD UG1099 / UG483 /
UG583, Intel AN114, NXP AN10778 / AN1902, TI SPRU811 / SPRABB3 / SPRAAV1 / SLUA271 / SSYZ015, Lattice TN02024, Hirose
DF40, Raspberry Pi CM4 / CM5 / CM4IO; local copies in the session scratchpad `gpuroute-place/refs/`.

### Fanout (`python3 -m gpuroute.fanout`)
Classifies footprints from pad geometry (BGA grid / rows of a QFN, QFP, SOIC or fine-pitch connector / two-pad chip /
exposed pad), plans each pin (plane via, signal via from the crossing-minimising escape order, surface escape, done),
places locked necks + vias with exact legality, renders each part, writes the copper into problem.json (and with
`--solution` as a solution for `kicad/import_solution.py --also`); `fanout prune` drops unused escapes after routing.
Fab profiles: `jlc_std` (owner: 0.3/0.6 only, 0.25/0.18 via to SMD pad, no via-in-pad), `jlc_bga` (0.25/0.45 and
0.2/0.4 vias, 0.10 to BGA lands), `jlc_vip` (POFV Type VII, paid on 4 L): both opt-in, owner approved 2026-10-25.
| case (synthetic unless noted) | jlc_std | jlc_bga | jlc_vip |
|---|---|---|---|
| BGA 0.8 mm 6x6, 0.40 lands | 0 of 20 via pins (owner rules: no 0.6 via fits) | 20 / 20 dog-bones, quadrant away from the centre | same |
| BGA 0.5 mm 8x8, 0.25 lands | 0 | 0 (no through-via dog-bone at 0.5 mm) | 42 / 42 Type VII (0.15 / 0.25) |
| QFN-48 0.5 mm, 5.2 mm EP | 4 / 4 GND pins + 25 EP thermal vias | | |
| DF40 dual row, destinations shuffled | 54 of 78 (all 22 GND), staggered tiers; crossings 334 -> 191, 375 -> 226 | | |
| carrier24 U2 (CM4, real) | 10 of 12 (the rest are pre-routed) | | |
| carrier24 whole board | 58 vias, 58 necks: **0 new KiCad DRC errors** (17 dangling = signal vias before routing) | | |
Routed (CPU): the 0.8 mm BGA leaves 10 islands unrouted without the fanout (no 0.6 mm via fits beside 0.8 mm balls) and
routes completely with it (0 unrouted, 0 conflicts, 0.2 s). Images: scratchpad `gpuroute-place/img/` (tools/fanout_demo.py).
Carrier24 (hand placement, route_pcb settings via_cost 4 etc., HIP, hist 2.0-3.5) with the jlc_std fanout first: all
four runs complete (0 unrouted / 0 conflicts), 168-186 vias (fanout 58 included) vs 153-156 without, 1447-1474 mm vs
1368-1453 mm, route 51-58 s vs 70-102 s. On this board the router's own plane fan-out already works, so the pre-placed
escapes cost vias; the fanout earns its place on fine-pitch parts the router cannot escape (BGA case). After `fanout
prune` (2 escapes, 5 vias dropped) the routed board has 0 unconnected in KiCad and no new errors beyond the starved
thermal the plain route also has (route_pcb's SMD rule fixes it); 1 via_dangling warning (a via in the +5V pour).

### Placement checker (`python3 -m gpuroute.placecheck`, also `signoff` group `placement`)
Needs `kicad/export.py --footprints` (new optional section; the default export is unchanged) and optionally a placement
sidecar (tests/carrier24/carrier.placement.json: CM4 0 mm zone, 7 mm screw keep-outs, heights, powers). Checks: side
(top-only classes on the bottom, height, mass per pad area on the second-reflow side, mirrored BGAs, parts under
BGAs / hot parts, single- vs double-sided), courtyard overlap / excess, DFA chip table, rework access, hole spacing,
edge (owner + JLC), fiducials (count, collinearity, keep-out, edge, local at fine pitch), orientation, decoupling
distance / order, thermal mutual heating (plate model), support-part grouping, flow order, keep-out / height zones.
`Placement.allowed_sides` is the rule-based side assignment (also used by the placer).
Carrier24 findings (FAIL 3 / WARN 11 / PASS 11 / INFO 3; owner design choices flagged as such, not "fixed"):
- FAIL side: J4 (USB-A, through-hole) and J5 (u.FL) on the bottom: both deliberate (RTL dongle folded under, GPS).
- FAIL keep: BR1 inside MH1's 7 mm screw keep-out; J3 near MH2 (removed on the later carrier); R7 at MH4 (the
  chassis-bond link, deliberate).
- FAIL decap: U3.6 /VBUS_RTL nearest cap C19 6.6 mm, U4.5 (USBLC6) 12.5 mm, U7.8 /+5V 24.7 mm (INA226 sense pin: a
  false positive, pin names are not exported); WARN U9.3 /VIN+ C28 4.2 mm (LT8304 input cap; HP asks 2-5 mm),
  U8.1 C28 5.4, U7.6 C25 5.3; U5.7's nearest cap is the 10 uF, not the 100 nF.
- WARN edge: 9 large parts inside 3.18 mm (T1 0.75, C27 0.80, D1 0.80, D5 0.82, D2 1.36, U8 1.35, U2 1.79, BR1 / BR2
  2.54); 19 parts closer than JLC's 2.5 mm without rails; fiducials FID2 / 9 / 10 2.2-2.6 mm from the edge (JLC 3.35).
- WARN side / thermal: BR1 / BR2 bridges and the 1808 Y caps on the bottom are not small passives; 11 bottom parts
  under T2 (hot, 0.5 W est.); the primary hot parts heat each other (R31 gets 3x its own rise from U9 / D5 / BR1).
- WARN spacing: 32 library courtyards tighter than 0.25 / 0.15 / 0.5; 31 tall-neighbour rework gaps; R14 11 mm from U6.
- PASS: courtyard overlaps 0, DFA chip spacing, PTH / SMD-to-hole spacing, orientation, fiducial counts (F 7, B 3).

### Placer v1 (`python3 -m gpuroute.placer`)
Movable = small passives / discretes off pre-routes and outside cans; quadratic global placement (clique nets, decaps
matched to IC power pins with springs); GPU demand map (csrc/gpu_place.cu: RUDY + L-route probabilities, int64
fixed point, HIP == numpy integer for integer); channel margins from the demand overflow + DFA chip margin;
legalisation per side in the part's own free region, off fixed copper, within 12 mm of the start.
Synthetic (9 passives scattered at random around 3 SOIC-8): HPWL 319 -> 177 mm, all decaps within 3 mm, no overlaps,
routed length 254 -> 153 mm, vias 18 -> 8, deterministic, HIP moves == numpy moves.
Carrier24 copy (57 movable, placer 19 s; route_pcb settings, HIP):
| placement | HPWL | demand overflow | bins over capacity | checker FAIL / WARN | routes (hist 2.0 / 2.5 / 3.0 / 3.5): tracks, vias, mm, s |
|---|---|---|---|---|---|
| hand (gen_pcb.py) | 2108 mm | 809 tracks | 827 | 3 / 11 | 785 / 845 / 921 / 803; 153 / 153 / 155 / 156; 1368 / 1453 / 1398 / 1421; 72 / 102 / 80 / 70 |
| placer | 2078 mm | 596 | 641 | 3 / 11 | 763 / 776 / 813 / 745; 165 / 161 / 162 / 156; 1395 / 1413 / 1487 / 1414; 65 / 58 / 67 / 56 |
All eight complete (0 unrouted, 0 conflicts). The placer lowers the estimated congestion 26 % and routes faster with
fewer segments, but the hand placement keeps the best route (1368 mm, 153 vias) and fewer vias: on this tight,
hand-floorplanned board v1 is not better than the owner's packer. Images: scratchpad `gpuroute-place/cmp/run1/`
(congestion.png, moves.png, routed renders).

Tests (all pass, `tools/run_tests.sh`): capsule, stamp, model_native, optimize, export_fp_clearance, m0_roundtrip
(carrier24), fieldsolve, sheet, physics, parity (carrier24, carrier_phys), parity_dir (both), determinism (digest
b13666e2f6a97ed0 = master), new fanout (incl. KiCad DRC, --route), placecheck, placer (--route).
Not done: placer v2 (side balancing, grouping / flow constraints, thermal term from the sheet solver, real global
route instead of RUDY, rotations beyond 0 / 90); fanout v2 (pairs escaped together, BGA escape order by destination,
bottom-side decaps under BGAs); route_pcb integration (adsb-receiver untouched). Owner decisions needed: BGA via class
and via-to-land clearance below 1.0 mm pitch (profiles jlc_bga / jlc_vip), Type VII on 4 layers (paid).

## 25 Oct 2026: carrier CM4 DF40 planned breakout (adsb-receiver hw/carrier, scratch only)
Goal (owner): a scripted breakout of U2's lower DF40 so the routing under the module reaches hand quality. Work in
the adsb-receiver session scratchpad `breakout/` (route_pcb.py copy, plan / before / after images, sweeps); the real
board was NOT regenerated (not clearly better, below). No router code changed.
- Pin plan (lower DF40, pins 1-100; outer row = odd pins, inner = even): inner signals 16/18 (SYNC), 24 ANT_nFAULT,
  46/48/54/56/58 (USB_PWR_EN, PWR_nALERT, PPS, SCL, SDA), +3V3 78/84/86, 92 RUN_PG; outer signals 21 nACT, 41
  AT_DET_N, 45 USB_nFAULT, 47 GPS_RST, 51/55 GPS_TXD/RXD, 93 nRPIBOOT. Outer-row nets cannot pass the inner row on
  F.Cu (0.2 mm pad gaps); the B.Cu +5V band (u -16..-1) carries the CM4's 3 A east-west and may not be cut north-south,
  so every north-bound outer net needs one B.Cu link under the inner row and a re-entry via (USB_nFAULT, TXD, RXD).
- Crossings forced by the pin order: PPS (pin 54) and ANT_nFAULT (24) must reach the 0402 group R8 / R9 / R10 / R17 /
  R19 / Q1 / D3 that sits under the Ethernet pairs (F.Cu there = pair keep-out except corridor v 78.0-79.3), past the
  risers of 46 / 48; TXD / RXD go north into the GPS can while 46-58 go west. The B.Cu side of that group is not planar
  with the +5V spine (checked by hand: R10.1 +3V3, R17.1 GPS_RST, R19.1 ANT_nFAULT compete for the same two lanes).
- Tried (each: export, full gpuroute run per hist_inc 1.5-4.0 at route_pcb's settings, max_iter 200):
  | variant | converged / runs | note |
  |---|---|---|
  | real board (baseline) | 2 / 6 (h3.5, h4.0) | conflicts ANT_nFAULT, PPS, SYNC_*, USB_nFAULT |
  | ordered F.Cu bus of all risers + re-entries + nACT / ANT_nFAULT lanes | 0 / 6 | 5-8 nets left in the 0402 group |
  | same, bus lines dropped to B.Cu before corridor K | 0 / 6 | |
  | bus only (no re-entries), head at v 78.4 / 80.4 / 82.0 | 0-1 / 4 | |
  | GND fan-out only (outer GND -> edge-fence vias, inner GND linked to them; channel via clusters gone) | 4 / 4 | |
  | + outer dog-bones, AT_DET_N / GPS_RST edge-lane vias, AT_DET_N lane (kept) | 4 / 4 (full sweep 4 / 6) | |
  | + nACT B.Cu lane | 1 / 4 | dropped |
  | + re-entry links (no bus) | 2 / 4 | dropped |
  | kept set with via_cost 6 | 1 / 4 | h3.0 run: 38 hops, 75 signal vias (best seen) |
  Negotiation experiments on a scratch copy: max_iter 500 (baseline h2.0 converges at iteration ~396; the bus variant
  not in 800); a history ramp / order rotation for a few nets stuck at pres_max (`stuck_ramp`, `stuck_rotate`): no
  gain (ramp 2.0 overflowed the cost field), not committed.
- Kept set, full route_pcb (best of 3, hist 2.5 kept), CM4 window v 52-112 vs the real board: segments 727 / 741,
  bends90 4 / 14, jogs 9 / 15, overlapping same-net pairs 11 / 24, stubs < 0.1 mm 15 / 25, length 1428 / 1429 mm,
  signal vias 83 / 78, vias > 1.5 mm from own pad 52 / 41, via-to-via hops 41 / 35 (< 5 mm: 17 / 14). Mixed, so not
  applied. route_pcb fixes that came with it (also scratch): stitch() tests rule areas by outline (not bounding box)
  plus a GND via ring outside the mounting-hole keep-outs near the edge (MH5 / MH6 fence gap 9.1 -> 7.3-7.5 mm);
  single-layer pre-route vias removed after routing; the C15 / C16 +3V3 via (no T-stub); nRPIBOOT square into J3.1.
- Next: the hops are a pin-order problem. A schematic pin swap (PPS / SYNC on pins west of 46 / 48, or the 0402
  group moved out from under the pairs) would make the planned bus converge; needs the owner.

## 25 Oct 2026: branch `repath` (route quality: staircases, via-to-pad wicking, wiggles / bus pitch)
Owner reviews of the 25 Oct carrier (board sha 66db577a): "This trace could have been done to eliminate the weird
staircase trace on the bottom" (/+3V3_GPS at U6 / C24: F.Cu drop to a via 0.05 mm from U6.5, B.Cu stub, 45-degree jog
to C24.1); a via "too close to the pad and will suck in solder" (164 router / route_pcb vias with copper < 0.25 mm from
an SMD pad, many at 0.01-0.03); "a lot of unnecessary wiggles. They should also be evenly spaced" (top under the CM4).
- Root cause of the staircases: the negotiation search has no bend cost, so every monotone grid path between two
  cells of equal length is a tie; with diag_cost 1.6 a diagonal bundle comes out as Manhattan staircases, which the
  smoothing turns into diagonal / orthogonal micro-stairs (destair only looked at orthogonal pairs). The polish
  (bend costs) re-routes one net at a time against the others as hard copper: inside a bundle every net is boxed in
  by its neighbours' staircases, so nothing straightens (/USB_PWR_EN kept 129 bends = 238 mm-equivalent of bend cost
  on 46 mm of track; history 0, physics fields not involved). Measured on the carrier: stairs 49 windows after
  smoothing, 38 after the polish, 19 (258 segments) after clean-up.
- `repath=1` (gpuroute/repath.py): defect windows (>= 3 consecutive segments < 1.5 mm with a turn reversal; same-layer
  runs < 3 mm between two layer changes) merged into boxes; per box a negotiated polish: every net's pieces inside
  the box are cut out (copper outside never moves) and re-routed point to point with the bend-cost search in
  PathFinder rounds (soft occupancy among the group, other nets x21 counts = hard, present cost x1.8 per round up to
  50, history on a disc of one pitch round each shared cell because the count maps are not symmetric, nets that keep
  being cut join the group, a non-converging box is retried 1 / 2.5 mm larger, pour splits / starved thermals get
  history and another round). Kept only if conflict-free, guards hold and defects drop within a 2 % metric slack.
  Tried first and dropped: whole-net group re-routes in fixed orders (later nets unroutable, 90 of 100 orders), box
  sub-routes in sequence (same), whole-net negotiation (converges but moves nets far outside the box and starves
  thermals elsewhere).
- `via_pad_gap` (default = rule FO-CLR-2, raised 0.127 -> 0.25 mm: mask expansion 0.05 + dam 0.10 + registration
  0.05 + margin; own net included; deliberate via-in-pad = via centre inside the pad, exempt): model via maps
  (gpuroute/viapad.py block_mask), physroute.Legal (return / current vias), fanout (BGA fields keep the opt-in
  bga_via_land), sign-off DFM row 'via-to-pad wicking'. Also `via_edge_clearance` from the custom rules (carrier:
  'vias to edge' 0.4; before, a return via could sit at 0.35).
- clean-up: destair also catches diagonal / orthogonal alternation and only accepts edits that remove bends (else it
  cycled with the chamfer edit: 9000 edits, 190 s); jog and stair limits = max(param, 2 x the net's pitch).
  `bus_space=1` (optimize.space_buses): pieces of >= 3 nets side by side (overlap >= 3 mm, gap <= 1 mm) shifted
  sideways (corners slide along the neighbour pieces, so nested corners stay nested) to one pitch = max neighbour
  (w + clearance) + grid margin. On the carrier it evens 2 of 7 candidate buses (the others are pinned by pads or
  blocked); the repath's bundles already come out at minimum pitch.
- Metrics: gpuroute/busmetrics.py (buses, pitch spread / std, wiggles < 2 x pitch) in the sign-off (si 'bus pitch
  uniformity', 'wiggles in buses'); tools/route_quality.py (stairs, z-jogs, short hops, detours with an obstacle-free
  L / Z / 45-degree alternative, via-pad, buses).
- Tests (tools/run_tests.sh, all pass): test_repath (synthetic: 3-net staircase bundle 199 -> 0 defect segments and
  3-4 segments per net; via gap in model / Legal / sign-off; bus spacing 0.5 / 1.0 -> 0.35 / 0.35; metrics),
  test_owner_case (real carrier fixture tests/carrier25: polish + repath + clean-up + buses from the smoothing
  checkpoint; stairs <= 60 segments, tiny jogs <= 30, right angles <= 20, no router via under the gap, /+3V3_GPS
  vias clear), test_optimize (+ diagonal micro-stair, lateral shift); parity / parity_dir / determinism unchanged.

| carrier 25 Oct stage 2 (tests/carrier25 problem), hist 3.0, HIP | segments | vias | length | right angles | tiny jogs | stairs (segments) | router vias < 0.25 mm from an SMD pad | buses uneven / max pitch spread | route |
|---|---|---|---|---|---|---|---|---|---|
| master (route_pcb settings) | 1029 | 206 | 1461.5 mm | 144 | 174 | 19 (258) | 115 | 5 / 0.83 mm | 103 s |
| repath + via gap + buses | 838 | 192 | 1514.4 mm | 3 | 10 | 3 (18) | 0 | 4 / 0.55 mm | 252 s |
- `decap_first=1` (router.prog_tree): an IC power pin (U..., >= 3 pads) with a two-pad cap of the same net within
  3 mm is joined to that cap first, and the rest of the net then joins at the cap or beyond, never at the pin or on
  the pin-cap link (supply -> cap -> pin, pcb-design-guides 8.6). This is the owner's /+3V3_GPS 'L': with the via gap
  alone the route still dropped to a via beside U6.5 (0.27 mm now) and jogged on to C24; with decap_first it runs to a
  via beside C24.1, cap first, then the C24.1 -> U6.5 link. test_repath (synthetic: 2 -> 1 paths at the pin) and
  test_owner_case (one track leaves U6.5).
Length +3.6 %: vias now sit >= 0.55 mm (centre) off their pads and a few bundles take one 45-degree diagonal
instead of hugging. Known limit: a via that must leave a pad column (U6.5 on the carrier) can come out as a hairpin
(F.Cu past the pad, via, B.Cu back 0.7 mm): the search resets the heading at a via, so a reversal through a via costs
nothing; pricing it needs a heading-carrying via state in both direction-aware kernels.
- Pour split: a route whose pour-net pour ends in more pieces than on the unrouted board now fails (exit 1) so the
  caller retries. Not enough on its own: on the 25 Oct carrier the router's fill model already counted 2 pieces
  before routing, so a real B.Cu +5V split (two signal tracks across the pour neck at v 72-74) passed; route_pcb.py
  now imports + fills each candidate in score order and keeps the first with no unconnected item.
- Two GPUs (owner: "Let GPU route use both GPUs if they're available"): HIP_VISIBLE_DEVICES=1 -> PCI 23:00
  (rocm-smi GPU[1], the routing card), 0 -> PCI 03:00 (rocm-smi GPU[0], desktop + openEMS), checked with the HIP
  device query. Same route on either card: byte-identical solution.json (tests/test_devices.py, carrier24 with the
  25 Oct passes; skipped when GPU 0 is busy). route_pcb.py runs its best-of-N runs one per free device
  (GPUROUTE_DEVICES=auto|1|0,1; GPU 0 only with no openEMS / fe_sim / fea_gpu process, use < 20 %, >= 6 GiB VRAM
  free), keeps the best score with ties by run index. A repath timing had leaked into solution.json stats
  (repath_seconds): now repath_time_s, moved to the timing sidecar like every *_s.
- Real carrier regenerated 25 Oct with all of it (UART J6, GPS V_BCKP supercap, PPS buffer U10, W 44.4, compact
  MDI bus; route_pcb: repath, bus_space, via_pad_gap 0.25 + DRU 'fab: via to SMD pad' + via_pad_check gate,
  decap_first, two GPUs, DRC-checked candidate choice, stitch-via pour-split repair, canonical final fill):
  board sha256 d8937a8d..., DRC 0 / 0 / 0, 0 vias under 0.25 mm from any SMD pad (was 169 vias, 138 of them at
  their own net's pad), identical bytes with GPUROUTE_DEVICES=auto (GPU 1 + 0) and =1.

| carrier, kept run (route_pcb) | segments | vias | router length | right angles | jogs (tiny) | acute | stairs (segments) | via-pad < 0.25 | sign-off FAIL / WARN |
|---|---|---|---|---|---|---|---|---|---|
| before (66db577a, 25 Oct 05:34) | 1029 | 206 | 1461.5 mm | 144 | 203 (174) | 17 | 19 (258) | 169 | 8 / 49 |
| after (d8937a8d; board 3 mm wider, +7 parts, compact MDI) | 910 | 215 | 1610.8 mm | 3 | 32 (8) | 21 | 7 (49) | 0 | 4 / 45 |
Length is not comparable 1:1 (new parts and nets, wider board). gpuroute wall for the 3 best-of-N runs: 1105 s on
GPU 1 alone, 666 s on GPU 1 + 0 (1.66 x); whole route_pcb 19.3 -> 12.0 min.

## 26 Oct 2026: hand-routing loop (owner: "keep improving the GPU route algorithm until the finished product looks like it was made by hand routing")
Bench: `tools/bench_hand.py TAG [--drc]` routes carrier26 (the 25 Oct real stage-2 board, new fixture), carrier25,
carrier24 and carrier_phys with route_pcb's settings on the free GPUs and scores the tells in one penalty (lower =
more hand-like; weights in the tool's docstring), KiCad DRC as new errors vs an empty-solution import; results in
tests/metrics/hand_TAG.json. `route_quality.py` gained a hairpin count; `kicad/kicad_run.py` retries KiCad children
that die on a signal (the test_fanout zone-fill segfault); `gpuroute/devices.py` = the GPU auto-selection.

| iteration | change | carrier26 | carrier25 | carrier24 | total (3 converging boards) |
|---|---|---|---|---|---|
| it0 | master 468f237 | 410.2 | 249.8 | 654.4 | 1314.4 |
| it1 | repath bans hairpin / hop via sites, accepts on cost + lambda x defects | 410.2 | 278.9 | 665.7 | 1354.8 |
| it2 | + acceptance per defect kind, 25 box rounds, bus spacing on edge gaps / spread-between-ends | 405.2 | 273.9 | 649.6 | 1328.7 |
| it3 | `via_head=1` (heading carried through vias in both direction-aware kernels) | 378.6 | 274.5 | 359.4 | 1012.5 |
| it4 | via_head + the 25 Oct repath acceptance, no bans (defaults) | **378.6** | **252.9** | **353.3** | **984.8** |
it4 vs it0: hairpins 5 / 9 / 4 -> 0 / 0 / 0; carrier24 right angles 62 -> 3, stair segments 169 -> 59, tiny jogs
69 -> 12, vias 142 -> 134; carrier26 hops 12 -> 10, worst bus spread 1.15 -> 0.62 mm; length within +-0.2 %;
carrier25 trades its hairpins for stair segments (17 -> 40). carrier_phys does not converge at any of 5 hist values
before or after (negotiation: 4-5 nets stuck at pres_max): open.
Dropped: the whole-board negotiated polish (`neg_polish`, off): converges on carrier26 but +15 % length; repath
bans / per-kind acceptance (`repath_ban`, `repath_accept='kinds'`, off): no gain.
`via_head`: CPU gr_search_dir / GPU relax_tile_dir: a via keeps the arriving heading (state d -> d; the free state 8
only from free states), so the next step pays b45 / b90 from it and a turn >= 135 degrees is impossible; no new
states (the GPU tile's shared memory stays ns x 9). parity_dir with via_head: 0 failures (tests/run_tests.sh
parity_dir_vhead); determinism, devices (byte-identical on both GPUs, now with via_head) and owner_case pass.

it5 (26 Oct, real carrier): master d59dfe4 + via_head regenerated on a scratch copy, then installed:
real board d8937a8d -> 840f5336 (twice the same bytes; DRC 0/0/0; via-to-pad gate 0). Board-level hand-routing
penalty (same weights, from the KiCad file) 302.4 -> 269.8: hairpins 5 -> 0, short hops 12 -> 10, worst bus spread
1.15 -> 0.62 mm, signal vias 119 -> 111, length 1610.8 -> 1605.0 mm; worse: staircase segments 49 -> 56, z-jogs 22 -> 24.
Fixes on the way: (1) return vias (physroute.add_return_vias) now try rings out to return_via_max (1.0 mm) when none
within return_via_gap (0.5) has room (a far return via beats none; `far` count in the log); the carrier's PPS via at
(177.70, 105.00) still has none within 1 mm (F.Cu bus above, U10 below: every ring cell blocked by routed copper) -
sign-off S7 'fast nets' FAIL (the old board had one at 0.65 mm = WARN): needs a route-time return-via site
reservation (open). (2) physics sidecar `via_pad_exempt` [{pos, min_gap, reason}]: owner-approved vias (the carrier's
two GPS fence vias in the can, 0.240 / 0.244 mm) are listed by sign-off / route_quality as approved exemptions
instead of failures; one position, one floor each. (3) route_pcb's canonical fill moved to a child process: in the
routing process two load-fill-save rounds were not a fixed point (two identical routes, digest b43dbe6e, saved
different fills: d0ed620f vs 1979b859); a fresh process reaches it in one round. (4) bench_hand --save-ckpt /
--resume-from (post-route experiments from the smoothed routes); BusSpacer counts why a shift is impossible.
