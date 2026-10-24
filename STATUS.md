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
