# gpuroute status

Updated 23 Oct 2026. Fixture: `tests/carrier` = adsb-receiver hw/carrier, stage 2 (route_pcb.py `--no-route`, 23 Oct
19:16) with the netclasses re-applied (`apply_netclasses.py`, see "Fixture notes"). Routed on F.Cu/B.Cu, In1/In2 planes.
Net `GND` (mounting holes MH1-3, see notes) is skipped with `--skip-net GND`.

## Milestones
| | state | result on the carrier |
|---|---|---|
| M0 export/import | done | round trip nm-exact (40 tracks, 13 vias); copper renders match KiCad SVG on all 4 layers (0 px beyond 1 px of an edge) |
| M1 CPU reference | done | 100 % of routable islands, 0 conflicts, **0 new KiCad DRC errors/warnings** |
| M2 CUDA | done | CPU/GPU parity exact (450+ jobs, cost diff < 1e-6); GPU route 6-8 s vs CPU A* 112 s vs Freerouting 264 s |
| M3 tuning/clean-up | open | |

## Numbers (carrier, 50 nets / 270 islands to connect)
| router | machine | route time | wall | unconnected (KiCad) | new DRC errors | tracks / vias |
|---|---|---|---|---|---|---|
| Freerouting 2.5.0 `-mp 100` | trogdor, 8 threads | 257 s | 264 s | 81 | 62 (26 clearance, 21 track width, 9 hole clearance, ...) | 536 / 63 |
| gpuroute CPU, Dijkstra (M1) | trogdor, 1 thread | 251-326 s | | 3 * | 0 | 1628 / 146 |
| gpuroute CPU, A* | claudette, 1 or 8 threads | 112 s | 115 s | 3 * | 0 | 3124 / 152 |
| gpuroute GPU | claudette RTX 5060 Ti | 6.3-8.5 s | ~10 s | 3 * | 0 | 1483 / 154 |

\* the 3 are not routable by design: D4.2 (the locked GPS_RF stub runs over the D4.2 GND pad, pre-route defect) and
the skipped `GND` mounting-hole net (2 connections).
"new DRC errors" = violations not present on the unrouted board (`kicad/drc_diff.py`); the fixture itself has 285 DRC
items before routing (pre-routes, footprints, silkscreen).

GPU time split (route 6.2 s): search 3.9 s (GPU sweeps 2.3, host job prep 1.2, setup 0.2, paths 0.1), stamping 0.9 s,
rest Python (conflicts, tree bookkeeping). CPU 8 threads = 1 thread because Gauss-Seidel PathFinder gives one search
at a time except for plane fan-out rounds.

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

## Next (M3)
Clean-up pass (octilinear smoothing, detour removal), lower Python overhead, in-tile directional sweeps on the GPU,
diff pairs (M4), more boards.
