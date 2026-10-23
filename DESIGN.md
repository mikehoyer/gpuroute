# gpuroute — GPU PCB autorouter for KiCad (design, rev 0, 23 Oct 2026)

Goal: route KiCad boards faster than Freerouting with equal or better DRC results, on an NVIDIA GPU (claudette,
RTX 5060 Ti sm_120, CUDA 13.4), with no network code at all. First target: hw/carrier in ~/projects/adsb-receiver
(71 nets, 4 layers, 0.4 mm DF40 fan-out, isolation rule areas, pre-routed controlled-impedance pairs).
Benchmark: Freerouting 2.5.0 on the same input (completion, KiCad DRC violations, wall time).

## Split across machines
```
trogdor (KiCad 7 pcbnew)                         claudette (CUDA)
  export.py  board -> problem.json  ──rsync──►  gpuroute  problem.json -> solution.json
  import.py  solution.json -> board ◄──rsync──
  DRC (KiCad, with the board's .kicad_dru)
```
No KiCad on claudette (no sudo there); the problem file carries everything the router needs.

## problem.json
- outline polygon; copper layers with type (signal / plane); which layers are routable
- rules: per-netclass track width and clearance, via diameter/drill, copper-edge clearance, hole clearance
- pads: net, layers (SMD layer or all for THT), shape as polygon (rect/roundrect/circle/oval approximated), hole
- obstacles: rule areas (no tracks/vias), locked tracks and vias (fixed, part of their nets), board edge
- planes: nets that own a plane on an inner layer (pads of those nets connect by a short stub + via, not by routing)
- nets to route: pad lists (locked copper counts as already-connected islands)

## Router core (claudette)
1. Rasterise every routable layer at pitch g (default 0.05 mm): per layer, a static obstacle map labelled with the
   owning net (pads, locked copper, keepouts = net -1, outline). Euclidean distance transform per layer gives, for
   every cell, the distance to the nearest copper of *another* net — a track of half-width w/2 and clearance c may
   use a cell only if that distance >= w/2 + c (+ g/2 margin). Done once on the GPU (jump-flooding EDT).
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
7. Diff pairs (stage 2): route the pair centre on a grid inflated by the pair's width + gap, then offset — the same
   construction as the hand pre-routes in adsb-receiver/hw/carrier/tools/route_pcb.py.

## Implementation
C++17/CUDA 13 core (librgpu.so) with a C ABI; Python 3 driver (numpy only) for I/O, decomposition and
orchestration via ctypes. CPU reference implementation of every kernel for parity tests (same spirit as the openEMS
GPU port: the GPU result must match the CPU reference on small cases).

## Milestones
- M0 export/import round trip on the carrier (no routing): problem.json renders back identically
- M1 CPU reference router (Python/numpy, slow) completes the carrier; KiCad DRC counted
- M2 CUDA kernels (EDT, batched wavefront search) with CPU parity; speed vs M1 and vs Freerouting
- M3 PathFinder tuning, plane fan-out, clean-up pass; DRC parity or better than Freerouting
- M4 diff pairs; more boards (hw/ant-fe, hw/fe-lna) as regression cases

## Hygiene
No network access in code (no telemetry, no update checks). Heavy jobs: at most 8 workers / threads (owner rule).
claudette: source in ~/gpuroute (home volume nearly full), build + data in /var/tmp/gpuroute.
