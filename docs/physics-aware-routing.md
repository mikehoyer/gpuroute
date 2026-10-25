# Physics-aware routing for gpuroute (design, rev 0, 24 Oct 2026)

Owner's brief: "board routing and layout should be a solved problem ... take into account trace current and speed,
thermal considerations and manufacturing constraints."

gpuroute today is a geometric router: it meets clearances and widths taken from KiCad netclasses and custom rules,
and its costs are length, vias, bends and congestion. Nothing in it knows how much current a net carries, how fast its
edges are, where heat goes or what the fab can build beyond min width/space. This document defines what "physics
aware" means for gpuroute, the requirements (with the source of every number), the architecture, and the milestones.
Status per item is in the table at the end (section 6) and is kept current with the code.

Requirements source: the owner's distilled guide skills, `pcb-design-guides` (Sierra Circuits guides, keys as in that
skill: HP = High-Power PCB Design Guide, HS = High-Speed PCB Design Guide, VIA = PCB Via Design Guide, CI = Controlled
Impedance Design Guide, SI = Signal Integrity eBook, CT = Clearance and Tolerance Handbook, DFM, DFA, TS, KC, EMI) and
`rf-pcb-layout` (vendor app notes; takes precedence on RF nets). Tags as in the skill: [derived] = arithmetic from cited
numbers, [unsourced] = engineering judgement that no guide states, [owner] = the owner's standing decision.

## 1. Requirements

### 1.1 Current (power integrity)
| id | requirement | value | source |
|---|---|---|---|
| C1 | Every net may carry a design current I (A) and an allowed temperature rise dT (C) | dT default 10 C (high reliability); 20 C industrial; 30 C only with cooling | HP p.8, p.11 |
| C2 | Trace width from current: IPC-2152 governs; IPC-2221 relation I = k dT^0.44 A^0.725 (A in mil^2, width = A / thickness) is the conservative fallback. IPC-2152 finds inner ~= outer, so k = 0.048 on every layer by default; k = 0.024 inner as the worst case (option) | 1 oz outer at dT 10: 0.5 A 0.12 mm, 1 A 0.30, 2 A 0.78, 3 A 1.37 | TS p.22-23; HP p.13-14; DFM p.47; IPC p.42-44 |
| C3 | Derate the current 20-30 % (design current = I x derate) | derate 1.2 default | HP p.8 |
| C4 | Use the finished copper thickness of the layer (stack-up) | outer 35 um, inner 15.2 um on JLC04161H-7628 | owner (stack-up), DFM p.73 |
| C5 | Neck-down below the current width only where a pad forces it, short, at the pad; constant width through pad entries | neck <= 1.0 mm from the pad [unsourced length]; teardrops | HP p.18, p.49 |
| C6 | Via current: <= 1 A per 0.3 mm via (20 um barrel, dT 20); >= 4 identical vias per high-current transition, never one; arrays for > 5 A; vias >= 2x drill apart | via ampacity = 0.024 dT^0.44 A_barrel^0.725 at dT 20 [derived] | VIA p.40; HP p.19-20, p.70, p.84-85 |
| C7 | IR drop <= 1-2 % of every main rail | 2 % FAIL, 1 % WARN | HP p.14, p.75 |
| C8 | Conservative current density, no hot spots | local J above the IPC density of the net's own required width by > 20 % outside necks = WARN [derived] | HP p.14-15 |
| C9 | Hot loop of a switching converter: input cap within 2-5 mm of the switch, no via in the power loop, loop area minimal | cap-switch distance <= 5 mm; loop area reported | HP p.44-46, p.70, p.85 |
| C10 | Power pads and thermal pads connected solid (no spokes); spokes on small signal pads | | HP p.49; DFA p.34-35; VIA p.27 |

### 1.2 Speed / signal integrity
| id | requirement | value | source |
|---|---|---|---|
| S1 | A net is high speed when Fm = 0.5/tr > 50 MHz; controlled impedance once length >= lambda_m/12 (~28 mm per ns of tr on FR-4 microstrip) | | HS p.11-13 |
| S2 | Impedance from a 2-D field solve on the real stack (mask, thickness), never closed forms; fab +-10 %, interface +-15 % | owner: build to drawn geometry, so the width must be right | CI p.15-16, p.53-56; HS p.44-45; owner |
| S3 | Pairs: same layer, constant gap, symmetric, same via count on P and N, nothing between them | | HS p.33-34, p.90-91; CI p.31-33 |
| S4 | Spacing: >= 5W pair to pair, >= 0.76 mm pair to other signals, >= 1.27 mm to clocks; single-ended 3W centre-centre (2W edge gap) minimum; 3W pairs only at documented bottlenecks | | HS p.34, p.89; CI p.31-32; SI p.16 |
| S5 | Skew: tightest of datasheet, 0.127 mm, 0.2 tr; compensate within 15 mm of the cause | | SI p.19; HS p.42; CI p.34-35 |
| S6 | Never route over a split/slot/void; reference plane >= 3W beyond each side of the trace; fast nets not along plane or board edges | | HS p.35, p.37; CI p.33, p.35; SI p.8-9 |
| S7 | Every signal via that changes reference plane gets a GND via within 0.5 mm (1.0 mm absolute); pairs two, symmetric, outside the pair. Interpretation here: pad edge to pad edge [unsourced: a centre distance of 0.5 mm cannot fit two 0.6 mm vias] | | VIA p.51, p.55; HS p.39, p.99; EMI p.51-52 |
| S8 | Vias at the source or load, not mid-line; stubs < lambda/4 | | SI p.9; HS p.16; VIA p.49 |
| S9 | Keep sensitive copper >= 3W from a switch node, over unbroken GND | | HP p.70-71, p.85; EMI p.46 |
| S10 | RF nets: rf-pcb-layout rules (no vias in the line, bends > 3W radius or mitred, fences <= 2-3 mm, no test points) | | rf-pcb-layout 2-5 |

### 1.3 Thermal
| id | requirement | value | source |
|---|---|---|---|
| T1 | Parts may carry a power dissipation P (W); heat spreads in copper (~400 W/mK) not FR-4 (0.3-0.4) | | HP p.49, p.56 |
| T2 | Exposed-pad parts: thermal vias in the pad, 0.2-0.4 mm drill at 0.8-1.2 mm pitch, landing on plane copper; QFN 1 W -> 4x4, 2 W buck -> 3x3 into a large pour; datasheet pattern first | | VIA p.25-29; HP p.41, p.50-52 |
| T3 | Board temperature: standard FR-4 <= 100-110 C continuous; Tg >= board temperature + 20-25 C; owner orders high-Tg (Tg >= 170) | limit = Tg - 25 C = 145 C for high-Tg, 105 C standard | HP p.11, p.21-22; owner |
| T4 | Junction: RthJC chain at worst-case ambient with >= 20 % margin | | HP p.57, p.74 |
| T5 | Spread power parts; sensitive parts away from heat | placement-level, reported only | HP p.44, p.56 |

### 1.4 Manufacturing (JLC, IPC Class 2, owner decisions)
| id | requirement | value | source |
|---|---|---|---|
| M1 | Min track/space 1 oz outer 0.15 mm (0.127 floor at fine-pitch necks); 0.5 oz inner 0.10 | | CT p.7, p.15; DFM p.51; TS p.6 |
| M2 | Via 0.3/0.6 (ring 0.15), PTH ring >= 0.25, aspect <= 8:1 (10:1 max) | | owner; VIA p.31-32; DFM p.39-45 |
| M3 | Hole to other-net copper 0.25 (0.20 floor); hole to hole 0.25 (0.20); via pad to SMD pad 0.25 (0.18) | | CT p.21-23; DFM p.18, p.79 |
| M4 | Copper to edge: outer 0.30, inner 0.40; pours 0.50 | | CT p.8-9; KC p.75 |
| M5 | No acid traps (acute angles), slivers, stubs, dangling copper, starved thermals | | DFM p.8, p.55, p.66, p.85-86 |
| M6 | Teardrops on | | KC p.51 |
| M7 | Mask expansion 0.05 mm per side, dam >= 0.10 mm (else a deliberate gang opening) | | CT p.17-20; DFM p.60-66 |
| M8 | Via-in-pad only as IPC-4761 Type VII, except thermal pads; never an open via in an SMD pad | | VIA p.15-17; DFM p.29-30, p.65 |
| M9 | Copper balance across the stack; no numeric target in any guide | imbalance reported; > 25 points across the centre = WARN [unsourced] | TS p.15-16; SU p.23 |

## 2. Architecture

```
KiCad board ── kicad/export.py ──► problem.json ─────────────┐
   netclasses, rules, stack-up       + physics section          │
   sidecar <board>.physics.json ─►   (per-net I / dT / kind /   ▼
   inference (names, classes)         Z / pair / skew; parts P;  gpuroute.physics.prepare(problem)
                                      loops; stack-up)            ├ widths from current (C2-C4), neck widths (C5)
                                                                   ├ impedance widths from the field solver (S2)
                                                                   ├ crosstalk spacing as clearance (S4)
                                                                   └ cost profiles (per-net static cost fields)
                                                                       ▼
                                             Router (unchanged search kernels; cost profile = extra history
                                             layer per (net, width variant), CPU pointers / GPU hist_off)
                                                                       ▼
                                             gpuroute.physroute: post-route passes on the solution
                                             (exact geometry legality): current via arrays (C6),
                                             GND return vias (S7)
                                                                       ▼
                       solution.json ── import ──► KiCad board ── export --fill ──► problem.json (as built)
                                                                       ▼
                                             gpuroute.signoff: one table of every check (C/S/T/M),
                                             raster + sheet-network solves (IR drop, current density,
                                             thermal) on the GPU (csrc/gpu_sheet.cu) or numpy, impedance
                                             by a 2-D Laplace field solve (gpuroute.fieldsolve)
```

### 2.1 Constraint format (`problem.json` -> `physics`)
```
"physics": {
  "version": 1,
  "stackup": {"source": "kicad|default", "board_t": 1.6, "plating_um": 20,
              "layers": [{"name": "F.Cu", "t_cu": 0.035}, ...],
              "dielectrics": [{"above": "F.Cu", "below": "In1.Cu", "h": 0.2104, "er": 4.4}, ...],
              "mask": {"t": 0.015, "er": 3.8}},
  "defaults": {"max_dt_c": 10, "current_derate": 1.2, "ambient_c": 25, "neck_max_mm": 1.0, "via_dt_c": 20,
               "max_drop_pct": 2.0, "tg_c": 170, ...},
  "nets": {"/+5V": {"kind": "power", "current_a": 3.0, "voltage_v": 5.0, "max_dt_c": 10,
                    "ir": {"source": ["R20.2"], "sinks": {"U2": 2.5, "U3": 0.4}}, "src": "sidecar"},
           "/ETH0_P": {"kind": "diff", "zdiff": 100, "pair": "/ETH0_N", "skew_group": "ETH0", "max_skew_mm": 0.127},
           "/PPS": {"kind": "fast", "rise_ns": 5}, ...},
  "parts": {"U9": {"power_w": 0.8, "ep": "9", "tj_max_c": 150}},
  "loops": [{"name": "flyback primary", "pads": ["C28.1", "T2.1", "T2.3", "U9.9", "C28.2"], "cap": "C28", "switch": "U9"}]
}
```
Kinds: `power`, `ground`, `switch` (switch node: aggressor), `rf`, `diff`, `fast` (single-ended, tr given), `signal`.
Precedence when export fills it: inferred < netclass-derived < sidecar (`<board>.physics.json`, same structure, net
keys may be fnmatch patterns). Inference: plane nets named GND* -> ground; netclass Power/PoE or names +5V, +3V3,
VBUS* -> power with voltage from the name; netclass Switch -> switch; RF<z> -> rf with z0; Diff<z> / Line<z> -> diff
with zdiff and the _P/_N partner. Currents are never invented: a power net without `current_a` is reported as
unannotated.

### 2.2 Router integration
- `physics.prepare` runs inside route.py when the problem has a `physics` section (`--param physics=0` disables;
  problems without the section route exactly as before, bit for bit).
- Width: `track_width = max(netclass width, IPC width(I x derate, dT, t_cu of the thinnest routable layer))`.
- Neck: the neck-down variant stays at the board minimum (fine-pitch access), but for current nets it costs
  `neck_far_cost` extra per mm beyond `neck_max_mm` from the net's own pads (cost profile on the neck state).
- Cost profiles: an extra float field per (profile, routable layer) added to the history term of the step cost
  (len x factor x (1 + hist + extra) x (1 + pres x cnt)). Profile 0 is empty and aliases the plain history, so nets
  without physics costs search exactly as before. GPU: the history buffer holds all profiles and each job's state
  points at its profile (`hist_off`); no kernel change. Fields:
  - reference margin (S6): for fast / diff / rf nets, cells where the reference plane under the layer does not extend
    `3W + W/2` beyond the centre line pay `ref_cost`; cells over no plane pay `ref_void_cost`. The plane raster is the
    plane zones minus other-net antipads (holes + zone clearance) and no-pour areas; board-edge pull-back is included,
    so the edge rule falls out of the same field.
  - switch-node keep-away (S9): sensitive nets (signal, fast, rf, diff) pay `sw_cost` within `3W_sw` of switch-node
    copper (pads and fixed copper of `switch` nets).
  - neck limit (C5): the neck-down variant of a current net pays `neck_far_cost` beyond `neck_max_mm` of its pads.
  - hot-part copper (T1): every net pays `hot_cost` within `hot_keep_mm` (3 mm) of the pads of parts dissipating
    >= `hot_min_w` (0.5 W into the board), so their spreading pours stay whole.
- Crosstalk (S4): a soft field around fixed pair / RF copper (0.76 mm) for other nets. Optional (`xtalk_edge_w`, off
  by default): fast single-ended nets get a hard edge gap of x W to other signal tracks / vias in the routed-copper
  clearance matrix (not the pad matrix, so fine-pitch pins stay reachable). With 2W the carrier did not converge.
- Post-route (`physroute`): exact-geometry legality (clearance matrix, pad local clearances, holes, edge, rule areas)
  against all fixed and routed copper; candidates on rings around each via; deterministic order.
  - current vias (C6): physics.prepare gives a current net's via the footprint of a k x k array of
    n = max(4 if I >= 1 A, ceil(I_design / I_via)) vias at pitch max(2 drill, drill + hole-to-hole), so the negotiation
    reserves the room; expand_via_arrays replaces each routed via by the array (grid links + one centre stub on both
    outer layers). A post-route search (add_current_vias) tops up any transition still short. (A post-route-only
    array found room for none of the carrier's 5 short transitions.)
  - return vias (S7): each reference-changing signal via gets a GND via whose pad edge is within 0.5 mm (1.0 max);
    two for a pair's vias, outside the pair; reports the vias that cannot get one.

### 2.3 Sign-off (`python3 -m gpuroute.signoff problem.json [solution.json]`)
Works on any problem.json; on an as-built board export (`kicad/export.py --fill`) it sees the real zone fills.
Rasterises copper per layer (supersampled area fractions), then:
- Current: segment widths vs IPC (necks allowed only at pads), via arrays vs current (solved currents when an IR
  model exists), pad entry, IR drop, current density (sheet solve), thermal reliefs on power pads.
- SI: impedance of each controlled net from the field solver at the as-built width / gap, pair gap, P/N via count,
  skew, reference continuity (plane margin along every segment), return vias, crosstalk parallelism, edge distance,
  switch-node proximity.
- Thermal: steady-state multilayer conduction (copper sheets + FR-4, vias, convection both sides) with the parts'
  power; part and board maxima vs Tg rule; thermal vias in exposed pads.
- DFM: min width / space, annular rings, drill-to-copper, hole-to-hole, edge clearance, acid traps, slivers in fills,
  floating copper, teardrops, mask dams, via-in-pad, copper balance.
Output: Markdown table (check, scope, value, limit, status, source) + JSON; `tools/physics_bench.py` appends board
metrics to `tests/metrics/signoff_history.jsonl`.

### 2.4 Solvers
- Sheet network: unknown per (layer, cell); in-plane conductances between neighbours, vertical conductances
  (vias, dielectric), diagonal terms (convection, Dirichlet by inactive neighbours); Jacobi-preconditioned CG.
  GPU (HIP/CUDA, `csrc/gpu_sheet.cu`, separate library so the router's kernels are untouched), numpy reference,
  scipy direct solve in the tests.
- Field solver: quasi-static 2-D Laplace on a uniform grid (ground plane, dielectric, conductor of finite thickness,
  conformal mask, optional coplanar ground), capacitance from the field energy with and without dielectric:
  Z0 = 1 / (c sqrt(C C_air)); odd / even modes for pairs. Validated against the owner's solve in
  `sim/carrier/out/impedance.json` (GCPW 50.2, 100 ohm pair 99.4, 90 ohm pair 89.2) and Hammerstad-Jensen.

## 3. Out of scope for now (designed, not built)
- True coupled diff-pair routing (pair centre-line search with offset P/N), serpentine length tuning. The carrier's
  pairs are hand pre-routes; the sign-off checks them.
- Hot-loop area minimisation inside the router (the loop is fixed by placement; the sign-off reports it).
- Thermal-via generation in exposed pads (footprint matter; reported).
- Silk and paste checks (no silk / paste geometry in problem.json).
- IPC-2152 chart model with modifiers (no chart data in the guides; the 2221 relation with outer k on all layers is
  used, per C2).

## 4. Milestones
| | content |
|---|---|
| P1 | constraint format, IPC calculators, export of stack-up / fills / mask / sidecar, inference |
| P2 | sheet solver (numpy + GPU, parity), raster, field solver (validated) |
| P3 | sign-off checker (current, SI, thermal, DFM) + report, regression bench |
| P4 | router: current widths + neck limits, cost profiles (reference margin, switch keep-away), crosstalk spacing |
| P5 | post-route passes: current via arrays, GND return vias |
| P6 | coupled diff pairs, length tuning, hot-loop-aware placement feedback (not started) |

## 5. Determinism and compatibility
Every new pass iterates sorted lists; the solvers are deterministic for a given backend (CG reductions on the GPU are
order-fixed per launch configuration; results are compared with a tolerance, never byte-wise). A problem.json
without `physics` takes none of the new code paths in the router.

## 6. Status (24 Oct 2026, branch `physics`)

| id | item | state | where |
|---|---|---|---|
| P1 | physics section, sidecar, inference, stack-up from the board file, fills / mask export | done | physics.py, kicad/export.py |
| P1 | IPC-2221 widths (2152 inner = outer), via ampacity, IPC-2221B table | done, tested against the skill's tables | ipc.py, tests/test_fieldsolve.py |
| P2 | sheet solver numpy + HIP/CUDA (separate library), scipy reference | done; HIP tested (6 networks, err <= 1e-12, repeatable); CUDA builds from the same source, not run (claudette) | sheet.py, csrc/gpu_sheet.cu, tests/test_sheet.py |
| P2 | 2-D field solver | done; within 1.0 % of the owner's carrier solve, 1.6 % of Hammerstad-Jensen | fieldsolve.py |
| P3 | sign-off (current, SI, thermal, DFM), Markdown + JSON | done | signoff.py, tests/test_physics.py |
| P3 | regression bench + history | done (carrier copy, ant-fe, gps-ant, fe-lna) | tools/physics_bench.py, tests/metrics/signoff_history.jsonl |
| P4 | current widths in the router | done | physics.prepare |
| P4 | neck limit (C5) | soft: neck_far_cost beyond 1 mm of own pads; the carrier still necks +5V over ~13 mm (the 1.68 mm IPC width does not fit the DF40 area) | physroute.build_profiles |
| P4 | cost profiles: reference margin (S6), switch keep-away (S9), pair keep-away (S4) | done; CPU/GPU parity 0 failures with profiles | router.py (hist_layer, _hist_buf), gpu.py (hist_off) |
| P4 | hard crosstalk spacing (S4) | implemented, OFF by default: as a board-wide hard rule it stops the carrier's negotiation converging | physics.prepare (xtalk_edge_w) |
| P5 | via arrays for current (C6) | done: footprint reserved in the negotiation, expanded post-route | physics.prepare, physroute.expand_via_arrays |
| P5 | GND return vias (S7) | done (exact legality); carrier: 41 added, 29 of 80 vias still without one within 0.5 mm | physroute.add_return_vias |
| P6 | coupled diff-pair routing, length tuning | not started (the carrier's pairs are pre-routes; the sign-off checks them) | |
| P4 | thermal: hot-part copper term (T1) | done: every net pays hot_cost within 3 mm of parts >= 0.5 W (keeps their pours whole; carrier BR1 167 -> 154 C) | physroute.build_profiles |
| P6 | thermal feedback from the solve into routing / pours, thermal-via generation | not started (reported only) | |
| P6 | hot-loop area minimisation | not started (placement; reported) | |
| - | silk / paste checks; IPC-2152 chart model with modifiers; CUDA run of gpu_sheet | not done | |

Carrier result (same board, route_pcb settings, hist_inc 3.5, HIP): see STATUS.md "physics".
