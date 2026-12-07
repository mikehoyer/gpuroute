# Placement and fanout for gpuroute

Motivation: alongside autorouting, `gpuroute` provides two rule-driven layout capabilities:

1. **Component placement**: rule-based side assignment, routing channels sized from a GPU global-routing demand
   map, decoupling caps at their pins, functional grouping, thermal spacing, DFA clearances (part-to-part, edge,
   fiducials, tooling, orientation) and keep-outs. Built as a **checker** (also part of the sign-off) and a
   **congestion-aware placer**.
2. **Fanout / escape routing**: dog-bones, via-in-pad and plane vias by footprint pitch and type (BGA, QFN / QFP,
   fine-pitch connectors such as the CM4's 0.4 mm DF40, 0402 / 0201 passives), via class by pitch, fab capability
   and cost, escape layer and order to minimise crossings, quadrant direction for BGAs, via / ring / neck rules.

The rules are **data**: `gpuroute/rules/placement.json` and `gpuroute/rules/fanout.json`. The code reads every value
through `rules.load(area).v(key)` and cites `R.cite(key)` (rule id + source) in its reports. The tables below are
generated from those files by `tools/rules_doc.py` (do not edit inside the marked blocks; edit the JSON and rerun).
Tags: **default** = project default fab/assembly policy;
**standard** = standard IPC / DFM / DFA / SI engineering rule; **derived** = derived directly from geometry or physics;
**heuristic** = engineering judgement or implementation parameter.

## 1. Standards and rule precedence

Rules follow a simple precedence order: (1) explicit user `--rules-override` JSON; (2) selected fab profile (`jlc_std`,
`jlc_bga`, `jlc_vip`); (3) project defaults aligned with standard IPC guidelines (`IPC-2221B`, `IPC-4761`,
`IPC-7095E`, `IPC-7351B`) and standard 4-layer fabrication/assembly tolerances. Where competing engineering tradeoffs
exist, the rationale is summarized in section 3.

## 2. Rules

### 2.1 Placement (`gpuroute/rules/placement.json`)

Side assignment
<!-- rules:placement:side -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-SIDE-1 | Prefer a single-sided SMT build (one reflow); every flip costs assembly time |  | any board | DFA assembly rule | standard |
| PL-SIDE-2 | Small passives (chip <= 1206) and small discretes (SOD / SOT-23 class) may go on the bottom of a double-sided board | chip_small, discrete_small | double-sided boards | DFA double-sided reflow | standard |
| PL-SIDE-3 | Top only: through-hole, hand-soldered, reflow-sensitive, connectors, heat-sinked parts, and parts taller than the bottom height limit | tht, hand_solder, reflow_sensitive, connector, heatsink | double-sided boards | DFA assembly rule | standard |
| PL-SIDE-4 | Bottom-side part height limit (parts hang through the second reflow; probe / fixture clearance) | 4 mm | bottom-side parts | DFA reflow / fixture clearance | heuristic |
| PL-SIDE-5 | Nothing heavy on the side that sees the second reflow upside down (the first-pass side, normally the bottom): mass / total pad contact area <= 30 g/in2 (0.0465 g/mm2) warn, 200 g/in2 (0.31 g/mm2) fail | warn_g_per_mm2 0.0465, fail_g_per_mm2 0.31 g/mm2 | bottom-side parts of a double-sided reflow board | DFA reflow gravity limit | standard |
| PL-SIDE-6 | Interpretation of "second reflow side": the side reflowed first (bottom) goes through the second reflow hanging upside down; the heavy parts go on the side reflowed last (top) | B | double-sided reflow | DFA double-sided reflow | standard |
| PL-SIDE-7 | Never a BGA directly opposite another BGA; no leadless parts (BGA / QFN / LGA) mirrored top and bottom at the same XY (X-ray, rework, reliability) |  | double-sided boards | IPC-7095E / DFA rework | standard |
| PL-SIDE-8 | Under a top-side BGA only small passives (decoupling caps, chip <= 0603) on the bottom, lands >= 0.33 mm apart, no open vias between them | classes chip_small, max_chip 0603, land_gap 0.33 mm | bottom parts inside a top BGA courtyard | BGA assembly rule | standard |
| PL-SIDE-9 | Under a top-side heat-sinked or hot part: no bottom parts inside its courtyard unless declared (heat sink back-plate / clip, hot spot) |  | bottom parts under heat-sinked / hot top parts | IPC-7095E / thermal clearance | standard |
| PL-SIDE-10 | Any bottom-side SMD part requires double-sided assembly (rails and fiducials mandatory); single-sided economic assembly only supports top-side SMD |  | JLC-assembled boards | fab assembly capability | standard |
<!-- /rules -->

Part-to-part spacing and routing channels
<!-- rules:placement:space -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-SPACE-1 | Courtyards never overlap on the same side | 0 mm | all parts | IPC-7351B courtyard rule | default |
| PL-SPACE-2 | Courtyard excess around the part: 0.25 mm (0.15 below 0603); connectors, crystals, cans 0.5 mm + mating space; BGA 1.0 mm | default 0.25, small 0.15, conn 0.5, bga 1 mm | part spacing (courtyard to courtyard when the library courtyard is tighter) | IPC-7351B level B | default |
| PL-SPACE-3 | Chip-to-chip minimum spacing (pad end to pad end, side by side): 0402-0402 0.30 / 0.46 / 0.25 mm (nominal / relaxed / dense); larger parts per the spacing table | 0201 0.25, 0402 0.3, 0603 0.38, 0805 0.51, 1206 0.64 mm | chip pairs on one side (A column, larger part decides) | DFA chip spacing | default |
| PL-SPACE-4 | Land to land of adjacent parts >= 0.508 mm; SMD body gap >= height of the taller part for rework (45 degree access) | land 0.508, height_factor 1 mm | adjacent SMD parts (WARN) | DFA rework access | standard |
| PL-SPACE-5 | PTH component hole to hole >= 0.45 mm; vias >= 0.25 mm | 0.45 mm | component PTH holes | fab drill capability | standard |
| PL-SPACE-6 | SMT pad edge to hole wall >= 0.20 mm; pad edge to annular ring >= 0.18; hand soldering 1.27-2.54 mm | hole 0.2, ring 0.18, hand 1.27 mm | SMD pads near THT / NPTH holes | DFA pad-to-hole clearance | default |
| PL-SPACE-7 | Routing channel between parts: width from the routing demand across it, tracks x (w + s) + s, minimum one track |  | placer legalisation | derived (channel capacity = (gap - s) / (w + s)) | derived |
| PL-SPACE-8 | Small parts not right beside large ones in the hot-gas shadow; tall parts not in front of short ones |  | placement review (INFO) | DFA / DFT inspection access | standard |
| PL-SPACE-9 | BGA rework clearance ~2 mm; ICT hold-down 5.08 mm around BGAs and between adjacent BGAs | rework 2, ict 5.08 mm | BGAs (INFO; ICT only if a fixture is planned) | IPC-7095E / DFT rework clearance | standard |
<!-- /rules -->

Board edge
<!-- rules:placement:edge -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-EDGE-1 | Part to board edge: large parts 3.18 mm, small parts 0.64 mm, hand-fitted parts 0.25 mm; more on the secondary side; less only with rails (rails optional unless required by assembly house) | large 3.18, small 0.64, hand 0.25 mm | courtyard to outline | DFA edge clearance | default |
| PL-EDGE-2 | Assembly clearance: component body >= 2.5 mm from the board edge unless breakaway rails (>= 5 mm) are present | 2.5 mm | JLC-assembled boards without rails (WARN) | fab assembly edge clearance | standard |
| PL-EDGE-3 | "Large part" = courtyard area >= 25 mm2 or height >= 3 mm | area 25, height 3 mm2 / mm | edge rule classification | implementation | heuristic |
| PL-EDGE-4 | Edge-launch and panel connectors that overhang the edge are exempt (by design) |  | connectors whose courtyard crosses the outline | mechanical overhang exception | default |
<!-- /rules -->

Fiducials and tooling
<!-- rules:placement:fid -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-FID-1 | Three global fiducials per populated side, near the edges, non-collinear and not symmetric (2 minimum) | 3 | every populated side of an assembled board | DFA fiducial rule | default |
| PL-FID-2 | Fiducial: 1.0 mm bare copper dot, copper / mask keep-out 3 mm, no silk | dot 1, keepout 3 mm | fiducials | DFA fiducial geometry | default |
| PL-FID-3 | Fiducial (with its clearance) >= 3.35 mm from the board edge (5.0 mm for wider rail margins) | jlc 3.35, pcbway 5 mm | fiducials on the board (rails carry their own) | fab panelization rule | standard |
| PL-FID-4 | Two local fiducials, diagonally across each fine-pitch part (pitch < 0.5 mm FAIL; = 0.5 mm INFO) | 0.5 mm | fine-pitch parts | DFA fine-pitch fiducials | default |
| PL-FID-5 | Every part within 101.6 mm of a fiducial | 101.6 mm | large boards | DFA fiducial asymmetry | standard |
<!-- /rules -->
<!-- rules:placement:tool -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-TOOL-1 | Tooling holes (only when a test fixture is planned): 2 NPTH 2.7 mm +- 0.05 on the long diagonal, 3 mm keep-out (or 3 holes >= 1.5 mm for high-precision routing) | d 2.7, keepout 3 mm | fixture-tested boards (INFO) | DFT fixture tooling | default |
<!-- /rules -->

Orientation (wave / reflow)
<!-- rules:placement:orient -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-ORIENT-1 | One orientation per row of like parts; polarised parts all one way; at most two orientations per part family per side | 2 | like parts (same footprint) on one side | DFA orientation uniformity | default |
| PL-ORIENT-2 | Rotations in 90 degree steps only (pick-and-place, AOI, silk) | 90 deg | all parts | DFA 90-degree alignment | default |
| PL-ORIENT-3 | Wave-soldered side: two-terminal SMDs with the body axis perpendicular to the board travel, multi-pin SMT ICs parallel, no small parts in the shadow of large ones |  | only when a wave side is declared | DFA wave-solder orientation | standard |
| PL-ORIENT-4 | Orient parts along the conveyor; keep BGA / large QFN / QFP off the board centre (bow and twist) |  | large leadless parts (INFO) | DFA reflow orientation | standard |
<!-- /rules -->

Decoupling
<!-- rules:placement:decap -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-DECAP-1 | Each IC power pin gets its smallest decoupling cap nearest, millimetres away (not centimetres): cap pad to pin <= 3 mm FAIL beyond 6 mm | warn 3, fail 6 mm | caps between an IC power pin net and GND | SI / EMI decoupling proximity | standard |
| PL-DECAP-2 | Smallest value nearest the pin, larger values farther out (concentric rings) |  | pins with several caps | SI decoupling hierarchy | default |
| PL-DECAP-3 | The cap sits between its GND via and the IC pin; the via at the cap pad, own via per cap (fanout FO-PAS-1 / FO-PAS-2) |  | decoupling caps (fanout places the via) | SI / EMI decoupling topology | default |
| PL-DECAP-4 | A cap may serve up to 3 balls when close; a cap behind a BGA on the bottom (via-in-pad or short dog-bone) is the reference practice | 3 | BGA power balls | BGA backside decoupling | standard |
<!-- /rules -->

Thermal spacing
<!-- rules:placement:therm -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-THERM-1 | Spread power parts (no clusters); temperature-sensitive parts away from heat |  | parts with power (physics sidecar) and sensitive parts | thermal placement rule | standard |
| PL-THERM-2 | Mutual heating: the hot neighbours together must add less than half the part's own temperature rise; a sensitive part must see < 10 C from any hot part. Rise from a plate model: dT(r) = P / (2 pi k t) K0(r / lambda), lambda = sqrt(k t / h), copper of the stack-up, h = 2 x 12 W/m2K | mutual_frac 0.5, sensitive_dt 10 - / C | parts >= place.therm.hot_w (WARN) | derived (thermal spreading distance) | heuristic |
| PL-THERM-3 | Hot part = dissipation into the board >= 0.5 W (same threshold as the router's hot-part term) | 0.5 W | thermal checks | docs/physics-aware-routing.md T1 | derived |
| PL-THERM-4 | Bottom-side SMD body gap >= height of the tallest neighbour (rework) also serves convection; heat-sinked parts top only |  | see PL-SPACE-4, PL-SIDE-3 | thermal / assembly clearance | standard |
<!-- /rules -->

Functional grouping and signal flow
<!-- rules:placement:group -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-GROUP-1 | Floorplan by function, signal flow one way; place the largest BGA / main IC first and build around it |  | placer order, checker INFO | signal-flow floorplanning | standard |
| PL-GROUP-2 | Support parts (passives sharing a non-plane net with exactly one IC) within this distance of that IC's courtyard | 5 mm | resistors, caps, ferrites tied to one IC (WARN) | signal-flow proximity | heuristic |
| PL-GROUP-3 | Devices that talk through a connector within 20 mm of it; no unrelated traces between them; surge / ESD parts at the connector | 20 mm | interface ICs and their connector | connector placement rule | standard |
| PL-GROUP-4 | Signal flow: groups listed in the sidecar flow order appear in that order along the flow axis |  | boards with a declared flow | functional domain partitioning | standard |
<!-- /rules -->

Keep-outs
<!-- rules:placement:keep -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-KEEP-1 | No part inside a rule area that forbids footprints; no part in a declared height zone above its limit (e.g. under a module, under a heat sink) |  | rule areas, sidecar zones | mechanical keep-out / height zone | standard |
| PL-KEEP-2 | Compute module carrier: with a 1.5 mm connector stack height there is 0 mm clearance under the module (no top-side parts in the module outline); 3.0 / 4.0 mm stacks leave 1.5 / 2.5 mm | 1.5 0, 3.0 1.5, 4.0 2.5 mm | CM4 / CM5 module outline (40 x 55 mm, M2.5 at 3.5 mm) | module mechanical envelope | standard |
| PL-KEEP-3 | On-module PCB antenna: >= 10 mm clear around the antenna, no metal or ground copper underneath (cut-out >= 6.5 x 11 mm, ideally 8 x 15 mm) | clear 10 mm | carriers using the module antenna | antenna RF keep-out | standard |
| PL-KEEP-4 | Mounting holes: no parts within the screw head / washer keep-out (head diameter + 0.75 mm, IPC-2221B uncoated hardware) |  | mounting holes | IPC-2221B hardware clearance | default |
| PL-KEEP-5 | Printed antennas: no copper or metal parts in the near-field keep-out on any layer |  | antenna keep-outs | RF antenna near-field keep-out | standard |
<!-- /rules -->

Placer parameters
<!-- rules:placement:placer -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-PLACER-1 | Global-routing demand map (RUDY + probabilistic L-route) on a 0.5 mm grid, per routable layer pair; congestion = demand / capacity | bin 0.5 mm | congestion-aware placer | derived (RUDY: Spindler & Johannes, DATE 2007) | derived |
| PL-PLACER-2 | Channel sizing: grow each movable part's courtyard by half the tracks over capacity in the bins around it, n x (w + s) / 2 per side, at most this much | 1 mm | legalisation | derived (routability-driven cell inflation) | derived |
| PL-PLACER-3 | Global placement: clique net model (weight 1 / (k - 1), nets of 2..40 pins, plane nets skipped), weak pull to the start position | 0.05 1/mm2 | quadratic placement | implementation (quadratic placement) | heuristic |
| PL-PLACER-5 | Decoupling caps (movable cap between a power net and a reference) are matched to IC power pins of their net, nearest pairs first, one high-frequency cap (<= 1 uF) per pin before any pin gets a second; bulk caps only within the reach of their start; each is tied to its pin by a spring of this weight; rails with > 4 pins are left out of the clique model for them; caps are legalised first | reach 10, weight 10, hf_max_F 1e-06 mm / - | placer | implementation (decoupling weight) | heuristic |
| PL-PLACER-6 | decap spring reach | 10 mm | placer | implementation (decoupling weight) | heuristic |
| PL-PLACER-7 | decap spring weight (x the clique weight of a 2-pin net) | 10 | placer | implementation (decoupling weight) | heuristic |
| PL-PLACER-8 | decap: largest value matched at any distance | 1e-06 F | placer | implementation (decoupling weight) | heuristic |
| PL-PLACER-9 | A movable part stays within this distance of its start (the placer refines a floorplan; it does not move parts between functional areas); its courtyard never lands on fixed copper of its side (pre-routes, vias) | 12 mm | legalisation | implementation (functional grouping) | heuristic |
| PL-PLACER-4 | Legalisation grid | 0.05 mm | legalisation | implementation (router grid) | heuristic |
<!-- /rules -->

Footprint classes (`profiles.classes` in placement.json): footprint-name regex -> class, typical height and mass.
Heights and masses there are ESTIMATES used only when the board's placement sidecar has no value; every check that
uses one says "(estimate)". Classes: mechanical, chip_small (chips up to 1206), chip_large, discrete_small (SOD /
SOT-23 / SC-70), discrete_power (SMA/B/C, PowerDI, DPAK, bridges), reflow_sensitive (aluminium electrolytics), crystal,
bga, leadless (QFN / DFN / LGA, GNSS modules), ic, connector, magnetic, can, other.

### 2.2 Fanout (`gpuroute/rules/fanout.json`)

Fab profile and vias
<!-- rules:fanout:fab -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-FAB-1 | Default fab profile: standard 4-layer stackup (JLC04161H-7628), IPC Class 2, through vias 0.3 / 0.6 mm only, no via-in-pad | jlc_std | always unless --fab | default | default |
<!-- /rules -->
<!-- rules:fanout:via -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-VIA-1 | Standard through via 0.3 mm drill / 0.6 mm pad (ring 0.15) on every board | drill 0.3, pad 0.6 mm | every fanout via in profile jlc_std | default | default |
| FO-VIA-2 | Standard fab minimum via 0.15 / 0.25 mm (hole / pad); pad >= hole + 0.10 (0.15 preferred); preferred minimum hole 0.2 mm; surcharge for 0.10 / 0.15 holes and 0.2 / 0.25 holes with pad < 0.45 | min_drill 0.15, min_pad 0.25, ring_min 0.05, ring_pref 0.075, no_surcharge_pad_min 0.45 mm | choosing BGA via classes (profiles jlc_bga, jlc_vip) | fab drill capability | standard |
| FO-VIA-3 | BGA via by pitch (vendor values): 1.0 mm 0.25-0.30 drill / 0.48-0.55 pad; 0.8 mm 0.25 / 0.48-0.50; 0.65 mm 0.20 / 0.425 at every other site; 0.5 mm microvia 0.10 in pad, or 0.127 / 0.254 laser offset, or 0.2 / 0.4 in the depopulated centre only; 0.4 mm microvia in pad |  | BGA fanout; cross-check of the profile via classes | BGA pitch geometry | standard |
| FO-VIA-4 | Via-in-pad only as IPC-4761 Type VII (filled, Cu-capped, planarised); otherwise dog-bone; never an open via in an SMD pad | VII | every via inside an SMD pad except thermal pads | IPC-4761 Type VII | default |
| FO-VIA-5 | POFV (IPC-4761 Type VII plated-over filled via) pairs: 0.2/0.3, 0.2/0.35, 0.25/0.4, 0.3/0.4, 0.3/0.45 mm (plus 0.15/0.25 mm at 0.5 mm BGA pitch); ring >= 0.05 (0.075 preferred); >= 0.45 mm from other PTH / NPTH |  | profile jlc_vip | IPC-4761 Type VII / POFV capability | standard |
| FO-VIA-6 | Thermal-pad vias need not be filled (standard Type VII exception); tent from the top with mask 0.1 larger than the hole, or plug |  | exposed-pad thermal arrays | IPC-4761 thermal-pad exception | default |
| FO-VIA-7 | Ink-plugged (tented) vias must be >= 0.35 mm from any mask opening; a via < 0.35 mm from a pad must be epoxy / copper filled | 0.35 mm | dog-bone vias next to their pads (reported, not enforced) | DFM solder-mask dam | standard |
| FO-VIA-8 | Below 0.5 mm pitch microvias are required; a mechanically drilled through-via dog-bone does not fit at 0.5 mm pitch | 0.5 mm | BGA pitch | BGA pitch geometry | derived |
<!-- /rules -->

Clearances
<!-- rules:fanout:clearance -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-CLR-1 | Via pad to other-net SMD pad: 0.25 mm, 0.18 mm floor at fine pitch (logged as floor) | use 0.25, floor 0.18 mm | every fanout via (jlc_std, jlc_vip) | DFM via-to-pad clearance | default |
| FO-CLR-2 | Via copper to every SMD pad's copper, its own net included (dog-bone stringer, decoupling and router vias): >= 0.25 mm, so a solder-mask web survives between the pad's mask opening and the tented via (else the tent breaks at the opening and the joint wicks down the barrel) | 0.25 mm | every via that is not a deliberate via-in-pad (Type VII, thermal vias in an exposed pad); router (model via maps), fanout, post-route vias (physroute), sign-off 'via-to-pad wicking' | derived (solder-mask dam geometry) | derived |
| FO-CLR-3 | Copper to copper inside the fanout: the problem's clearance matrices (netclass / .kicad_dru), 0.15 default, 0.127 floor only at fine-pitch necks |  | all fanout copper | DFM copper clearance | default |
| FO-CLR-4 | Hole to hole 0.25 mm (0.20 floor); hole to other-net copper 0.25 mm; via hole to track 0.20 mm |  | every fanout via (problem rules hole_to_hole / hole_clearance) | DFM drill clearance | default |
<!-- /rules -->

Necks
<!-- rules:fanout:neck -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-NECK-1 | Escape neck width = max(board minimum track width, 0.127 mm) | 0.127 mm | fanout necks / dog-bone stringers | DFM trace width floor | default |
| FO-NECK-2 | Narrow (necked) traces only inside the breakout region; full width outside |  | fanout necks | BGA escape neck-down rule | standard |
| FO-NECK-3 | BGA power / ground ball-to-via traces <= 0.15 mm wide for the first 1 mm | max_w 0.15, len 1 mm | BGA plane pins | DFM trace-to-pad transition | standard |
| FO-NECK-4 | A trace entering a land is never wider than the land; do not gang lands with wide copper |  | all fanout necks | DFM solder-mask relief | standard |
<!-- /rules -->

BGA
<!-- rules:fanout:bga -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-BGA-1 | Dog-bone direction by quadrant, 45 degrees away from the centre (default); options toward the centre | away | BGA dog-bones | BGA quadrant dog-bone topology | standard |
| FO-BGA-2 | Dog-bone via centred between four lands, pitch x 0.707 from the ball | 0.7071 x pitch | BGA dog-bones | BGA diagonal dog-bone geometry | standard |
| FO-BGA-3 | Traces through a gap g = pitch - land: 1 trace if g >= 2s + w, 2 if g >= 3s + 2w |  | surface rings and via-channel capacity | BGA channel capacity geometry | derived |
| FO-BGA-4 | Surface escape: outer row plus one row per trace that fits between outer lands; the rest dog-bone to vias |  | BGA plan | BGA outer-ring surface escape | standard |
| FO-BGA-5 | Each further signal layer takes 1 + (traces per via channel) rows; through-via-only boards need about one layer more than blind vias |  | layer estimate in the report | BGA escape layer count estimate | derived |
| FO-BGA-6 | Channel space for the BGA estimate = the board copper clearance | 0.15 mm | surface rings / layer estimate | DFM copper clearance | default |
| FO-BGA-7 | NSMD lands 10-15 % smaller than the package pad; mask clearance 0.06-0.075 per side; land by pitch 1.0: 0.45-0.50, 0.8: 0.30-0.40, 0.65: 0.25, 0.5: 0.25 (0.23-0.26), 0.4: 0.20-0.22 (TI: SMD 0.28 at 0.4) |  | footprint check (library), documented | BGA land-size ratio | standard |
| FO-BGA-8 | All vias under a BGA tented, filled or capped; an unfilled via-in-pad voids and outgasses |  | BGA fields | BGA via-in-pad clearance | standard |
| FO-BGA-9 | Plane vias in the BGA field connect solid (360 degrees), no thermal relief |  | BGA plane pins | BGA symmetric stringer entry | standard |
| FO-BGA-10 | Differential pairs escape first, on the same layer, side by side |  | escape order | BGA fanout geometry | standard |
| FO-BGA-11 | Work from the outer rows inward; each inner row drops one layer |  | escape order | BGA plane-pin via-in-pad priority | standard |
| FO-BGA-12 | Classification: lands on a 2-D grid (within 10 % of pitch), median aspect < 1.3, interior sites occupied | 1.3 | classifier | implementation | heuristic |
<!-- /rules -->

QFN / exposed pads
<!-- rules:fanout:qfn -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-QFN-1 | Exposed-pad thermal vias 0.3 mm drill at ~1.0-1.2 mm pitch, landing on plane copper | drill 0.3, pad 0.6, pitch 1 mm | exposed pads of plane nets | QFN thermal via array rule | standard |
| FO-QFN-2 | Thermal via hole edge inset from the exposed-pad edge | 0.1 mm | exposed pads | implementation | heuristic |
| FO-QFN-3 | Exposed pad = a pad > 6x the median pad area of the part | 6 | classifier | implementation | heuristic |
| FO-QFN-4 | Exposed pad to perimeter land >= 0.25 mm (0.20 mm minimum) | ti 0.2, nxp 0.25 mm | footprint check, documented | QFN land-to-EP clearance | standard |
| FO-QFN-5 | No traces or vias in the pin-1 corner under the part; no exposed vias / traces near package corners (tie bars) |  | QFN fanout (documented; corner pins escape outward only) | QFN perimeter escape rule | standard |
| FO-QFN-6 | Exposed-pad paste 50-70 % (window pane), no paste over an unplugged via, voids <= 50 % (25 % diminishing returns) |  | paste (documented; no paste data in problem.json) | QFN paste / thermal relief rule | standard |
<!-- /rules -->

Rows (QFN / QFP / SOIC sides, fine-pitch connectors)
<!-- rules:fanout:rows -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-ROW-1 | Rows of elongated pads (QFN / QFP / SOIC / connectors): escape straight off the pad's outer end, then 45 degrees to the via (vias outside the row span, nothing between the rows) | out | rows parts | derived (0.4 mm dual-row escape geometry) | derived |
| FO-ROW-2 | 0.4 mm dual-row mezzanine land geometry: 0.20 +- 0.02 mm wide, 0.70 mm long, outer span 3.78 mm, inner 2.38 mm |  | CM4 / CM5 carriers | 0.4 mm mezzanine connector geometry | standard |
| FO-ROW-3 | 0.4 mm pitch lead rows: 0.2 pad / 0.2 gap, no trace between pads; gang mask opening if a web cannot be held |  | connectors / QFN at 0.4 mm | fine-pitch row escape rule | standard |
<!-- /rules -->

Passives and plane pins
<!-- rules:fanout:passive -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-PAS-1 | Every plane pin and every decoupling-cap pad gets its own via, never shared | yes | plane pins, decoupling caps | SI / PDN per-pad via rule | default |
| FO-PAS-2 | Passive via side: outboard (the cap sits between the IC pin and its via), then beside the pad | outboard, side | two-pad parts on plane nets | SI / EMI decoupling via placement | default |
<!-- /rules -->

Escape ordering
<!-- rules:fanout:escape -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-ESC-1 | Escape order: in each row, the largest crossing-free subset (longest increasing subsequence of destination angles) stays on the pins' layer; the rest go through a via to the next routable layer (repeated per layer) | lis | signal pins of rows parts | derived (Dilworth / patience sorting) | derived |
<!-- /rules -->

Classifier and search parameters
<!-- rules:fanout:classify -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-PAS-3 | Two-pad part = pads <= 4 mm apart | 4 mm | classifier | implementation | heuristic |
<!-- /rules -->
<!-- rules:fanout:search -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-ROW-4 | Via search window: outward distance step / maximum, lateral maximum | step 0.05, max_out 2.5, max_lateral 1.2 mm | rows / chip parts | implementation | heuristic |
| FO-ROW-5 | search step | 0.05 mm | rows | implementation | heuristic |
| FO-ROW-6 | maximum outward distance of a via from the pad end | 2.5 mm | rows | implementation | heuristic |
| FO-ROW-7 | maximum lateral jog of a via from the pad axis | 1.2 mm | rows | implementation | heuristic |
| FO-ROW-8 | Rows parts with at least this many via pins: try both pin orders (far tiers first / plane pins first) and keep the one with fewer unescaped plane pins | 8 | dense rows parts | implementation | heuristic |
| FO-PRE-1 | Prefilter grid (candidates are re-checked exactly) | 0.025 mm | all | implementation | heuristic |
<!-- /rules -->

Fab profiles (`profiles` in fanout.json):

| profile | vias (drill / pad) | via-in-pad | via to BGA land | policy |
|---|---|---|---|---|
| `jlc_std` (default) | 0.3 / 0.6 | no | 0.25 (0.18 floor) | project default |
| `jlc_bga` | 0.3 / 0.6, 0.25 / 0.45, 0.2 / 0.4 | no | 0.10 | **opt-in** (relaxes FO-VIA-1 and FO-CLR-1) |
| `jlc_vip` | as `jlc_bga` | POFV Type VII: 0.15/0.25, 0.2/0.3, 0.2/0.35, 0.25/0.4, 0.3/0.45 | 0.10 | **opt-in** (POFV via-in-pad) |

What each profile can fan out (geometry, synthetic tests, `tests/test_fanout.py`):

| part | jlc_std | jlc_bga | jlc_vip |
|---|---|---|---|
| BGA 1.0 mm, 0.45 lands | dog-bone with 0.3 / 0.6 at the 0.18 floor (0.707 diagonal leaves 0.182 to the lands) | dog-bone (0.3 / 0.6, 0.10 to lands) | dog-bone |
| BGA 1.0 mm, 0.50 lands | only vias outside the ball field (0.157 < 0.18 inside) | dog-bone (0.3 / 0.6) | dog-bone |
| BGA 0.8 mm, 0.40 lands | **nothing** (0.6 pad cannot keep 0.18 to the lands) | dog-bone, 0.25 / 0.45 | dog-bone |
| BGA 0.5 mm, 0.25 lands | nothing | nothing (FO-VIA-8) | Type VII in every pad (0.15 / 0.25) |
| QFN 0.5 mm + exposed pad | perimeter plane pins outward, thermal array in the EP | same | same |
| 0.4 mm dual-row connector | plane pins + crossing signals, staggered tiers outside the rows | same | same |

## 3. Design tradeoffs and rule resolution

The table below lists every rule that records an engineering tradeoff (generated from JSON). Key decisions:

- **BGA via size and via-to-land clearance (FO-VIA-1, FO-CLR-1).** The default profile (`jlc_std`) uses 0.3 / 0.6 mm vias and
  0.25 mm (0.18 floor) from a via pad to another net's SMD pad. Under those values no dog-bone fits below 1.0 mm pitch;
  opt-in profiles `jlc_bga` and `jlc_vip` enable 0.25/0.45 and 0.2/0.4 mm vias with 0.10 mm BGA via-to-land clearance for
  <= 0.8 mm BGAs.
- **Dog-bone at 0.5 mm.** Through-via dog-bones cannot clear adjacent lands at 0.5 mm pitch under standard drill/pad
  minimums. The generator checks exact geometry and requires IPC-4761 Type VII via-in-pad (`jlc_vip`) at 0.5 mm.
- **Via-in-pad policy.** Dog-bone fanout is the default (`jlc_std`); via-in-pad is opt-in (`jlc_vip`) and restricted to
  IPC-4761 Type VII filled/capped vias.
- **Escape neck width.** The default trace floor is 0.127 mm at fine-pitch necks, meaning no trace routes between 0.5 mm
  BGA balls and one trace fits between 0.8 mm balls at 0.127 mm spacing.
- **Dog-bone via mask dam.** Dog-bones at 0.8-1.0 mm pitch sit 0.13-0.28 mm from their lands; the fanout report flags
  them so fabrication notes can specify filled vias or appropriate mask expansion.
- **Passive via placement.** Decoupling caps place vias outboard first (cap between IC pin and via), falling back to
  side-of-pad vias when blocked (configurable via rules override).
- **Part to board edge.** Default DFA clearances are 0.64 mm (small parts), 3.18 mm (large parts), and 0.25 mm (hand-fit);
  assembly body clearance (< 2.5 mm without breakaway rails) triggers WARN when no rails are declared.
- **Fiducials.** Global fiducials use 1.0 mm copper dots with a 3.0 mm mask/copper keep-out; edge clearance (< 3.35 mm)
  is WARN when no panel rails are declared. Local fiducials are required for pitch < 0.5 mm (FAIL) and noted at = 0.5 mm (INFO).
- **Second-reflow-side mass.** 30 g/in2 is WARN and 200 g/in2 is FAIL for parts hanging upside down during the second
  reflow pass (bottom side).
- **Hole-to-hole clearance.** Vias default to 0.25 mm hole-to-hole; component PTH holes of different parts check >= 0.45 mm (WARN).
- **Chip spacing vs rework access.** Dense chip spacing (0.30 mm for 0402) is FAIL; tall-neighbor rework clearance is WARN
  for parts >= 3 mm tall.

<!-- conflicts -->
| rule | conflict and resolution |
|---|---|
| PL-SIDE-5 | Pb-free second-side reflow thresholds range from 30 g/in2 (conservative) to 200 g/in2 (upper limit). Resolved: 30 g/in2 = WARN, 200 g/in2 = FAIL. |
| PL-SPACE-2 | IPC-7351B defines density levels A (0.50 mm), B (0.25 mm), and C (0.10 mm). Resolved: default values follow nominal level B (0.25 mm, 1.0 mm for BGAs). |
| PL-SPACE-4 | Tall-part rework spacing conflicts with dense 0402 packing (0.30 mm) and 0.25 mm courtyards. Resolved: WARN only for rework access; courtyard overlap remains FAIL. |
| PL-EDGE-2 | Board-edge copper/body clearance varies by assembly process (2.5-3.5 mm without rails). Resolved: WARN when no rails are declared. |
| PL-FID-2 | Fiducial mask keep-out guidelines range from 2x dot diameter to 3 mm. Resolved: default 3 mm. |
| PL-FID-3 | Edge distance for fiducials is advisory when panel rails provide global fiducials; reported as WARN. |
| PL-FID-4 | Some assembly guidelines require local fiducials at <= 0.5 mm pitch rather than strictly < 0.5 mm. Resolved: < 0.5 mm is FAIL, = 0.5 mm is INFO. |
| PL-DECAP-1 | Decoupling distance scales with loop inductance (millimetres, not centimetres). 3 mm / 6 mm are heuristic WARN / FAIL thresholds. |
| FO-VIA-1 | Fine-pitch BGAs (<= 0.8 mm) require smaller vias (0.25/0.45 or 0.2/0.4 mm). Resolved: 0.3/0.6 mm stays the default in jlc_std; smaller BGA vias are enabled in opt-in profile jlc_bga. |
| FO-VIA-4 | Via-in-pad improves density and inductance at higher fab cost. Resolved: dog-bone by default (jlc_std); opt-in profile jlc_vip enables IPC-4761 Type VII via-in-pad. |
| FO-VIA-7 | Dog-bone vias at 0.8-1.0 mm BGA pitch sit 0.13-0.28 mm from adjacent lands. Resolved: the fanout report flags vias closer than the mask-dam threshold so fab notes can specify Type VII fill or adjusted mask expansion; geometry rule stays FO-CLR-1. |
| FO-VIA-8 | Through-via dog-bones cannot physically clear lands at 0.5 mm BGA pitch under standard drill/pad minimums. Resolved by exact geometry: at 0.5 mm pitch, fanout requires opt-in via-in-pad (jlc_vip). |
| FO-CLR-1 | Inside 0.8 mm BGA fields, 0.25/0.18 mm via-to-land clearance leaves no dog-bone room. Resolved: 0.25/0.18 mm default in jlc_std; opt-in profile jlc_bga uses 0.10 mm inside BGA fields. |
| FO-CLR-2 | With 0.05 mm mask expansion per side, a >= 0.10 mm solder-mask dam, and +/- 0.05 mm registration, the via edge needs 0.20 mm from the pad edge; 0.25 mm provides 0.05 mm margin against solder wicking down tented via barrels. Inside BGA fields, opt-in profiles apply bga_via_land and flag vias for Type VII fill (FO-VIA-7). |
| FO-CLR-4 | Fab minimums allow 0.20 mm via hole-to-hole but require 0.45 mm component PTH hole-to-hole. Resolved: 0.25 mm default for vias; placement checker applies 0.45 mm between component PTH holes. |
| FO-NECK-1 | Fine-pitch BGA processes allow 0.076-0.10 mm traces, whereas the default floor is 0.127 mm. Consequence: no trace escapes between 0.5 mm balls under default rules (FO-BGA-4). |
| FO-QFN-4 | Stricter 0.25 mm clearance is used as the library check default (0.20 mm floor). |
| FO-PAS-1 | Each plane pin and decoupling-cap pad receives a dedicated via rather than sharing vias across components. |
| FO-PAS-2 | Side-of-pad vias can reduce mounting inductance vs outboard vias. Resolved: outboard-first order by default, side as fallback (configurable via rules override). |
<!-- /rules -->

## 4. Architecture

```
KiCad board ── kicad/export.py --footprints ──► problem.json (+ footprints: ref, value, lib id, pos, rot, side,
                                                 attributes, courtyards, pad counts, 3D models)
board.placement.json (sidecar: heights, masses, powers, hand-solder / reflow-sensitive / heat-sink flags, height
zones, mount keep-out, flow order, movable / fixed lists)
        │
        ├─► gpuroute.placecheck ─► table of PL-* checks (also signoff --only placement, group "placement")
        │
        ├─► gpuroute.placer ─► placed problem.json (pads + footprint records moved; "placement" section)
        │     movable set ─► quadratic global placement (clique nets, decap springs, anchor)
        │     ─► GPU demand map (csrc/gpu_place.cu: RUDY + L-route probabilities, int64 fixed point)
        │     ─► channel margins (overflow -> n (w + s) / 2 per side) + DFA chip margin
        │     ─► legalisation (window sums on a 0.05 mm grid per side, own free region, nearest to target)
        │
        └─► gpuroute.fanout ─► problem.json + locked necks / vias (src "fanout:<ref>.<pin>") ─► gpuroute.route
              classify (bga / rows / chip / exposed pad) ─► plan per pin (plane / via / top / done / skip,
              escape order by LIS of destination angles per row) ─► place vias (profile options cheapest first,
              exact legality, prefilter fields) ─► report + PNG per part
```

### 4.1 Data
- `footprints` (problem.json, only with `--footprints`, so existing exports stay byte-identical): sorted by ref; each
  record `{ref, value, lib, pos, rot, side F|B, locked, smd, tht, board_only, no_pos, no_bom, courtyard
  [{outer, holes}], bbox, n_pads, n_pth, n_npth, models}`.
- Placement sidecar (`<board>.placement.json`, optional): `{board: {double_sided, assembler, rails, wave_side,
  fixture, mount_keepout_d}, parts: {REF: {height, mass_g, hand_solder, reflow_sensitive, heatsink, power_w,
  sensitive, group, class}}, zones: [{name, side, max_h, poly, except}], flow: {axis, groups}, movable: [...],
  fixed: [...]}`. Part power also comes from the physics section (`physics.parts.<ref>.power_w`).
- Fanout output: tracks / vias appended to the problem as locked copper with `src` and `via_type` (`through`,
  `vip-type-vii`, `thermal-in-pad`), lists re-sorted like export.py's; a `fanout` section with the summary. The router
  treats them as fixed copper and does not repeat them in its solution, so `gpuroute.fanout --solution f.json` also
  writes them as a gpuroute-solution and `kicad/import_solution.py board sol.json out --also f.json` puts both on the
  board. Verified this way: the whole carrier24 fanout (58 vias) gives 0 new KiCad DRC errors.
- After routing, `python3 -m gpuroute.fanout prune fanned.json routed.json kept.json` drops the signal escapes the
  router did not use (no route reaches the via or the neck: via and neck go) and the vias where the route stayed on
  the neck's layer (the via goes, a bridge joins the neck to the track ends on the via disk); vias of plane nets, in
  their own net's pour, or thermal arrays always stay. Carrier24, hand placement + fanout, hist 2.5: 2 escapes and 5
  vias pruned; KiCad: 0 unconnected, no new errors apart from the starved thermal that the plain route has too.

### 4.2 Fanout algorithm
- Classification is pure pad geometry (no names): BGA = round / square lands on a 2-D grid with interior sites; rows =
  elongated pads in lines (split at gaps > 1.6 pitch), each row's outward normal points away from the facing row of
  the same connector / package (else away from the part centre); exposed pad = > 6x the median pad area.
- Plan: pins on nets with an inner plane need a via (own via per pin); pins already on locked copper are done; BGA
  rings beyond the surface-escapable ones need vias (channel capacity `(gap - s) / (w + s)`); in each row, signal pins
  are ordered by the angle of their nearest destination and the longest increasing subsequence stays on the pins'
  layer (crossing-free), the rest go to the next layer through a via (greedy chain cover, one LIS per layer).
- Placement: BGA dog-bone to the interstitial site in the quadrant direction (FO-BGA-1), other diagonals as fallback,
  then the profile's smaller vias, then the floor value of FO-CLR-1, then Type VII via-in-pad when allowed (largest
  POFV via whose pad fits in the land). Rows: neck out of the pad end, optional 45-degree jog, via; via tiers sized
  so K / (via pad + (K - 1) necks + K spaces) covers the row's via density; dense rows try two pin orders (far
  tiers first / plane pins first) on a scratch copy and keep the one with fewer unescaped plane pins. Chips: outboard
  then beside the pad. Exposed pads: thermal array at the rule pitch inside the pad.
- Legality: every via and neck is checked exactly against all copper of the problem plus the fanout so far
  (clearance matrices incl. pad local clearance, hole clearance, hole-to-hole, edge, rule areas, plane zones, via to
  SMD pads). A NetField prefilter (nearest and second-nearest net distance on a 0.025 mm grid) discards most
  candidates before the exact test.

### 4.3 Placer algorithm (first version)
- Movable set: small passives / discretes that are not locked, have no pad on locked copper (pre-routes stay
  attached) and are not inside another part's courtyard hole (parts under a can).
- Global placement: quadratic, x and y separately, clique model (1 / (k - 1)), plane nets and the clique of rails that
  carry matched decaps left out, decap springs (weight 10) to the IC power pins they are matched to, weak anchor.
- Demand map on the GPU: per net a RUDY box ((w + h) / (w h) track-mm per bin) and the two L-shapes of every MST edge
  at probability 1/2, accumulated with 64-bit integer atomics (exact, order-independent: the HIP map equals numpy's
  integer for integer). Capacity: routable layers x bin / (w + s) less pad copper; bins mostly covered by pads are
  pin-access bins and are left out of the congestion figures.
- Channels: each part's courtyard grows by half the overflow tracks around its target, n (w + s) / 2 per side (capped
  at 1 mm), plus the DFA chip-spacing margin.
- Legalisation: decaps first, then larger parts; nearest free window to the target on the part's side (0 / 90 degree
  rotations), inside its own free region (keep-outs that forbid pads are walls: a part never jumps an isolation band),
  never on fixed copper of that side (pre-routes, vias), within place.placer.max_move (12 mm) of its start; edge band
  = the small-part edge rule.
- Side assignment: `Placement.allowed_sides(part)` applies PL-SIDE-1..5 (single-sided board: top; double-sided: THT,
  hand-soldered, reflow-sensitive, connector, heat-sinked, too tall or too heavy -> top; small passives / discretes ->
  top or bottom, top preferred). The checker uses the same rules; the placer uses it with `--assign-sides`.

### 4.4 Determinism
Fanout: parts sorted by reference, pads by (number, position), candidates sorted by cost then index; the output lists
are re-sorted; shuffling the problem's pad list gives the same copper (tested). Placer: sorted movable list, scipy
direct solves, integer demand sums, deterministic legalisation order; HIP and numpy give the same moves (tested). A
problem without footprints / fanout copper routes exactly as before (determinism digest b13666e2f6a97ed0 unchanged).

## 5. Milestones

| | content | state |
|---|---|---|
| F1 | rules files + loader + doc generator; fanout generator (BGA / rows / chip / exposed pad), profiles, legality, escape order, report, renders | done |
| F2 | fanout tests: BGA 0.8 / 0.5, QFN-48, DF40, carrier24 CM4; route with and without fanout | done |
| P1 | footprints export; placement checker (side, spacing, edge, fiducials, orientation, decap, thermal, grouping, keep-outs); sign-off group | done |
| P2 | GPU demand map (HIP / CUDA kernel + numpy reference, bit-identical) | done |
| P3 | placer v1: quadratic + decap springs + channel-sized legalisation; synthetic test; carrier comparison on a copy | done (see STATUS.md) |
| P4 | placer v2: side assignment beyond the per-part rule (`Placement.allowed_sides` decides the allowed sides; `--assign-sides` lets the legaliser use the other allowed side, no balancing yet), functional grouping / flow constraints in the global step, thermal term from the sheet solver, rotation search beyond 0/90, routability feedback from a real gpuroute global route instead of RUDY | not started |
| F3 | fanout v2: differential pairs escaped together, BGA escape order by destination (LIS per side), fanout of 0201 caps under BGAs (bottom-side decaps), KiCad import of fanout copper as locked tracks (kicad/import_solution.py already imports tracks / vias) | not started |
