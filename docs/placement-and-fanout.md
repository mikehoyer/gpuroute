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
Tags: **owner** = project default fab/assembly policy;
**cited** = stated by a source; **derived** = arithmetic / construction from cited numbers; **unsourced** =
engineering judgement or an implementation parameter.

## 1. Sources and precedence

Precedence: (1) project default rules and Sierra Circuits PCB design guides (cited by guide keys CT, DFA, DFM, VIA, HP, KC, ...),
plus RF PCB layout guidelines on RF nets; (2) the target fab / assembler capabilities (JLCPCB); (3) chip-vendor application
notes; (4) Altium / IPC secondary material. Where a new source disagrees with the default policy, the default wins and the
conflict is recorded (section 3).

The IPC standards are paywalled: only their free tables of contents were consulted directly, and IPC numbers come from
secondary sources that quote them (marked as such). Page numbers are PDF page indices unless the source key says otherwise.

<!-- sources -->
| key | document | reference | URL |
|---|---|---|---|
| AD-IROUTE | Altium Designer documentation, Interactive Routing: Fanout and Escape Routes | refs/altium_doc_interactive_routing.html | https://www.altium.com/documentation/altium-designer/pcb/routing/interactive |
| AD-PLACE | Altium Designer documentation, Placement Rule Types | refs/altium_doc_placement_rule_types.html | https://www.altium.com/documentation/altium-designer/pcb/design-rule-types/placement |
| AD-ROUTE | Altium Designer documentation, Routing Rule Types (Fanout Control, Neck-Down) | refs/altium_doc_routing_rule_types.html | https://www.altium.com/documentation/altium-designer/pcb/design-rule-types/routing |
| ADVPCB | Advanced Circuits (AdvancedPCB), Tech Talk: Highly Reliable Via-In-Pad Design (Feb 2013) | refs/advcirc_techtalk_via_in_pad_2013.pdf | https://www.advancedpcb.com/ |
| ALT-2SIDE | Altium (Z. Peterson), Best Design Practices for Double-Sided PCB Reflow Soldering with SMD Parts | refs/altium_res_best-design-practices-double-sided-pcb-soldering-smd-parts.html | https://resources.altium.com/p/best-design-practices-double-sided-pcb-soldering-smd-parts |
| ALT-BGA | Altium, C. Keller, BGA Fanout Routing (4 pp.) |  |  |
| ALT-BGADES | Altium (C. Yap), How to Successfully Design With a BGA | refs/altium_res_how-to-successfully-design-a-bga.html | https://resources.altium.com/p/how-to-successfully-design-a-bga |
| ALT-DECAP | Altium, When Does Decoupling Capacitor Location Matter on a PCB? | refs/altium_res_when-does-decoupling-capacitor-location-matter-pcb.html | https://resources.altium.com/p/when-does-decoupling-capacitor-location-matter-pcb |
| ALT-DECAPVIA | Altium, Decoupling Capacitor Connections: Traces or Vias? | refs/altium_res_decoupling-capacitor-connections-traces-or-vias.html | https://resources.altium.com/p/decoupling-capacitor-connections-traces-or-vias |
| ALT-DFA | Altium / Sierra, DFA Guidelines for an Efficient PCB Design | refs/altium_res_dfa-guidelines-efficient-pcb-design.html | https://resources.altium.com/p/dfa-guidelines-efficient-pcb-design |
| ALT-FANSTRAT | Altium, Utilizing Fanout Strategies to Maximize PCB Real Estate | refs/altium_res_utilizing-fanout-strategies-to-maximize-pcb-real-estate.html | https://resources.altium.com/p/utilizing-fanout-strategies-to-maximize-pcb-real-estate |
| ALT-MATCH | Altium (Z. Peterson), How to Match PCB Via Types to BGA Pitch | refs/altium_res_how-match-pcb-types-bga-pitch.html | https://resources.altium.com/p/how-match-pcb-types-bga-pitch |
| AN10778 | NXP AN10778 Rev 2, PCB layout guidelines for NXP MCUs in BGA packages | refs/nxp_an10778.pdf | https://www.nxp.com/docs/en/application-note/AN10778.pdf |
| AN114 | Altera/Intel AN 114 (683481), Board Design Guidelines for Programmable Device Packages | refs/intel_an114_683481.pdf | https://docs.altera.com/r/docs/683481/current |
| AN1902 | NXP AN1902 Rev 9, Assembly guidelines for QFN and SON packages | refs/nxp_an1902.pdf | https://www.nxp.com/docs/en/application-note/AN1902.pdf |
| CM4 | Raspberry Pi Compute Module 4 datasheet | refs/rpi_cm4_datasheet.pdf | https://datasheets.raspberrypi.com/cm4/cm4-datasheet.pdf |
| CM4IO | Raspberry Pi CM4IO board datasheet | refs/rpi_cm4io_datasheet.pdf | https://datasheets.raspberrypi.com/cm4io/cm4io-datasheet.pdf |
| CM5 | Raspberry Pi Compute Module 5 datasheet | refs/rpi_cm5_datasheet.pdf | https://datasheets.raspberrypi.com/cm5/cm5-datasheet.pdf |
| DF40 | Hirose DF40 Series catalog (1 May 2020) | refs/hirose_df40_series_catalog.pdf | https://datasheet.lcsc.com/datasheet/pdf/64263735f593df7939d34534ad34b7d6.pdf |
| IPC-2221B | IPC-2221B table of contents (free) | refs/ipc_toc_IPC-2221B.pdf | https://www.ipc.org/TOC/IPC-2221B.pdf |
| IPC-4761 | IPC-4761 table of contents and sample (free) | refs/ipc_toc_IPC-4761.pdf | https://www.ipc.org/TOC/IPC-4761.pdf |
| IPC-7095E | IPC-7095E table of contents (free) | refs/ipc_toc_IPC-7095E.pdf | https://www.ipc.org/TOC/IPC-7095E_toc.pdf |
| IPC-7351B | IPC-7351B table of contents and sample pages (free) | refs/ipc_toc_IPC-7351B.pdf | https://www.ipc.org/TOC/IPC-7351B.pdf |
| JLC-ASSY | JLCPCB PCB Assembly Capabilities | refs/jlc_assembly_capabilities.html | https://jlcpcb.com/capabilities/pcb-assembly-capabilities |
| JLC-BGA | JLCPCB BGA Design Guidelines (updated 9 Sep 2026) | refs/jlc_help_bga_design_guidelines.html | https://jlcpcb.com/help/article/bga-design-guidelines---pcb-layout-recommendations-for-bga-packages |
| JLC-CAP | JLCPCB PCB Capabilities | refs/jlc_pcb_capabilities.html | https://jlcpcb.com/capabilities/pcb-capabilities |
| JLC-COVER | JLCPCB help, Via Covering in PCBs | refs/jlc_help_via_covering.html | https://jlcpcb.com/help/article/pcb-via-covering |
| JLC-ESC | JLCPCB blog, Effective BGA Escape Routing Strategies | refs/jlc_blog_escape_routing.html | https://jlcpcb.com/blog/effective-escape-routing-strategies |
| JLC-FID | JLCPCB blog, What Are Fiducial Marks? | refs/jlc_blog_fiducial_marks.html | https://jlcpcb.com/blog/fiducial-marks |
| JLC-POFV | JLCPCB blog, Free Via-in-Pad on 6-20 Layer PCBs with POFV | refs/jlc_blog_free_via_in_pad_pofv.html | https://jlcpcb.com/blog/Free-Via-in-Pad-on-6-20-Layer-PCBs-with-POFV |
| JLC-TERMS | JLCPCB, Terms and Conditions of JLCPCB Assembly Service | refs/jlc_help_assembly_terms.html | https://jlcpcb.com/help/article/61-Terms-and-Conditions-of-JLCPCB-Assembly-Service |
| OWNER | Project standing design decisions (default fab and assembly rules) |  |  |
| PCBLIB | PCB Libraries forum topic 3372, Placement Courtyard Excess (T. Hausherr, secondary) | refs/ipc_secondary_pcblibraries_forum_3372.html | https://www.pcblibraries.com/forum/topic3372.html |
| PCBSYNC | pcbsync, IPC-7351 guide (secondary, quotes IPC-7351B) | refs/ipc_secondary_pcbsync_7351.html | https://pcbsync.com/?p=35832 |
| PCBW-BGA | PCBWay, PCB BGA | refs/pcbway_pcb_bga.html | https://www.pcbway.com/pcb_prototype/PCB_BGA.html |
| PCBW-PANEL | PCBWay, PCB Panelization, Breakaway Rails, Fiducial Marks, Tooling Holes | refs/pcbway_pcb_panelization__breakaway_rails__fiducial_marks_.html | https://www.pcbway.com/helpcenter/design_instruction/PCB_Panelization__Breakaway_Rails__Fiducial_Marks__Tooling_Holes.html |
| PCBW-REMIND | PCBWay, Assembly Special Remind | refs/pcbway_assembly-special-remind.html | https://www.pcbway.com/assembly-special-remind.html |
| RFSKILL | RF PCB layout reference guidelines |  |  |
| SC-BLOG | Sierra Circuits blog, How to breakout a .5mm BGA | refs/sierra_blog_how_to_breakout_a_5mm_bga.html | https://www.protoexpress.com/blog/how-to-breakout-a-5mm-bga/ |
| SKILL | Distilled Sierra Circuits PCB design guides (CT, DFA, DFM, VIA, HP, KC, HS, SI, TS, EMI) |  |  |
| SLUA271 | TI SLUA271C, QFN and SON PCB Attachment | refs/ti_slua271_qfn_son.pdf | https://www.ti.com/lit/pdf/slua271 |
| SPRAAV1 | TI SPRAAV1C, PCB Design Guidelines for 0.4mm Package-On-Package (PoP) Packages, Part I | refs/ti_spraav1_pop.pdf | https://www.ti.com/lit/pdf/spraav1 |
| SPRABB3 | TI SPRABB3, PCB Design Guidelines for 0.5mm Package-on-Package Applications Processor, Part I | refs/ti_sprabb3_nfbga.pdf | https://www.ti.com/lit/pdf/sprabb3 |
| SPRU811 | TI SPRU811A, Flip Chip Ball Grid Array Package Reference Guide | refs/ti_spru811_fcbga.pdf | https://www.ti.com/lit/pdf/spru811 |
| SSYZ015 | TI SSYZ015B, MicroStar BGA Packaging Reference Guide | refs/ti_ssyz015_microstar_bga.pdf | https://www.ti.com/lit/pdf/ssyz015 |
| TN02024 | Lattice FPGA-TN-02024 v4.1, PCB Layout Recommendations for BGA Packages | refs/lattice_tn02024_bga.pdf |  |
| UG1099 | AMD UG1099 v2.0, Recommended Design Rules and Strategies for BGA Devices | refs/amd_ug1099_bga_design_rules.pdf | https://docs.amd.com/r/en-US/ug1099-bga-device-design-rules |
| UG483 | AMD UG483 v1.14, 7 Series FPGAs PCB Design Guide | refs/amd_ug483_7series_pcb.pdf | https://docs.amd.com/ |
| UG583 | AMD UG583 v1.29, UltraScale Architecture PCB Design | refs/amd_ug583_ultrascale_pcb.pdf | https://docs.amd.com/r/en-US/ug583-ultrascale-pcb-design |
| VSE | VSE, Wave Soldering Placement Guidelines (assembler) | refs/misc_vse_wave_soldering_placement.html | https://www.vse.com/blog/wave-soldering-placement-guidelines/ |
| WURTH | Wuerth WEdirekt, Design Guide 03/25 for PCBs from the online shop | refs/wurth_wedirekt_basic_design_guide_0325_en.pdf | https://www.wedirekt.com/web/cms/content/_files//pdf1/basic_design-guide_110325_en_web.pdf |
<!-- /rules -->

Not verified (kept out of FAIL-level rules or marked): the 30 g/in2 second-side mass limit (primary paper behind a
bot check; the verified TI value 200 g/in2 is the FAIL level); the IPC-7351B BGA courtyard excess (1.0 mm, secondary
only, agrees with the owner); IPC-7095 per-pitch conductor tables (titles only); JLC's 5 mm edge-rail statement and
its SMD minimum-spacing table (JavaScript page, not readable); the DF40 drawing's "1.5 MAX / 0.92 MAX" between-row
dimension (read as the resist strip between the rows); the CM4 / CM5 connector coordinates (raster figure only); no
source gives a numeric thermal spacing or a decoupling distance (the checks use derived / unsourced thresholds and
say so).

## 2. Rules

### 2.1 Placement (`gpuroute/rules/placement.json`)

Side assignment
<!-- rules:placement:side -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-SIDE-1 | Prefer a single-sided SMT build (one reflow); every flip costs assembly time |  | any board | SKILL 10.2 (DFA p.10); JLC-ASSY (Economic PCBA is single-sided only) | cited |
| PL-SIDE-2 | Small passives (chip <= 1206) and small discretes (SOD / SOT-23 class) may go on the bottom of a double-sided board | chip_small, discrete_small | double-sided boards | ALT-2SIDE Overlapping BGAs (caps behind BGAs); TN02024 p.28; SPRABB3 p.24 Fig 34; SKILL 10.2 | cited |
| PL-SIDE-3 | Top only: through-hole, hand-soldered, reflow-sensitive, connectors, heat-sinked parts, and parts taller than the bottom height limit | tht, hand_solder, reflow_sensitive, connector, heatsink | double-sided boards | SKILL 8.8 (HP p.42-45: heavy and tall parts on top); ALT-2SIDE (heavy parts hand / selective soldered); VSE (no tall SMD on the wave side); AD-PLACE Permitted Layers | cited |
| PL-SIDE-4 | Bottom-side part height limit (parts hang through the second reflow; probe / fixture clearance) | 4 mm | bottom-side parts | derived from SKILL 10.6 (test-point shadow L = 0.29 H + 0.7 mm) and DFT p.11; no source states a bottom reflow height | unsourced |
| PL-SIDE-5 | Nothing heavy on the side that sees the second reflow upside down (the first-pass side, normally the bottom): mass / total pad contact area <= 30 g/in2 (0.0465 g/mm2) warn, 200 g/in2 (0.31 g/mm2) fail | warn_g_per_mm2 0.0465, fail_g_per_mm2 0.31 g/mm2 | bottom-side parts of a double-sided reflow board | SPRU811 p.37 and SSYZ015 p.20 (200 g/in2, verified); 30 g/in2 Pb-free from Liu / Geiger / Shangguan, Component Candidacy of Second Side Reflow (secondary, not verified) | cited |
| PL-SIDE-6 | Interpretation of "second reflow side": the side reflowed first (bottom) goes through the second reflow hanging upside down; the heavy parts go on the side reflowed last (top) | B | double-sided reflow | ALT-2SIDE Offset BGAs (light parts reflowed first, heavy BGA alone on the second pass) | cited |
| PL-SIDE-7 | Never a BGA directly opposite another BGA; no leadless parts (BGA / QFN / LGA) mirrored top and bottom at the same XY (X-ray, rework, reliability) |  | double-sided boards | SKILL 10.2 (DFA p.27); SPRABB3 17 p.13; SPRAAV1 12 p.9 | cited |
| PL-SIDE-8 | Under a top-side BGA only small passives (decoupling caps, chip <= 0603) on the bottom, lands >= 0.33 mm apart, no open vias between them | classes chip_small, max_chip 0603, land_gap 0.33 mm | bottom parts inside a top BGA courtyard | SPRU811 p.37; SSYZ015 p.20; ALT-2SIDE; SPRABB3 p.24 | cited |
| PL-SIDE-9 | Under a top-side heat-sinked or hot part: no bottom parts inside its courtyard unless declared (heat sink back-plate / clip, hot spot) |  | bottom parts under heat-sinked / hot top parts | SKILL 8.8; HP p.53-56 (heatsink mounting); IPC-7095E 6.7.5 (title only) | cited |
| PL-SIDE-10 | Any bottom-side SMD part needs JLC Standard PCBA (rails and fiducials mandatory); Economic PCBA is single-sided only |  | JLC-assembled boards | JLC-ASSY; JLC-TERMS item 5 | cited |
<!-- /rules -->

Part-to-part spacing and routing channels
<!-- rules:placement:space -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-SPACE-1 | Courtyards never overlap on the same side | 0 mm | all parts | SKILL 10.1 (DFA p.19-20, p.30); IPC-7351B 3.4.1 (title); AD-PLACE Component Clearance | owner |
| PL-SPACE-2 | Courtyard excess around the part: 0.25 mm (0.15 below 0603); connectors, crystals, cans 0.5 mm + mating space; BGA 1.0 mm | default 0.25, small 0.15, conn 0.5, bga 1 mm | part spacing (courtyard to courtyard when the library courtyard is tighter) | SKILL 10.1 (DFA p.30, p.47); PCBSYNC and PCBLIB (IPC-7351B nominal 0.25, least 0.10, most 0.50) | owner |
| PL-SPACE-3 | Chip-to-chip minimum spacing (DFA p.48-49 table, pad end to pad end, side by side): 0402-0402 0.30 / 0.46 / 0.25 mm (A / B / C); larger parts per the table | 0201 0.25, 0402 0.3, 0603 0.38, 0805 0.51, 1206 0.64 mm | chip pairs on one side (A column, larger part decides) | SKILL 10.1, dfa_dft 3.4 (DFA p.48-49) | owner |
| PL-SPACE-4 | Land to land of adjacent parts >= 0.508 mm; SMD body gap >= height of the taller part for rework (45 degree access) | land 0.508, height_factor 1 mm | adjacent SMD parts (WARN) | SPRU811 p.37 | cited |
| PL-SPACE-5 | PTH component hole to hole >= 0.45 mm (JLC pad hole-to-hole); vias 0.25 | 0.45 mm | component PTH holes | JLC-CAP Drilling (pad hole-to-hole 0.45, via 0.20); SKILL 2 (0.25) | cited |
| PL-SPACE-6 | SMT pad edge to hole wall >= 0.20 mm; pad edge to annular ring >= 0.18; hand soldering 1.27-2.54 mm | hole 0.2, ring 0.18, hand 1.27 mm | SMD pads near THT / NPTH holes | SKILL 10.3 (DFA p.30, p.50); ALT-DFA Part-to-hole spacing | owner |
| PL-SPACE-7 | Routing channel between parts: width from the routing demand across it, tracks x (w + s) + s, minimum one track |  | placer legalisation | derived (channel capacity = (gap - s) / (w + s), AN114 Table 11 p.19 generalised); demand from the global routing pass | derived |
| PL-SPACE-8 | Small parts not right beside large ones in the hot-gas shadow; tall parts not in front of short ones |  | placement review (INFO) | SKILL dfa_dft 3.8 (DFA p.45), 9.1 (DFT p.6) | cited |
| PL-SPACE-9 | BGA rework clearance ~2 mm; ICT hold-down 5.08 mm around BGAs and between adjacent BGAs | rework 2, ict 5.08 mm | BGAs (INFO; ICT only if a fixture is planned) | SKILL dfa_dft 10.5 (DFT p.22); IPC-7095E 6.1.2 (title only; ~2 mm secondary) | cited |
<!-- /rules -->

Board edge
<!-- rules:placement:edge -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-EDGE-1 | Part to board edge: large parts 3.18 mm, small parts 0.64 mm, hand-fitted parts 0.25 mm; more on the secondary side; less only with rails (owner: rails only when ordering JLC PCBA) | large 3.18, small 0.64, hand 0.25 mm | courtyard to outline | SKILL 10.3 (DFA p.29-30, p.50); ALT-DFA Part-to-edge spacing; OWNER 0.6 | owner |
| PL-EDGE-2 | JLC assembly: component body >= 2.5 mm from the board edge, else edge rails (>= 5 mm, snippet only) | 2.5 mm | JLC-assembled boards without rails (WARN) | JLC-TERMS item 3; JLC-ASSY (rails necessary for Standard PCBA) | cited |
| PL-EDGE-3 | "Large part" = courtyard area >= 25 mm2 or height >= 3 mm | area 25, height 3 mm2 / mm | edge rule classification | implementation | unsourced |
| PL-EDGE-4 | Edge-launch and panel connectors that overhang the edge are exempt (by design) |  | connectors whose courtyard crosses the outline | SKILL 2 (edge-launch exception) | owner |
<!-- /rules -->

Fiducials and tooling
<!-- rules:placement:fid -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-FID-1 | Three global fiducials per populated side, near the edges, non-collinear and not symmetric (2 minimum) | 3 | every populated side of an assembled board | SKILL 10.4 (DFA p.51; FAN p.56-57; DFT p.16); JLC-FID; PCBW-PANEL fiducials 1-10; SPRU811 p.36 | owner |
| PL-FID-2 | Fiducial: 1.0 mm bare copper dot, copper / mask keep-out 3 mm, no silk | dot 1, keepout 3 mm | fiducials | SKILL 10.4 (DFA p.51); JLC-FID (mask opening >= 2x dot); PCBW-PANEL (clear radius >= 2R, 3R better) | owner |
| PL-FID-3 | Fiducial (with its clearance) >= 3.35 mm from the board edge (JLC); PCBWay >= 5 mm | jlc 3.35, pcbway 5 mm | fiducials on the board (rails carry their own) | JLC-FID; PCBW-PANEL | cited |
| PL-FID-4 | Two local fiducials, diagonally across each fine-pitch part (pitch < 0.5 mm owner; <= 0.5 mm JLC / PCBWay) | 0.5 mm | fine-pitch parts | SKILL 10.4 (DFA p.51); JLC-FID | owner |
| PL-FID-5 | Every part within 101.6 mm of a fiducial | 101.6 mm | large boards | SPRU811 p.36 | cited |
<!-- /rules -->
<!-- rules:placement:tool -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-TOOL-1 | Tooling holes (only when a test fixture is planned): 2 NPTH 2.7 mm +- 0.05 on the long diagonal, 3 mm keep-out; JLC high-precision routing wants 3 holes >= 1.5 mm; PCBWay ~2 mm | d 2.7, keepout 3 mm | fixture-tested boards (INFO) | SKILL 10.7 (DFT p.18); JLC-CAP Outline 4; PCBW-PANEL Tooling holes | owner |
<!-- /rules -->

Orientation (wave / reflow)
<!-- rules:placement:orient -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-ORIENT-1 | One orientation per row of like parts; polarised parts all one way; at most two orientations per part family per side | 2 | like parts (same footprint) on one side | SKILL 10.2 (DFA p.27-28); ALT-DFA Component orientation; SPRU811 p.37 | owner |
| PL-ORIENT-2 | Rotations in 90 degree steps only (pick-and-place, AOI, silk) | 90 deg | all parts | SKILL 9.7 (refdes 0 / 90); DFA p.36 (conveyor alignment) | owner |
| PL-ORIENT-3 | Wave-soldered side: two-terminal SMDs with the body axis perpendicular to the board travel, multi-pin SMT ICs parallel, no small parts in the shadow of large ones |  | only when a wave side is declared | VSE; SKILL dfa_dft 2.5 (DFA p.10, p.25) | cited |
| PL-ORIENT-4 | Orient parts along the conveyor; keep BGA / large QFN / QFP off the board centre (bow and twist) |  | large leadless parts (INFO) | SKILL dfa_dft 4.2-4.3 (DFA p.27, p.36) | cited |
<!-- /rules -->

Decoupling
<!-- rules:placement:decap -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-DECAP-1 | Each IC power pin gets its smallest decoupling cap nearest, millimetres away (not centimetres): cap pad to pin <= 3 mm FAIL beyond 6 mm | warn 3, fail 6 mm | caps between an IC power pin net and GND | SKILL 8.6 (KC p.71-72; SI p.30); emi 27 (EMI p.54); ALT-DECAP (directly at the pin pair); SPRABB3 11 p.9 (as close as possible to the ball) | cited |
| PL-DECAP-2 | Smallest value nearest the pin, larger values farther out (concentric rings) |  | pins with several caps | SKILL 8.6 (KC p.71-72); UG483 p.36; SKILL conflict table (RF p.30 wording resolved: smallest at the pin) | owner |
| PL-DECAP-3 | The cap sits between its GND via and the IC pin; the via at the cap pad, own via per cap (fanout FO-PAS-1 / FO-PAS-2) |  | decoupling caps (fanout places the via) | SKILL 8.6; emi 27 (EMI p.54 figure); UG483 p.24, p.30 | owner |
| PL-DECAP-4 | A cap may serve up to 3 balls when close; a cap behind a BGA on the bottom (via-in-pad or short dog-bone) is the reference practice | 3 | BGA power balls | SPRABB3 11 p.9, p.24 Fig 34; ALT-2SIDE; TN02024 p.28 | cited |
<!-- /rules -->

Thermal spacing
<!-- rules:placement:therm -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-THERM-1 | Spread power parts (no clusters); temperature-sensitive parts away from heat |  | parts with power (physics sidecar) and sensitive parts | SKILL power_conn 5.8 (HP p.44, p.56, p.84); SKILL T5 | cited |
| PL-THERM-2 | Mutual heating: the hot neighbours together must add less than half the part's own temperature rise; a sensitive part must see < 10 C from any hot part. Rise from a plate model: dT(r) = P / (2 pi k t) K0(r / lambda), lambda = sqrt(k t / h), copper of the stack-up, h = 2 x 12 W/m2K | mutual_frac 0.5, sensitive_dt 10 - / C | parts >= place.therm.hot_w (WARN) | derived (fin / plate spreading solution; no guide gives a distance, only "spread power parts", SKILL power_conn 5.8 HP p.44, p.56); thresholds unsourced | unsourced |
| PL-THERM-3 | Hot part = dissipation into the board >= 0.5 W (same threshold as the router's hot-part term) | 0.5 W | thermal checks | docs/physics-aware-routing.md T1 (hot_min_w) | derived |
| PL-THERM-4 | Bottom-side SMD body gap >= height of the tallest neighbour (rework) also serves convection; heat-sinked parts top only |  | see PL-SPACE-4, PL-SIDE-3 | SPRU811 p.37 | cited |
<!-- /rules -->

Functional grouping and signal flow
<!-- rules:placement:group -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-GROUP-1 | Floorplan by function, signal flow one way; place the largest BGA / main IC first and build around it |  | placer order, checker INFO | SKILL 6.1 (HS p.77-80, p.85); ALT-BGA design (G1) | cited |
| PL-GROUP-2 | Support parts (passives sharing a non-plane net with exactly one IC) within this distance of that IC's courtyard | 5 mm | resistors, caps, ferrites tied to one IC (WARN) | SKILL 6.1 (HS p.77-80); DFA p.25 (bypass caps close) | unsourced |
| PL-GROUP-3 | Devices that talk through a connector within 20 mm of it; no unrelated traces between them; surge / ESD parts at the connector | 20 mm | interface ICs and their connector | SKILL 6.8 (CON p.23-24; HS p.84) | cited |
| PL-GROUP-4 | Signal flow: groups listed in the sidecar flow order appear in that order along the flow axis |  | boards with a declared flow | SKILL 6.1 (HS p.77-80, p.85) | cited |
<!-- /rules -->

Keep-outs
<!-- rules:placement:keep -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-KEEP-1 | No part inside a rule area that forbids footprints; no part in a declared height zone above its limit (e.g. under a module, under a heat sink) |  | rule areas, sidecar zones | AD-PLACE Room Definition (Outside) and Height; SKILL 12 (KiCad rule areas) | cited |
| PL-KEEP-2 | CM4 / CM5 carrier: with the 1.5 mm stack (DF40C-100DS / Amphenol 10164227-1001) there is 0 mm under the module: no top-side carrier parts in the module outline; 3.0 / 4.0 mm stacks leave 1.5 / 2.5 mm | 1.5 0, 3.0 1.5, 4.0 2.5 mm | CM4 / CM5 module outline (40 x 55 mm, M2.5 at 3.5 mm) | CM4 3.1 p.14; CM5 4.1.1 p.17 | cited |
| PL-KEEP-3 | CM4 / CM5 antenna: >= 10 mm clear around it, no metal or ground under it (cut-out >= 6.5 x 11 mm, ideally 8 x 15) | clear 10 mm | carriers using the module antenna | CM4 p.14; CM5 4.1.2 p.18; CM4IO p.5 | cited |
| PL-KEEP-4 | Mounting holes: no parts within the screw head / washer keep-out (head diameter + 0.75 mm, IPC-2221B uncoated hardware) |  | mounting holes | SKILL 2 (IPC-2221B hardware clearance), owner carrier note | owner |
| PL-KEEP-5 | Printed antennas: no copper or metal parts in the near-field keep-out on any layer |  | antenna keep-outs | RFSKILL 10 (SCRF p.5, p.34) | cited |
<!-- /rules -->

Placer parameters
<!-- rules:placement:placer -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| PL-PLACER-1 | Global-routing demand map (RUDY + probabilistic L-route) on a 0.5 mm grid, per routable layer pair; congestion = demand / capacity | bin 0.5 mm | congestion-aware placer | derived (RUDY: Spindler / Johannes, DATE 2007; capacity from the board track pitch) | derived |
| PL-PLACER-2 | Channel sizing: grow each movable part's courtyard by half the tracks over capacity in the bins around it, n x (w + s) / 2 per side, at most this much | 1 mm | legalisation | derived (cell inflation as in routability-driven placement; capacity per PL-SPACE-7) | derived |
| PL-PLACER-3 | Global placement: clique net model (weight 1 / (k - 1), nets of 2..40 pins, plane nets skipped), weak pull to the start position | 0.05 1/mm2 | quadratic placement | implementation (standard quadratic placement) | unsourced |
| PL-PLACER-5 | Decoupling caps (movable cap between a power net and a reference) are matched to IC power pins of their net, nearest pairs first, one high-frequency cap (<= 1 uF) per pin before any pin gets a second; bulk caps only within the reach of their start; each is tied to its pin by a spring of this weight; rails with > 4 pins are left out of the clique model for them; caps are legalised first | reach 10, weight 10, hf_max_F 1e-06 mm / - | placer | PL-DECAP-1 sources (cap at the pin); weights are implementation | unsourced |
| PL-PLACER-6 | decap spring reach | 10 mm | placer | PL-PLACER-5 | unsourced |
| PL-PLACER-7 | decap spring weight (x the clique weight of a 2-pin net) | 10 | placer | PL-PLACER-5 | unsourced |
| PL-PLACER-8 | decap: largest value matched at any distance | 1e-06 F | placer | PL-PLACER-5 | unsourced |
| PL-PLACER-9 | A movable part stays within this distance of its start (the placer refines a floorplan; it does not move parts between functional areas); its courtyard never lands on fixed copper of its side (pre-routes, vias) | 12 mm | legalisation | implementation; PL-GROUP-1 (floorplan by function) | unsourced |
| PL-PLACER-4 | Legalisation grid | 0.05 mm | legalisation | implementation (the router grid) | unsourced |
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
| FO-FAB-1 | Default fab profile: JLC 4-layer JLC04161H-7628, IPC Class 2, through vias 0.3 / 0.6 only, no via-in-pad | jlc_std | always unless --fab | OWNER 0.1-0.2; SKILL 5.1 | owner |
<!-- /rules -->
<!-- rules:fanout:via -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-VIA-1 | Standard through via 0.3 mm drill / 0.6 mm pad (ring 0.15) on every board | drill 0.3, pad 0.6 mm | every fanout via in profile jlc_std | SKILL 5.1 (VIA p.31-32, HDI p.12); OWNER 24 Oct | owner |
| FO-VIA-2 | JLC minimum via 0.15 / 0.25 mm (hole / pad); pad >= hole + 0.10 (0.15 preferred); preferred minimum hole 0.2; surcharge for 0.10 / 0.15 holes and for 0.2 / 0.25 holes with pad < 0.45 | min_drill 0.15, min_pad 0.25, ring_min 0.05, ring_pref 0.075, no_surcharge_pad_min 0.45 mm | choosing BGA via classes (profiles jlc_bga, jlc_vip) | JLC-CAP Drilling, Min. via hole size notes 1-3 | cited |
| FO-VIA-3 | BGA via by pitch (vendor values): 1.0 mm 0.25-0.30 drill / 0.48-0.55 pad; 0.8 mm 0.25 / 0.48-0.50; 0.65 mm 0.20 / 0.425 at every other site; 0.5 mm microvia 0.10 in pad, or 0.127 / 0.254 laser offset, or 0.2 / 0.4 in the depopulated centre only; 0.4 mm microvia in pad |  | BGA fanout; cross-check of the profile via classes | UG1099 Table 2 p.13; AN10778 Tables 3-5 p.9-11; AN114 Tables 8-9 p.16-17; SPRABB3 p.11; SPRAAV1 p.8, p.11 | cited |
| FO-VIA-4 | Via-in-pad only as IPC-4761 Type VII (filled, Cu-capped, planarised); otherwise dog-bone; never an open via in an SMD pad | VII | every via inside an SMD pad except thermal pads | SKILL 5.5 (VIA p.15-17; DFM p.29-30, p.65); IPC-4761 TOC 5.7 p.9; SPRAAV1 16 p.12 | owner |
| FO-VIA-5 | JLC POFV (plated over filled via) pairs: 0.2/0.3, 0.2/0.35, 0.25/0.4, 0.3/0.4, 0.3/0.45 (hole/pad); paid on 4-layer, free on 6-20 layers; ring >= 0.05 (0.075 preferred); >= 0.45 from other PTH / NPTH. JLC BGA guide also shows 0.15/0.25 filled via-in-pad at 0.5 mm |  | profile jlc_vip | JLC-POFV table; JLC-CAP Via-in-Pad process; JLC-BGA 0.5 mm example | cited |
| FO-VIA-6 | Thermal-pad vias need not be filled (the owner's Type VII exception); tent from the top with mask 0.1 larger than the hole, or plug |  | exposed-pad thermal arrays | SKILL 5.5 (VIA p.15-17); SLUA271 3.4.1 p.7; AN1902 4.2.2.3 p.16 | owner |
| FO-VIA-7 | Ink-plugged (tented) vias must be >= 0.35 mm from any mask opening; a via < 0.35 mm from a pad must be epoxy / copper filled | 0.35 mm | dog-bone vias next to their pads (reported, not enforced) | JLC-COVER; JLC-CAP Plugged vias | cited |
| FO-VIA-8 | Below 0.5 mm pitch microvias are required; a mechanically drilled through-via dog-bone does not fit at 0.5 mm pitch | 0.5 mm | BGA pitch | ALT-MATCH Example 2 and FAQ; AN10778 4.3 p.10; ADVPCB p.1-2; JLC-ESC table | cited |
<!-- /rules -->

Clearances
<!-- rules:fanout:clearance -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-CLR-1 | Via pad to other-net SMD pad: 0.25 mm, 0.18 mm floor at fine pitch (logged as floor) | use 0.25, floor 0.18 mm | every fanout via (jlc_std, jlc_vip) | SKILL 2 table (CT p.23; DFA p.30; HDI p.72); ALT-DFA Part-to-hole spacing (7 mil) | owner |
| FO-CLR-2 | Via copper to every SMD pad's copper, its own net included (dog-bone stringer, decoupling and router vias): >= 0.25 mm, so a solder-mask web survives between the pad's mask opening and the tented via (else the tent breaks at the opening and the joint wicks down the barrel) | 0.25 mm | every via that is not a deliberate via-in-pad (Type VII, thermal vias in an exposed pad); router (model via maps), fanout, post-route vias (physroute), sign-off 'via-to-pad wicking' | SPRABB3 20.4 p.17; pcb-design-guides 9.6 (CT p.17-20, DFM p.60-66); owner review 25 Oct 2026 | derived |
| FO-CLR-3 | Copper to copper inside the fanout: the problem's clearance matrices (netclass / .kicad_dru), 0.15 default, 0.127 floor only at fine-pitch necks |  | all fanout copper | SKILL 2 (CT p.7, p.15; DFM p.51; TS p.6) | owner |
| FO-CLR-4 | Hole to hole 0.25 (0.20 floor); hole to other-net copper 0.25; via hole to track 0.20 (JLC) |  | every fanout via (problem rules hole_to_hole / hole_clearance) | SKILL 2 (DFM p.79; CT p.21-22); JLC-CAP Drilling | owner |
<!-- /rules -->

Necks
<!-- rules:fanout:neck -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-NECK-1 | Escape neck width = max(board minimum track width, 0.127 mm) | 0.127 mm | fanout necks / dog-bone stringers | SKILL 2 table and 9.3 (CT p.7, p.15) | owner |
| FO-NECK-2 | Narrow (necked) traces only inside the breakout region; full width outside |  | fanout necks | ALT-BGA p.4; AN10778 5.1 p.11; TN02024 p.10; AD-ROUTE Routing Neck-Down | cited |
| FO-NECK-3 | BGA power / ground ball-to-via traces <= 0.15 mm wide for the first 1 mm | max_w 0.15, len 1 mm | BGA plane pins | AN10778 6 p.12 | cited |
| FO-NECK-4 | A trace entering a land is never wider than the land; do not gang lands with wide copper |  | all fanout necks | SPRABB3 19 p.14, p.29; SPRAAV1 13 p.10 | cited |
<!-- /rules -->

BGA
<!-- rules:fanout:bga -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-BGA-1 | Dog-bone direction by quadrant, 45 degrees away from the centre (default); options toward the centre | away | BGA dog-bones | ALT-BGA p.3 (Image 4); AD-IROUTE Fanout and Escape Routes; AN10778 Fig 4 p.8 | cited |
| FO-BGA-2 | Dog-bone via centred between four lands, pitch x 0.707 from the ball | 0.7071 x pitch | BGA dog-bones | UG1099 Table 2 p.13; SPRABB3 p.11 | cited |
| FO-BGA-3 | Traces through a gap g = pitch - land: 1 trace if g >= 2s + w, 2 if g >= 3s + 2w |  | surface rings and via-channel capacity | AN114 Table 11 p.19; SPRU811 Table 3 p.21 | cited |
| FO-BGA-4 | Surface escape: outer row plus one row per trace that fits between outer lands; the rest dog-bone to vias |  | BGA plan | AN10778 5.2 p.11; UG1099 p.9-10; ALT-BGA p.2; AD-IROUTE (outer 2 rows normally not fanned out) | cited |
| FO-BGA-5 | Each further signal layer takes 1 + (traces per via channel) rows; through-via-only boards need about one layer more than blind vias |  | layer estimate in the report | UG1099 p.9-10, Table 1 p.6-9; AN10778 5.2 p.11; AN114 1.3.4.1 p.21; ALT-BGADES layer count | cited |
| FO-BGA-6 | Channel space for the BGA estimate = the board copper clearance | 0.15 mm | surface rings / layer estimate | SKILL 2 table | owner |
| FO-BGA-7 | NSMD lands 10-15 % smaller than the package pad; mask clearance 0.06-0.075 per side; land by pitch 1.0: 0.45-0.50, 0.8: 0.30-0.40, 0.65: 0.25, 0.5: 0.25 (0.23-0.26), 0.4: 0.20-0.22 (TI: SMD 0.28 at 0.4) |  | footprint check (library), documented | AN10778 3.1-3.2 p.5-7; AN114 1.3.1 p.7-9; UG1099 Table 2 p.13; SPRAAV1 10 p.8 | cited |
| FO-BGA-8 | All vias under a BGA tented, filled or capped; an unfilled via-in-pad voids and outgasses |  | BGA fields | SPRABB3 20.2 p.16, 20.5 p.17; SPRAAV1 16 p.12 | cited |
| FO-BGA-9 | Plane vias in the BGA field connect solid (360 degrees), no thermal relief |  | BGA plane pins | AN10778 6 p.12 Fig 7 | cited |
| FO-BGA-10 | Differential pairs escape first, on the same layer, side by side |  | escape order | AD-IROUTE Fanout and Escape Routes | cited |
| FO-BGA-11 | Work from the outer rows inward; each inner row drops one layer |  | escape order | AD-IROUTE; ADVPCB p.2; ALT-FANSTRAT | cited |
| FO-BGA-12 | Classification: lands on a 2-D grid (within 10 % of pitch), median aspect < 1.3, interior sites occupied | 1.3 | classifier | implementation | unsourced |
<!-- /rules -->

QFN / exposed pads
<!-- rules:fanout:qfn -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-QFN-1 | Exposed-pad thermal vias 0.3 mm drill at ~1.0 mm pitch (NXP: 1.2 grid, 0.30-0.33), landing on plane copper | drill 0.3, pad 0.6, pitch 1 mm | exposed pads of plane nets | SKILL 5.4 (VIA p.25-29; HP p.50-52); SLUA271 3.4.1 p.7; AN1902 4.2.2.3 p.16 | cited |
| FO-QFN-2 | Thermal via hole edge inset from the exposed-pad edge | 0.1 mm | exposed pads | implementation | unsourced |
| FO-QFN-3 | Exposed pad = a pad > 6x the median pad area of the part | 6 | classifier | implementation | unsourced |
| FO-QFN-4 | Exposed pad to perimeter land >= 0.2 (TI) / >= 0.25 (NXP) | ti 0.2, nxp 0.25 mm | footprint check, documented | SLUA271 Table 3-1 p.6; AN1902 4.2.2.1 p.15 | cited |
| FO-QFN-5 | No traces or vias in the pin-1 corner under the part; no exposed vias / traces near package corners (tie bars) |  | QFN fanout (documented; corner pins escape outward only) | SLUA271 3.5 p.8; AN1902 4.2.1.3-4.2.1.4 p.13-14 | cited |
| FO-QFN-6 | Exposed-pad paste 50-70 % (window pane), no paste over an unplugged via, voids <= 50 % (25 % diminishing returns) |  | paste (documented; no paste data in problem.json) | SLUA271 4.4 p.11; AN1902 p.20-21 | cited |
<!-- /rules -->

Rows (QFN / QFP / SOIC sides, fine-pitch connectors)
<!-- rules:fanout:rows -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-ROW-1 | Rows of elongated pads (QFN / QFP / SOIC / connectors): escape straight off the pad's outer end, then 45 degrees to the via (vias outside the row span, nothing between the rows) | out | rows parts | DF40 p.4, p.6 (resist area between rows); derived for 0.4 mm (no vendor escape geometry for DF40) | derived |
| FO-ROW-2 | DF40 receptacle land: 0.2 +- 0.02 wide at 0.4 pitch, 0.70 long, outer span 3.78, inner 2.38; 100 pins B = 19.6; not polarised; not a mechanical support |  | CM4 / CM5 carriers | DF40 p.4, p.6, p.16, p.18 | cited |
| FO-ROW-3 | 0.4 mm pitch lead rows: 0.2 pad / 0.2 gap, no trace between pads; gang mask opening if a web cannot be held |  | connectors / QFN at 0.4 mm | SLUA271 4.3 p.11; AN1902 4.2.1.2 p.13 | cited |
<!-- /rules -->

Passives and plane pins
<!-- rules:fanout:passive -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-PAS-1 | Every plane pin and every decoupling-cap pad gets its own via, never shared | yes | plane pins, decoupling caps | SKILL 8.6 (KC p.71-72; SI p.30); UG483 p.30 | owner |
| FO-PAS-2 | Passive via side: outboard (the cap sits between the IC pin and its via), then beside the pad | outboard, side | two-pad parts on plane nets | SKILL 8.6 (cap between its vias and the pins); RFSKILL 6 (never a via between cap and pin) | owner |
<!-- /rules -->

Escape ordering
<!-- rules:fanout:escape -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-ESC-1 | Escape order: in each row, the largest crossing-free subset (longest increasing subsequence of destination angles) stays on the pins' layer; the rest go through a via to the next routable layer (repeated per layer) | lis | signal pins of rows parts | derived (Dilworth / patience sorting); goal from AD-IROUTE and AN10778 5.2 | derived |
<!-- /rules -->

Classifier and search parameters
<!-- rules:fanout:classify -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-PAS-3 | Two-pad part = pads <= 4 mm apart | 4 mm | classifier | implementation | unsourced |
<!-- /rules -->
<!-- rules:fanout:search -->
| id | rule | value | applies when | source | tag |
|---|---|---|---|---|---|
| FO-ROW-4 | Via search window: outward distance step / maximum, lateral maximum | step 0.05, max_out 2.5, max_lateral 1.2 mm | rows / chip parts | implementation | unsourced |
| FO-ROW-5 | search step | 0.05 mm | rows | implementation | unsourced |
| FO-ROW-6 | maximum outward distance of a via from the pad end | 2.5 mm | rows | implementation | unsourced |
| FO-ROW-7 | maximum lateral jog of a via from the pad axis | 1.2 mm | rows | implementation | unsourced |
| FO-ROW-8 | Rows parts with at least this many via pins: try both pin orders (far tiers first / plane pins first) and keep the one with fewer unescaped plane pins | 8 | dense rows parts | implementation | unsourced |
| FO-PRE-1 | Prefilter grid (candidates are re-checked exactly) | 0.025 mm | all | implementation | unsourced |
<!-- /rules -->

Fab profiles (`profiles` in fanout.json):

| profile | vias (drill / pad) | via-in-pad | via to BGA land | approval |
|---|---|---|---|---|
| `jlc_std` (default) | 0.3 / 0.6 | no | 0.25 (0.18 floor) | owner's standing decisions |
| `jlc_bga` | 0.3 / 0.6, 0.25 / 0.45 (JLC no surcharge), 0.2 / 0.4 (surcharge) | no | 0.10 (JLC 4-layer BGA guide) | **opt-in, owner approved 2026-10-25** (relaxes FO-VIA-1 and FO-CLR-1) |
| `jlc_vip` | as jlc_bga | POFV Type VII: 0.15/0.25, 0.2/0.3, 0.2/0.35, 0.25/0.4, 0.3/0.45 | 0.10 | **opt-in, owner approved 2026-10-25** (paid option on 4 layers) |

What each profile can fan out (geometry, synthetic tests, `tests/test_fanout.py`):

| part | jlc_std | jlc_bga | jlc_vip |
|---|---|---|---|
| BGA 1.0 mm, 0.45 lands | dog-bone with 0.3 / 0.6 at the 0.18 floor (0.707 diagonal leaves 0.182 to the lands) | dog-bone (0.3 / 0.6, 0.10 to lands) | dog-bone |
| BGA 1.0 mm, 0.50 lands | only vias outside the ball field (0.157 < 0.18 inside) | dog-bone (0.3 / 0.6) | dog-bone |
| BGA 0.8 mm, 0.40 lands | **nothing** (0.6 pad cannot keep 0.18 to the lands) | dog-bone, 0.25 / 0.45 | dog-bone |
| BGA 0.5 mm, 0.25 lands | nothing | nothing (FO-VIA-8) | Type VII in every pad (0.15 / 0.25) |
| QFN 0.5 mm + exposed pad | perimeter plane pins outward, thermal array in the EP | same | same |
| DF40 0.4 mm dual row | plane pins + crossing signals, staggered tiers outside the rows | same | same |

## 3. Conflicts between sources and how they were resolved

The table lists every rule whose JSON records a conflict (generated). The main ones in words:

- **BGA via size and via-to-land clearance (FO-VIA-1, FO-CLR-1).** The owner keeps 0.3 / 0.6 vias on every board and
  0.25 mm (0.18 floor) from a via pad to another net's SMD pad. Every BGA vendor (AMD UG1099, NXP AN10778, Intel AN114,
  TI SPRU811) and JLC's own BGA guide use 0.45-0.5 mm via pads and 0.10-0.13 mm to the lands at 0.8 mm. Under the
  owner's values no dog-bone fits below 1.0 mm pitch. Resolved: the default profile follows the owner; `jlc_bga` /
  `jlc_vip` carry the vendor values and are flagged as needing the owner's approval. **Owner decision needed** before
  any 0.8 mm BGA is laid out.
- **Dog-bone at 0.5 mm.** The skill's conflict table settled on "dog-bone pitch >= 0.5 mm" (HDI p.57-58). NXP AN10778
  4.3, Altium "How to Match PCB Via Types to BGA Pitch" and AdvancedPCB say a through-via dog-bone does not fit at
  0.5 mm. Resolved by geometry: the generator places only what passes every clearance, so at 0.5 mm it reports
  failure unless Type VII via-in-pad is allowed.
- **Via-in-pad preference.** The owner's Altium whitepaper (p.3) says via-in-pad should always be preferred despite
  cost; the owner allows it only as Type VII when ordered. Owner wins (profile choice).
- **Escape neck width.** JLC accepts 0.076-0.09 mm traces in BGA fan-outs and vendors use 0.08-0.10 mm; the owner's
  floor is 0.127 mm at fine-pitch necks. Owner wins; consequence: no trace between 0.5 mm balls, one between 0.8 mm
  balls only with 0.127 spaces (not with the 0.15 default clearance).
- **Dog-bone via next to its pad vs ink plugging.** JLC wants ink-plugged vias >= 0.35 mm from any mask opening;
  dog-bones sit 0.13-0.28 mm from their lands. The fanout report lists them so the fab note can call them filled.
- **Passive via side.** The skill puts the cap between its via and the IC pin (outboard via); AMD UG483 prefers vias
  at the sides of the pads (lower mounting inductance). Owner order first, side as fallback (rules override can swap).
- **Part to edge.** Owner / Sierra: small parts 0.64 mm, large 3.18 mm, hand-fit 0.25. JLC assembly: bodies >= 2.5 mm
  from the edge or rails; PCBWay: rails when copper is within 3.5 mm. Resolved: the owner's values are the FAIL / WARN
  levels; the JLC value is a WARN when the sidecar declares no rails (owner: rails only for JLC PCBA orders).
- **Fiducials.** Keep-out 3 mm (owner, DFA) vs 2 mm (FAN) vs 2x dot (JLC): owner. Fiducial-to-edge >= 3.35 mm (JLC) /
  5 mm (PCBWay) is not in the owner's list: added as WARN. Local fiducials: owner below 0.5 mm pitch (FAIL), JLC /
  PCBWay at <= 0.5 mm (INFO at exactly 0.5).
- **Second-reflow-side mass.** 30 g/in2 (Pb-free reflow literature, secondary) vs 200 g/in2 (TI SPRU811 / SSYZ015,
  verified): 30 = WARN, 200 = FAIL. "Second reflow side" is read as the side reflowed first (it hangs upside down in
  the second pass), normally the bottom (Altium double-sided reflow article).
- **Assembly floor and double-sided builds.** The owner's floor (0.4 mm pitch, 0.5 mm BGA, 0402) equals JLC Economic
  PCBA exactly, but Economic is single-sided: any bottom part forces JLC Standard PCBA (rails, fiducials mandatory).
  The checker reports it (INFO, WARN when the sidecar says `jlc_economic`).
- **Hole to hole.** Owner 0.25 mm for vias; JLC component (PTH) hole to hole 0.45 mm: the checker applies 0.45
  between component holes of different parts (WARN).
- **Chip spacing vs rework access.** DFA's 0402-0402 0.30 mm (FAIL level) vs TI SPRU811 "body gap >= tallest
  neighbour, lands >= 0.508" (rework): rework is a WARN for parts >= 3 mm tall.
- **QFN exposed pad to perimeter land.** TI 0.2 vs NXP 0.25: 0.25 for a library check (documented only).

<!-- conflicts -->
| rule | conflict and resolution |
|---|---|
| PL-SIDE-5 | Two values: TI 200 g/in2 (verified text), the reflow literature 30 g/in2 for Pb-free (secondary only). Resolved: 30 = WARN, 200 = FAIL. |
| PL-SPACE-2 | IPC-7351B density levels A 0.50 / B 0.25 / C 0.10 (secondary); BGA 1.0 only secondary. Resolved: owner values = level B. |
| PL-SPACE-4 | Conflicts with dense 0402 packing (DFA 0.30) and the owner's 0.25 courtyards. Resolved: WARN only (rework access), the owner's courtyard rule is the FAIL. |
| PL-EDGE-2 | PCBWay: rails if copper < 3.5 mm from the edge (PCBW-REMIND 3). Owner: rails only for JLC PCBA. Resolved: WARN when no rails are declared. |
| PL-FID-2 | FAN p.56 says 2 mm keep-out, DFA 3 mm; JLC 2x dot. Resolved: owner 3 mm. |
| PL-FID-3 | Not in the owner list. Added as WARN; on a railed panel the rail fiducials govern. |
| PL-FID-4 | JLC / PCBWay include exactly 0.5 mm. Resolved: owner (< 0.5) is FAIL, = 0.5 is INFO. |
| PL-DECAP-1 | No guide gives a number; "millimetres, not centimetres" (EMI p.54) and UG483 p.24 (1/40 wavelength of the mounted resonance) set the scale. 3 / 6 mm are [unsourced] thresholds inside that bound. |
| FO-VIA-1 | Every BGA vendor uses smaller BGA vias: 0.25/0.48 at 1.0 and 0.8 mm (UG1099 Table 2 p.13), 0.25/0.485 at 0.8 (AN10778 Table 3 p.9), 0.2/0.425 at 0.65 (AN10778 Table 4 p.10); Altium max dog-bone via pad at 0.8 mm is 0.53 (ALT-MATCH Example 1). Resolved: 0.3/0.6 stays the default (owner); smaller BGA vias only in opt-in profile jlc_bga (owner approved 2026-10-25). |
| FO-VIA-4 | ALT-BGA p.3 says via-in-pad should always be preferred for density and inductance despite the cost; owner: dog-bone unless Type VII is ordered. Resolved: owner (profile jlc_std has no via-in-pad; jlc_vip enables it). |
| FO-VIA-7 | Dog-bones at 0.8-1.0 mm pitch sit 0.13-0.28 mm from the lands; owner tents every via (SKILL 5.5). Resolved: the fanout report lists dog-bone vias closer than this so the fab note can call them filled (VII) or let JLC expand the mask; the geometry rule stays FO-CLR-1. |
| FO-VIA-8 | SKILL conflict table: "dog-bone pitch >= 0.5 mm" (HDI p.57-58). Vendors: a through-via dog-bone at 0.5 mm is impossible (AN10778, Altium, AdvancedPCB). Resolved by geometry: the generator only places what passes every clearance, so at 0.5 mm it reports failure unless via-in-pad (jlc_vip) is allowed. |
| FO-CLR-1 | JLC 4-layer BGA: via copper to BGA pad 0.10 (JLC-BGA table G); UG1099 0.8 mm geometry gives ~0.13. With 0.25/0.18 no dog-bone fits at 0.8 mm. Resolved: owner value by default; opt-in profile jlc_bga uses 0.10 inside BGA fields (owner approved 2026-10-25). |
| FO-CLR-2 | SPRABB3 asks >= 0.127 mm (a dam across the stringer; below 0.076 no tent). With the owner's mask expansion 0.05 mm per side, a dam >= 0.10 mm and registration +/- 0.05 mm the via edge needs 0.05 + 0.10 + 0.05 = 0.20 mm from the pad edge; 0.25 keeps 0.05 margin (owner review 25 Oct 2026: a via at 0.01-0.03 mm from its pad 'will suck in solder'). UG483 p.24 butts vias against cap pads: rejected (owner never leaves an open via at a pad, SKILL 5.5). Inside BGA fields the opt-in profiles' bga_via_land applies instead (vias there are reported for fill, FO-VIA-7). |
| FO-CLR-4 | JLC: via hole-to-hole 0.20 but PTH (component) hole-to-hole 0.45. Resolved: the board rule (0.25) for vias; the placement checker applies 0.45 between component PTH holes. |
| FO-NECK-1 | JLC accepts 3 mil (0.076) in BGA fan-outs, 0.09 preferred (JLC-CAP BGA; JLC-BGA); vendors use 0.08-0.10 between balls at 0.5-0.8 mm (UG1099 Table 3 p.14; AN10778). Resolved: owner floor 0.127; consequence: no trace between 0.5 mm balls (FO-BGA-4). |
| FO-QFN-4 | Vendors disagree; 0.25 (stricter) for a library check. |
| FO-PAS-1 | TI SPRABB3 11 p.9 lets one cap serve up to 3 balls; that is a cap count, not via sharing. No conflict on vias. |
| FO-PAS-2 | UG483 p.24 Fig 2-1: vias at the sides of the pads beat vias at the ends (lower mounting inductance). Resolved: owner order by default; the side option is the fallback and a rules override can put it first. |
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
  rings beyond the surface-escapable ones need vias (channel capacity per AN114 Table 11); in each row, signal pins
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
