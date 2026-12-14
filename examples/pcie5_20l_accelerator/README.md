# 20-Layer PCIe Gen5 ×16 + 4× DDR5 + Dual QSFP28 AI Accelerator Card

Self-contained KiCad 7/8/9 `.kicad_pcb` benchmark routed and verified end-to-end with `gpuroute`.

- **Inspect in browser (KiCanvas):** https://kicanvas.org/?github=https://github.com/mikehoyer/gpuroute/blob/master/examples/pcie5_20l_accelerator/pcie5_20l_accelerator.kicad_pcb
- **Board files:**
  - `pcie5_20l_accelerator.kicad_pcb` — complete 20-layer Megtron-6 HHHL (`167.65 × 68.90 mm`) board with all footprints, stackup, rules, copper pours, concentric `PCB_ARC` curves, antipad keepouts, teardrops, silkscreen, fiducials, and `User.Drawings` fab table
  - `pcie5_20l_accelerator.kicad_pro` — matching KiCad project netclasses & HDI design rules
  - `pcie5_20l_accelerator_drc.rpt` — KiCad post-repour DRC report (**0 violations, 0 unconnected pads, 0 footprint errors**)
  - `si_report_tier1.json` — `python3 -m gpuroute.si_check --f-nyquist 16 --strict` audit (**PASS, 0 failures**)

## Key Specifications

| Subsystem | Implementation |
|---|---|
| **Stackup** | 20-layer symmetric Megtron-6 (`er = 3.25`, `tan_d = 0.002`, `1.66 mm` / `1.69 mm` incl. mask): 10 signal layers + 6 solid GND planes + 4 power planes |
| **Core FPGA (`U1`)** | 400-ball `0.8 mm`-pitch BGA (`16.5 × 16.5 mm`), blind/buried HDI fanout, 36× backside `0402` decoupling matrix (`C1–C36`) |
| **PCIe Gen5 ×16 (`J1`)** | 32 coupled differential pairs (`16 TX` + `16 RX`) + `100 MHz REFCLK`, 32× `0402` TX AC-coupling caps (`C101–C132`), concentric `PCB_ARC` curves & bank-aligned meanders, `In1.Cu` antipads, GSSG twin return vias |
| **4× DDR5 (`U2–U5`)** | Fly-by `CA/CK` bus + 4 byte-lane `DQ/DQS` buses, 3-D electrical flight-time (`ps`) matched across layers |
| **Dual 100GbE QSFP28 (`J2, J3`)** | Authentic `38 mm` SFF-8661 press-fit cages, 16 coupled SerDes pairs, `TCA9548ARGER` (`VQFN-24`) I2C mux (`U17`) |
| **4-Phase VRM (`U10–U14, L1–L4`)** | 4× DrMOS + 4× shielded inductors + `MP2975` (`QFN-24`) PWM controller + 48× `0603` MLCC banks + IR-drop-verified copper pours & via farms |
| **Sign-Off** | **0 KiCad post-repour DRC violations**, **0 unconnected**, **0 footprint errors**, **100% PASS** on `gpuroute.si_check --f-nyquist 16 --strict` (2-D EM NEXT/FEXT, TDR, stubs, flight-time skew) |
