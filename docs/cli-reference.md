# CLI & Parameter Reference

Every `gpuroute` tool can be invoked either as an installed console script (`gpuroute`, `gpuroute-fanout`, ...) or directly via `python3 -m gpuroute.<module>`.

---

## Core CLIs

### `gpuroute` (`python3 -m gpuroute.route`)

Autoroute a `problem.json` into a deterministic `solution.json` (plus `<solution>.timing.json`).

```bash
gpuroute problem.json solution.json [options]
```

| Flag | Default | Description |
|---|---|---|
| `--preset {fast,balanced,quality,single-sided}` | *(none)* | Speed/quality preset (explicit `--param` flags override preset values) |
| `--pitch MM` | `0.05` | Routing grid pitch in mm (smaller = finer grid, more VRAM/time) |
| `--backend {auto,cpu,cuda,hip}` | `auto` | Compute backend (`auto` prefers CUDA/HIP when both device and compiler are available) |
| `--device N` | `$GPUROUTE_DEVICE` or `0` | GPU device ordinal among visible devices |
| `--threads N` | `1` | Worker threads for CPU backend (`GPUROUTE_THREADS` controls native helpers) |
| `--skip-net NAME` | *(none)* | Skip routing a net (repeatable) |
| `--only-net GLOB` | *(none)* | Route only nets matching this name or fnmatch glob (repeatable) |
| `--only-netclass CLASS` | *(none)* | Route only nets in this netclass (repeatable) |
| `--region X0,Y0,X1,Y1` | *(none)* | Route only nets touching bounding box `[X0,X1] x [Y0,Y1]` in mm |
| `--disable-layer LAYER` | *(none)* | Disable routing on a copper layer, e.g. `F.Cu` (repeatable) |
| `--no-vias [CLASS ...]` | *(off)* | Forbid vias globally (no arguments) or for specific netclasses |
| `--pour-net NAME` | *(none)* | Treat a copper pour on a routing layer as a plane (tracks end inside pour without a via; repeatable) |
| `--auto-pour` | `false` | Automatically treat signal-layer copper zones as pour nets |
| `--reroute-unlocked` | `false` | Keep only locked tracks/vias fixed; rip up and reroute unlocked copper |
| `--optimize-only` | `false` | Load unlocked tracks/vias and run polish/cleanup without PathFinder rip-up |
| `--best-effort` | `false` | If conflicts remain after `max_iter` or early stop, drop the minimal conflicting nets for 0-conflict output |
| `--fail-on-baseline-shorts` | `false` | Abort immediately before routing (exit `2`) if pre-existing overlapping different-net fixed pads are detected |
| `--fast-polish` | `false` | Single-pass GPU-accelerated polish (`polish=1, polish_passes=1, repath=0`) for fast placement-iteration loops |
| `--plateau-iters N` | `10` | Dump top conflicting net names and `(x_mm, y_mm, layer)` hotspot clusters (with nearby blocking pads, keepouts, and nets) after `N` flat iterations at `pres_max` (`0` = off) |
| `--plateau-stop` | `false` | Exit negotiation early when `--plateau-iters` triggers (defaults to `15` iterations if `--plateau-iters` is omitted) |
| `--conflicts-out FILE.json` | *(none)* | Write conflict hotspot cluster diagnostics JSON to `FILE.json` |
| `--fillets MM` | `0.0` | Tangent-arc corner fillet radius in mm (`0` = off; emits `PCB_ARC` segments) |
| `--pin-swap {off,auto,ddr,explicit}` | `off` | Pre-route DDR bit/byte and FPGA pin/diff-pair swapping (untangles crossings before routing; writes `pin_swaps` into `solution.json`) |
| `--pin-swap-ref REF` | *(auto)* | Restrict auto DDR bit/byte swapping to specific component reference(s) (repeatable) |
| `--no-byte-swap` | `false` | With `--pin-swap auto`/`ddr`, allow intra-byte bit swaps only (keep byte lanes fixed) |
| `--lock-dq0` | `false` | With `--pin-swap auto`/`ddr`, keep bit 0 (`DQ0`/`DQ8`/...) fixed for DDR training/MPR |
| `--keep-nibble` | `false` | With `--pin-swap auto`/`ddr`, keep bit swaps inside 4-bit nibbles (`DQ0..3`, `DQ4..7`) |
| `--swaps-out FILE.json` | *(none)* | Write standalone pin-swap manifest JSON (for `kicad/backannotate_swaps.py`) |
| `--exact-span` | `false` | Shrink signal via spans to exact `[min_layer, max_layer]` connected layers (eliminates stubs) |
| `--antipads` | `false` | Generate GND-safe reference-plane pad antipads and shared differential-via antipads |
| `--antipad-ref REF` | *(diff pairs)* | With `--antipads`, restrict pad antipads to specific component reference(s) (repeatable) |
| `--antipad-merge-gap MM` | `0.18` | With `--antipads`, maximum gap (mm) to merge adjacent signal-pad voids without swallowing GND |
| `--gssg` | `false` | Place arc-aware symmetric twin GND return vias straddling differential layer-transition via pairs |
| `--neckdowns` | `false` | Add symmetric stepped tapered neckdowns where narrow traces enter wider pads |
| `--backdrill-out FILE` | *(none)* | Export IPC-4761 backdrill table (`.csv` or `.json`) for remaining through-via stubs |
| `--f-nyquist GHZ` | `16.0` | With `--backdrill-out`, Nyquist frequency in GHz for stub resonance check |
| `--progress-json` | `false` | Emit NDJSON progress events to stdout for GUI/plugin integration |
| `--param KEY=VAL` | *(none)* | Override a `Params` router parameter (repeatable; see table below) |
| `--save-routes FILE.npz` | *(none)* | Save route checkpoint after octilinear smoothing |
| `--save-final FILE.npz` | *(none)* | Save final route checkpoint after polish/cleanup |
| `--resume FILE.npz` | *(none)* | Resume from a saved checkpoint (runs polish and later passes only) |
| `--version` | — | Print `gpuroute` version and exit |

---

### `gpuroute-dsn` (`python3 -m gpuroute.dsn`)

Route a Specctra `.dsn` design file directly into a Specctra `.ses` session file (no `pcbnew` required).

```bash
gpuroute-dsn board.dsn board.ses [--preset balanced] [--pitch 0.05] [--backend auto|cpu|cuda|hip] [--threads 4]
```

Supports `--preset`, `--pitch`, `--backend`, `--threads`, `--skip-net`, `--only-net`, `--only-netclass`, `--region`, `--disable-layer`, `--no-vias`, `--pour-net`, `--auto-pour`, `--reroute-unlocked`, `--best-effort`, `--param`, `--save-problem`, and `--save-solution`.

---

### `gpuroute-fanout` (`python3 -m gpuroute.fanout`)

Generate rules-driven BGA (dog-bone / via-in-pad), QFN (exposed thermal pad arrays), fine-pitch connector, and passive fanout.

```bash
gpuroute-fanout problem.json problem_fanned.json [--fab jlc_std|jlc_bga|jlc_vip] [--ref U1] [--signals plane|all|none]
```

| Flag | Default | Description |
|---|---|---|
| `--ref REF` | *(all)* | Limit fanout to specific reference designator(s) (repeatable) |
| `--fab PROFILE` | auto | Fab capability profile from `gpuroute/rules/fanout.json` (e.g. `jlc_std`, `jlc_bga`, `jlc_vip`, `jlc_hdi`) |
| `--signals {plane,all,none}` | `plane` | `plane`: plane pins + inner/escaping signal pins; `all`: every pin that fits a via; `none`: plane pins only |
| `--rules-override FILE.json` | *(none)* | JSON file overriding `gpuroute/rules/fanout.json` entries |
| `--md FILE.md` | *(none)* | Write Markdown fanout summary report |
| `--png DIR` | *(none)* | Render one zoomed PNG per fanned-out component |
| `--solution FILE.json` | *(none)* | Also emit fanout copper as a standalone `solution.json` for KiCad import |

Prune unused fanout stubs after routing:

```bash
python3 -m gpuroute.fanout prune problem_fanned.json solution.json fanout_kept.json
```

---

### `gpuroute-placer` (`python3 -m gpuroute.placer`)

Congestion-driven, DFM- and physics-aware component placer.

```bash
gpuroute-placer problem.json placed.json [--sidecar board.placement.json] [--assign-sides] [--backend auto|cpu|cuda|hip]
```

| Flag | Default | Description |
|---|---|---|
| `--sidecar FILE.json` | *(none)* | Placement sidecar JSON (height keepouts, assembly rules, flow groups) |
| `--movable R1,R2,...` | *(auto)* | Comma-separated reference designators allowed to move |
| `--backend {auto,cpu,cuda,hip}` | `auto` | Congestion solver backend |
| `--assign-sides` | `false` | Allow automatic top/bottom side assignment for movable parts |
| `--png DIR` | *(none)* | Save before/after routing congestion heatmaps |

---

### `gpuroute-placecheck` (`python3 -m gpuroute.placecheck`)

Rules-driven DFA, courtyard, keepout, decoupling-distance, thermal, and side-assignment placement checker. Exits with code `1` if any `FAIL` row is present.

```bash
gpuroute-placecheck problem.json [--sidecar board.placement.json] [--md report.md] [--json report.json]
```

---

### `gpuroute-physroute` (`python3 -m gpuroute.physroute`)

Re-apply post-route physics passes (expanding high-current vias into orthogonal via arrays and adding GND return vias near reference-plane-changing signal vias).

```bash
gpuroute-physroute problem.json solution.json solution_phys.json [--no-current] [--no-return]
```

---

### `gpuroute-signoff` (`python3 -m gpuroute.signoff`)

Full physics sign-off report: DC IR drop (2-D sheet PDE), trace/via ampacity (IPC-2152 / IPC-2221), controlled impedance &amp; SI (2-D Laplace solver), 3-D thermal spreading, DFM, and placement.

```bash
gpuroute-signoff problem.json [solution.json] [--backend auto|cpu|cuda|hip] [--only current,si,thermal,dfm,placement] [--md report.md] [--json report.json]
```

| Flag | Default | Description |
|---|---|---|
| `--backend {auto,cpu,cuda,hip}` | `auto` | PDE solver backend for IR drop and thermal analysis |
| `--only GROUPS` | `current,si,thermal,dfm[,placement]` | Comma-separated subset of check groups |
| `--placement-sidecar FILE.json` | *(none)* | Placement sidecar JSON for the `placement` group |
| `--ir-pitch MM` | `0.05` | 2-D IR-drop grid pitch in mm |
| `--th-pitch MM` | `0.25` | 3-D thermal grid pitch in mm |
| `--md FILE.md` / `--json FILE.json` | stdout / none | Report output paths |

---

### `gpuroute-sicheck` (`python3 -m gpuroute.si_check`)

Post-route Signal Integrity audit on `(problem.json, solution.json)` using the 2-D finite-volume field solver (`gpuroute.fieldsolve`) for microstrip and stripline impedance, 2-D EM multi-conductor NEXT/FEXT crosstalk (dB), segment-by-segment TDR impedance profiles (with antipad compensation), 3-D electrical flight-time (`ps`) bus/pair skew, via-stub quarter-wave resonance, return GND via proximity, and Nyquist insertion loss.

```bash
gpuroute-sicheck problem.json solution.json [--f-nyquist 16.0] [--loss-budget 9.5] [--z-tol 10.0] [--max-next-db -24.0] [--json si.json] [--strict]
```

---

### `gpuroute-render` (`python3 -m gpuroute.render`)

Render a `problem.json` (and optional `solution.json`) directly to PNG with no KiCad dependency.

```bash
gpuroute-render problem.json out.png [--solution solution.json] [--px-per-mm 20] [--layer F.Cu] [--side F|B] [--bbox X0 Y0 X1 Y1] [--mono]
```

---

## KiCad Bridge Commands (`gpuroute.kicad` / `kicad/`)

Installed automatically with `pip install gpuroute` (also runnable as `python3 kicad/<script>.py` from a repo checkout). `gpuroute-kicad-export` and `gpuroute-kicad-import` support KiCad 7 / 8 / 9 / 10 / 11 via either `pcbnew` or the built-in pure-Python S-expression backend (`--backend auto|pcbnew|sexpr`, automatically falling back to `sexpr` when `pcbnew` is absent) and automatically dispatch DRC to `kicad-cli pcb drc` on KiCad 8/9/10/11 (`pcbnew.WriteDRCReport` on KiCad 7). `gpuroute-backannotate` and `gpuroute-drc-diff` are pure Python; `gpuroute-dfm-polish` uses `pcbnew`.

| Command | Usage | Purpose |
|---|---|---|
| `gpuroute-kicad-export` (`kicad/export.py`) | `gpuroute-kicad-export board.kicad_pcb problem.json [--pro ...] [--dru ...] [--backend auto\|pcbnew\|sexpr] [--footprints] [--physics [sidecar.json]] [--allow-in-pad] [--via-pad-gap MM] [--via-diameter MM] [--via-drill MM] [--fill\|--refill]` | Export `.kicad_pcb` + `.kicad_pro` + `.kicad_dru` to deterministic `problem.json` (with `pcbnew` or pure-Python S-expression reader), applying declarative POFV/via rules from CLI or `.physics.json` and warning on single-layer keepouts overlapping opposite-side SMD pads under through-via-only rules |
| `gpuroute-kicad-import` (`kicad/import_solution.py`) | `gpuroute-kicad-import board.kicad_pcb solution.json out_dir_or_pcb [--backend auto\|pcbnew\|sexpr] [--also extra.json] [--prune-dangling] [--teardrops] [--no-fill] [--no-drc] [--empty]` | Apply `pin_swaps` (syncing concentric VIPPO microvia nets), write tracks, concentric `PCB_ARC` curves, vias, antipad keepouts, power pours, optional dangling via/stub pruning, and teardrops into either an output directory or an explicit `.kicad_pcb` file path, refill zones (automatically via `kicad-cli pcb drc --refill-zones --save-board` in `--backend sexpr` on KiCad 10+), and run DRC |
| `gpuroute-dfm-polish` (`kicad/dfm_polish.py`) | `gpuroute-dfm-polish in.kicad_pcb [out.kicad_pcb] [--silk-mode all\|ics\|none] [--title ...] [--note ...]` | De-conflict 3D-body-aware refdes silkscreen (`all`, `ics`, or `none`), add Pin-1 dots, global optical fiducials inside non-rectangular outlines, and a `User.Drawings` stackup/impedance fabrication table |
| `gpuroute-backannotate` (`kicad/backannotate_swaps.py`) | `gpuroute-backannotate swaps_or_solution.json sheet.kicad_sch [...] [--in-place] [--dry-run] [--eco-report eco.md]` | Atomically back-annotate stub net labels in `.kicad_sch` files and emit manual ECO items for point-to-point wired pins (no `pcbnew` required) |
| `gpuroute-drc-diff` (`kicad/drc_diff.py`) | `gpuroute-drc-diff baseline/drc.rpt routed/drc.rpt [--json diff.json] [--show 10]` | Report only violations newly introduced by routing |

---

## Router `--param` Reference (`gpuroute.router.Params`)

### Negotiation &amp; Search

| Parameter | Default | Description |
|---|---|---|
| `max_iter` | `80` | Maximum PathFinder negotiation iterations |
| `pres0` | `2.0` | Initial present-congestion penalty factor |
| `pres_mult` | `2.5` | Multiplier applied to present-congestion penalty each iteration |
| `pres_max` | `2000.0` | Upper cap on present-congestion penalty (prevents GPU cost overflow) |
| `hist_inc` | `1.0` | History cost added per iteration on conflicted cells |
| `batch` | `gs` | Scheduling mode: `gs` (Gauss-Seidel, 1 net/batch), `disjoint`, or `jacobi` |
| `order` | `small-first` | Net ordering strategy |
| `astar` | `1` | Enable A\* heuristic pruning |
| `delta` | `4.0` | GPU delta-stepping bucket width (mm cost units) |
| `roi_margin` | `2.0` | Initial ROI padding around net bounding box (mm) |
| `fan_margin` | `1.5` | ROI padding for plane-net fan-out islands (mm) |
| `ripup` | `0` | Rip up stuck nets and blocking neighbors (`ripup_after`, `ripup_plateau`, `ripup_max_nets=12`) |
| `ripup_plateau` | `8` | Trigger rip-up after this many flat iterations at `pres_max` (up to `ripup_max_nets` worst nets even when the conflicting net set oscillates) |
| `cleanup` | `1` | Post-convergence clean-up pass (reroute each net alone with history off) |
| `smooth` | `1` | Octilinear smoothing of grid paths |

### Layer Direction &amp; Via Costs

| Parameter | Default | Description |
|---|---|---|
| `pref` | `-` | Preferred direction per routable layer: comma-separated `h`, `v`, or `-` (e.g. `-,v` or `h,v,h,v`) |
| `wrong_way` | `1.0` | Step cost multiplier perpendicular to a layer's preferred direction |
| `diag_cost` | `1.0` | Step cost multiplier for 45&deg; diagonal steps |
| `via_cost` | `1.5` | Via penalty in mm of track equivalent (polish defaults to `max(via_cost, 3.0)`) |
| `plane_via_cost` | `0.6` | Via cost in mm equivalent for plane-net fanout vias (`-1` = fall back to `via_cost` / `polish_via_cost`) |
| `plane_direct_drop` | `1` | Prefer direct POFV via-in-pad (`0 mm` track) or short local plane-via stubs (`plane_direct_mm=0.9`) over signal-layer daisy-chaining for plane-covered SMD pads |
| `pth_as_via` | `1` | Allow same-net PTH pad barrels to act as 0-cost layer-transition portals without emitting extra vias |
| `microvia_cost` | `0.85` | Cost multiplier for laser microvias (when `via_types` defines microvias) |
| `blind_via_cost` | `1.0` | Cost multiplier for mechanical blind vias |
| `buried_via_cost` | `1.1` | Cost multiplier for buried core vias |
| `allow_stacked_microvias` | `0` | Allow stacking microvias directly on top of adjacent microvia spans (`0` = staggered only) |
| `neck_down` | `0` | Off by default (`0`): nominal track width only, allowing neck-down only on nets with a pad physically unattachable at nominal width (`1` = allow globally, `-1` = strictly off everywhere) |
| `wchange` | `1.0` | Width-change (neck-down) transition penalty (mm equivalent; polish defaults to `max(wchange, 2.5, 3*b45)`) |
| `neck_factor` | `3.0` | Step cost multiplier on necked-down cells |
| `no_neck_first` | `1` | When `neck_down=1`, prefer full-width routes with 0 neck-down during polish whenever every island allows nominal width |
| `widen_necks` | `1` | Post-polish pass that restores necked-down runs to full nominal width (in place or via 45&deg; lateral nudge) |
| `pad_center` | `1` | Center-anchor PTH/pad terminals during polish, center SMD pad-to-pad jumpers, and snap pad ends to pad centers |

### Differential Pairs &amp; Serpentine Length Tuning

| Parameter | Default | Description |
|---|---|---|
| `diff_pairs` | `1` | Enable coupled differential-pair routing (`gpuroute.diffpair`) for pairs declared in `problem.json` / `.physics.json` (`diff_pairs`, `series_diff_pairs`) or auto-detected from KiCad `_P`/`_N` / `+`/`-` naming |
| `diff_pair_layer_pen` | `6.0` | Step cost multiplier on layers not used by the mate of a single-ended fallback differential pair (`<= 1.0` = off) |
| `diff_pair_via_sym_pen` | `6.0` | Millimeter-equivalent cost per via-count asymmetry between legs of a fallback differential pair |
| `length_tune` | `1` | Enable post-route 45&deg;-chamfered serpentine/trombone length &amp; intra-pair/series-chain skew tuning (`gpuroute.length_tune`) for `diff_pairs`, `series_diff_pairs`, and `length_groups` |

### Direction-Aware 45&deg; Polish

| Parameter | Default | Description |
|---|---|---|
| `polish` | `0` | Enable direction-aware post-route polish (`1` = on) |
| `polish_passes` | `2` | Maximum number of polish passes over all nets |
| `polish_min_gain` | `0.015` | Early-stop remaining polish passes when relative cost drop falls below this fraction (`0` = always run all `polish_passes`) |
| `polish_gpu` | `1` | Run polish search on GPU when using CUDA/HIP (`0` = CPU reference) |
| `b45` | `0.8` | Penalty for a 45&deg; bend (mm equivalent) |
| `b90` | `2.0` | Penalty for a 90&deg; bend (larger than `2 * b45` encourages chamfered corners) |
| `bexit` | `0.3` | Penalty for diagonal pad/via exit or entry (`< b45` avoids adding short stub bends into pads) |
| `via_head` | `1` | Carry trace heading through mid-air vias so post-via turns prefer 45&deg; chamfers over 90&deg; turns (PTH portals reset heading) |
| `pad_axis` | `0` | Enforce straight centre-line approach (`pad_approach` mm) on non-round pads |
| `polish_margin` | `3.0` | ROI padding around each net during polish (mm) |
| `polish_via_cost` | `-1.0` | Override `via_cost` during polish (`-1` = `max(via_cost, 3.0)`) |
| `via_near_mm` | `0.0` | Prefer vias within this distance of fixed copper (`via_far_cost`, `via_near_route`) |

### Post-Route Cleanup, Repathing &amp; Bus Spacing

| Parameter | Default | Description |
|---|---|---|
| `clean` | `0` | Enable staircase straightening, jog removal, and 45&deg; corner chamfering (`optimize.py`) |
| `jog_mm` | `0.5` | Maximum jog segment length eligible for removal (mm) |
| `chamfer_mm` | `0.25` | Target 45&deg; chamfer length on 90&deg; corners (mm) |
| `stair_mm` | `0.15` | Enable straightening of &ge;4-piece alternating staircases during `clean` (`0` = off) |
| `repath` | `0` | Negotiated multi-net repathing of staircase/jog/short-hop defect groups (`repath.py`) |
| `bus_space` | `1` | Re-space declared `.physics.json` `buses`, auto-detected component-pair buses, and parallel corridor runs evenly across available channel width (`optimize.space_buses`, up to `bus_max_gap_mm=3.0`) |
| `decap_first` | `0` | Route each IC power pin to its nearest decoupling cap (`decap_mm`) before the rest of the rail |

### Pour, Solder-Wicking &amp; Physics Guards

| Parameter | Default | Description |
|---|---|---|
| `pour_guard` | `1` | Reject post-route edits that split a `--pour-net` copper pour into additional islands |
| `pour_penalty` | `0.0` | Extra step-cost factor for routing through a pour-net's copper zone |
| `via_pad_gap` | `-1.0` | Hard copper-to-copper gap between vias and SMD pads (`-1` = rules default; e.g. `0.15` mm prevents solder wicking) |
| `keep_matched` | `1` | Preserve length-matched / coupled nets during polish and cleanup |
| `physics` | `1` | Honor `problem.json` physics cost profiles when present (`0` = ignore) |
| `current_vias` | `1` | Expand high-current layer transitions into multi-via arrays after routing |
| `return_vias` | `1` | Insert GND return vias near reference-plane-changing signal vias after routing |
