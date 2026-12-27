# Changelog

All notable changes to `gpuroute` are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.4.8] - 2026-12-26

### Added
- **Cross-layer / tight-pitch coupled diff-pair fanout via launch, polarity-swap crossover, multi-pad trunks &amp; summary logging (`gpuroute/diffpair.py`)**: Synthesizes short legal uncoupled fanout stubs and via pairs from tight-pitch (`0.40 mm`) or opposite-layer (`F.Cu` ↔ `B.Cu`) pads onto open inner/target layers (including staggered zero-crossing via-pair polarity swaps), supports 3–5 pad multi-pad coupled trunks with intermediate inline-termination / ESD tap stubs, and logs a concise `diff_pairs: X/Y coupled (...)` breakdown.
- **Polish early-stop &amp; deterministic `reduce_vias` yield cutoff (`gpuroute/router.py`, `gpuroute/optimize.py`, `docs/cli-reference.md`)**: Adds `Params.polish_min_gain = 0.015` to stop diminishing-return polish passes when relative cost drop is `< 1.5%`, and adds deterministic stall cutoffs (`max_stale_nets=6`, `max_pair_misses=6`) in `reduce_vias()`.

### Improved
- **Own-layer planar escape check for opposite-side keepout warnings (`gpuroute/kicad/export.py`)**: Checks whether an SMD pad has an unobstructed cardinal escape ray on its own copper layer past the keepout before raising a through-via-only opposite-side keepout warning under `allow_in_pad=False`, eliminating false alarms on galvanic isolation transformers straddling a bottom moat while continuing to warn on boxed-in interior pads and POFV (`allow_in_pad=True`).
- **`bus_spacing` trapezoid sliding across short 45° chamfers &amp; diagonal trunks (`gpuroute/optimize.py`)**: Extends `_trapezoid_shift` to all 8 directions (orthogonal and diagonal), falls back cleanly when adjacent 45° chamfer segments are too short/off-grid to intersect, and strips leading/trailing pad-attach pin cells on interior bus trunks.
- **Stepped fallback corner chamfering &amp; diagonal 90° corners (`gpuroute/optimize.py`)**: Removes the premature `break` in `Cleaner.chamfer()` so tight `0.40 mm`-pitch corners automatically fall back from `cmax` down to `2 → 1` grid cell when exact clearance checks reject wider cuts, and adds orthogonal-bridge chamfering for 90° diagonal-to-diagonal (`45° → -45°`) corners.

## [0.4.7] - 2026-12-26

### Added
- **Pre-route baseline pad-to-pad short detector (`gpuroute/problem.py`, `gpuroute/router.py`, `gpuroute/route.py`)**: Runs a sub-millisecond per-layer sweep-and-prune + exact primitive overlap check (`Problem.baseline_pad_shorts()`) before routing begins, logging overlapping different-net fixed pads, recording `baseline_shorts` in `solution.json`, and adding `--fail-on-baseline-shorts` (exits immediately with status `2` before iter 1).
- **Coupled diff-pair uncoupled breakout stubs (`gpuroute/diffpair.py`)**: Scans past pocketed launch points and routes short legal uncoupled single-ended breakout stubs around neighboring pads to laterally offset open coupled launch points so tight/asymmetric QFN, passive, and SOT-23 pad exits stay coupled instead of falling back to single-ended.

### Improved
- **Earlier 4–12 net plateau rip-up (`gpuroute/router.py`)**: Raises `Params.ripup_max_nets` to `12`, prevents `rip_flat` from resetting when conflicting net count fluctuates above `ripup_max_nets`, requires a meaningful drop (`>= max(4, 5%)`) to reset plateau counters, and rips up the top `ripup_max_nets` worst conflicting nets + blockers after `ripup_plateau=8` flat iterations at `pres_max`.
- **Polish stub pre-filtering (`gpuroute/optimize.py`)**: Pre-checks pinned spans before `meet`/`legal` in `Cleaner.fix_jog()`, hoists per-member `C.runs()`/`pieces()`/`C.pinned()` out of the anchor loop in `space_buses()`, pre-filters unshiftable diagonal/short/collinear/pinned stubs, and skips rollback re-stamping when zero moves occur.
- **Gated opposite-side keepout export warnings (`gpuroute/kicad/export.py`)**: Restricts through-via-only opposite-side SMD warnings to `no_vias` keepouts and, when `allow_in_pad=False`, only warns when the keepout blocks all four cardinal escape-ring directions around the pad (eliminating false alarms on fiducial and small single-pad keepouts).

## [0.4.6] - 2026-12-25

### Added
- **Differential-pair layer/via symmetry &amp; series-chain skew matching (`gpuroute/diffpair.py`, `gpuroute/router.py`, `gpuroute/gpu.py`, `gpuroute/length_tune.py`, `gpuroute/physics.py`)**: Enforces per-net layer-mismatch (`diff_pair_layer_pen`) and via-count asymmetry (`diff_pair_via_sym_pen`) penalties across CPU and GPU kernels for single-ended fallback diff pairs, expands coupled launch candidate search, adds multi-millimeter intra-pair trombone tuning, and supports end-to-end `series_diff_pairs` (`p_chain` / `n_chain`) across series passives/CMCs in `.physics.json`.
- **Direct plane-pad POFV &amp; short-stub via drops (`gpuroute/router.py`)**: Adds `plane_direct_drop=1`, `plane_direct_mm=0.9`, and dedicated-plane `plane_via_cost=0.6` so SMD pads sitting over a solid power/ground plane drop an immediate POFV via-in-pad (`0 mm` signal track) or short local plane stub instead of daisy-chaining across signal layers, while reserving signal-layer routing for off-plane pads.
- **First-class POFV &amp; via rule exposure (`gpuroute/kicad/export.py`, `gpuroute/kicad/sexpr_pcb.py`, `gpuroute/physics.py`)**: Exposes `--allow-in-pad`, `--via-pad-gap` (preserving explicit `0.0`), `--via-diameter`, and `--via-drill` CLI flags on `gpuroute-kicad-export` (both `pcbnew` and `sexpr` backends) alongside declarative loading from `.physics.json` (`CLI > .physics.json > board`).
- **Single-layer keepout opposite-side SMD export warning (`gpuroute/kicad/export.py`, `gpuroute/kicad/sexpr_pcb.py`)**: Warns during export when a partial-layer `no_vias`/`no_tracks` keepout overlaps opposite-side SMD pads under through-via-only rules.

### Improved
- **Earlier plateau rip-up &amp; hotspot blocker diagnostics (`gpuroute/router.py`)**: Adds `ripup_plateau=8` to break oscillating 2–6 net stalls at `pres_max` without waiting for identical net-set repetition, enables default diagnostic `plateau_iters=10`, and enriches `conflict_hotspots()` with nearby `blocking_pads`, `blocking_keepouts`, and `blocking_nets`.
- **Polish cleanup speed &amp; declared/component-pair bus spacing (`gpuroute/optimize.py`, `gpuroute/physics.py`, `gpuroute/problem.py`)**: Eliminates $O(K^2)$ re-scans on rejected candidates in `Cleaner.clean_net()` with lazy `octi_candidates()` generation, and extends `space_buses()` to handle explicit `.physics.json` `buses` (including 2-wire I2C pairs and interleaved multi-wire SPI buses) plus automatic component-endpoint `(refA, refB)` bus grouping.

## [0.4.5] - 2026-12-24

### Added
- **Native KiCad 10 `(version 20260206)` name-only `(net "NAME")` S-expression I/O (`gpuroute/kicad/sexpr_pcb.py`)**: Synthesizes deterministic internal net IDs when top-level numeric `(net id name)` declarations are absent, emits name-only `(net "NAME")` and `(via buried ...)` on KiCad 10+ import, and supports name-only pin-swap edits.
- **SWIG-free headless `kicad-cli` zone fill (`gpuroute/kicad/_compat.py`, `gpuroute/kicad/import_solution.py`)**: Automatically runs `kicad-cli pcb drc --refill-zones --save-board` when `--backend sexpr` is used without `--no-fill` on KiCad 10+, and accepts either an output directory or an explicit `.kicad_pcb` output file path.
- **Plateau hotspot diagnostics &amp; readable net logs (`gpuroute/router.py`, `gpuroute/route.py`)**: Added `--plateau-iters N`, `--plateau-stop`, and `--conflicts-out FILE.json` dumping top conflicting net names and `(X_mm, Y_mm, layer)` hotspot clusters, plus `name(id)` net labels across router logs.
- **Fast single-pass polish (`gpuroute/route.py`)**: Added `--fast-polish` (`polish=1, polish_passes=1, repath=0, polish_gpu=1`) for rapid placement-iteration loops.

### Improved
- **Elongated oval PTH thermal-spoke ripup (`gpuroute/router.py`)**: Expands thermal-ripup history halo by `+0.15 mm` on elongated oval PTH pads (`aspect >= 1.35`) and logs exact offending pad ref/num/coordinates plus a solid `zone_connect 2` hint if ripup rounds are exhausted.
- **Physics sidecar matching, hints &amp; inductor keepout SNR (`gpuroute/physics.py`, `gpuroute/physroute.py`)**: Infers suffix switch nodes (`*_SW`, `*_LX`, `*_BST`, `*_PHASE`), matches leading-slash sidecar net keys, promotes declared `diff_pairs` to `kind='diff'`, prints concise `physics hint:` diagnostics when expected profiles are zero, and tags/downgrades solid-plane-shielded DC power rails in `audit_inductor_keepout()` to `'info'` (with optional `ignore_plane_shielded=True`).

## [0.4.4] - 2026-12-24

### Added
- **Full KiCad 7 / 8 / 9 / 10 / 11 compatibility &amp; pure-Python S-expression backend (`gpuroute/kicad/_compat.py`, `gpuroute/kicad/sexpr_pcb.py`)**:
  - Added `--backend {auto,pcbnew,sexpr}` to `gpuroute-kicad-export` and `gpuroute-kicad-import`, automatically falling back to pure-Python `.kicad_pcb` S-expression I/O when SWIG `pcbnew` is absent (future-proof for KiCad 11).
  - Auto-dispatches headless DRC to `kicad-cli pcb drc` on KiCad 8/9/10/11 (falling back to `pcbnew.WriteDRCReport` on KiCad 7) and handles KiCad 8/9/10 SWIG API changes (`PCB_VIA` layer-indexed padstack overloads, `VIATYPE_BLIND`/`VIATYPE_BURIED`/`VIATYPE_THROUGH` enum changes, `BOARD.GetBoardPolygonOutlines`, `ZONE.Get/SetDoNotAllowZoneFills`, `GetLocalZoneConnection`, `std::optional` clearance/mask margins, and `PAD.SetPos0` removal).
  - Added containerized multi-version KiCad test suite (`docker/Dockerfile.kicad-test`, `tools/test_kicad_matrix.sh`, `tests/test_kicad10_compat.py`) verified 44/44 PASS across KiCad `7.0.11`, `8.0.9`, `9.0.9`, and `10.0.9`.
- **Power-stage star-ground synthesis &amp; FO-CLR-2 solder-wicking enforcement (`gpuroute/physroute.py`, `gpuroute/viapad.py`, `gpuroute/antipad.py`)**:
  - Added `synthesize_star_ground_island()` for compact switching-regulator ground islands with stitched return vias and `audit_inductor_keepout()` for under-inductor copper audits.
  - Enforced the `0.25 mm` via-to-SMD solder-mask dam (`FO-CLR-2`) across power-polygon, star-ground, and GSSG return-via synthesizers, plus standalone `viapad.audit_solder_wicking()`.

### Fixed
- **DFM silkscreen, Pin-1 &amp; fiducial polish (`gpuroute/kicad/dfm_polish.py`)**: Fixed rotated footprint reference-designator world-angle orientation, improved Pin-1 marker placement on 6-pin+ ICs, and enforced solder-mask-bridge clearance around global fiducials near copper pours.

## [0.4.3] - 2026-12-13

### Changed
- **Complete batteries-included `pip install gpuroute`**: Moved `scipy>=1.9` into base dependencies (keeping `[physics]` as a backward-compatible no-op extra) so the full 2-D EM field solver, crosstalk/TDR SI audit, thermal PDE, IR drop, placement, and pin-swapping suite works immediately after `pip install gpuroute`.
- **Packaged KiCad bridge (`gpuroute.kicad`) &amp; CLI commands**: Shipped the KiCad 7/8/9/10 bridge inside the wheel with `gpuroute-kicad-export`, `gpuroute-kicad-import`, `gpuroute-dfm-polish`, `gpuroute-backannotate`, and `gpuroute-drc-diff` entry points while keeping `kicad/*.py` backward-compatible in repo checkouts.

## [0.4.2] - 2026-12-13

### Added
- Published the self-contained 20-layer PCIe Gen5 ×16 AI accelerator showcase board (`examples/pcie5_20l_accelerator/` with full IPC-7351 QFN-24/QFN-16 footprints on `U17`/`U14`/`U15`, 0-DRC report, and 16 GHz SI audit) and refreshed the high-resolution `README.md` hero render with direct GitHub and KiCanvas inspect links.

## [0.4.1] - 2026-12-13

### Changed
- Updated PCBWorld-Bench (`109/109` Routing Clean Pass, `0.81 s/board` mean, `0.57 s` median, `87.9 s` total) and CUDA parity benchmarks in `README.md` and `STATUS.md` to NVIDIA GeForce RTX 5080 (`sm_120`).

## [0.4.0] - 2026-12-13

### Added
- **2-D EM stripline &amp; multi-conductor crosstalk field solver (`gpuroute/fieldsolve.py`)**: Added `stripline_impedance()`, `stripline_width_for()`, `pitch=` locked-centerline bisection, `prop_delay_ps_per_mm()`, and `multiconductor_matrix()` solving exact $N \times N$ Maxwell $\mathbf{C}, \mathbf{L}$ matrices for saturated NEXT/FEXT (dB) crosstalk.
- **Concentric curved (`PCB_ARC`) differential pairs &amp; rounded trombones (`gpuroute/optimize.py`)**: Added `fillet_diff_pairs_standalone()` and coupled differential-pair handling inside `fillet_solution()`, replacing paired 45° bends and trombone corners with exact concentric tangent arcs ($R_{\text{out}} = R_{\text{in}} + \text{pitch}$) preserving pair gap and zero intra-pair skew.
- **Reference-plane antipads, GSSG launches &amp; exact-span via minimization (`gpuroute/antipad.py`, `gpuroute/route.py`, `kicad/import_solution.py`)**: Added field-solved GND-safe pad antipads with intra-pair merging (`generate_pad_antipads`, `merge_rect_antipads`), oval differential-via antipads (`generate_diff_via_antipads`), arc-aware symmetric twin GND return-via stitching (`add_gssg_return_vias`), exact-span via stub minimization (`minimize_via_spans`), IPC-4761 backdrill table export (`export_backdrill_table`), and single-command CLI flags (`--exact-span`, `--antipads`, `--antipad-ref`, `--antipad-merge-gap`, `--gssg`, `--neckdowns`, `--backdrill-out`, `--f-nyquist`).
- **Fine-pitch HDI VIPPO BGA fanout &amp; pin-swap sync (`gpuroute/fanout.py`, `gpuroute/pinswap.py`, `kicad/import_solution.py`)**: Added concentric VIPPO microvia net-syncing during DDR/FPGA pin swaps, ring-0 outer-layer preservation and VIPPO-first 2+N+2 escape on `<= 0.60 mm` pitch HDI BGAs, and `--prune-dangling` in `kicad/import_solution.py` to remove unused pre-placed signal vias and orphaned outer-layer fanout stubs.
- **Glass-weave mitigation &amp; bank-aligned trombone bays (`gpuroute/diffpair.py`, `gpuroute/length_tune.py`)**: Added optional `weave_deg` periodic off-axis zig-zag routing on coupled differential trunks (`apply_fiber_weave_zigzag`) and `align_bank=True` longitudinal bay alignment across parallel length-matched bus lanes.
- **3-D electrical flight-time (`ps`) delay matching &amp; coupled differential trombones (`gpuroute/length_tune.py`)**: Added `net_delay_ps()`, `mode='delay_ps'` / `max_skew_ps` in `tune_length_group()`, `tune_coupled_pair()` lockstep 45° miter-offset differential trombones, uniform low-amplitude multi-wave accordion selection (`max_amp_mm`), and short-segment outward phase-matching fallback in `tune_diff_pair_skew()`.
- **HDI fanout-via coupled differential launch (`gpuroute/diffpair.py`)**: Inner-ring BGA differential pairs launch coupled directly from pre-existing HDI fanout escape vias on their preferred stripline layer (`dp['layer']`).
- **Post-route Signal Integrity audit (`gpuroute/si_check.py` / `gpuroute-sicheck`)**: Audits microstrip and stripline impedance, 2-D EM NEXT/FEXT dB crosstalk, segment-by-segment TDR impedance profiles (with antipad compensation), 3-D `ps` bus/pair skew, via-stub quarter-wave resonance, return GND via proximity, and Nyquist insertion loss.
- **Tapered neckdowns, teardrops, IR-drop power polygons &amp; DFM polish (`gpuroute/optimize.py`, `gpuroute/physroute.py`, `kicad/import_solution.py`, `kicad/dfm_polish.py`)**: Added `add_tapered_neckdowns()`, `synthesize_power_polygon()` verified via `gpuroute.sheet`, `--teardrops` and `power_pours` KiCad import, and standalone `kicad/dfm_polish.py` with 3D-body/mask-aware silkscreen placement (`--silk-mode all|ics|none`), Pin-1 markers, non-rectangular-outline global fiducials, and `User.Drawings` fab/impedance tables.

## [0.3.3] - 2026-12-11

### Added
- **Maximum board temperature cap (`--max-board-c` / `physics.defaults.max_board_c`)**: Adds an explicit maximum board temperature constraint enforced by `gpuroute.signoff` alongside exact steady-state isothermal equilibrium floor reporting.
- **Closed-loop 3D thermal via stitching (`physroute.add_thermal_vias` / `Params.thermal_vias`)**: Solves the 3D thermal field after routing, populates legally-checked Type VII thermal via arrays strictly inside declared exposed pads (`ep`), ties thermal vias and GND stitching rings around parts exceeding `max_board_c`, and re-solves to verify peak reduction.

### Fixed
- **Coupled differential-pair pad exits & launch selection (`gpuroute/diffpair.py`)**: Builds pair-dilated legality maps before launch selection so fine-pitch and long-pad connectors escape adjacent pad halos; selects diagonal-first vs. axis-first octilinear stubs to match trunk headings with tighter midpoint coupling; eliminates 180° miter fold-back hairpins and `135°` via-stub kinks; hard-rejects acute/backward (`> 95°`) turns; adds soft pad-proximity keep-clear cost; and orders outer-edge pairs first.
- **Outward differential-pair phase-bump tuning (`gpuroute/length_tune.py`)**: Uses strictly single-sided outward 45° bumps with a clean minimum amplitude (`>= max(0.24 mm, 1.1W)`) for differential pairs (eliminating micro-sawtooth ripples) and unstamps the partner leg during exact-geometry candidate checks.
- **Escalating mutual-pinch rip-up (`gpuroute/router.py`)**: Excludes `protected_nets` from rip-up blocker sets and widens the rip-up neighborhood (`1.5 → 2.5 mm`) on mutual pinches or repeated stalls.
- **Thermal source pad selection (`gpuroute/signoff.py`)**: Skips floating NC (`net=0`) pads when distributing heat across non-exposed-pad components.

## [0.3.2] - 2026-12-11

### Added
- **Per-layer routing cost bias (`--layer-cost` / `Params.layer_cost`)**: Supports explicit per-layer multipliers (e.g. `1.0,1.25`) or `auto` to keep opposite-layer underpasses short and local to crossings on single-sided SMD boards while preserving A* admissibility and CPU/GPU parity.
- **Plane-net fanout via cost (`Params.plane_via_cost`)**: Separates plane-drop via cost from signal layer-change via cost across CPU and GPU search/polish kernels so dense `GND`/power SMD arrays drop straight to solid internal planes instead of daisy-chaining across signal buses.
- **Placer structured 1-D array preservation & CLI controls (`gpuroute.placer`)**: Added `--max-move` CLI override, comma-separated reference list support alongside regexes in `--movable`, and coherent 1-D passive array detection/gutter nudging (`_detect_arrays`, `_nudge_arrays`).

### Fixed
- **Placer zero-overlap legalization**: Replaced single-grid inflated occupancy (which double-counted margins and could leave unplaced passives overlapping moved QFN pads) with dual occupancy (`occ_real` + `occ_guard`) and a progressive fallback ladder guaranteeing zero courtyard overlaps.
- **Via-reduction detour cap (`optimize.reduce_vias`)**: Bounded single-net and pairwise detour budgets (`max_detour_per_via=3.5`, `max_total_detour=10.0`, 18% relative cap) to prevent board-wrapping detours on multi-via nets.

## [0.3.1] - 2026-12-06

### Fixed
- Converted `README.md` image `src` and documentation links to absolute GitHub URLs so showcase renders and links display properly on PyPI.

## [0.3.0] - 2026-12-06

### Added
- **KiCad CLI & Workflow Parity**:
  - Added `--reroute-unlocked` and `--optimize-only` to keep locked copper fixed while rerouting or polishing unlocked tracks/vias (`kicad/export.py`, `gpuroute.route`), plus `--replace-unlocked` and atomic `--in-place` (with `.bak` backup) in `kicad/import_solution.py`.
  - Added selective routing (`--only-net` globs, `--only-netclass`, `--region`), layer/via controls (`--disable-layer`, `--no-vias` global or per-netclass), `--auto-pour`, `--best-effort` conflict-free partial output, `--progress-json`, and presets (`--preset fast|balanced|quality|single-sided`).
- **KiCad PCM Action Plugin (`kicad_plugin/`)**:
  - Added a clean-room KiCad 7/8/9 `ActionPlugin` (`Route with gpuroute`) with a `wxPython` configuration dialog, live progress bar &amp; log, **Stop &amp; Keep Best** graceful cancellation, in-place undoable board updates, and a PCM zip packager (`tools/build_kicad_pcm.py`).
- **Cross-Platform Prebuilt CPU Wheels**:
  - Added portable `GR_API` C++17 exports in `csrc/cpu_core.cpp`, prebuilt `.so`/`.dylib`/`.dll` loading in `gpuroute/core.py`, `GPUROUTE_BUILD_NATIVE=1` wheel building in `setup.py`, and `.github/workflows/wheels.yml` (`cibuildwheel` across Linux, macOS, and Windows).
- **Specctra `.dsn` / `.ses` Bridge (`gpuroute-dsn`)**:
  - Added clean-room Specctra DSN parser and SES session writer in `gpuroute/dsn.py` with full CLI support and KiCad round-trip DRC verification (`tests/test_dsn_ses.py`).
- **Via Reduction, Tangent-Arc Corner Fillets &amp; Multi-Via Fallback**:
  - Added cooperative multi-net via reduction (`optimize.reduce_vias`, enabled in `--preset quality` or `--param reduce_vias=1`), exact-clearance tangent-arc corner filleting (`--fillets MM` / `fillet_mm`, emitted as native KiCad `PCB_ARC`), and automatic `.kicad_pro` `via_dimensions` fallback via export in `kicad/export.py`.

## [0.2.0] - 2026-12-06

### Added
- **24-Layer PCB Stackup Support (CPU &amp; GPU)**:
  - Lifted `NSMAX` to `49` (supporting up to 24 copper layers / 24 routable layers) and widened `plane_site` to `uint32_t` physical-layer bitmasks across CPU/GPU kernels and Python model/router so `--pour-net` and multi-plane stackups work on all 24 copper layers.
  - Added dual-path GPU kernels (`k_relax_gmem`, `k_relax_dir_gmem`) with automatic `maxSharedMemoryPerBlock` fallback for high-layer boards (6–24 layers) while keeping zero-overhead shared-memory fast paths on 2–4 layer boards.
  - Extended `gpuroute.render` palette to all 24 copper layers (`F.Cu`, `In1.Cu`–`In22.Cu`, `B.Cu`) with span-filtered via rendering.
- **Blind, Buried, and Laser Microvia (HDI) Routing**:
  - Backward-compatible `via_types` schema in `problem.json` (up to 16 via types per board) with per-via-type exact-geometry legality, per-span drill/copper clearance, stacked vs. staggered microvia rules, and laser microvia-in-pad (`allow_in_pad`) support.
  - HDI-aware `gpuroute.fanout`, `gpuroute.viapad`, `gpuroute.signoff` (microvia aspect-ratio &amp; per-span drill checks), `kicad/export.py`, and `kicad/import_solution.py` (`VIATYPE_MICROVIA` / `VIATYPE_BLIND_BURIED` / `VIATYPE_THROUGH` + `--empty` baseline mode).
- **Coupled Differential-Pair Routing &amp; Serpentine Length/Skew Tuning**:
  - New `gpuroute.diffpair` module: pair-inflated centreline routing with constant intra-pair gap, 45&deg; mitered parallel P/N tracks, symmetric via pairs at layer changes, and auto-extraction of KiCad diff pairs in `kicad/export.py`.
  - New `gpuroute.length_tune` module: 45&deg;-chamfered trombone/serpentine meander synthesis for intra-pair skew and bus `length_groups` (including `.kicad_dru` `skew`/`length` rules), verified in `gpuroute.signoff`.
- **Routing Aesthetics &amp; Hand-Routed Defaults**:
  - Turned neck-down off by default (`neck_down=0`) with automatic per-net fallback for physically trapped/unattachable fine-pitch pads, plus `no_neck_first=1` and post-polish `widen_necks`.
  - Added 0-cost PTH-as-via layer-transition portals (`pth_as_via=1`, `vblock == 255`) across CPU and GPU kernels (`−39%` vias across PCBWorld-Bench).
  - Enabled `via_head=1`, `pad_center=1` (`0/1,568` off-center PTH pads), `bus_space=1` (with pad-terminated end-piece 45&deg; dog-leg spreading), `center_smd_jumpers`, `reduce_bends`, default staircase elimination, and tuned bend/exit defaults (`b45=0.8`, `b90=2.0`, `bexit=0.3`).
- **PCBWorld-Bench Harness &amp; Example 08**:
  - Added `benchmarks/pcbworld_bench.py` (`D3-A` + `D3-B`, 109 real KiCad boards evaluated through native KiCad DRC: **109/109 Routing Clean Pass**, **0.81 s/board** mean on RTX 5080).
  - Added `examples/08_6layer_motor_esc.py` (6-layer 2 oz 4-in-1 FOC motor ESC fixture with showcase renders).
- **Non-Editable Wheel &amp; Cache Packaging**:
  - Added `setup.py` `build_py` hook to bundle `csrc/` into non-editable wheel installs, automatic `~/.cache/gpuroute/build` fallback when `<repo>/build` is absent or read-only, and source-hash `.meta` invalidation in `gpuroute/core.py` and `gpuroute/gpu.py`.
- **Tests &amp; Examples**:
  - Added `tests/test_hdi_multilayer.py`, `tests/test_diffpair_tuning.py` (including live 6-layer KiCad HDI + diff-pair + serpentine DRC round-trip), expanded `tests/test_pcb_regressions.py` and `tests/test_optimize.py`, and added `examples/06_hdi_12layer_microvias.py` and `examples/07_diffpair_and_length_tuning.py`.

### Fixed
- Guarded zero-cost transitions in `csrc/gpu_core.cu` (`relax_tile_impl`, `relax_tile_dir_shm`, `relax_tile_dir_gmem`) against Bellman-Ford equal-distance parent-pointer cycles at 0-cost PTH portals.
- Fixed VIPPO/hole-clearance symmetry in `csrc/cpu_core.cpp`, `gpuroute/physroute.py`, and KiCad 7 `PCB_TEXT` copper bbox + empty `LT_POWER` layer export in `kicad/export.py`.
- Fixed 2-D `vblock` indexing and polish-cost parity checks in `tests/test_parity.py` and `tests/test_parity_dir.py`.

## [0.1.0] - 2026-12-02

### Added
- **Core Autorouter (`gpuroute.route`, `gpuroute.router`, `gpuroute.model`)**:
  - Exact-geometry obstacle rasterization (pads, locked tracks/vias, board outlines with milled cutouts, keepouts, mounting holes, per-netclass and `.kicad_dru` clearance matrices).
  - PathFinder negotiated-congestion router with CUDA (`nvcc`), ROCm/HIP (`hipcc`), and multi-threaded C++17 CPU backends sharing `< 1e-6` cost parity.
  - Direction-aware 45&deg; polish (`b45`, `b90`, `bexit`, `via_head`, `pad_axis`), octilinear cleanup (`clean`), multi-net defect repathing (`repath`), parallel bus spacing (`bus_space`), decap-first routing (`decap_first`), pour guards (`pour_guard`), and via-to-pad solder-wicking guards (`via_pad_gap`).
  - Deterministic, byte-identical `problem.json` and `solution.json` output (`*.timing.json` split).
- **KiCad 7 / 8 / 9 Integration (`kicad/`)**:
  - `kicad/export.py` (`.kicad_pcb` + `.kicad_pro` + `.kicad_dru` including KiCad 8/9 selectors), `kicad/import_solution.py` (safe zone refill &amp; DRC), and `kicad/drc_diff.py`.
- **Placement &amp; Fanout (`gpuroute.placer`, `gpuroute.placecheck`, `gpuroute.fanout`)**:
  - Data-driven placement and fab rules in `gpuroute/rules/*.json` with auto-generated `docs/placement-and-fanout.md`.
  - Congestion-aware placement with optional double-sided assignment and courtyard/keepout/decap checks.
  - Automatic BGA (dog-bone &amp; VIP), QFN (thermal pad arrays), fine-pitch connector, and passive fanout.
- **Physics-Aware Routing &amp; Sign-Off (`gpuroute.physics`, `gpuroute.physroute`, `gpuroute.fieldsolve`, `gpuroute.signoff`)**:
  - IPC-2152 / IPC-2221 ampacity sizing, 2-D Laplace impedance solver, GPU/CPU 2-D sheet &amp; 3-D thermal PDE solver (`csrc/gpu_sheet.cu`), orthogonal high-current via arrays, and GND return-via insertion.
- **Visualization &amp; Examples (`gpuroute.render`, `examples/`)**:
  - Zero-KiCad PNG renderer supporting multi-layer (2/4/6+) copper and interior board cutouts.
  - Self-contained runnable examples (`examples/01`–`05`), sidecar templates, CLI reference, and GitHub Actions CPU CI.
