#!/usr/bin/env python3
"""gpuroute command line: problem.json -> solution.json

    python3 -m gpuroute.route problem.json solution.json [--preset fast|balanced|quality|single-sided]
        [--pitch 0.05] [--backend auto|cpu|cuda|hip] [--device N]
        [--skip-net NAME] [--only-net GLOB] [--only-netclass CLASS] [--region X0,Y0,X1,Y1]
        [--disable-layer LAYER] [--no-vias [CLASS ...]] [--pour-net NAME] [--auto-pour]
        [--reroute-unlocked] [--optimize-only] [--best-effort] [--param name=value ...]
"""
import argparse
import fnmatch
import hashlib
import json
import signal
import sys
import time

from . import __version__
from .devices import detect_backend
from .model import Model
from .problem import Problem
from .router import Params, Router

PRESETS = {
    'fast': dict(max_iter=80, polish=0, clean=1, bus_space=0, ripup=1, repath=0),
    'balanced': dict(max_iter=200, polish=1, polish_passes=2, clean=1, bus_space=1, ripup=1, repath=0, flyby_esd=1),
    'quality': dict(max_iter=300, polish=1, polish_passes=3, clean=1, bus_space=1, ripup=1, repath=1,
                    via_head=1, pth_as_via=1, no_neck_first=1, widen_necks=1, decap_first=1, flyby_esd=1,
                    reduce_vias=1),
    'single-sided': dict(max_iter=200, polish=1, polish_passes=2, clean=1, bus_space=1, ripup=1),
}


def parse_region(spec):
    parts = [p.strip() for p in spec.split(',')]
    if len(parts) != 4:
        raise ValueError(f'invalid --region {spec!r}: expected x0,y0,x1,y1')
    x0, y0, x1, y1 = (float(p) for p in parts)
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def split_unlocked(prob_d):
    """Separate unlocked tracks/vias out of fixed copper into unlocked_tracks/unlocked_vias (in-place)."""
    locked_t, unl_t = [], list(prob_d.get('unlocked_tracks') or [])
    for t in prob_d.get('tracks', ()):
        if t.get('locked', False):
            locked_t.append(t)
        else:
            unl_t.append(t)
    locked_v, unl_v = [], list(prob_d.get('unlocked_vias') or [])
    for v in prob_d.get('vias', ()):
        if v.get('locked', False):
            locked_v.append(v)
        else:
            unl_v.append(v)
    prob_d['tracks'] = locked_t
    prob_d['vias'] = locked_v
    if unl_t or unl_v:
        prob_d['unlocked_tracks'] = unl_t
        prob_d['unlocked_vias'] = unl_v
    return dict(tracks=unl_t, vias=unl_v)


def detect_pour_nets(prob_d):
    """Return sorted list of net names that own non-teardrop copper zones on routable signal layers,
    excluding nets that already have a dedicated non-routable plane layer (so 4+ layer boards still
    stitch pads cleanly to their solid plane instead of relying on fractured signal-layer pours)."""
    routable = {l['name'] for l in prob_d.get('layers', ()) if l.get('routable')}
    plane_layers = {l['name'] for l in prob_d.get('layers', ()) if not l.get('routable')}
    id_to_name = {n['id']: n['name'] for n in prob_d.get('nets', ()) if n.get('id', 0) > 0 and n.get('name')}
    has_plane = set()
    found = set()
    for z in prob_d.get('zones', ()):
        if z.get('teardrop'):
            continue
        nid = z.get('net', 0)
        if nid not in id_to_name:
            continue
        zlays = z.get('layers', ())
        if any(L in plane_layers for L in zlays):
            has_plane.add(nid)
        if any(L in routable for L in zlays):
            found.add(nid)
    return sorted(id_to_name[nid] for nid in (found - has_plane))


def _nets_touching_region(prob_d, region):
    x0, y0, x1, y1 = region
    hit = set()

    def _in(x, y):
        return x0 <= x <= x1 and y0 <= y <= y1

    for p in prob_d.get('pads', ()):
        if p.get('net', 0) > 0 and _in(p['pos'][0], p['pos'][1]):
            hit.add(p['net'])
    for t in prob_d.get('tracks', ()):
        if t.get('net', 0) > 0 and (_in(t['a'][0], t['a'][1]) or _in(t['b'][0], t['b'][1])):
            hit.add(t['net'])
    for v in prob_d.get('vias', ()):
        if v.get('net', 0) > 0 and _in(v['pos'][0], v['pos'][1]):
            hit.add(v['net'])
    return hit


def prepare_problem_options(prob_d, skip_nets=(), only_nets=(), only_netclasses=(), region=None,
                            disable_layers=(), pour_nets=(), auto_pour=False,
                            reroute_unlocked=False, optimize_only=False):
    """Apply CLI/plugin workflow filters to prob_d (mutating prob_d) and return (skip_set, pour_list, initial_sol)."""
    initial_sol = None
    if reroute_unlocked or optimize_only:
        initial_sol = split_unlocked(prob_d)
        if not optimize_only:
            initial_sol = None
    if disable_layers:
        dis = set(disable_layers)
        known = {l['name'] for l in prob_d.get('layers', ())}
        unknown = sorted(dis - known)
        if unknown:
            raise ValueError(f'unknown --disable-layer name(s): {", ".join(unknown)}')
        for l in prob_d['layers']:
            if l['name'] in dis:
                l['routable'] = False
        if not any(l.get('routable') for l in prob_d['layers']):
            raise ValueError('cannot disable all routable copper layers')
    pours = list(pour_nets or ())
    if auto_pour:
        for nm in detect_pour_nets(prob_d):
            if nm not in pours:
                pours.append(nm)
    skip = set(skip_nets or ())
    if only_nets or only_netclasses or region is not None:
        reg_ids = _nets_touching_region(prob_d, region) if region is not None else None
        nc_set = set(only_netclasses or ())
        for n in prob_d.get('nets', ()):
            if n.get('id', 0) <= 0 or not n.get('name'):
                continue
            nm = n['name']
            keep = True
            if only_nets and not any(fnmatch.fnmatchcase(nm, pat) for pat in only_nets):
                keep = False
            if nc_set and n.get('netclass', '') not in nc_set:
                keep = False
            if reg_ids is not None and n['id'] not in reg_ids:
                keep = False
            if not keep:
                skip.add(nm)
    return skip, pours, initial_sol


def timing_path(solution):
    return (solution[:-5] if solution.endswith('.json') else solution) + '.timing.json'


def split_timing(sol):
    """Move the run-dependent numbers out of the solution (into <solution>.timing.json): wall times, and the GPU
    work counters (sweeps / tiles depend on how the hardware schedules the tiles, not on the result). What stays is a
    function of (problem, parameters, backend) alone, so the same inputs give a byte-identical solution.json."""
    st = sol['stats']
    timing = {k: st.pop(k) for k in list(st) if k.endswith('_s') or k.startswith('gpu_')}
    timing['iter_seconds'] = [h.pop('seconds', None) for h in sol.get('history', [])]
    return timing


def digest(sol):
    """sha256 of the routed result (tracks, vias, unrouted islands, conflicts, and any pin swaps) in canonical JSON."""
    keep = {k: sol[k] for k in ('tracks', 'vias', 'unrouted', 'conflicts')}
    if sol.get('pin_swaps'):
        keep['pin_swaps'] = sol['pin_swaps'].get('swaps', [])
    return hashlib.sha256(json.dumps(keep, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _parse_param(spec):
    if '=' not in spec:
        raise SystemExit(f'invalid --param {spec!r}: expected name=value')
    k, v = spec.split('=', 1)
    if not hasattr(Params, k):
        raise SystemExit(f'unknown --param {k!r}')
    t = type(getattr(Params, k))
    lv = v.strip().lower()
    if t is bool:
        if lv in ('1', 'true', 'yes', 'on'):
            return k, True
        if lv in ('0', 'false', 'no', 'off'):
            return k, False
        raise SystemExit(f'invalid boolean value {v!r} for --param {k}')
    if t is int:
        if lv in ('true', 'yes', 'on'):
            return k, 1
        if lv in ('false', 'no', 'off'):
            return k, 0
    return k, t(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('problem', help='input problem.json path')
    ap.add_argument('solution', help='output solution.json path')
    ap.add_argument('--preset', choices=tuple(PRESETS), default=None,
                    help='routing quality/speed preset (explicit --param flags override preset values)')
    ap.add_argument('--pitch', type=float, default=0.05, help='routing grid pitch in mm (default: 0.05)')
    ap.add_argument('--backend', default='auto', choices=('auto', 'cpu', 'cuda', 'hip'),
                    help='compute backend (default: auto; prefers CUDA/HIP when available, else CPU)')
    ap.add_argument('--skip-net', action='append', default=[], help='net name to skip routing (repeatable)')
    ap.add_argument('--only-net', action='append', default=[],
                    help='route only nets matching this name/glob pattern (repeatable)')
    ap.add_argument('--only-netclass', action='append', default=[],
                    help='route only nets belonging to this netclass (repeatable)')
    ap.add_argument('--region', default=None,
                    help='route only nets touching bounding box x0,y0,x1,y1 (mm)')
    ap.add_argument('--disable-layer', action='append', default=[],
                    help='disable routing on this copper layer (repeatable, e.g. F.Cu)')
    ap.add_argument('--no-vias', nargs='*', default=None,
                    help='forbid vias globally (no args) or for listed netclass names')
    ap.add_argument('--pour-net', action='append', default=[],
                    help="net whose copper pour on a routing layer counts as its plane (tracks end in it, no via)")
    ap.add_argument('--auto-pour', action='store_true',
                    help='automatically treat signal-layer copper zones as pour nets')
    ap.add_argument('--reroute-unlocked', action='store_true',
                    help='treat only locked tracks/vias as fixed; rip up and reroute unlocked tracks/vias')
    ap.add_argument('--optimize-only', action='store_true',
                    help='load unlocked tracks/vias and run post-route polish/cleanup without PathFinder rip-up')
    ap.add_argument('--best-effort', action='store_true',
                    help='if conflicts remain after max_iter (or stop), drop minimal conflicting nets for 0-conflict output')
    ap.add_argument('--fail-on-baseline-shorts', action='store_true',
                    help='abort immediately before routing if pre-existing overlapping different-net pads are detected')
    ap.add_argument('--fast-polish', action='store_true',
                    help='single-pass GPU-accelerated polish (polish=1, polish_passes=1, repath=0) for fast placement loops')
    ap.add_argument('--plateau-iters', type=int, default=0,
                    help='dump top conflicting net names & (x, y, layer) hotspots after N flat iterations at pres_max')
    ap.add_argument('--plateau-stop', action='store_true',
                    help='exit negotiation early when --plateau-iters triggers')
    ap.add_argument('--conflicts-out', default=None,
                    help='write residual/plateau conflict hotspot clusters JSON to this path when conflicts remain')
    ap.add_argument('--fillets', type=float, default=0.0,
                    help='tangent-arc corner fillet radius in mm (0 = off; emits PCB_ARC segments)')
    ap.add_argument('--layer-cost', default='',
                    help='per-routable-layer step cost multipliers >= 1.0 (e.g. "1.0,1.25" or "auto")')
    ap.add_argument('--max-board-c', type=float, default=None,
                    help='maximum board temperature target in C (overrides physics.defaults.max_board_c)')
    ap.add_argument('--pin-swap', default='off', choices=('off', 'auto', 'ddr', 'explicit'),
                    help='pre-route DDR bit/byte and FPGA pin/diff-pair swapping (default: off)')
    ap.add_argument('--pin-swap-ref', action='append', default=[],
                    help='restrict auto DDR pin/byte swapping to these component reference(s) (repeatable)')
    ap.add_argument('--no-byte-swap', action='store_true',
                    help='with --pin-swap auto/ddr, allow intra-byte bit swaps only (disable byte-lane swaps)')
    ap.add_argument('--lock-dq0', action='store_true',
                    help='with --pin-swap auto/ddr, keep bit 0 (DQ0/DQ8/...) fixed for DDR training/MPR')
    ap.add_argument('--keep-nibble', action='store_true',
                    help='with --pin-swap auto/ddr, restrict bit swaps within 4-bit nibbles (DQ0..3, DQ4..7)')
    ap.add_argument('--swaps-out', default=None,
                    help='write pin-swap manifest JSON (for kicad/backannotate_swaps.py)')
    ap.add_argument('--exact-span', action='store_true',
                    help='shrink signal via spans to exact [min_layer, max_layer] connected layers (eliminates stubs)')
    ap.add_argument('--antipads', action='store_true',
                    help='generate GND-safe reference-plane pad antipads and shared diff-via antipads')
    ap.add_argument('--antipad-ref', action='append', default=[],
                    help='with --antipads, restrict pad antipads to these component ref(s) (repeatable)')
    ap.add_argument('--antipad-merge-gap', type=float, default=0.18,
                    help='with --antipads, max gap (mm) to merge adjacent signal-pad voids without swallowing GND (default: 0.18)')
    ap.add_argument('--gssg', action='store_true',
                    help='place symmetric twin GND return vias straddling differential layer-transition via pairs')
    ap.add_argument('--neckdowns', action='store_true',
                    help='add symmetric stepped tapered neckdowns where narrow traces enter wider pads')
    ap.add_argument('--backdrill-out', default=None,
                    help='export IPC-4761 backdrill table (.csv or .json) for remaining through-via stubs')
    ap.add_argument('--f-nyquist', type=float, default=16.0,
                    help='with --backdrill-out, Nyquist frequency in GHz for stub resonance check (default: 16.0)')
    ap.add_argument('--progress-json', action='store_true',
                    help='emit NDJSON progress events to stdout for GUI/plugin integration')
    ap.add_argument('--param', action='append', default=[], help='override router parameter name=value (repeatable)')
    ap.add_argument('--threads', type=int, default=1, help='CPU backend: worker threads (default: 1)')
    ap.add_argument('--save-routes', help='write a routes checkpoint (npz) after smoothing')
    ap.add_argument('--save-final', help='write a routes checkpoint (npz) of the final routes')
    ap.add_argument('--resume', help='start from a routes checkpoint: polish and later passes only')
    ap.add_argument('--device', type=int, default=None,
                    help='GPU backends: device index among the visible ones (default $GPUROUTE_DEVICE or 0)')
    ap.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    a = ap.parse_args()
    if a.threads < 1:
        raise SystemExit(f'--threads must be >= 1 (got {a.threads})')
    if a.pitch <= 0:
        raise SystemExit(f'--pitch must be > 0 (got {a.pitch})')
    backend = detect_backend() if a.backend == 'auto' else a.backend
    kw = dict(PRESETS[a.preset]) if a.preset else {}
    if a.best_effort:
        kw['best_effort'] = 1
    if a.fast_polish:
        kw.update(polish=1, polish_passes=1, repath=0, polish_gpu=1)
    if a.plateau_iters > 0:
        kw['plateau_iters'] = a.plateau_iters
    if a.plateau_stop:
        kw['plateau_stop'] = 1
        if kw.get('plateau_iters', 0) <= 0:
            kw['plateau_iters'] = 15
    if a.fillets > 0:
        kw['fillet_mm'] = a.fillets
    if a.layer_cost:
        kw['layer_cost'] = a.layer_cost
    if a.optimize_only and 'polish' not in kw:
        kw.setdefault('polish', 1)
        kw.setdefault('clean', 1)
    kw.update(dict(_parse_param(s) for s in a.param))
    no_vias = False
    if a.preset == 'single-sided' and a.no_vias is None:
        no_vias = True
    elif a.no_vias is not None:
        no_vias = True if len(a.no_vias) == 0 else list(a.no_vias)
    region = parse_region(a.region) if a.region else None
    t0 = time.perf_counter()
    with open(a.problem) as f:
        prob_d = json.load(f)
    try:
        skip_nets, pour_nets, initial_sol = prepare_problem_options(
            prob_d, skip_nets=a.skip_net, only_nets=a.only_net, only_netclasses=a.only_netclass,
            region=region, disable_layers=a.disable_layer, pour_nets=a.pour_net,
            auto_pour=a.auto_pour, reroute_unlocked=a.reroute_unlocked, optimize_only=a.optimize_only,
        )
    except ValueError as e:
        raise SystemExit(str(e))
    if kw.get('via_pad_gap', -1.0) >= 0:
        prob_d.setdefault('rules', {})['via_pad_gap'] = kw['via_pad_gap']
    if a.max_board_c is not None and prob_d.get('physics'):
        prob_d['physics'].setdefault('defaults', {})['max_board_c'] = a.max_board_c
    phys_on = bool(prob_d.get('physics')) and kw.get('physics', Params.physics)
    swap_manifest = None
    if a.pin_swap != 'off':
        from . import pinswap
        prob_d, swap_manifest = pinswap.optimize_swaps(
            prob_d, mode=a.pin_swap, refs=a.pin_swap_ref or None,
            allow_byte_swap=not a.no_byte_swap, lock_dq0=a.lock_dq0, keep_nibble=a.keep_nibble, apply=True,
        )
        if a.swaps_out:
            with open(a.swaps_out, 'w') as f:
                json.dump(swap_manifest, f, indent=2)
    if phys_on:
        from .physics import prepare
        prepare(prob_d)
    prob = Problem(prob_d)
    base_shorts = prob.baseline_pad_shorts()
    if base_shorts:
        print(f'WARNING: {len(base_shorts)} pre-existing baseline pad-to-pad short(s) detected before routing:',
              file=sys.stderr)
        for sh in base_shorts[:8]:
            lays = ','.join(sh['layers'])
            print(f"  baseline short: {sh['pad_a']} ({sh['net_a']}) overlaps {sh['pad_b']} ({sh['net_b']}) "
                  f"on {lays} at ({sh['pos'][0]:.2f}, {sh['pos'][1]:.2f}) mm (overlap {sh['overlap_mm']:.3f} mm)",
                  file=sys.stderr)
        if a.fail_on_baseline_shorts:
            raise SystemExit(2)
    model = Model(prob, a.pitch, skip_nets=skip_nets, pour_nets=pour_nets, no_vias=no_vias)
    t1 = time.perf_counter()
    if backend == 'cpu':
        from .core import CpuCore
        core = CpuCore(a.threads)
    elif backend in ('cuda', 'hip'):
        from .gpu import GpuCore
        core = GpuCore(backend, a.device)
        print(f'{backend}: {core.device}')
    else:
        raise SystemExit(f'unknown backend {backend}')
    stop_flag = [False]

    def _on_stop(signum, frame):
        stop_flag[0] = True

    old_sigint = signal.signal(signal.SIGINT, _on_stop)
    old_sigterm = signal.signal(signal.SIGTERM, _on_stop)
    progress_cb = (lambda ev: print(json.dumps({'gpuroute_progress': ev}), flush=True)) if a.progress_json else None
    r = Router(model, core, Params(**kw))
    try:
        ok = r.run(resume=a.resume, save=a.save_routes, initial_solution=initial_sol,
                   optimize_only=a.optimize_only, stop_check=lambda: stop_flag[0], progress_cb=progress_cb)
    finally:
        signal.signal(signal.SIGINT, old_sigint)
        signal.signal(signal.SIGTERM, old_sigterm)
    if a.save_final:
        r.save_routes(a.save_final)
    sol = r.solution()
    if swap_manifest and swap_manifest.get('swaps'):
        sol['pin_swaps'] = swap_manifest
        sol['stats']['pin_swaps'] = len(swap_manifest['swaps'])
    if phys_on and ok:
        from . import physroute
        st = {}
        if r.p.current_vias:
            st['phys_via_arrays'] = physroute.expand_via_arrays(prob_d, sol)['expanded']
            c = physroute.add_current_vias(prob_d, sol)
            st.update(phys_current_vias=c['added'], phys_current_short=len(c['short']))
        if r.p.return_vias:
            c = physroute.add_return_vias(prob_d, sol)
            st.update(phys_return_vias=c['added'], phys_return_needed=c['needed'], phys_return_failed=c['failed'])
        if r.p.thermal_vias and any(pa.get('power_w') for pa in (prob_d.get('physics', {}).get('parts') or {}).values()):
            tb = 'numpy' if backend == 'cpu' else backend
            c = physroute.add_thermal_vias(prob_d, sol, max_board_c=a.max_board_c, backend=tb)
            st.update(phys_thermal_vias=c['added'], phys_t_before_c=c['t_before_c'],
                      phys_t_after_c=c['t_after_c'], phys_t_target_c=c['target_c'])
        sol['stats'].update(st)
    if a.exact_span or a.antipads or a.gssg or a.neckdowns or a.backdrill_out:
        from . import antipad, optimize
        si_st = {}
        if a.exact_span:
            mr = antipad.minimize_via_spans(prob_d, sol, exact=True)
            si_st.update(exact_span_shrunk=mr['vias_shrunk'], max_stub_mm=mr['max_stub_after_mm'])
        if a.neckdowns:
            si_st['neckdowns_added'] = optimize.add_tapered_neckdowns(prob_d, sol)
        if a.antipads:
            pad_aps = antipad.generate_pad_antipads(
                prob_d, pad_refs=a.antipad_ref or None,
                exclude_power_gnd=True, merge_gap_mm=a.antipad_merge_gap,
            )
            via_aps = antipad.generate_diff_via_antipads(prob_d, sol)
            sol.setdefault('antipads', []).extend(pad_aps + via_aps)
            si_st['antipads_added'] = len(pad_aps) + len(via_aps)
        if a.gssg:
            _, gst = antipad.add_gssg_return_vias(prob_d, sol)
            si_st.update(gssg_twins=gst['twins_placed'], gssg_added=gst['total_added'])
        if a.backdrill_out:
            bd_csv = a.backdrill_out if a.backdrill_out.lower().endswith('.csv') else None
            bd_json = a.backdrill_out if a.backdrill_out.lower().endswith('.json') else None
            if bd_csv is None and bd_json is None:
                bd_csv = a.backdrill_out
            rows = antipad.export_backdrill_table(
                prob_d, sol, f_nyquist_ghz=a.f_nyquist, csv_path=bd_csv, json_path=bd_json,
            )
            si_st['backdrill_vias'] = len(rows)
        sol['stats'].update(si_st)
    t2 = time.perf_counter()
    sol['stats'].update(backend=backend, pitch=a.pitch)
    timing = split_timing(sol)
    timing.update(model_s=t1 - t0, route_s=t2 - t1, wall_s=t2 - t0)
    sol['digest'] = digest(sol)
    with open(a.solution, 'w') as f:
        json.dump(sol, f)
    with open(timing_path(a.solution), 'w') as f:
        json.dump(timing, f)
    if a.conflicts_out:
        rep = getattr(r, 'conflict_report', None) or dict(
            iter=len(getattr(r, 'history', ())),
            conflict_nets=len(sol.get('conflicts', ())),
            total_conflict_cells=0,
            top_nets=[],
            hotspots=[],
        )
        with open(a.conflicts_out, 'w') as f:
            json.dump(rep, f, indent=2)
    print(f"{a.solution}: {len(sol['tracks'])} tracks, {len(sol['vias'])} vias, {len(sol['unrouted'])} unrouted "
          f"islands, {len(sol['conflicts'])} nets in conflict; model {t1 - t0:.1f} s, route {t2 - t1:.1f} s "
          f"({r.stats['searches']:.0f} searches, {r.stats['search_s']:.1f} s in search, "
          f"{r.stats['expanded'] / 1e6:.1f} M states expanded); digest {sol['digest'][:16]}")
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
