#!/usr/bin/env python3
"""Compare a board's own placement with gpuroute.placer's on a COPY: demand (congestion), wirelength and the routed
result (unrouted, conflicts, length, layer hops) after gpuroute routes both with the same settings.

    python3 tools/placer_compare.py board.kicad_pcb OUTDIR [--sidecar board.placement.json] [--hist 2.0,2.5,3.0]
        [--backend hip] [--movable REGEX]

The board file is only read (kicad/export.py --footprints). Route settings: hw/carrier route_pcb.py's (24 Oct, after the routing
review: tests/test_determinism.py CARRIER_ARGS with via_cost 4, chamfer 0.5, stair 0.15, via_near 0.8 / 6) with each
--hist value (route_pcb keeps the best of its runs; a run that
does not converge is reported as such). Output: OUTDIR/compare.json, compare.md, congestion.png, moves.png and the
routed renders.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tests'))


def route_stats(prob_path, sol_path):
    sol = json.load(open(sol_path))
    L = sum(math.dist(t['a'], t['b']) for t in sol['tracks'])
    conf = sol.get('conflicts') or {}
    nconf = len(conf) if not isinstance(conf, int) else conf
    return dict(tracks=len(sol['tracks']), vias=len(sol['vias']), length_mm=round(L, 1),
                unrouted=len(sol['unrouted']), conflict_nets=nconf, digest=sol.get('digest', '')[:16])


def render_moves(orig, placed, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    fo = {f['ref']: f for f in orig['footprints']}
    fpl = {f['ref']: f for f in placed['footprints']}
    moved = sorted(placed.get('placement', {}).get('moves', {}))
    fig, axs = plt.subplots(2, 1, figsize=(12, 8.5), dpi=120)
    xs = [p[0] for r in orig['outline'] for p in r['outer']]
    ys = [p[1] for r in orig['outline'] for p in r['outer']]
    for ax, sd in zip(axs, ('F', 'B')):
        for reg in orig['outline']:
            ax.add_patch(Polygon(reg['outer'], closed=True, fill=False, ec='k', lw=0.8))
        for r, f in sorted(fpl.items()):
            if f['side'] != sd:
                continue
            for c in f['courtyard']:
                if r in moved:
                    ax.add_patch(Polygon(c['outer'], closed=True, fc='#1f77b4', ec='#1f77b4', alpha=0.55, lw=0.5))
                else:
                    ax.add_patch(Polygon(c['outer'], closed=True, fc='#d9d9d9', ec='#9e9e9e', lw=0.4))
        for r in moved:
            if fo[r]['side'] != sd:
                continue
            for c in fo[r]['courtyard']:
                ax.add_patch(Polygon(c['outer'], closed=True, fill=False, ec='#d62728', ls='--', lw=0.6))
            a, b = fo[r]['pos'], fpl[r]['pos']
            if math.dist(a, b) > 0.2:
                ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='->', color='#d62728', lw=0.6))
        ax.set_xlim(min(xs) - 1, max(xs) + 1)
        ax.set_ylim(max(ys) + 1, min(ys) - 1)
        ax.set_aspect('equal')
        ax.set_xlabel('x (mm)')
        ax.set_ylabel('y (mm)')
        ax.set_title(f'side {sd}: moved parts (blue = placer, red dashed = hand placement, arrow = move); grey = fixed',
                     fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    from test_determinism import CARRIER_ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument('board')
    ap.add_argument('out')
    ap.add_argument('--sidecar')
    ap.add_argument('--hist', default='2.0,2.5,3.0')
    ap.add_argument('--backend', default='auto')
    ap.add_argument('--movable')
    ap.add_argument('--fanout', help='also route each placement after gpuroute.fanout with this fab profile')
    ap.add_argument('--arms', default='hand,placer', help='which placements to route (hand, placer)')
    ap.add_argument('--only-fanout', action='store_true', help='with --fanout: route only the fanned-out arms')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    orig_p = os.path.join(a.out, 'orig.json')
    subprocess.run([sys.executable, os.path.join(HERE, 'kicad', 'export.py'), a.board, orig_p, '--footprints'],
                   check=True, capture_output=True)
    from gpuroute import placer
    orig = json.load(open(orig_p))
    side = json.load(open(a.sidecar)) if a.sidecar else None
    t0 = time.perf_counter()
    from gpuroute.devices import detect_backend
    backend = detect_backend() if a.backend == 'auto' else a.backend
    pl = placer.Placer(orig, side, backend=backend, log=lambda s: print(s, file=sys.stderr))
    before, after, moves = pl.run(a.movable)
    t_place = time.perf_counter() - t0
    placed_p = os.path.join(a.out, 'placed.json')
    json.dump(pl.d, open(placed_p, 'w'), separators=(',', ':'))
    placer.render_maps(before, after, pl.D, os.path.join(a.out, 'congestion.png'), 'carrier copy')
    render_moves(orig, pl.d, os.path.join(a.out, 'moves.png'))
    # checker on both
    from gpuroute import placecheck, signoff
    chk = {}
    for name, d in (('hand', orig), ('placer', pl.d)):
        R = signoff.Report()
        placecheck.check_placement(d, R, side, log=lambda s: None)
        chk[name] = dict(summary=R.summary(), fails=sorted(r['check'] for r in R.rows if r['status'] == 'FAIL'))
    res = dict(movable=len(pl.d['placement']['movable']), moved=sum(
        1 for m in moves.values() if True), place_s=round(t_place, 1), before=pl.d['placement']['before'],
        after=pl.d['placement']['after'], check=chk, routes={})
    env = dict(os.environ)
    args = [x if x != 'via_cost=2.0' else 'via_cost=4.0' for x in CARRIER_ARGS]
    args += ['--param', 'chamfer_mm=0.5', '--param', 'stair_mm=0.15', '--param', 'via_near_mm=0.8', '--param',
             'via_far_cost=6']
    arms = [x for x in (('hand', orig_p), ('placer', placed_p)) if x[0] in a.arms.split(',')]
    fo_vias = {}
    if a.fanout:
        from gpuroute import fanout
        for name, pp in list(arms):
            fo = fanout.Fanout(json.load(open(pp)), fab=a.fanout, log=lambda s: None)
            fo.run()
            fp = pp.replace('.json', f'_fanout.json')
            json.dump(fo.apply(), open(fp, 'w'), separators=(',', ':'))
            json.dump(fo.solution(), open(pp.replace('.json', '_fanout_sol.json'), 'w'))
            arms.append((name + '+fanout', fp))
            fo_vias[name + '+fanout'] = (len(fo.vias), len(fo.tracks),
                                         sum(math.dist(t['a'], t['b']) for t in fo.tracks))
        if a.only_fanout:
            arms = [x for x in arms if x[0].endswith('+fanout')]
    res['fanout_copper'] = fo_vias
    for name, pp in arms:
        for h in a.hist.split(','):
            sp = os.path.join(a.out, f'sol_{name}_{h}.json')
            t1 = time.perf_counter()
            r = subprocess.run([sys.executable, '-m', 'gpuroute.route', pp, sp, '--backend', backend] + args
                               + ['--param', f'hist_inc={h}'], cwd=HERE, capture_output=True, text=True, env=env)
            if r.returncode:
                print(r.stderr[-2000:], file=sys.stderr)
                continue
            st = route_stats(pp, sp)
            if name in fo_vias:      # the fanout copper is fixed copper of the problem: count it in the totals
                st['vias'] += fo_vias[name][0]
                st['tracks'] += fo_vias[name][1]
                st['length_mm'] = round(st['length_mm'] + fo_vias[name][2], 1)
            st['wall_s'] = round(time.perf_counter() - t1, 1)
            res['routes'][f'{name} hist {h}'] = st
            print(name, h, st, file=sys.stderr)
            subprocess.run([sys.executable, '-m', 'gpuroute.render', pp, sp.replace('.json', '.png'), '--solution', sp,
                            '--px-per-mm', '8'], cwd=HERE, capture_output=True)
    json.dump(res, open(os.path.join(a.out, 'compare.json'), 'w'), indent=1)
    md = ['| placement | HPWL mm | demand overflow (tracks) | bins over capacity | p95 congestion | checker FAIL / WARN |',
          '|---|---|---|---|---|---|']
    for name, m in (('hand', res['before']), ('placer', res['after'])):
        s = chk[name]['summary']
        md.append(f"| {name} | {m['hpwl']:.0f} | {m['overflow']:.0f} | {m['bins_over']} | {m['p95_cong']:.2f} | "
                  f"{s.get('FAIL', 0)} / {s.get('WARN', 0)} |")
    md += ['', '| route | unrouted | nets in conflict | tracks | vias | length mm | wall s |', '|---|---|---|---|---|---|---|']
    for k, st in res['routes'].items():
        md.append(f"| {k} | {st['unrouted']} | {st['conflict_nets']} | {st['tracks']} | {st['vias']} | "
                  f"{st['length_mm']} | {st['wall_s']} |")
    open(os.path.join(a.out, 'compare.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
