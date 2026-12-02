#!/usr/bin/env python3
"""Hand-routing bench (25 Oct 2026, owner: "keep improving the GPU route algorithm until the finished product looks like
it was made by hand routing"). Routes the regression boards with the carrier's route_pcb settings on the free GPUs
(gpuroute/devices.py, one route per device at a time), measures every hand-routing tell and combines them into one
penalty score (lower = more like hand routing), optionally imports the result into KiCad for DRC.

    python3 tools/bench_hand.py TAG [--boards carrier26,carrier25,carrier24,carrier_phys] [--drc] [--extra '...']
        -> tests/metrics/hand_TAG.json + a table on stdout

Score (per board, router copper only; weights = how badly a reviewer reads each tell):
    1 x staircase segment + 2 x z-jog + 5 x short layer hop + 5 x via hairpin + 3 x wiggle in a bus + 1 x other wiggle
  + 5 x uneven bus + 10 x worst bus edge-gap spread (mm) + 2 x right angle + 1 x tiny jog + 2 x acute junction
  + 10 x router via under the via-pad gap + 0.05 x via + 100 x max(0, length / baseline - 1.02)
  (+ 1000 if not converged / unrouted / conflicts, + 50 per KiCad DRC error or unconnected item with --drc)
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

CARRIER = ('--param max_iter=200 --param pref=-,v --param wrong_way=1.3 --param diag_cost=1.6 --param pour_penalty=3.0 '
           '--param via_cost=4.0 --param b45=0.8 --param b90=2.0 --param bexit=0.8 --param polish=1 '
           '--param polish_passes=3 --param polish_via_cost=10 --param polish_wchange=1.0 --param clean=1 '
           '--param chamfer_mm=0.5 --param stair_mm=0.15 --param via_near_mm=0.8 --param via_far_cost=6 '
           '--param repath=1 --param bus_space=1 --param via_pad_gap=0.25 --param decap_first=1 --param via_head=1')
# board: (problem, hist values tried in order until one converges, pour nets, KiCad board or None, baseline length mm)
BOARDS = {
    'carrier26': ('tests/carrier26/problem.json', (3.0, 4.0, 5.0), ('/+5V', '/+5V_PD'),
                  'tests/carrier26/carrier.kicad_pcb', 1610.8),
    'carrier25': ('tests/carrier25/problem.json', (3.0, 4.0, 5.0), ('/+5V', '/+5V_PD'), None, 1461.5),
    'carrier24': ('tests/carrier24/problem.json', (3.5, 4.5, 5.5), ('/+5V',), 'tests/carrier24/carrier.kicad_pcb',
                  1349.0),
    'carrier_phys': ('tests/carrier_phys/problem.json', (3.5, 3.0, 4.0, 2.5, 4.5), ('/+5V',), None, 1537.0),
}


def score(m, base_len):
    s = (m['stair_segments'] + 2 * m['zjogs'] + 5 * m['hops'] + 5 * m['hairpins'] + 3 * m['wiggles_in_bus']
         + (m['wiggles'] - m['wiggles_in_bus']) + 5 * m['buses_uneven'] + 10 * m['bus_spread_max'] + 2 * m['bends90']
         + m['tiny_jogs'] + 2 * m['acute'] + 10 * m['viapad_router'] + 0.05 * m['vias']
         + 100 * max(0.0, m['length_mm'] / base_len - 1.02))
    if not m['ok']:
        s += 1000
    s += 50 * (m.get('drc_errors') or 0) + 50 * (m.get('drc_unconnected') or 0)
    return round(s, 1)


def measure(prob_path, sol_path):
    import route_quality as RQ
    import sol_stats
    sol = json.load(open(sol_path))
    P = RQ.merge_solution(json.load(open(prob_path)), sol)
    sv = RQ.survey(P)
    ex = RQ.extra_metrics(P)
    st = sol_stats.stats(sol)
    return dict(ok=not sol['unrouted'] and not sol['conflicts'], segments=st['segments'], vias=st['vias'],
                length_mm=round(st['length_mm'], 1), bends90=st['bends90'], tiny_jogs=st['tiny_jogs'],
                jogs=st['jogs'], acute=st['acute_junctions'], stairs=len(sv['stairs']),
                stair_segments=sum(x['n'] for x in sv['stairs']), zjogs=len(sv['zjogs']), hops=len(sv['hops']),
                hairpins=len(sv['hairpins']), wiggles=ex['bus']['wiggles'], wiggles_in_bus=ex['bus']['wiggles_in_bus'],
                buses=ex['bus']['buses'], buses_uneven=ex['bus']['buses_uneven'],
                bus_spread_max=ex['bus']['spread_max'], viapad_router=sum(1 for x in ex['viapad'] if not x['fixed']),
                digest=sol.get('digest', '')[:16])


def kicad_drc(board, sol_path, out):
    """Import + fill + DRC (child process, retried if KiCad dies on a signal), compared with the same board imported
    with an empty solution: -> (new DRC errors, unconnected items left)."""
    sys.path.insert(0, os.path.join(REPO, 'kicad'))
    import kicad_run
    base = out + '_base'
    if not os.path.exists(os.path.join(base, 'drc.rpt')):
        empty = out + '_empty.json'
        json.dump(dict(format='gpuroute-solution', version=1, tracks=[], vias=[], unrouted=[], conflicts={}, stats={}),
                  open(empty, 'w'))
        kicad_run.run([sys.executable, os.path.join(REPO, 'kicad', 'import_solution.py'), board, empty, base],
                      capture_output=True, text=True)
    r = kicad_run.run([sys.executable, os.path.join(REPO, 'kicad', 'import_solution.py'), board, sol_path, out],
                      capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(os.path.join(out, 'drc.rpt')):
        return None, None
    dj = os.path.join(out, 'diff.json')
    subprocess.run([sys.executable, os.path.join(REPO, 'kicad', 'drc_diff.py'), os.path.join(base, 'drc.rpt'),
                    os.path.join(out, 'drc.rpt'), '--json', dj], capture_output=True, text=True)
    d = json.load(open(dj))['summary']
    unc = json.load(open(os.path.join(out, 'drc.json'))).get('unconnected')
    return d['new_errors'], unc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tag')
    ap.add_argument('--boards', default='carrier26,carrier25,carrier24,carrier_phys')
    ap.add_argument('--backend', default='auto', help='routing backend (auto|hip|cuda|cpu)')
    ap.add_argument('--drc', action='store_true')
    ap.add_argument('--extra', default='')
    ap.add_argument('--gpuroute', default=REPO, help='gpuroute tree to route with (default: this one)')
    ap.add_argument('--reuse', action='store_true', help='re-measure the solutions of an earlier run of this tag')
    ap.add_argument('--save-ckpt', action='store_true', help='also write each board\'s smoothed routes checkpoint '
                    '(<tmp>/gpuroute-hand-TAG/NAME.npz) for --resume-from')
    ap.add_argument('--resume-from', help='TAG of a --save-ckpt run: start from its checkpoints (post-route passes only, '
                    'its hist_inc); for quick experiments on the post-route passes')
    a = ap.parse_args()
    from gpuroute.devices import detect_backend, devices
    backend = detect_backend() if a.backend == 'auto' else a.backend
    if backend == 'cpu':
        devs, why = [0], 'cpu'
    else:
        devs, why = devices()
    print(f'backend {backend}, devices {devs} ({why})', flush=True)
    out = os.path.join(tempfile.gettempdir(), f'gpuroute-hand-{a.tag}')
    os.makedirs(out, exist_ok=True)
    free, lock = list(devs), threading.Lock()

    def run(name):
        prob, hists, pours, board, base = BOARDS[name]
        prob = os.path.join(REPO, prob)
        with lock:
            dev = free.pop(0)
        try:
            t0 = time.time()
            if a.resume_from:
                src = os.path.join(tempfile.gettempdir(), f'gpuroute-hand-{a.resume_from}')
                with open(os.path.join(REPO, 'tests', 'metrics', f'hand_{a.resume_from}.json')) as f:
                    hists = (json.load(f)['boards'][name]['hist'],)
            env = dict(os.environ)
            if backend == 'hip':
                env['HIP_VISIBLE_DEVICES'] = str(dev)
                env.pop('ROCR_VISIBLE_DEVICES', None)
            elif backend == 'cuda':
                env['CUDA_VISIBLE_DEVICES'] = str(dev)
            for h in (() if a.reuse and os.path.exists(os.path.join(out, f'{name}.json')) else hists):
                sol = os.path.join(out, f'{name}.json')
                ck = (['--save-routes', os.path.join(out, f'{name}.npz')] if a.save_ckpt else []) + \
                    (['--resume', os.path.join(src, f'{name}.npz')] if a.resume_from else [])
                cmd = ([sys.executable, '-m', 'gpuroute.route', prob, sol, '--backend', backend, '--param',
                        f'hist_inc={h}'] + sum((['--pour-net', p] for p in pours), []) + CARRIER.split() + a.extra.split()
                       + ck)
                r = subprocess.run(cmd, cwd=a.gpuroute, env=env, capture_output=True, text=True)
                with open(os.path.join(out, f'{name}.log'), 'w') as f:
                    f.write(r.stdout + r.stderr)
                if r.returncode == 0:
                    break
            dt = time.time() - t0
            sol = os.path.join(out, f'{name}.json')
            if a.reuse:
                h = json.load(open(os.path.join(REPO, 'tests', 'metrics', f'hand_{a.tag}.json')))['boards'].get(
                    name, {}).get('hist', '?') if os.path.exists(os.path.join(REPO, 'tests', 'metrics',
                                                                         f'hand_{a.tag}.json')) else '?'
        finally:
            with lock:
                free.append(dev)
        m = measure(prob, sol)
        m.update(hist=h, gpu=dev, seconds=round(dt))
        if a.drc and board:
            m['drc_errors'], m['drc_unconnected'] = kicad_drc(os.path.join(REPO, board), sol, os.path.join(out, name))
        m['score'] = score(m, base)
        print(name, json.dumps(m), flush=True)
        return name, m

    names = a.boards.split(',')
    with ThreadPoolExecutor(max_workers=len(devs)) as ex:
        res = dict(ex.map(run, names))
    os.makedirs(os.path.join(REPO, 'tests', 'metrics'), exist_ok=True)
    jp = os.path.join(REPO, 'tests', 'metrics', f'hand_{a.tag}.json')
    allb = json.load(open(jp))['boards'] if os.path.exists(jp) else {}
    allb.update(res)                                   # boards of earlier runs of this tag are kept
    total = round(sum(m['score'] for m in allb.values()), 1)
    json.dump(dict(tag=a.tag, extra=a.extra, total=total, boards=allb), open(jp, 'w'), indent=1)
    res = allb
    names = [n for n in BOARDS if n in allb]
    keys = ['score', 'ok', 'segments', 'vias', 'length_mm', 'stair_segments', 'zjogs', 'hops', 'hairpins',
            'wiggles_in_bus', 'buses_uneven', 'bus_spread_max', 'bends90', 'tiny_jogs', 'acute', 'viapad_router',
            'drc_errors', 'drc_unconnected', 'seconds']
    print('| board | ' + ' | '.join(keys) + ' |')
    for n in names:
        print(f'| {n} | ' + ' | '.join(str(res[n].get(k, '')) for k in keys) + ' |')
    print(f'total hand-routing penalty {total}')


if __name__ == '__main__':
    main()
