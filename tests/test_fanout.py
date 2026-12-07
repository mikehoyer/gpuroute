#!/usr/bin/env python3
"""Fanout / escape generator on SYNTHETIC parts (tests/synth_boards.py) and the carrier24 CM4 footprint.

    python3 tests/test_fanout.py [--route] [--png DIR]

1. escape ordering: LIS / layer chains / crossing counts (unit)
2. classification: BGA 0.8 / 0.5, QFN-48 with exposed pad, DF40 dual row, 0402
3. BGA 0.8 mm: default profile jlc_std places no dog-bone (0.6 via pads cannot keep 0.18 mm to the lands: FO-CLR-1),
   jlc_bga dog-bones every ball that needs a via, quadrant direction away from the centre (FO-BGA-1)
4. BGA 0.5 mm: no through-via dog-bone in any profile (FO-VIA-8); jlc_vip puts Type VII vias in every pad
5. QFN: exposed-pad thermal array (FO-QFN-1), plane pins dog-boned outward
6. DF40: plane pins dog-boned, staggered tiers, signal pins sent to B.Cu make the remaining F.Cu escapes crossing-free
7. every generated via and neck is legal by an independent exact check (poly_poly_dist against every other-net item,
   hole-to-hole, via to SMD pad)
8. determinism: same problem twice and with the pad list shuffled -> identical output
9. carrier24 U2 (real CM4 footprint): runs, every via legal
10. (--route) the 0.8 mm BGA does not route without the fanout and routes completely with it (CPU backend)
"""
import argparse
import copy
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tests'))
import synth_boards as S  # noqa: E402
from gpuroute import fanout, rules  # noqa: E402
from gpuroute.model import poly_poly_dist  # noqa: E402

FAILS = []


def ok(cond, msg):
    print(('OK   ' if cond else 'FAIL ') + msg)
    if not cond:
        FAILS.append(msg)


def run(d, fab, refs, signals='plane'):
    fo = fanout.Fanout(copy.deepcopy(d), rules.load('fanout'), fab, signals, log=lambda s: None)
    fo.run(refs)
    return fo


def legal_check(d, fo):
    """Independent exact check of the fanout copper against the problem and against itself. Returns violations."""
    R = fo.R
    rl = d['rules']
    cl = d['clearance']['matrix'][0][0]
    bad = []
    items = []      # (net, layer or None (all), pts, r, kind, src)
    for p in d['pads']:
        for L in p['layers']:
            s = p['shape'] or p['shapes'][L]
            items.append((p['net'], L, s['pts'], s['r'], 'smd' if p['kind'] in ('smd', 'conn') else 'pad', None))
    for t in d['tracks']:
        items.append((t['net'], t['layer'], [t['a'], t['b']], t['width'] / 2, 'track', None))
    for v in d['vias']:
        items.append((v['net'], None, [v['pos']], v['diameter'] / 2, 'via', None))
    for k, t in enumerate(fo.tracks):
        items.append((t['net'], t['layer'], [t['a'], t['b']], t['width'] / 2, 'track', ('t', k)))
    for k, v in enumerate(fo.vias):
        items.append((v['net'], None, [v['pos']], v['diameter'] / 2, 'via', ('v', k)))
    vsmd = R.v('fanout.clear.via_smd')['floor']
    bga_land = fo.prof.get('bga_via_land')
    for k, v in enumerate(fo.vias):
        for (n2, L, pts, r, kind, src) in items:
            if src == ('v', k) or n2 == v['net']:
                continue
            dd = poly_poly_dist([v['pos']], v['diameter'] / 2, pts, r)
            need = cl
            if kind == 'smd' and v.get('via_type') == 'through':
                need = max(cl, bga_land if bga_land is not None else vsmd) if bga_land is None else min(vsmd, bga_land)
            if dd < need - 1e-6:
                bad.append(f"via {v['src']} to {kind} net {n2}: {dd:.3f} < {need}")
        for k2, v2 in enumerate(fo.vias):
            if k2 > k and math.dist(v['pos'], v2['pos']) - v['drill'] / 2 - v2['drill'] / 2 < rl['hole_to_hole'] - 1e-6:
                bad.append(f"hole-to-hole {v['src']} / {v2['src']}")
    for k, t in enumerate(fo.tracks):
        for (n2, L, pts, r, kind, src) in items:
            if src == ('t', k) or n2 == t['net'] or (L is not None and L != t['layer']):
                continue
            dd = poly_poly_dist([t['a'], t['b']], t['width'] / 2, pts, r)
            if dd < cl - 1e-6:
                bad.append(f"neck {t['src']} to {kind} net {n2}: {dd:.3f}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--route', action='store_true', help='also route the fanned-out BGA (CPU backend, ~1 min)')
    ap.add_argument('--png')
    a = ap.parse_args()

    # 1. ordering
    li = fanout.lis_indices([3, 1, 2, 5, 4, 6])
    ok(len(li) == 4 and fanout.crossings([[3, 1, 2, 5, 4, 6][i] for i in li]) == 0, f'LIS of 3 1 2 5 4 6: length 4 {li}')
    ok(fanout.crossings([1, 2, 3]) == 0 and fanout.crossings([3, 2, 1]) == 3, 'crossings = inversions')
    ch = fanout.layer_chains([2, 0, 1, 4, 3], 2)
    ok(fanout.crossings([k for k, c in zip([2, 0, 1, 4, 3], ch) if c == 0]) == 0, 'chain 0 is crossing-free')
    ok(sum(c == 0 for c in ch) == 3, 'chain 0 keeps the longest crossing-free subset (3 of 5)')

    # 2-3. BGA 0.8
    B = S.Board(24, 24)
    names = S.bga(B, 'U1', 12, 12, 6, 0.8, 0.40)
    S.receivers(B, names, 12, 12, 10.5)
    d8 = B.problem()
    part = fanout.classify('U1', [p for p in d8['pads'] if p['ref'] == 'U1'], [], rules.load('fanout'))
    ok(part.kind == 'bga' and abs(part.pitch - 0.8) < 1e-6 and part.grid['nx'] == 6, 'BGA 0.8 classified (6 x 6)')
    fo = run(d8, 'jlc_std', ['U1'])
    st = fo.summary()['parts']['U1']
    ok(st['result'].get('dogbone', 0) == 0 and st['result'].get('failed', 0) > 0,
       f"jlc_std (default 0.3/0.6, 0.25/0.18 to lands): no dog-bone fits at 0.8 mm: {st['result']}")
    fo = run(d8, 'jlc_bga', ['U1'])
    st = fo.summary()['parts']['U1']
    nneed = st['need'].get('plane', 0) + st['need'].get('via', 0)
    ok(st['result'].get('dogbone', 0) == nneed and nneed > 0, f"jlc_bga: all {nneed} via pins dog-boned: {st['result']}")
    good = 0
    for (ref, num), pin in fo.pin.items():
        if pin.get('status') == 'dogbone':
            p = [q for q in d8['pads'] if q['ref'] == ref and q['num'] == num][0]
            dx, dy = pin['dir']
            good += (dx * (p['pos'][0] - 12) >= 0) and (dy * (p['pos'][1] - 12) >= 0)
    ok(good >= 0.9 * st['result']['dogbone'], f'quadrant direction away from the centre for {good} of {st["result"]["dogbone"]}')
    bad = legal_check(d8, fo)
    ok(not bad, f'BGA 0.8 jlc_bga fanout legal ({len(fo.vias)} vias): {bad[:3]}')
    ok(st['surface_rings'] == 1 and st['layers_estimate'] == 2, f"0.8 mm, 0.40 lands, 0.15 space: 1 surface ring, "
       f"estimate {st['layers_estimate']} signal layers")
    fo8 = fo

    # 4. BGA 0.5
    B = S.Board(20, 20)
    names = S.bga(B, 'U1', 10, 10, 8, 0.5, 0.25)
    S.receivers(B, names, 10, 10, 8.5)
    d5 = B.problem()
    st = run(d5, 'jlc_bga', ['U1']).summary()['parts']['U1']
    ok(st['result'].get('dogbone', 0) == 0, f'0.5 mm: no through-via dog-bone (FO-VIA-8): {st["result"]}')
    fo = run(d5, 'jlc_vip', ['U1'])
    st = fo.summary()['parts']['U1']
    nneed = st['need'].get('plane', 0) + st['need'].get('via', 0)
    ok(st['result'].get('via-in-pad', 0) == nneed, f'0.5 mm jlc_vip: Type VII in all {nneed} pads: {st["result"]}')
    ok(all(v['via_type'] == 'vip-type-vii' and v['diameter'] <= 0.25 + 1e-9 for v in fo.vias),
       'VIP via pad fits inside the 0.25 land (pofv15 0.15 / 0.25, JLC-BGA)')
    bad = legal_check(d5, fo)
    ok(not bad, f'BGA 0.5 VIP legal: {bad[:3]}')

    # 5. QFN
    B = S.Board(24, 24)
    names = S.qfn(B, 'U1', 12, 12, 12, 0.5, 0.25, 0.8, 7.0, 5.2, gnd_pins=(6, 18, 30, 42))
    S.receivers(B, names, 12, 12, 10.5)
    dq = B.problem()
    fo = run(dq, 'jlc_std', ['U1'])
    st = fo.summary()['parts']['U1']
    ep = [v for v in fo.vias if v['via_type'] == 'thermal-in-pad']
    ok(st['kind'] == 'rows' and len(st['rows']) == 4, 'QFN: four rows')
    ok(len(ep) == 25, f'QFN 5.2 mm exposed pad: 5 x 5 thermal vias at 1.0 mm pitch fit inside (FO-QFN-1): {len(ep)}')
    ok(st['result'].get('dogbone', 0) == 4, f"QFN: the 4 GND perimeter pins dog-boned: {st['result']}")
    ok(all(r['crossings_before'] == 0 for r in st['rows']), 'QFN with receivers in angular order: no crossings')
    bad = legal_check(dq, fo)
    ok(not bad, f'QFN fanout legal: {bad[:3]}')

    # 6. DF40 with destinations in shuffled order
    B = S.Board(40, 20)
    nm = S.df40(B, 'J1', 20, 10)
    order = [v[2] for p, v in sorted(nm.items()) if v[2] != '/GND']
    random.Random(1).shuffle(order)
    for k, n_ in enumerate(order):
        B.pad('RX', k + 1, n_, 2 + 36 * k / len(order), 1.5 if k % 2 else 18.5, 0.6, 0.6)
    dd_ = B.problem()
    fo = run(dd_, 'jlc_std', ['J1'])
    st = fo.summary()['parts']['J1']
    ok(st['kind'] == 'rows' and len(st['rows']) == 2 and st['pitch'] == 0.4, 'DF40: two rows at 0.4 mm')
    for r in st['rows']:
        ok(r['crossings_after'] < r['crossings_before'], f"DF40 row: crossings {r['crossings_before']} -> "
           f"{r['crossings_after']} after the layer split")
    plane_ok = sum(1 for (ref, num), p in fo.pin.items() if p['need'] == 'plane' and p.get('status') == 'dogbone')
    nplane = st['need']['plane']
    ok(plane_ok == nplane, f'DF40: every GND pin has its own via ({plane_ok} / {nplane})')
    placed = st['result'].get('dogbone', 0) + st['result'].get('dogbone(floor)', 0)
    ok(placed >= 0.65 * (nplane + st['need']['via']), f"DF40 (destinations shuffled at random): >= 65 % of via pins escaped ({st['result']})")
    outs = sorted({round(abs(v['pos'][1] - 10), 2) for v in fo.vias})
    ok(len(outs) >= 3, f'DF40: staggered via tiers ({len(outs)} distances from the connector axis)')
    bad = legal_check(dd_, fo)
    ok(not bad, f'DF40 fanout legal: {bad[:3]}')
    # chain 0 stays crossing-free: pins still 'top' have increasing destination keys
    part = [p for p in fo.parts if p.ref == 'J1'][0]
    for r in part.rows:
        top = [k for k in r['pads'] if part.need[k] == 'top' and fo.dest(part, k) is not None]
        keys = [fanout.dest_key(r['center'], r['axis'], r['normal'], fo.dest(part, k)) for k in top]
        ok(fanout.crossings(keys) == 0, f'DF40 row: the {len(top)} pins left on F.Cu escape without crossings')

    # 8. determinism
    o1 = json.dumps(run(dd_, 'jlc_std', ['J1']).apply(), sort_keys=True)
    o2 = json.dumps(run(dd_, 'jlc_std', ['J1']).apply(), sort_keys=True)
    sh = copy.deepcopy(dd_)
    random.Random(7).shuffle(sh['pads'])
    fo3 = run(sh, 'jlc_std', ['J1'])
    o3 = fo3.apply()
    o3['pads'] = sorted(o3['pads'], key=lambda p: (p['ref'], p['num'], p['pos']))
    o3 = json.dumps(o3, sort_keys=True)
    ok(o1 == o2, 'same problem twice -> identical output')
    ok(o1 == o3, 'pad list shuffled -> identical fanout copper')

    # 9. carrier24 CM4 footprint
    c24 = json.load(open(os.path.join(HERE, 'tests', 'carrier24', 'problem.json')))
    fo = run(c24, 'jlc_std', ['U2'])
    st = fo.summary()['parts']['U2']
    ok(st['kind'] == 'rows' and len(st['rows']) == 4 and st['pitch'] == 0.4, 'carrier24 U2 (CM4): 4 DF40 rows at 0.4')
    ok(len(fo.vias) >= 8, f"carrier24 U2: {len(fo.vias)} vias ({st['result']})")
    # the carrier has netclass-specific clearances (legal_check assumes one class): check every via against the
    # original board with a fresh engine instead (KiCad's DRC is the independent judge in 9b)
    viol = 0
    fo_chk = fanout.Fanout(copy.deepcopy(c24), rules.load('fanout'), 'jlc_std', log=lambda s: None)
    for v in fo.vias:
        if not fo_chk.via_legal(v['net'], v['pos'], v['diameter'], v['drill'], None):
            viol += 1
    ok(viol == 0, f'carrier24 U2 vias legal against the original board ({viol} violations)')
    if a.png:
        os.makedirs(a.png, exist_ok=True)
        fanout.render(d8, fo8, 'U1', os.path.join(a.png, 'bga08_jlc_bga.png'))

    # 9b. KiCad as the independent judge: the whole carrier24 fanout imported into the board, DRC vs the unrouted board
    try:
        import pcbnew  # noqa: F401
        have_kicad = True
    except ImportError:
        have_kicad = False
    if have_kicad:
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            fo = run(c24, 'jlc_std', None)
            with open(os.path.join(tmp, 'fo.json'), 'w') as f:
                json.dump(fo.solution(), f)
            with open(os.path.join(tmp, 'empty.json'), 'w') as f:
                json.dump(dict(format='gpuroute-solution', version=1, tracks=[], vias=[], unrouted=[], conflicts={}, stats={}), f)
            brd = os.path.join(HERE, 'tests', 'carrier24', 'carrier.kicad_pcb')
            for tag, sj in (('base', 'empty.json'), ('fo', 'fo.json')):
                sys.path.insert(0, os.path.join(HERE, 'kicad'))
                import kicad_run                      # retries a KiCad child that dies on a signal (zone-fill segfault)
                kicad_run.run([sys.executable, os.path.join(HERE, 'kicad', 'import_solution.py'), brd,
                               os.path.join(tmp, sj), os.path.join(tmp, tag)], check=True, capture_output=True)
            r = subprocess.run([sys.executable, os.path.join(HERE, 'kicad', 'drc_diff.py'), os.path.join(tmp, 'base', 'drc.rpt'),
                                os.path.join(tmp, 'fo', 'drc.rpt'), '--json', os.path.join(tmp, 'diff.json')],
                               capture_output=True, text=True)
            with open(os.path.join(tmp, 'diff.json')) as f:
                diff = json.load(f)['summary']
            ok(not diff['new_errors_by_type'], f"KiCad DRC of the whole-carrier fanout ({len(fo.vias)} vias, "
               f"{len(fo.tracks)} necks): new errors {diff['new_errors_by_type']}, new warnings "
               f"{diff['new_warnings_by_type']} (dangling = signal vias before routing)")
    else:
        print('skip KiCad DRC check (no pcbnew)')

    # 10. route
    if a.route:
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            res = {}
            sig_via = [v for v in fo8.vias if v['net'] not in fanout.plane_nets(d8)][0]
            res_net = {n['id']: n['name'] for n in d8['nets']}[sig_via['net']]
            res_net_pin = sig_via['src'].split(':')[1]
            for name, prob in (('raw', d8), ('fanout', fo8.apply())):
                pj = os.path.join(tmp, f'{name}.json')
                with open(pj, 'w') as f:
                    json.dump(prob, f)
                sj = os.path.join(tmp, f'{name}_sol.json')
                r = subprocess.run([sys.executable, '-m', 'gpuroute.route', pj, sj, '--backend', 'cpu',
                                    '--param', 'max_iter=200'], cwd=HERE, capture_output=True, text=True)
                ok(r.returncode == 0, f'route {name} ran')
                print('     ' + r.stdout.strip().splitlines()[-1])
                with open(sj) as f:
                    res[name] = json.load(f)
        ok(len(res['raw']['unrouted']) > 0, f"without fanout the router leaves {len(res['raw']['unrouted'])} islands "
           f"(no 0.6 mm via fits beside 0.8 mm balls)")
        sol = res['fanout']
        ok(len(sol['unrouted']) == 0 and not sol.get('conflicts'), f"with the fanout: {len(sol['unrouted'])} unrouted, "
           f"no conflicts")
        kept = fanout.prune(fo8.apply(), sol, log=lambda s: None)
        ok(len(kept['vias']) == len(fo8.vias) and not kept['stats']['dropped'],
           f"prune after routing keeps every BGA escape (all used): {len(kept['vias'])} / {len(fo8.vias)} vias")
        # an escape the router never touches is dropped
        sol2 = dict(sol, tracks=[t for t in sol['tracks'] if t['net_name'] != res_net])
        kept2 = fanout.prune(fo8.apply(), sol2, log=lambda s: None)
        ok(any(res_net_pin in x for x in kept2['stats']['dropped']), f'prune drops the escape of {res_net} when no '
           f'route reaches it')
    print(f'\n{len(FAILS)} failure(s)')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
