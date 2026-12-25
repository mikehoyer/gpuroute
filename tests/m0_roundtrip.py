#!/usr/bin/env python3
"""M0 round trip: synthetic (not routed) solution -> import -> re-export -> compare.
    python3 tests/m0_roundtrip.py tests/carrier24/carrier.kicad_pcb out/m0
"""
import json, os, subprocess, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R)
from gpuroute import geom
from gpuroute.problem import Problem
pcb, od = sys.argv[1], sys.argv[2]
os.makedirs(od, exist_ok=True)
prob = os.path.join(od, 'problem.json')
subprocess.run([sys.executable, os.path.join(R, 'kicad/export.py'), pcb, prob], check=True)
p = json.load(open(prob))
rng = np.random.default_rng(1)
x0 = min(q[0] for q in p['outline'][0]['outer']); x1 = max(q[0] for q in p['outline'][0]['outer'])
y0 = min(q[1] for q in p['outline'][0]['outer']); y1 = max(q[1] for q in p['outline'][0]['outer'])
names = [n['name'] for n in p['nets'] if n['name']]
tracks, vias = [], []
P = Problem(prob)
cop = {L: P.copper(L) for L in ('F.Cu', 'B.Cu')}
def clear(a, b, L, w):
    # keep synthetic copper 0.3 mm from all fixed copper and 1 mm inside the outline: KiCad re-nets a track that
    # touches a foreign pad on load, which a real router never produces
    t = np.linspace(0, 1, 50); X = a[0] + t * (b[0] - a[0]); Y = a[1] + t * (b[1] - a[1])
    if X.min() < x0 + 1 or X.max() > x1 - 1 or Y.min() < y0 + 1 or Y.max() > y1 - 1:
        return False
    return all(geom.prim_dist(X, Y, c['pts'], c['r']).min() > w / 2 + 0.6 for LL in ('F.Cu', 'B.Cu') for c in cop[LL])
k = -1
while len(tracks) < 40:   # synthetic geometry: random 45-degree segments and vias (not a routing result)
    k += 1
    a = [round(float(rng.uniform(x0 + 2, x1 - 2)), 4), round(float(rng.uniform(y0 + 2, y1 - 2)), 4)]
    d = rng.integers(0, 8); L = float(rng.uniform(1, 8))
    dx, dy = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)][d]
    b = [round(a[0] + dx * L, 4), round(a[1] + dy * L, 4)]
    if not clear(a, b, None, 0.5) or any(geom.seg_dist(np.linspace(a[0], b[0], 40), np.linspace(a[1], b[1], 40), *t['a'], *t['b']).min() < 1.2
                                         for t in tracks):
        continue
    tracks.append(dict(net_name=names[k % len(names)], layer=['F.Cu', 'B.Cu'][k % 2], a=a, b=b, width=[0.15, 0.4, 0.5][k % 3]))
    if len(tracks) % 3 == 0:
        vias.append(dict(net_name=names[k % len(names)], pos=b, diameter=0.5, drill=0.2, span=['F.Cu', 'B.Cu']))
sol = dict(format='gpuroute-solution', version=1, synthetic=True, tracks=tracks, vias=vias, unrouted=[])
sp = os.path.join(od, 'synthetic_solution.json'); json.dump(sol, open(sp, 'w'))
imp = os.path.join(od, 'imported')
sys.path.insert(0, os.path.join(R, 'kicad'))
import kicad_run  # noqa: E402  (retries a KiCad child that dies on a signal)
kicad_run.run([sys.executable, os.path.join(R, 'kicad/import_solution.py'), pcb, sp, imp, '--no-fill', '--no-drc'], check=True)
prob2 = os.path.join(od, 'problem_after_import.json')
subprocess.run([sys.executable, os.path.join(R, 'kicad/export.py'), os.path.join(imp, os.path.basename(pcb)), prob2], check=True)
q = json.load(open(prob2))
nid = {n['id']: n['name'] for n in q['nets']}
old = {(t['layer'], tuple(t['a']), tuple(t['b'])) for t in p['tracks']}
new = [t for t in q['tracks'] if (t['layer'], tuple(t['a']), tuple(t['b'])) not in old]
want = {(t['net_name'], t['layer'], tuple(t['a']), tuple(t['b']), t['width']) for t in tracks}
got = {(nid[t['net']], t['layer'], tuple(t['a']), tuple(t['b']), round(t['width'], 6)) for t in new}
oldv = {tuple(v['pos']) for v in p['vias']}
gotv = {(nid[v['net']], tuple(v['pos']), v['diameter'], v['drill']) for v in q['vias'] if tuple(v['pos']) not in oldv}
wantv = {(v['net_name'], tuple(v['pos']), v['diameter'], v['drill']) for v in vias}
print(sorted(want - got)[:3], sorted(got - want)[:3])
print(f'tracks: {len(want)} written, {len(got)} read back, exact matches {len(want & got)}')
print(f'vias:   {len(wantv)} written, {len(gotv)} read back, exact matches {len(wantv & gotv)}')
def _norm_by_name(d):
    nm = {n['id']: n['name'] for n in d['nets']}
    pads = sorted([{**x, 'net': nm.get(x['net'], x['net'])} for x in d['pads']], key=lambda x: (x['ref'], x['num'], x['pos']))
    zones = sorted([{**x, 'net': nm.get(x['net'], x['net'])} for x in d['zones']], key=lambda x: (str(x['net']), x['priority'], x['layers']))
    nets = sorted([{k: v for k, v in x.items() if k != 'id'} for x in d['nets']], key=lambda x: x['name'])
    return pads, zones, nets


p_pads, p_zones, p_nets = _norm_by_name(p)
q_pads, q_zones, q_nets = _norm_by_name(q)
same = (json.dumps(p_pads) == json.dumps(q_pads), p_zones == q_zones, p['keepouts'] == q['keepouts'],
        p['clearance'] == q['clearance'], p_nets == q_nets)
print('pads/zones/keepouts/clearance/nets unchanged by import:', same)
sys.exit(0 if want == got and wantv == gotv and all(same) else 1)
