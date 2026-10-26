#!/usr/bin/env python3
"""Route-quality survey (25 Oct 2026) of a routed board (gpuroute problem-format export of the routed .kicad_pcb, kicad/export.py) for the
'not like a careful human' defect class:

  stairs   : >= 3 consecutive segments, each < 1.5 mm, inside one chain, with >= 2 turn-sense reversals
  zjogs    : same but exactly 1 reversal (a short S / Z jog of >= 3 short pieces)
  hops     : a chain on one layer between two router vias of the net, < 3 mm long (F-B-F or B-F-B jumper);
             'free' when a 2-segment octilinear path between the two vias is clear on the other layer
  detours  : a chain (router copper, between fixed points) longer than 1.3 x |dx|+|dy| although an L, 45-degree L
             or Z path on the same layer is clear of other nets' copper (clearance matrix + half width) and keep-outs

  via-pad  : vias whose copper is closer than via_pad_gap to an SMD pad (gpuroute/viapad.py; via-in-pad exempt)
  buses    : parallel bundles, their pitch spread, and wiggles (lateral offsets < 2 x pitch; gpuroute/busmetrics.py)

    python3 tools/route_quality.py board.json [solution.json] [--json out.json] [--win x0 y0 x1 y1] [--list]
board.json: kicad/export.py of a routed board (every track; unlocked = router copper), or the problem with a solution
(its tracks / vias are added as router copper). Coordinates: KiCad frame (mm, y down).
"""
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpuroute import geom  # noqa: E402

SHORT = 1.5
HOP = 3.0
DETOUR = 1.3
POUR_NETS = ('/+5V', '/+5V_PD')


def k(p):
    return (round(p[0], 3), round(p[1], 3))


class Obstacles:
    def __init__(self, P):
        self.P = P
        sigs = [tuple(s) for s in P['clearance']['signatures']]
        self.mat = np.asarray(P['clearance']['matrix'])
        nets = {n['id']: n for n in P['nets']}
        self.nets = nets
        self.name2id = {n['name']: n['id'] for n in P['nets']}
        self.sig = {}
        for n in P['nets']:
            s = (n['netclass'], n['name'])
            self.sig[n['id']] = sigs.index(s) if s in sigs else sigs.index((n['netclass'], ''))
        self.prims = defaultdict(list)       # layer -> [(net, pts, r, bbox)]
        for p in P['pads']:
            for L in p['layers']:
                sh = p['shape'] or p['shapes'][L]
                pts = np.asarray(sh['pts'], float)
                self.prims[L].append((p['net'], pts, sh['r'], geom.bbox(pts, sh['r'])))
        for t in P['tracks']:
            pts = np.asarray([t['a'], t['b']], float)
            self.prims[t['layer']].append((t['net'], pts, t['width'] / 2, geom.bbox(pts, t['width'] / 2)))
        for v in P['vias']:
            pts = np.asarray([v['pos']], float)
            for L in v['layers']:
                self.prims[L].append((v['net'], pts, v['diameter'] / 2, geom.bbox(pts, v['diameter'] / 2)))
        self.keep = defaultdict(list)
        for ko in P['keepouts']:
            if ko.get('no_tracks'):
                for L in ko['layers']:
                    for reg in ko['outline'] if isinstance(ko['outline'], list) else [ko['outline']]:
                        self.keep[L].append(reg)
        for z in P['zones']:
            nm = nets[z['net']]['name']
            if nm in POUR_NETS:
                for L in z['layers']:
                    for reg in (z['outline'] if isinstance(z['outline'], list) else [z['outline']]):
                        self.keep[L].append(dict(reg, net=z['net']))

    def clear(self, net, layer, w, poly, skip_tracks=()):
        """polyline [(x, y)..] of width w for net on layer clear of every other net's copper?"""
        pts = []
        for (ax, ay), (bx, by) in zip(poly, poly[1:]):
            n = max(2, int(math.hypot(bx - ax, by - ay) / 0.02) + 1)
            t = np.linspace(0, 1, n)
            pts.append(np.stack([ax + t * (bx - ax), ay + t * (by - ay)], 1))
        S = np.concatenate(pts)
        X, Y = S[:, 0], S[:, 1]
        x0, y0, x1, y1 = X.min(), Y.min(), X.max(), Y.max()
        si = self.sig[net]
        for (n2, pp, r, bb) in self.prims[layer]:
            if n2 == net:
                continue
            c = self.mat[si, self.sig[n2]] + w / 2 - 1e-4
            if bb[0] > x1 + c or bb[2] < x0 - c or bb[1] > y1 + c or bb[3] < y0 - c:
                continue
            if (geom.prim_dist(X, Y, pp, r) < c).any():
                return False
        for reg in self.keep[layer]:
            if reg.get('net') == net:
                continue
            _, inside, d = geom.poly_region_dist(X, Y, reg)
            if inside.any() or (d < w / 2).any():
                return False
        return True


def candidates(a, b):
    """L, 45-degree L and Z (two 90 / two 45 corners) polylines from a to b."""
    (ax, ay), (bx, by) = a, b
    dx, dy = bx - ax, by - ay
    sx, sy = math.copysign(1, dx), math.copysign(1, dy)
    out = [[a, (bx, ay), b], [a, (ax, by), b]]
    m = min(abs(dx), abs(dy))
    if abs(dx) >= abs(dy):
        out += [[a, (ax + sx * m, by), b], [a, (bx - sx * m, ay), b]]
    else:
        out += [[a, (bx, ay + sy * m), b], [a, (ax, by - sy * m), b]]
    for f in (0.25, 0.5, 0.75):
        out.append([a, (ax + f * dx, ay), (ax + f * dx, by), b])
        out.append([a, (ax, ay + f * dy), (bx, ay + f * dy), b])
        # Z with 45-degree corners: straight, diagonal across, straight
        if abs(dx) >= abs(dy):
            xm = ax + f * (dx - sx * abs(dy))
            out.append([a, (xm, ay), (xm + sx * abs(dy), by), b])
        else:
            ym = ay + f * (dy - sy * abs(dx))
            out.append([a, (ax, ym), (bx, ym + sy * abs(dx)), b])
    return [[tuple(p) for p in c] for c in out]


def plen(c):
    return sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(c, c[1:]))


def chains(P):
    """Chains of segments per (net, layer) between fixed nodes: [(net, layer, [track idx], [node keys])]."""
    tr = P['tracks']
    vias = defaultdict(set)
    for v in P['vias']:
        vias[v['net']].add(k(v['pos']))
    by = defaultdict(list)
    for i, t in enumerate(tr):
        by[(t['net'], t['layer'])].append(i)
    pads = defaultdict(list)
    for p in P['pads']:
        for L in p['layers']:
            sh = p['shape'] or p['shapes'][L]
            pads[(p['net'], L)].append((np.asarray(sh['pts'], float), sh['r']))
    out = []
    for (net, L), idx in by.items():
        adj = defaultdict(list)
        for i in idx:
            t = tr[i]
            if math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1]) < 1e-6:
                continue
            adj[k(t['a'])].append((i, k(t['b'])))
            adj[k(t['b'])].append((i, k(t['a'])))

        def fixed(n):
            if len(adj[n]) != 2 or n in vias[net]:
                return True
            for pts, r in pads[(net, L)]:
                if geom.prim_dist(np.array([n[0]]), np.array([n[1]]), pts, r)[0] <= 1e-6:
                    return True
            return False
        fx = {n: fixed(n) for n in adj}
        seen = set()
        starts = [n for n in adj if fx[n]]
        for s in starts:
            for (i, nb) in adj[s]:
                if i in seen:
                    continue
                segs, nodes = [i], [s, nb]
                seen.add(i)
                cur, prev = nb, i
                while not fx[cur]:
                    nxt = [(j, m) for (j, m) in adj[cur] if j != prev]
                    if not nxt or nxt[0][0] in seen:
                        break
                    j, m = nxt[0]
                    seen.add(j)
                    segs.append(j)
                    nodes.append(m)
                    cur, prev = m, j
                out.append((net, L, segs, nodes))
    return out


def turn(p, q, r):
    v1 = (q[0] - p[0], q[1] - p[1])
    v2 = (r[0] - q[0], r[1] - q[1])
    c = v1[0] * v2[1] - v1[1] * v2[0]
    return 0 if abs(c) < 1e-9 else (1 if c > 0 else -1)


def survey(P, win=None):
    O = Obstacles(P)
    tr = P['tracks']
    names = {n['id']: n['name'] for n in P['nets']}
    res = dict(stairs=[], zjogs=[], hops=[], detours=[], hairpins=[])
    rvias = defaultdict(set)
    for v in P['vias']:
        if not v.get('locked'):
            rvias[v['net']].add(k(v['pos']))

    def inwin(p):
        return win is None or (win[0] <= p[0] <= win[2] and win[1] <= p[1] <= win[3])
    CH = chains(P)
    # hairpins: a router via where the copper arriving on one layer and leaving on the other run back the same way
    # (the path overshoots the via's target and returns on the other side of the board): the two segments' directions
    # away from the via within 45 degrees of each other, the shorter one < 3 mm
    at_via = defaultdict(list)
    for t in tr:
        if t['locked']:
            continue
        for e, o in ((t['a'], t['b']), (t['b'], t['a'])):
            kv = k(e)
            if kv in rvias[t['net']]:
                L_ = math.hypot(o[0] - e[0], o[1] - e[1])
                if L_ > 1e-6:
                    at_via[(t['net'], kv)].append((t['layer'], ((o[0] - e[0]) / L_, (o[1] - e[1]) / L_), L_))
    for (net, kv), segs in sorted(at_via.items()):
        lays = {s_[0] for s_ in segs}
        if len(segs) != 2 or len(lays) != 2:
            continue
        (l1, d1, L1), (l2, d2, L2) = segs
        if d1[0] * d2[0] + d1[1] * d2[1] > math.cos(math.radians(45)) and min(L1, L2) < 3.0 and inwin(kv):
            res['hairpins'].append(dict(net=names[net], at=kv, legs=(round(L1, 3), round(L2, 3))))
    ends_on = defaultdict(set)                  # (net, frozenset(ends)) -> layers with a chain between them
    for net, L, segs, nodes in CH:
        ends_on[(net, frozenset((nodes[0], nodes[-1])))].add(L)
    for net, L, segs, nodes in CH:
        if all(tr[i]['locked'] for i in segs):
            continue
        lens = [math.hypot(tr[i]['b'][0] - tr[i]['a'][0], tr[i]['b'][1] - tr[i]['a'][1]) for i in segs]
        w = max(tr[i]['width'] for i in segs)
        # staircases: maximal windows of consecutive short segments
        i = 0
        while i < len(segs):
            if lens[i] >= SHORT:
                i += 1
                continue
            j = i
            while j + 1 < len(segs) and lens[j + 1] < SHORT:
                j += 1
            if j - i + 1 >= 3:
                pts = nodes[i:j + 2]
                ts = [turn(pts[m], pts[m + 1], pts[m + 2]) for m in range(len(pts) - 2)]
                ts = [t for t in ts if t]
                rev = sum(1 for a, b in zip(ts, ts[1:]) if a != b)
                if rev >= 1 and inwin(pts[0]):
                    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                    rec = dict(net=names[net], layer=L, n=j - i + 1, reversals=rev, length=round(sum(lens[i:j + 1]), 3),
                               at=[round((min(xs) + max(xs)) / 2, 2), round((min(ys) + max(ys)) / 2, 2)],
                               bbox=[min(xs), min(ys), max(xs), max(ys)])
                    res['stairs' if rev >= 2 else 'zjogs'].append(rec)
            i = j + 1
        a, b = nodes[0], nodes[-1]
        tot = sum(lens)
        # short layer hops between two router vias
        if a in rvias[net] and b in rvias[net] and tot < HOP and a != b and len(ends_on[(net, frozenset((a, b)))]) < 2:
            # (both layers joining the same two vias = a via array / stitched pair, not a hop)
            other = 'B.Cu' if L == 'F.Cu' else 'F.Cu'
            free = any(O.clear(net, other, w, c) for c in candidates(a, b)[:4])
            if inwin(a):
                res['hops'].append(dict(net=names[net], layer=L, length=round(tot, 3), a=a, b=b, free_on_other=free))
        # detours
        man = abs(b[0] - a[0]) + abs(b[1] - a[1])
        if man > 0.2 and tot > DETOUR * man and len(segs) >= 3 and a != b:
            best = None
            for c in candidates(a, b):
                if O.clear(net, L, w, c):
                    best = c if best is None or plen(c) < plen(best) else best
            if best is not None and inwin(a):
                res['detours'].append(dict(net=names[net], layer=L, length=round(tot, 3), lpath=round(man, 3),
                                           ratio=round(tot / man, 2), a=a, b=b, nseg=len(segs),
                                           alt=[list(p) for p in best]))
    return res


def names_of(P, x):
    nm = {n['id']: n['name'] for n in P['nets']}
    return dict(x, net=nm.get(x['net'], x['net']))


def merge_solution(P, S):
    ids = {n['name']: n['id'] for n in P['nets']}
    for t in P['tracks']:
        t['locked'] = True
    for v in P['vias']:
        v['locked'] = True
    for t in S['tracks']:
        P['tracks'].append(dict(net=ids[t['net_name']], layer=t['layer'], a=t['a'], b=t['b'], width=t['width'],
                                locked=False))
    for v in S['vias']:
        P['vias'].append(dict(net=ids[v['net_name']], pos=v['pos'], diameter=v['diameter'], drill=v['drill'],
                              layers=[l['name'] for l in P['layers']], locked=False))
    return P


def extra_metrics(P, win=None):
    from gpuroute import busmetrics, viapad
    O = Obstacles(P)
    names = {n['id']: n['name'] for n in P['nets']}

    def inwin(p):
        return win is None or (win[0] <= p[0] <= win[2] and win[1] <= p[1] <= win[3])
    outer = (P['layers'][0]['name'], P['layers'][-1]['name'])
    vias = [dict(pos=v['pos'], diameter=v['diameter'], layers=[L for L in v['layers'] if L in outer],
                 locked=v.get('locked')) for v in P['vias'] if inwin(v['pos'])]
    vp = [x for x in viapad.violations(P, vias) if not x[3] and viapad.exempt(P, vias[x[0]]['pos'], x[2]) is None]
    pad = P['pads']
    vp_list = [dict(pad=f"{pad[k]['ref']}.{pad[k]['num']}", net=names.get(pad[k]['net'], ''), d=d,
                    at=vias[vi]['pos'], fixed=bool(vias[vi]['locked'])) for (vi, k, d, _) in vp]
    tr = [dict(net=t['net'], layer=t['layer'], a=t['a'], b=t['b'], w=t['width']) for t in P['tracks']
          if inwin(t['a']) or inwin(t['b'])]

    def pitch_of(net, w):
        si = O.sig[net]
        return w + float(O.mat[si, si])
    pairs = frozenset(n['id'] for n in P['nets'] if n.get('matched'))
    summ, bs, wg = busmetrics.summary(tr, pitch_of, skip=pairs)
    return dict(viapad=vp_list, bus=summ, buses=bs, wiggles=wg)


def main():
    a = sys.argv[1:]
    P = json.load(open(a[0]))
    if len(a) > 1 and not a[1].startswith('--'):
        P = merge_solution(P, json.load(open(a[1])))
    win = None
    if '--win' in a:
        i = a.index('--win')
        win = tuple(map(float, a[i + 1:i + 5]))
    r = survey(P, win)
    r.update(extra_metrics(P, win))
    print(f"{a[0]}: via-pad < gap {len(r['viapad'])} ({sum(1 for x in r['viapad'] if not x['fixed'])} router), "
          f"buses {r['bus']['buses']} (uneven {r['bus']['buses_uneven']}, pitch spread max {r['bus']['spread_max']} mm, "
          f"mean {r['bus']['spread_mean']}), wiggles {r['bus']['wiggles']} ({r['bus']['wiggles_in_bus']} in buses)")
    print(f"{a[0]}: stairs {len(r['stairs'])} (segments {sum(x['n'] for x in r['stairs'])}), "
          f"z-jogs {len(r['zjogs'])}, hairpins {len(r['hairpins'])}, short hops {len(r['hops'])} (free on other layer "
          f"{sum(x['free_on_other'] for x in r['hops'])}), detours {len(r['detours'])}")
    if '--list' in a:
        for x in r['viapad']:
            print('viapad', x)
        for x in r['wiggles']:
            print('wiggle', names_of(P, x))
        for kk in ('stairs', 'zjogs', 'hops', 'detours', 'hairpins'):
            for x in r[kk]:
                print(kk, {q: v for q, v in x.items() if q not in ('bbox', 'alt')})
    if '--json' in a:
        json.dump(r, open(a[a.index('--json') + 1], 'w'), indent=1)


if __name__ == '__main__':
    main()
