#!/usr/bin/env python3
"""Geometry quality metrics of a gpuroute solution.json (router-added copper only; no KiCad needed).

    python3 tools/sol_stats.py solution.json [more.json ...] [--json out.json]

Per solution: track segments, vias, total length (mm), bends (45 / 90 degree / sharper turns at two-segment joints
of one net on one layer that are not at a via), acute junctions (any two track ends meeting at < 90 degrees where
three or more segments join), off-axis segments (within 5 degrees of 0/45/90 but not exact), short jogs (a segment
< 0.5 mm between two turns of opposite sense: a zig-zag / S-jog), and wall/route times from the stats block.
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

JOG = 0.5          # mm: a segment shorter than this between opposite turns is a jog
TINY = 0.15        # mm: ... a tiny jog (a lateral step that reads as a routing defect, not a lane change)


def key(p):
    return (round(p[0], 4), round(p[1], 4))


class PadIndex:
    """Pad copper per layer for 'inside a pad' tests (problem-aware metrics)."""

    def __init__(self, prob):
        from gpuroute import geom
        self.geom = geom
        self.by_layer = defaultdict(list)
        for p in prob.d['pads']:
            for L in p['layers']:
                sh = p['shape'] or p['shapes'][L]
                pts = np.asarray(sh['pts'], float)
                self.by_layer[L].append((pts, sh['r'], geom.bbox(pts, sh['r'])))

    def inside(self, layer, x, y):
        X, Y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        out = np.zeros(X.shape, bool)
        for pts, r, (x0, y0, x1, y1) in self.by_layer.get(layer, []):
            m = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1) & ~out
            if m.any():
                out[m] |= self.geom.prim_dist(X[m], Y[m], pts, r) <= 1e-6
        return out


def stats(sol, where=None, pads=None, path=None, prob=None):
    """pads: PadIndex -> joints inside pad copper are not counted as bends / junctions, and length_out_mm /
    segments_out count only copper outside pads. prob: Problem -> also computes necked_mm, necked_runs,
    and off_center_pth."""
    where = [] if where is None else where
    tr = sol['tracks']
    vias = sol['vias']
    out = dict(segments=len(tr), vias=len(vias), length_mm=0.0, bends45=0, bends90=0, bends_sharp=0,
               acute_junctions=0, off_axis=0, jogs=0, tiny_jogs=0)
    if prob is not None:
        from gpuroute import geom
        nom_w = {n['name']: float(n['track_width']) for n in prob.d['nets']}
        necked_mm, necked_runs = 0.0, 0
        for t in tr:
            nw = nom_w.get(t['net_name'])
            if nw is not None and float(t['width']) < nw - 1e-4:
                (ax, ay), (bx, by) = t['a'], t['b']
                necked_mm += math.hypot(bx - ax, by - ay)
                necked_runs += 1
        out['necked_mm'] = round(necked_mm, 2)
        out['necked_runs'] = necked_runs
        # Measure PTH pad connections terminating > 0.15 mm from the pad center
        by_nl = defaultdict(list)
        for t in tr:
            by_nl[(t['net_name'], t['layer'])].append(t['a'])
            by_nl[(t['net_name'], t['layer'])].append(t['b'])
        net_name_by_id = {n['id']: n['name'] for n in prob.d['nets']}
        pth_conn = off_pth = 0
        for pad in prob.d['pads']:
            if not (pad.get('plated') or pad.get('kind') == 'pth'):
                continue
            nn = net_name_by_id.get(pad['net'], '')
            if not nn:
                continue
            cx, cy = pad['pos']
            hit_d = None
            for L in pad['layers']:
                pts_l = by_nl.get((nn, L))
                if not pts_l:
                    continue
                sh = pad['shape'] or pad['shapes'][L]
                p_arr = np.asarray(sh['pts'], float)
                xs = np.array([q[0] for q in pts_l], float)
                ys = np.array([q[1] for q in pts_l], float)
                ins = geom.prim_dist(xs, ys, p_arr, sh['r']) <= 1e-4
                if ins.any():
                    ds = np.hypot(xs[ins] - cx, ys[ins] - cy)
                    md = float(ds.min())
                    hit_d = md if hit_d is None else min(hit_d, md)
            if hit_d is not None:
                pth_conn += 1
                if hit_d > 0.15:
                    off_pth += 1
        out['pth_connected'] = pth_conn
        out['off_center_pth'] = off_pth
    ends = defaultdict(list)       # (net, layer, point) -> [(segment index, direction away from the point)]
    via_pts = defaultdict(set)
    for v in vias:
        via_pts[v['net_name']].add(key(v['pos']))
    for k, t in enumerate(tr):
        (ax, ay), (bx, by) = t['a'], t['b']
        L = math.hypot(bx - ax, by - ay)
        out['length_mm'] += L
        if L < 1e-9:
            continue
        ang = math.degrees(math.atan2(by - ay, bx - ax)) % 45.0
        dev = min(ang, 45.0 - ang)
        if 1e-3 < dev < 5.0:
            out['off_axis'] += 1
        ends[(t['net_name'], t['layer'], key(t['a']))].append((k, ((bx - ax) / L, (by - ay) / L)))
        ends[(t['net_name'], t['layer'], key(t['b']))].append((k, ((ax - bx) / L, (ay - by) / L)))
    other = {}                     # (segment, end point) -> direction of the other segment at a bent 2-joint
    inpad = {}
    if pads is not None:
        keys = list(ends)
        for layer in {k[1] for k in keys}:
            ks = [k for k in keys if k[1] == layer]
            ins = pads.inside(layer, [k[2][0] for k in ks], [k[2][1] for k in ks])
            inpad.update(zip(ks, ins.tolist()))
        lo, so = 0.0, 0
        for t in tr:
            (ax, ay), (bx, by) = t['a'], t['b']
            L = math.hypot(bx - ax, by - ay)
            n = max(2, int(L / 0.025) + 1)
            f = np.linspace(0, 1, n)
            ins = pads.inside(t['layer'], ax + f * (bx - ax), ay + f * (by - ay))
            lo += L * (1 - ins.mean())
            so += int(not ins.all())
        out['length_out_mm'] = round(lo, 1)
        out['segments_out'] = so
    for (net, layer, p), lst in ends.items():
        if inpad.get((net, layer, p)):
            continue
        if len(lst) == 2 and p not in via_pts[net]:
            (k1, d1), (k2, d2) = lst
            # interior angle between the two segments leaving p: 180 = straight
            cosang = max(-1.0, min(1.0, d1[0] * d2[0] + d1[1] * d2[1]))
            inner = math.degrees(math.acos(cosang))
            turn = 180.0 - inner
            if turn > 1e-3:
                if turn < 46:
                    out['bends45'] += 1
                elif turn < 91:
                    out['bends90'] += 1
                else:
                    out['bends_sharp'] += 1
            if turn > 1e-3:
                other[(k1, p)], other[(k2, p)] = d2, d1        # the neighbour's direction away from the joint
        elif len(lst) >= 3:
            for i in range(len(lst)):
                for j in range(i + 1, len(lst)):
                    d1, d2 = lst[i][1], lst[j][1]
                    c = d1[0] * d2[0] + d1[1] * d2[1]
                    if c > math.cos(math.radians(89.0)):        # angle between the two arms < 89 degrees
                        out['acute_junctions'] += 1
                        where.append(('acute', net, layer, p[0], p[1], 0))
    for k, t in enumerate(tr):
        (ax, ay), (bx, by) = t['a'], t['b']
        if math.hypot(bx - ax, by - ay) >= JOG:
            continue
        wa, wb = other.get((k, key(t['a']))), other.get((k, key(t['b'])))
        if wa is None or wb is None:
            continue
        # Z / S jog: the neighbours leave on opposite sides of the short segment's line
        ux, uy = bx - ax, by - ay
        ca, cb = ux * wa[1] - uy * wa[0], ux * wb[1] - uy * wb[0]
        if ca * cb < 0:
            out['jogs'] += 1
            out['tiny_jogs'] += math.hypot(ux, uy) < TINY
            where.append(('jog', t['net_name'], t['layer'], round((ax + bx) / 2, 2), round((ay + by) / 2, 2),
                          round(math.hypot(ux, uy), 3)))
    out['length_mm'] = round(out['length_mm'], 1)
    st = dict(sol.get('stats', {}))
    tp = path and ((path[:-5] if path.endswith('.json') else path) + '.timing.json')   # route.py: wall times beside
    if path and os.path.exists(tp):
        st.update(json.load(open(tp)))
    for k in ('wall_s', 'route_s', 'model_s', 'polish_s', 'cleanup_s', 'smooth_s', 'backend'):
        if k in st:
            out[k] = round(st[k], 1) if isinstance(st[k], float) else st[k]
    out['unrouted'] = len(sol.get('unrouted', []))
    out['conflicts'] = len(sol.get('conflicts', {}))
    if 'digest' in sol:
        out['digest'] = sol['digest']
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('solutions', nargs='+')
    ap.add_argument('--json')
    ap.add_argument('--where', action='store_true', help='list jog / acute junction locations')
    ap.add_argument('--problem', help='problem.json: ignore joints inside pad copper, add length / segments outside pads')
    a = ap.parse_args()
    res = {}
    pads = None
    prob = None
    if a.problem:
        from gpuroute.problem import Problem
        prob = Problem(a.problem)
        pads = PadIndex(prob)
    for p in a.solutions:
        w = []
        res[p] = stats(json.load(open(p)), w, pads, p, prob=prob)
        print(p, json.dumps(res[p]))
        if a.where:
            for x in w:
                print('   ', *x)
    if a.json:
        json.dump(res, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
