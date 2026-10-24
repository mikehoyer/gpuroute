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
from collections import defaultdict

JOG = 0.5          # mm: a segment shorter than this between opposite turns is a jog


def key(p):
    return (round(p[0], 4), round(p[1], 4))


def stats(sol, where=None):
    where = [] if where is None else where
    tr = sol['tracks']
    vias = sol['vias']
    out = dict(segments=len(tr), vias=len(vias), length_mm=0.0, bends45=0, bends90=0, bends_sharp=0,
               acute_junctions=0, off_axis=0, jogs=0)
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
    for (net, layer, p), lst in ends.items():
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
            where.append(('jog', t['net_name'], t['layer'], round((ax + bx) / 2, 2), round((ay + by) / 2, 2),
                          round(math.hypot(ux, uy), 3)))
    out['length_mm'] = round(out['length_mm'], 1)
    st = sol.get('stats', {})
    for k in ('wall_s', 'route_s', 'model_s', 'polish_s', 'cleanup_s', 'smooth_s', 'backend'):
        if k in st:
            out[k] = round(st[k], 1) if isinstance(st[k], float) else st[k]
    out['unrouted'] = len(sol.get('unrouted', []))
    out['conflicts'] = len(sol.get('conflicts', {}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('solutions', nargs='+')
    ap.add_argument('--json')
    ap.add_argument('--where', action='store_true', help='list jog / acute junction locations')
    a = ap.parse_args()
    res = {}
    for p in a.solutions:
        w = []
        res[p] = stats(json.load(open(p)), w)
        print(p, json.dumps(res[p]))
        if a.where:
            for x in w:
                print('   ', *x)
    if a.json:
        json.dump(res, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
