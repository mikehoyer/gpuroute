"""Bundle metrics (25 Oct 2026, owner: "a lot of unnecessary wiggles. They should also be evenly spaced").

Buses: groups of track segments of different nets on one layer that run in the same direction (0 / 45 / 90 / 135
degrees) side by side, overlapping along that direction by >= min_overlap mm, with an edge gap <= max_gap mm between
neighbours (connected components of that relation). Per bus: member count, centre-line offsets across the bus, the
neighbour pitches (centre to centre), the edge gaps, and the gaps' spread (max - min) and standard deviation.

Wiggles: lateral offsets in a net's run: two parallel pieces of one net joined by short pieces (a Z / S jog) whose
lateral offset is below 2 x the net's pitch (track width + clearance): the run could have been straight. Counted
overall and inside buses (either parallel piece belongs to a bus).

Used by the sign-off (group 'si', bus spacing / wiggles), by tools/route_quality.py and the repath tests.
"""
import math
from collections import defaultdict

import numpy as np

DIRS = ((1.0, 0.0), (math.sqrt(0.5), math.sqrt(0.5)), (0.0, 1.0), (-math.sqrt(0.5), math.sqrt(0.5)))


def seg_dir(a, b, tol=1e-3):
    dx, dy = b[0] - a[0], b[1] - a[1]
    L = math.hypot(dx, dy)
    if L < 1e-9:
        return None, 0.0
    ux, uy = dx / L, dy / L
    for k, (cx, cy) in enumerate(DIRS):
        if abs(abs(ux * cx + uy * cy) - 1.0) < tol:
            return k, L
    return None, L


def buses(tracks, min_overlap=3.0, max_gap=1.0, min_len=1.0, skip=frozenset()):
    """tracks: [dict(net, layer, a, b, w)] -> list of dict(layer, dir, members=[(net, offset, w, track idx)],
    pitches=[...] (centre to centre), gaps=[...] (edge to edge), spread / std (of the gaps), extent). skip: nets left
    out (length-matched pairs keep their own pair geometry: their intra-pair gap is not a bus pitch)."""
    by = defaultdict(list)
    for i, t in enumerate(tracks):
        if t['net'] in skip:
            continue
        k, L = seg_dir(t['a'], t['b'])
        if k is None or L < min_len:
            continue
        cx, cy = DIRS[k]
        nx_, ny_ = -cy, cx
        s0 = t['a'][0] * cx + t['a'][1] * cy
        s1 = t['b'][0] * cx + t['b'][1] * cy
        off = t['a'][0] * nx_ + t['a'][1] * ny_
        by[(t['layer'], k)].append((i, min(s0, s1), max(s0, s1), off, t['w'], t['net']))
    out = []
    for (layer, k), items in sorted(by.items()):
        items.sort(key=lambda x: x[3])
        n = len(items)
        parent = list(range(n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for x in range(n):
            ix, s0, s1, o, w, net = items[x]
            for y in range(x + 1, n):
                iy, t0, t1, p, w2, net2 = items[y]
                gap = p - o - (w + w2) / 2
                if gap > max_gap:
                    break
                if net2 == net or gap < -1e-6:
                    continue
                if min(s1, t1) - max(s0, t0) >= min_overlap:
                    parent[find(x)] = find(y)
        comp = defaultdict(list)
        for x in range(n):
            comp[find(x)].append(items[x])
        for c in comp.values():
            nets = {it[5] for it in c}
            if len(nets) < 2:
                continue
            # one offset per net (the longest member of that net in this bus)
            best = {}
            for it in c:
                if it[5] not in best or it[2] - it[1] > best[it[5]][2] - best[it[5]][1]:
                    best[it[5]] = it
            mem = sorted(best.values(), key=lambda it: it[3])
            pitches = [round(b[3] - a[3], 4) for a, b in zip(mem, mem[1:])]
            # evenness is judged on the edge gaps (tracks of different widths sit at different centre pitches)
            gaps = [round(b[3] - a[3] - (a[4] + b[4]) / 2, 4) for a, b in zip(mem, mem[1:])]
            out.append(dict(layer=layer, dir=k * 45, members=[(it[5], round(it[3], 4), it[4], it[0]) for it in mem],
                            pitches=pitches, gaps=gaps, spread=round(max(gaps) - min(gaps), 4) if gaps else 0.0,
                            std=round(float(np.std(gaps)), 4) if gaps else 0.0,
                            extent=round(max(it[2] for it in c) - min(it[1] for it in c), 3)))
    return out


def wiggles(tracks, pitch_of, bus_idx=frozenset(), long_mm=0.5):
    """Z / S jogs per net and layer: chains of segments; a jog = two parallel pieces (each >= long_mm) joined by
    shorter pieces, lateral offset between them > 0 and < 2 x pitch_of(net). -> list of dict(net, layer, at,
    offset, in_bus)."""
    ends = defaultdict(list)
    for i, t in enumerate(tracks):
        ends[(t['net'], t['layer'], (round(t['a'][0], 3), round(t['a'][1], 3)))].append(i)
        ends[(t['net'], t['layer'], (round(t['b'][0], 3), round(t['b'][1], 3)))].append(i)
    out = []
    seen = set()
    for i, t in enumerate(tracks):
        k, L = seg_dir(t['a'], t['b'])
        if k is None or L < long_mm:
            continue
        lim = 2 * pitch_of(t['net'], t['w'])
        for end in (t['a'], t['b']):
            # walk through short pieces from this end
            key = (t['net'], t['layer'], (round(end[0], 3), round(end[1], 3)))
            prev, cur_pt, walked = i, end, 0.0
            for _ in range(6):
                nb = [j for j in ends[key] if j != prev]
                if len(nb) != 1:
                    break
                j = nb[0]
                u = tracks[j]
                far = u['b'] if (round(u['a'][0], 3), round(u['a'][1], 3)) == key[2] else u['a']
                kj, Lj = seg_dir(u['a'], u['b'])
                if kj == k and Lj >= long_mm:
                    cx, cy = DIRS[k]
                    off = abs((u['a'][0] - t['a'][0]) * -cy + (u['a'][1] - t['a'][1]) * cx)
                    if 1e-3 < off < lim and walked > 0:
                        pair = (min(i, j), max(i, j))
                        if pair not in seen:
                            seen.add(pair)
                            out.append(dict(net=t['net'], layer=t['layer'], at=(round(cur_pt[0], 2), round(cur_pt[1], 2)),
                                            offset=round(off, 3), in_bus=(i in bus_idx or j in bus_idx)))
                    break
                if Lj >= long_mm:
                    break
                walked += Lj
                prev, cur_pt = j, far
                key = (t['net'], t['layer'], (round(far[0], 3), round(far[1], 3)))
    return out


def summary(tracks, pitch_of, **kw):
    """-> (dict of counts, buses, wiggles); uneven = a bus of >= 3 tracks whose edge gaps differ by > 0.05 mm."""
    bs = buses(tracks, **kw)
    idx = {m[3] for b in bs for m in b['members']}
    wg = wiggles(tracks, pitch_of, frozenset(idx))
    sp = [b['spread'] for b in bs if len(b['members']) >= 3]
    return dict(buses=len(bs), bus_tracks=sum(len(b['members']) for b in bs),
                buses_uneven=sum(1 for b in bs if b['spread'] > 0.05),
                spread_max=max(sp) if sp else 0.0, spread_mean=round(float(np.mean(sp)), 4) if sp else 0.0,
                std_mean=round(float(np.mean([b['std'] for b in bs])), 4) if bs else 0.0,
                wiggles=len(wg), wiggles_in_bus=sum(1 for w in wg if w['in_bus'])), bs, wg
