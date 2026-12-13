#!/usr/bin/env python3
"""Physics sign-off of a routed board: current, signal integrity, thermal and manufacturing checks in one table.

    python3 -m gpuroute.signoff problem.json [solution.json] [--md report.md] [--json report.json]
        [--backend auto|numpy|hip|cuda] [--only current,si,thermal,dfm] [--ir-pitch 0.05] [--th-pitch 0.25]

problem.json: best an as-built export of the routed board (kicad/export.py board.kicad_pcb out.json --physics
--fill), which carries every track, via and the zones' fill; a solution.json is merged in as routed copper (no fill).
Requirement ids (C*, S*, T*, M*) and their sources: docs/physics-aware-routing.md. Status: PASS / WARN / FAIL /
INFO; numbers that come from annotations marked as estimates in the sidecar are only as good as those estimates.
"""
import argparse
import json
import math
import sys
import time
from collections import defaultdict

import numpy as np

from . import geom, ipc
from .model import poly_poly_dist
from .physics import Physics, CONTROLLED, SENSITIVE
from .raster import Raster

ORDER = {'FAIL': 0, 'WARN': 1, 'INFO': 2, 'PASS': 3}


# ====================================================================== board model
class Board:
    """All copper of a problem (+ solution) as primitives per layer."""

    def __init__(self, prob_d, sol=None):
        self.d = prob_d
        self.ph = Physics(prob_d)
        self.layers = [l['name'] for l in prob_d['layers']]
        self.outer = (self.layers[0], self.layers[-1])
        self.net_name = {n['id']: n['name'] for n in prob_d['nets']}
        self.net_id = {n['name']: n['id'] for n in prob_d['nets']}
        self.tracks = []          # dict(net, layer, a, b, w, routed)
        self.vias = []            # dict(net, pos, d, drill, layers, routed)
        for t in prob_d['tracks']:
            self.tracks.append(dict(net=t['net'], layer=t['layer'], a=tuple(t['a']), b=tuple(t['b']), w=t['width'],
                                    routed=False, physics=t.get('physics')))
        for v in prob_d['vias']:
            if v.get('layers'):
                vlays = list(v['layers'])
            elif v.get('span'):
                i0, i1 = self.layers.index(v['span'][0]), self.layers.index(v['span'][-1])
                vlays = self.layers[min(i0, i1):max(i0, i1) + 1]
            else:
                vlays = list(self.layers)
            self.vias.append(dict(net=v['net'], pos=tuple(v['pos']), d=v['diameter'], drill=v['drill'],
                                  layers=vlays, routed=False, via_type=v.get('via_type', 'through')))
        if sol:
            for t in sol['tracks']:
                self.tracks.append(dict(net=self.net_id[t['net_name']], layer=t['layer'], a=tuple(t['a']),
                                        b=tuple(t['b']), w=t['width'], routed=True, physics=t.get('physics')))
            for v in sol['vias']:
                span = v.get('span') or [self.layers[0], self.layers[-1]]
                i0, i1 = self.layers.index(span[0]), self.layers.index(span[-1])
                self.vias.append(dict(net=self.net_id[v['net_name']], pos=tuple(v['pos']), d=v['diameter'],
                                      drill=v['drill'], layers=self.layers[min(i0, i1):max(i0, i1) + 1], routed=True,
                                      via_type=v.get('via_type', 'through')))
        self.pads = []
        for k, p in enumerate(prob_d['pads']):
            for L in p['layers']:
                s = p['shape'] or p['shapes'][L]
                self.pads.append(dict(k=k, net=p['net'], layer=L, pts=np.asarray(s['pts'], float), r=s['r'],
                                      ref=p['ref'], num=p['num'], pad=p))
        self.fills = defaultdict(list)    # layer -> [(net, region, zone)]
        self.has_fill = any('fill' in z for z in prob_d['zones'])
        for z in prob_d['zones']:
            for L, regs in (z.get('fill') or {}).items():
                for reg in regs:
                    self.fills[L].append((z['net'], reg, z))
        x0 = min(min(p[0] for p in r['outer']) for r in prob_d['outline'])
        y0 = min(min(p[1] for p in r['outer']) for r in prob_d['outline'])
        x1 = max(max(p[0] for p in r['outer']) for r in prob_d['outline'])
        y1 = max(max(p[1] for p in r['outer']) for r in prob_d['outline'])
        self.bbox = (x0, y0, x1, y1)

    def prims(self, layer, nets=None, kinds=('pad', 'track', 'via')):
        """[(net, pts, r, kind, item)] on a layer."""
        out = []
        if 'pad' in kinds:
            for p in self.pads:
                if p['layer'] == layer and (nets is None or p['net'] in nets):
                    out.append((p['net'], p['pts'], p['r'], 'pad', p))
        if 'track' in kinds:
            for t in self.tracks:
                if t['layer'] == layer and (nets is None or t['net'] in nets):
                    out.append((t['net'], np.array([t['a'], t['b']]), t['w'] / 2, 'track', t))
        if 'via' in kinds:
            for v in self.vias:
                if layer in v['layers'] and (nets is None or v['net'] in nets):
                    out.append((v['net'], np.array([v['pos']]), v['d'] / 2, 'via', v))
        return out

    def in_own_fill(self, t, h=0.05):
        """True when the whole segment lies inside its net's poured copper on its layer (the pour carries the
        current, the track is redundant there)."""
        key = (t['layer'], t['net'])
        if not hasattr(self, '_fm'):
            self._fm = {}
        if key not in self._fm:
            regs = [reg for (zn, reg, z) in self.fills.get(t['layer'], []) if zn == t['net']]
            if not regs:
                self._fm[key] = None
            else:
                Rr = Raster.around(self.bbox, h, 1, 0.1)
                m = Rr.blank(Rr.full())
                Rr.add_polys(m, Rr.full(), regs)
                self._fm[key] = (Rr, m)
        fm = self._fm[key]
        if fm is None:
            return False
        Rr, m = fm
        n = max(2, int(seg_len(t) / h) + 1)
        for k in range(n):
            u = k / (n - 1)
            x = t['a'][0] + u * (t['b'][0] - t['a'][0])
            y = t['a'][1] + u * (t['b'][1] - t['a'][1])
            i, j = int(round((x - Rr.x0) / h)), int(round((y - Rr.y0) / h))
            if not (0 <= j < m.shape[0] and 0 <= i < m.shape[1] and m[j, i]):
                return False
        return True

    def kind(self, net):
        return self.ph.kind(self.net_name.get(net, '')) if net > 0 else 'none'

    def pad_by_ref(self, spec):
        """'U2' -> all pads of U2; 'U2.5' -> pad 5 (every layer copy)."""
        ref, _, num = spec.partition('.')
        return [p for p in self.pads if p['ref'] == ref and (not num or p['num'] == num)]


class Bucket:
    """Uniform bucket grid over bounding boxes."""

    def __init__(self, cell=1.0):
        self.c = cell
        self.b = defaultdict(list)

    def add(self, bb, item):
        c = self.c
        for i in range(int(math.floor(bb[0] / c)), int(math.floor(bb[2] / c)) + 1):
            for j in range(int(math.floor(bb[1] / c)), int(math.floor(bb[3] / c)) + 1):
                self.b[(i, j)].append(item)

    def near(self, bb):
        c = self.c
        seen = set()
        for i in range(int(math.floor(bb[0] / c)), int(math.floor(bb[2] / c)) + 1):
            for j in range(int(math.floor(bb[1] / c)), int(math.floor(bb[3] / c)) + 1):
                for it in self.b.get((i, j), ()):
                    if id(it) not in seen:
                        seen.add(id(it))
                        yield it


def seg_len(t):
    return math.hypot(t['b'][0] - t['a'][0], t['b'][1] - t['a'][1])


def ring_area(pts):
    p = np.asarray(pts, float)
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))


# ====================================================================== report
class Report:
    def __init__(self):
        self.rows = []

    def add(self, group, check, status, value='', limit='', scope='', source='', detail=None):
        self.rows.append(dict(group=group, check=check, status=status, value=value, limit=limit, scope=scope,
                              source=source, detail=detail or []))

    def summary(self):
        c = defaultdict(int)
        for r in self.rows:
            c[r['status']] += 1
        return dict(c)

    def markdown(self, title, meta):
        s = [f'# {title}', '', *meta, '',
             '| group | check | scope | value | limit | status | source |', '|---|---|---|---|---|---|---|']
        for r in sorted(self.rows, key=lambda r: (('current', 'si', 'thermal', 'dfm', 'placement').index(r['group']),
                                                  ORDER[r['status']], r['check'], r['scope'])):
            s.append(f"| {r['group']} | {r['check']} | {r['scope']} | {r['value']} | {r['limit']} | **{r['status']}** "
                     f"| {r['source']} |")
        det = [r for r in self.rows if r['detail'] and r['status'] in ('FAIL', 'WARN')]
        if det:
            s += ['', '## Details (FAIL / WARN)']
            for r in sorted(det, key=lambda r: (ORDER[r['status']], r['group'], r['check'])):
                s.append(f"- **{r['check']}** ({r['scope']}, {r['status']}):")
                for line in r['detail'][:12]:
                    s.append(f'  - {line}')
                if len(r['detail']) > 12:
                    s.append(f"  - ... {len(r['detail']) - 12} more")
        s += ['', 'Summary: ' + ', '.join(f'{k} {v}' for k, v in sorted(self.summary().items(),
                                                                       key=lambda kv: ORDER[kv[0]]))]
        return '\n'.join(s) + '\n'


# ====================================================================== current
def neck_len_ok(B, t, maxd):
    """A narrow segment is an allowed neck when every point of it lies within maxd of a pad of its net on its layer
    (C5: the neck-down only where the pad forces it)."""
    pads = [p for p in B.pads if p['net'] == t['net'] and p['layer'] == t['layer']]
    if not pads:
        return False
    n = max(2, int(seg_len(t) / 0.1) + 1)
    u = np.linspace(0.0, 1.0, n)
    X = t['a'][0] + u * (t['b'][0] - t['a'][0])
    Y = t['a'][1] + u * (t['b'][1] - t['a'][1])
    best = np.full(n, 1e9)
    for p in pads:
        best = np.minimum(best, geom.prim_dist(X, Y, p['pts'], p['r']))
    return bool((best <= maxd).all())


def check_current(B, R, ir_pitch, backend, log):
    ph, D = B.ph, B.ph.defaults
    cur_nets = sorted({n for n in B.net_name if n > 0 and ph.current(B.net_name[n]) > 0})
    power_unannotated = [B.net_name[n] for n in B.net_name if n > 0 and B.kind(n) == 'power'
                         and ph.current(B.net_name[n]) <= 0]
    if power_unannotated:
        R.add('current', 'power nets without a current annotation', 'WARN', len(power_unannotated), '0',
              'all', 'C1', sorted(power_unannotated))
    # C2 / C5 widths
    for n in cur_nets:
        name = B.net_name[n]
        tr = [t for t in B.tracks if t['net'] == n]
        if not tr:
            continue
        nvs = [v for v in B.vias if v['net'] == n]
        v_boxes = []
        if len(nvs) >= 2:
            for cl in cluster_points([v['pos'] for v in nvs], 1.5):
                if len(cl) >= 2:
                    xs = [nvs[i]['pos'][0] for i in cl]
                    ys = [nvs[i]['pos'][1] for i in cl]
                    pad = max(nvs[i]['d'] for i in cl) / 2.0 + 0.05
                    min_d = min(nvs[i]['d'] for i in cl)
                    v_boxes.append((min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad, min_d))

        def _is_via_array_tie(t):
            if t.get('physics') == 'array':
                return True
            if not v_boxes or seg_len(t) > 1.5:
                return False
            ax, ay = t['a']
            bx, by = t['b']
            for x0, y0, x1, y1, min_d in v_boxes:
                if (x0 <= ax <= x1 and y0 <= ay <= y1 and x0 <= bx <= x1 and y0 <= by <= y1
                        and t['w'] + 1e-6 >= min_d):
                    return True
            return False

        bad, necks = [], []
        for t in tr:
            req = ph.width_req(name, t['layer'])
            if t['w'] + 1e-6 >= req or B.in_own_fill(t) or _is_via_array_tie(t):
                continue
            L = seg_len(t)
            if neck_len_ok(B, t, D['neck_max_mm']):
                necks.append((t, req, L))
            else:
                bad.append((t, req, L))
        req0 = max(ph.width_req(name, L) for L in {t['layer'] for t in tr})
        wmin = min(t['w'] for t in tr)
        if bad:
            st = 'FAIL'
        elif necks:
            st = 'WARN'
        else:
            st = 'PASS'
        det = [f"{t['layer']} w {t['w']:.3f} < {req:.3f} mm over {L:.2f} mm at ({t['a'][0]:.2f}, {t['a'][1]:.2f})"
               for t, req, L in sorted(bad, key=lambda x: -x[2])]
        det += [f"neck {t['layer']} w {t['w']:.3f} over {L:.2f} mm at ({t['a'][0]:.2f}, {t['a'][1]:.2f})"
                for t, req, L in sorted(necks, key=lambda x: -x[2])]
        R.add('current', 'trace width vs current (IPC-2221 relation, 2152 inner=outer)', st,
              f"min {wmin:.3f} mm; {len(bad)} seg too narrow ({sum(x[2] for x in bad):.1f} mm), "
              f"{len(necks)} necks at pads", f">= {req0:.3f} mm @ {ph.current(name):.2f} A, dT {ph.dt(name):.0f} C",
              name, 'C2-C5 IPC-2152 / IPC-2221', det)
    # C6 via arrays
    for n in cur_nets:
        name = B.net_name[n]
        vs = [v for v in B.vias if v['net'] == n]
        if not vs:
            continue
        clusters = cluster_points([v['pos'] for v in vs], 1.5)
        need_total = ph.vias_needed(name, min(v['drill'] for v in vs))
        short = []
        for cl in clusters:
            if len(cl) < need_total:
                p = vs[cl[0]]['pos']
                short.append(f'{len(cl)} via(s) at ({p[0]:.2f}, {p[1]:.2f}), needs {need_total}')
        st = 'PASS' if not short else ('FAIL' if ph.current(name) >= D['via_hc_a'] else 'WARN')
        R.add('current', 'vias per layer transition vs current', st,
              f'{len(clusters)} via groups, {len(short)} short', f'>= {need_total} x {vs[0]["drill"]} mm '
              f'({ph.via_amp(vs[0]["drill"]):.2f} A each)', name, 'C6 via ampacity', short)
    # C7 / C8 IR drop + density
    for n in cur_nets:
        name = B.net_name[n]
        spec = ph.net(name).get('ir')
        if not spec:
            continue
        try:
            res = ir_solve(B, n, spec, ir_pitch, backend, log)
            if not hasattr(B, 'ir'):
                B.ir = {}
            B.ir[name] = res
        except Exception as e:      # noqa: BLE001 - one net's model problem must not stop the report
            R.add('current', 'IR drop', 'WARN', f'not solved: {e}', '', name, 'C7')
            continue
        v = ph.net(name).get('voltage_v') or 5.0
        pct = 100.0 * res['drop'] / v
        st = 'FAIL' if pct > D['max_drop_pct'] else ('WARN' if pct > D['warn_drop_pct'] else 'PASS')
        R.add('current', 'IR drop (sheet solve, 20 C copper)', st,
              f"{res['drop'] * 1e3:.1f} mV = {pct:.2f} % (worst sink {res['worst']}; R {res['r_mohm']:.1f} mohm)",
              f"<= {D['max_drop_pct']} % of {v} V", name,
              f"C7 IR drop ({res['info']['backend']}, {res['info']['iters']} it, {res['cells']} cells)",
              res['detail'])
        jr = res['j_ratio']
        st = 'WARN' if jr > 1.2 else 'PASS'
        R.add('current', 'current density outside pad/via necks', st,
              f"max {res['j_max']:.0f} A/mm2 = {jr:.2f} x the IPC width's density", '<= 1.2 x', name,
              'C8 current density', res['jdetail'])
        if res['via_over']:
            R.add('current', 'solved via currents', 'FAIL', f"{len(res['via_over'])} vias over rating",
                  f"<= {ph.via_amp(0.3):.2f} A per 0.3 mm via", name, 'C6 via ampacity', res['via_over'])
        else:
            R.add('current', 'solved via currents', 'PASS', f"max {res['via_max']:.2f} A", '', name, 'C6 via ampacity')
    # C10 power pads into pours: solid, not spokes
    spoke_pads = []
    zones_by_layer_net = defaultdict(list)
    for z in B.d['zones']:
        for L in z['layers']:
            zones_by_layer_net[(L, z['net'])].append(z)
    for p in B.d['pads']:
        n = p['net']
        if n <= 0 or ph.current(B.net_name.get(n, '')) < 1.0:
            continue
        for L in p['layers']:
            for z in zones_by_layer_net.get((L, n), []):
                mode = p['zone_conn']
                thermal = (mode == 1) or (mode == -1 and z['thermal']) or (mode == 3 and p['kind'] == 'pth')
                if thermal and not z.get('teardrop'):
                    spoke_pads.append(f"{p['ref']}.{p['num']} {L} ({B.net_name[n]})")
    R.add('current', 'power pads (>= 1 A) connected solid to their pours', 'WARN' if spoke_pads else 'PASS',
          f'{len(spoke_pads)} pads on thermal spokes', '0', 'all', 'C10 thermal relief', sorted(set(spoke_pads)))
    # C9 hot loops
    for lp in ph.loops:
        pts = []
        missing = []
        for spec in lp['pads']:
            ps = B.pad_by_ref(spec)
            if not ps:
                missing.append(spec)
                continue
            pts.append(ps[0]['pad']['pos'])
        if missing or len(pts) < 3:
            R.add('current', 'hot loop', 'WARN', f'pads not found: {missing}', '', lp['name'], 'C9')
            continue
        area = ring_area(pts)
        cap = [p['pad']['pos'] for p in B.pad_by_ref(lp['cap'])]
        sw = [p['pad']['pos'] for p in B.pad_by_ref(lp['switch'])]
        dcs = min(math.dist(a, b) for a in cap for b in sw)
        st = 'FAIL' if dcs > D['cap_switch_mm'] else 'PASS'
        lay = {p['layer'] for spec in lp['pads'] for p in B.pad_by_ref(spec)}
        R.add('current', 'hot loop: cap-to-switch distance; loop area (pad centres)', st,
              f'{dcs:.1f} mm; {area:.0f} mm2; pads on {"/".join(sorted(lay))}', f"<= {D['cap_switch_mm']} mm",
              lp['name'], 'C9 switching hot loop')


def cluster_points(pts, d):
    """Single-linkage clusters (index lists) of points closer than d."""
    n = len(pts)
    par = list(range(n))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for i in range(n):
        for j in range(i + 1, n):
            if math.dist(pts[i], pts[j]) < d:
                par[f(i)] = f(j)
    out = defaultdict(list)
    for i in range(n):
        out[f(i)].append(i)
    return sorted(out.values())


def net_raster(B, n, h, ss=3, pad=0.6):
    """Per-layer area fractions of net n's copper (fills, tracks, pads, vias) on a raster around its copper."""
    pts = [t['a'] for t in B.tracks if t['net'] == n] + [t['b'] for t in B.tracks if t['net'] == n]
    pts += [v['pos'] for v in B.vias if v['net'] == n] + [tuple(p['pad']['pos']) for p in B.pads if p['net'] == n]
    for L, fl in B.fills.items():
        for (zn, reg, _) in fl:
            if zn == n:
                pts += [tuple(q) for q in reg['outer']]
    a = np.array(pts)
    bb = (a[:, 0].min() - 2, a[:, 1].min() - 2, a[:, 0].max() + 2, a[:, 1].max() + 2)
    Rr = Raster.around(bb, h, ss, pad)
    win = Rr.full()
    cov = {}
    for L in B.layers:
        m = Rr.blank(win)
        fl = [reg for (zn, reg, _) in B.fills.get(L, []) if zn == n]
        if fl:
            Rr.add_polys(m, win, fl)
        for (_, p, r, kind, it) in B.prims(L, nets={n}):
            Rr.add_prim(m, win, p, r)
        cov[L] = Rr.coverage(m)
    return Rr, cov


def ir_solve(B, n, spec, h, backend, log):
    """IR drop of net n: sheet resistance per layer, via barrels, source pads at 0 V, sink currents."""
    from . import sheet
    ph = B.ph
    Rr, cov = net_raster(B, n, h)
    Ls = B.layers
    net = sheet.Network(len(Ls), Rr.ny, Rr.nx)
    for li, L in enumerate(Ls):
        f = cov[L].astype(np.float64)
        g = 1.0 / ipc.sheet_res(ph.t_cu.get(L, 0.035))
        hx = 2 * f[:, :-1] * f[:, 1:] / np.maximum(f[:, :-1] + f[:, 1:], 1e-12)
        hy = 2 * f[:-1, :] * f[1:, :] / np.maximum(f[:-1, :] + f[1:, :], 1e-12)
        net.gx[li, :, :-1] = g * hx
        net.gy[li, :-1, :] = g * hy
        net.active[li] = f > 0.05
    # dielectric heights between consecutive copper layers
    gap = {}
    for d in ph.stackup['dielectrics']:
        gap[(d['above'], d['below'])] = d['h']
    # barrels: vias and plated pad holes
    barrels = [(v['pos'], v['drill'], v['layers']) for v in B.vias if v['net'] == n]
    for p in B.d['pads']:
        if p['net'] == n and p['hole'] and p['plated']:
            barrels.append((tuple(p['pos']), 2 * p['hole']['r'], p['layers']))
    for (pos, drill, lays) in barrels:
        i, j = int(round((pos[0] - Rr.x0) / h)), int(round((pos[1] - Rr.y0) / h))
        idx = sorted(Ls.index(L) for L in lays if L in Ls)
        for a, b in zip(idx, idx[1:]):
            for k in range(a, b):
                hh = gap.get((Ls[k], Ls[k + 1]), 0.5)
                net.gz[k, j, i] += 1.0 / ipc.via_res(drill, hh, ph.stackup.get('plating_um', 20.0))
                net.active[k, j, i] = net.active[k + 1, j, i] = True
    # sources: Dirichlet (inactive, linked); sinks: current draws
    src_cells = []
    for s in spec['source']:
        for p in B.pad_by_ref(s):
            if p['net'] != n:
                continue
            li = Ls.index(p['layer'])
            cells = pad_cells(Rr, p)
            for (j, i) in cells:
                src_cells.append((li, j, i))
    if not src_cells:
        raise ValueError(f"source pads {spec['source']} not found on the net")
    for (li, j, i) in src_cells:
        net.active[li, j, i] = False
    sinks = []
    total = 0.0
    for s, amps in spec['sinks'].items():
        ps = [p for p in B.pad_by_ref(s) if p['net'] == n]
        if not ps:
            raise ValueError(f'sink {s} has no pad on the net')
        cells = [(Ls.index(p['layer']), j, i) for p in ps for (j, i) in pad_cells(Rr, p)]
        cells = [c for c in cells if net.active[c]]
        for c in cells:
            net.b[c] -= amps / len(cells)
        sinks.append((s, cells, amps))
        total += amps
    dropped = net.trim()
    t0 = time.perf_counter()
    x, info = sheet.solve(net, tol=1e-9, backend=backend)
    log(f'ir {B.net_name[n]}: {int(net.active.sum())} cells, {info["iters"]} it, {time.perf_counter() - t0:.1f} s '
        f'({info["backend"]})')
    det = []
    worst, wname = 0.0, ''
    for s, cells, amps in sinks:
        live = [c for c in cells if net.active[c]]
        if not live:
            det.append(f'{s}: not connected to the source (floating)')
            worst = float('inf')
            wname = s
            continue
        dv = -float(np.mean([x[c] for c in live]))
        det.append(f'{s}: {dv * 1e3:.1f} mV at {amps:.2f} A')
        if dv > worst:
            worst, wname = dv, s
    if dropped:
        det.append(f'{dropped} copper cells not connected to the source (floating copper of the net)')
    # density: |flux| per cell / (cell width * t)
    F = sheet.edge_flux(net, x)
    jmax, jr, jdet = 0.0, 0.0, []
    nk_mask = np.zeros(net.shape, bool)       # exclude pad / via neighbourhoods (necks, injection)
    rad = int(math.ceil(ph.defaults['neck_max_mm'] / h))
    for p in B.pads:
        if p['net'] == n:
            for (j, i) in pad_cells(Rr, p, grow=ph.defaults['neck_max_mm']):
                nk_mask[:, j, i] = True
    for (pos, drill, lays) in barrels:
        i, j = int(round((pos[0] - Rr.x0) / h)), int(round((pos[1] - Rr.y0) / h))
        nk_mask[:, max(0, j - rad):j + rad + 1, max(0, i - rad):i + rad + 1] = True
    i_des = ph.current(B.net_name[n])
    for li, L in enumerate(Ls):
        t_cu = ph.t_cu.get(L, 0.035)
        J = F[li] / (h * t_cu)
        J[~net.active[li] | nk_mask[li]] = 0.0
        if not J.size:
            continue
        w_req = ph.width_req(B.net_name[n], L) or 1e9
        j_ref = i_des / (w_req * t_cu) if i_des > 0 else 1e9
        k = int(np.argmax(J))
        jj, ii = divmod(k, Rr.nx)
        if J.max() > jmax:
            jmax = float(J.max())
        r = float(J.max()) / j_ref
        if r > jr:
            jr = r
        if r > 1.2:
            jdet.append(f'{L}: {J.max():.0f} A/mm2 at ({Rr.x0 + ii * h:.2f}, {Rr.y0 + jj * h:.2f}) '
                        f'= {r:.2f} x ({j_ref:.0f} A/mm2 for {w_req:.3f} mm)')
    # via currents (per-barrel share against each barrel's drill ampacity)
    cell_barrels = defaultdict(list)
    for (pos, drill, lays) in barrels:
        i = max(0, min(Rr.nx - 1, int(round((pos[0] - Rr.x0) / h))))
        j = max(0, min(Rr.ny - 1, int(round((pos[1] - Rr.y0) / h))))
        cell_barrels[(j, i)].append(drill)
    cell_cur = {}
    cell_amp = {}
    for (j, i), drills in cell_barrels.items():
        cnt = len(drills)
        cmax = 0.0
        for k in range(len(Ls) - 1):
            g = net.gz[k, j, i]
            if g > 0:
                xa = x[k, j, i] if net.active[k, j, i] else 0.0
                xb = x[k + 1, j, i] if net.active[k + 1, j, i] else 0.0
                cmax = max(cmax, abs(g * (xa - xb)) / cnt)
        cell_cur[(j, i)] = cmax
        cell_amp[(j, i)] = min(ph.via_amp(dr) for dr in drills)
    vmax = max(cell_cur.values(), default=0.0)
    vover = []
    for (j, i), c in sorted(cell_cur.items(), key=lambda kv: -kv[1]):
        if c > cell_amp[(j, i)]:
            vover.append(f'{c:.2f} A in a via at ({Rr.x0 + i * h:.2f}, {Rr.y0 + j * h:.2f})')
    return dict(drop=worst, worst=wname, detail=det, r_mohm=1e3 * worst / max(total, 1e-9), info=info,
                cells=int(net.active.sum()), j_max=jmax, j_ratio=jr, jdetail=jdet, via_max=vmax, via_over=vover)


def pad_cells(Rr, p, grow=0.0):
    pts, r = p['pts'], p['r'] + grow
    x0, y0, x1, y1 = geom.bbox(pts, r)
    i0, j0, i1, j1 = Rr.window(x0, y0, x1, y1)
    X, Y = Rr.cell_xy((i0, j0, i1, j1))
    d = geom.prim_dist(X, Y, pts, r)
    jj, ii = np.nonzero(d <= 0)
    if not len(jj):        # tiny pad: its nearest cell
        i = max(0, min(Rr.nx - 1, int(round((p['pad']['pos'][0] - Rr.x0) / Rr.h))))
        j = max(0, min(Rr.ny - 1, int(round((p['pad']['pos'][1] - Rr.y0) / Rr.h))))
        return [(j, i)]
    return list(zip((jj + j0).tolist(), (ii + i0).tolist()))


# ====================================================================== signal integrity
def plane_raster(B, layer, h, ss=2):
    """Plane copper of a plane-type layer: zone fills (as built) or zone outlines minus other-net antipads."""
    Rr = Raster.around(B.bbox, h, ss, 0.2)
    win = Rr.full()
    m = Rr.blank(win)
    nets = defaultdict(lambda: Rr.blank(win))
    if B.has_fill:
        for (zn, reg, _) in B.fills.get(layer, []):
            mm_ = nets[zn]
            Rr.add_polys(mm_, win, [reg])
    else:
        for z in B.d['zones']:
            if layer in z['layers'] and z['net'] > 0:
                Rr.add_polys(nets[z['net']], win, z['outline'])
        for zn, mm_ in nets.items():
            for h_ in B.d['pads']:
                if h_['hole'] and h_['net'] != zn:
                    Rr.add_prim(mm_, win, h_['hole']['pts'], h_['hole']['r'] + 0.25, value=False)
            for v in B.vias:
                if v['net'] != zn:
                    Rr.add_prim(mm_, win, np.array([v['pos']]), v['d'] / 2 + 0.25, value=False)
    return Rr, {n: Rr.coverage(mm_) > 0.5 for n, mm_ in nets.items()}


def check_si(B, R, log):
    from scipy.ndimage import distance_transform_edt
    ph, D = B.ph, B.ph.defaults
    nets = sorted(n for n in B.net_name if n > 0)
    kinds = {n: B.kind(n) for n in nets}
    fastish = [n for n in nets if kinds[n] in ('fast', 'diff', 'rf')]
    gnd = {n for n in nets if kinds[n] == 'ground'}
    # reference nets: every net with a zone on a plane-type layer (GND, and e.g. an isolated primary return)
    plane_layers = {L for L in B.layers if B.ph.layer_type.get(L) == 'plane'}
    refnets = {z['net'] for z in B.d['zones'] if z['net'] > 0 and set(z['layers']) & plane_layers} | gnd
    # ---- S6 reference continuity (plane under every fast / diff / rf segment)
    h = 0.05
    planes = {}
    for L in B.layers:
        if L in B.outer:
            continue
        if B.ph.layer_type.get(L) == 'plane':
            Rr, per = plane_raster(B, L, h)
            planes[L] = (Rr, per)
    margins = {}
    ref_void = {}
    for L, (Rr, per) in planes.items():
        for zn, m in per.items():
            margins[(L, zn)] = distance_transform_edt(m) * h      # distance from a plane cell to the nearest non-plane
    for n in fastish:
        name = B.net_name[n]
        segs = [t for t in B.tracks if t['net'] == n]
        if not segs:
            continue
        void, thin, total, worst = 0.0, 0.0, 0.0, 1e9
        det = []
        # the plane's clearance hole around the net's own vias / plated holes is not a void under the trace
        own_holes = [(v['pos'], v['d'] / 2 + 0.4) for v in B.vias if v['net'] == n]
        own_holes += [(tuple(p_['pos']), p_['hole']['r'] + 0.6) for p_ in B.d['pads'] if p_['net'] == n and p_['hole']]
        for t in segs:
            refs = ph.ref_planes(t['layer'])
            if not refs:
                continue
            L = refs[0]
            if L not in planes:
                continue
            Rr, per = planes[L]
            need = D['ref_margin_w'] * t['w'] + t['w'] / 2
            Ls = seg_len(t)
            ns = max(2, int(Ls / 0.1) + 1)
            for k in range(ns):
                u = k / (ns - 1)
                x = t['a'][0] + u * (t['b'][0] - t['a'][0])
                y = t['a'][1] + u * (t['b'][1] - t['a'][1])
                i, j = int(round((x - Rr.x0) / h)), int(round((y - Rr.y0) / h))
                if any(math.dist(q, (x, y)) < rr for q, rr in own_holes):
                    continue
                best = 0.0
                for g in per.keys():
                    mg = margins.get((L, g))
                    if mg is not None and 0 <= j < mg.shape[0] and 0 <= i < mg.shape[1]:
                        best = max(best, float(mg[j, i]))
                seg_part = Ls / ns
                total += seg_part
                if best <= 0:
                    void += seg_part
                    if len(det) < 40:
                        det.append(f"{t['layer']} ({x:.2f}, {y:.2f}) over no plane on {L}")
                elif best < need:
                    thin += seg_part
                worst = min(worst, best)
            if worst < need and len(det) < 50:
                pass
        if total == 0:
            continue
        ref_void[n] = void / total
        st = 'FAIL' if void > 0.2 else ('WARN' if thin > 0.5 else 'PASS')
        R.add('si', 'reference plane under the trace (>= 3W each side)', st,
              f'{void:.1f} mm over no plane, {thin:.1f} mm with < 3W margin of {total:.1f} mm',
              'void 0; margin >= 3W + W/2', name, 'S6 reference plane', det)
    # ---- S7 return vias
    scope = D['return_via_scope']
    sig_kinds = ('signal', 'fast', 'diff', 'rf') if scope == 'signal' else ('fast', 'diff', 'rf')
    gvias = [v for v in B.vias if v['net'] in refnets]
    gb = Bucket(1.0)
    for v in gvias:
        p = v['pos']
        gb.add((p[0], p[1], p[0], p[1]), v)
    tr_by_net = defaultdict(list)
    for t in B.tracks:
        tr_by_net[t['net']].append(t)
    pad_by_net = defaultdict(list)
    for pd in B.pads:
        pad_by_net[pd['net']].append(pd)
    miss, far, ok, tot = [], [], 0, 0
    per_kind = defaultdict(lambda: [0, 0, 0])
    for v in B.vias:
        k = kinds.get(v['net'], 'none')
        if k not in sig_kinds:
            continue
        lays = set()
        for t in tr_by_net[v['net']]:
            for e in (t['a'], t['b']):
                if math.dist(e, v['pos']) <= v['d'] / 2 + 1e-3:
                    lays.add(t['layer'])
        for pd in pad_by_net[v['net']]:
            if pd['layer'] in B.outer and float(geom.prim_dist(np.array(v['pos'][0]), np.array(v['pos'][1]), pd['pts'],
                                                               pd['r'])) <= v['d'] / 2:
                lays.add(pd['layer'])
        refs = {tuple(ph.ref_planes(L)) for L in lays}
        if len(lays) < 2 or len(refs) < 2:
            continue      # no reference change (or a via into a pad / pour only)
        tot += 1
        best = 1e9
        p = v['pos']
        for g in gb.near((p[0] - 2, p[1] - 2, p[0] + 2, p[1] + 2)):
            best = min(best, math.dist(g['pos'], p) - g['d'] / 2 - v['d'] / 2)
        need_n = 2 if k == 'diff' else 1
        cnt = sum(1 for g in gb.near((p[0] - 2, p[1] - 2, p[0] + 2, p[1] + 2))
                  if math.dist(g['pos'], p) - g['d'] / 2 - v['d'] / 2 <= D['return_via_gap'] + 1e-6)
        name = B.net_name[v['net']]
        per_kind[k][0] += 1
        if cnt >= need_n:
            ok += 1
            per_kind[k][1] += 1
        elif best <= D['return_via_max']:
            far.append(f'{name} via ({p[0]:.2f}, {p[1]:.2f}): nearest GND via {best:.2f} mm (edge), {cnt} within 0.5')
            per_kind[k][2] += 1
        else:
            miss.append(f'{name} via ({p[0]:.2f}, {p[1]:.2f}): nearest GND via {best:.2f} mm (edge)')
    for k in sig_kinds:
        n_, o_, f_ = per_kind[k]
        if not n_:
            continue
        m_ = n_ - o_ - f_
        st = 'FAIL' if m_ and k != 'signal' else ('WARN' if (m_ or f_) else 'PASS')
        R.add('si', 'GND return via beside every reference-changing via', st,
              f'{o_} of {n_} ok, {f_} within 1 mm only, {m_} none within 1 mm',
              '<= 0.5 mm pad edge (1.0 max); pairs 2', f'{k} nets', 'S7 return vias',
              [x for x in miss + far if kinds.get(B.net_id[x.split(' via')[0]], '') == k])
    # ---- S2 impedance, S3 / S5 pairs
    st_ = ph.stackup
    mask = st_.get('mask') or dict(t=0.015, er=3.8)
    done_pairs = set()
    for n in nets:
        k = kinds[n]
        if k not in CONTROLLED:
            continue
        name = B.net_name[n]
        a = ph.net(name)
        segs = [t for t in B.tracks if t['net'] == n]
        if not segs:
            continue
        if k == 'rf' and a.get('z0'):
            rows = impedance_rf(B, n, segs, a, mask)
            for (L, w, g, z, ln) in rows:
                err = abs(z - a['z0']) / a['z0']
                st = 'FAIL' if err > 0.15 else ('WARN' if err > 0.10 else 'PASS')
                vf = ref_void.get(n, 0.0)
                if vf > 0.05:
                    st = 'FAIL'
                if ln < 2.0 and st != 'PASS':
                    st = 'INFO'      # short inter-part piece: a discontinuity, not a transmission line
                R.add('si', 'impedance (2-D field solve, as built)', st,
                      f'{z:.1f} ohm ({L} w {w:.3f}{", gap %.3f" % g if g else " microstrip"}, {ln:.1f} mm)'
                      + (f'; {100 * vf:.0f} % of the line has no reference plane (value assumes one)' if vf > 0.05
                         else ''),
                      f"{a['z0']:.0f} ohm +-10 %", name, 'S2 2-D field solve')
        if k == 'diff' and a.get('pair') and a.get('zdiff'):
            pn = B.net_id.get(a['pair'])
            if pn is None:
                continue
            key = tuple(sorted((n, pn)))
            if key in done_pairs:
                continue
            done_pairs.add(key)
            check_pair(B, R, n, pn, a, mask, max(ref_void.get(n, 0.0), ref_void.get(pn, 0.0)))
    # ---- S10 / S3: bends sharper than 135 degrees on controlled nets; vias in RF lines
    for n in nets:
        if kinds[n] not in CONTROLLED:
            continue
        segs = [t for t in B.tracks if t['net'] == n]
        if not segs:
            continue
        ends = defaultdict(list)
        for t in segs:
            for e, o in ((t['a'], t['b']), (t['b'], t['a'])):
                ends[(t['layer'], round(e[0], 3), round(e[1], 3))].append(o)
        sharp = []
        pads_n = [p for p in B.pads if p['net'] == n]
        for (L, x, y), others in ends.items():
            if len(others) != 2:
                continue
            if any(p['layer'] == L and float(geom.prim_dist(np.array(x), np.array(y), p['pts'], p['r'])) <= 0
                   for p in pads_n):
                continue
            (ax, ay), (bx, by) = others
            u = (ax - x, ay - y)
            v = (bx - x, by - y)
            lu, lv = math.hypot(*u), math.hypot(*v)
            if lu < 1e-6 or lv < 1e-6:
                continue
            ang = math.degrees(math.acos(max(-1.0, min(1.0, (u[0] * v[0] + u[1] * v[1]) / (lu * lv)))))
            if ang < 135 - 0.5:
                sharp.append(f'{L} ({x:.2f}, {y:.2f}): {ang:.0f} deg')
        R.add('si', 'bends on controlled nets (>= 135 deg)', 'WARN' if sharp else 'PASS', f'{len(sharp)} sharper',
              '0', B.net_name[n], 'S10 RF bend geometry', sharp)
        if kinds[n] == 'rf':
            nv = sum(1 for v in B.vias if v['net'] == n)
            R.add('si', 'vias in the RF line', 'WARN' if nv else 'PASS', nv, '0 (several in parallel if forced)',
                  B.net_name[n], 'S10 RF via rule')
    # ---- S4 crosstalk / S9 switch node / edge
    check_spacing_si(B, R, kinds)
    # ---- S11 bundles: pitch spread and wiggles (lateral offsets < 2 x pitch) inside routed buses (gpuroute/busmetrics.py)
    check_buses(B, R)
    # ---- S12 declared diff_pairs and length_groups skew / length checks
    check_diff_and_length(B, R)
    # ---- S13 crystal / feedback roles & ordered fly-by topology
    check_roles_and_topology(B, R, kinds)


def _net_flow_through(B, nid, tok_a, tok_mid, tok_c):
    """Return True if routed copper of `nid` connects tok_a to tok_c ONLY through tok_mid (no bypass T-stub)."""
    pads_n = [p for p in B.pads if p['net'] == nid]
    tracks_n = [t for t in B.tracks if t['net'] == nid]
    vias_n = [v for v in B.vias if v['net'] == nid]
    if not pads_n or not tracks_n:
        return None

    def match_pads(tok):
        tok_s = str(tok)
        if '.' in tok_s:
            return [i for i, p in enumerate(pads_n) if f"{p['ref']}.{p['num']}" == tok_s]
        return [i for i, p in enumerate(pads_n) if p['ref'] == tok_s]

    pa, pm, pc = match_pads(tok_a), match_pads(tok_mid), match_pads(tok_c)
    if not pa or not pm or not pc:
        return None
    # Build nodes: pads (0..np-1), tracks (np..np+nt-1), vias (np+nt..)
    np_ = len(pads_n)
    nt_ = len(tracks_n)
    nv_ = len(vias_n)
    adj = [set() for _ in range(np_ + nt_ + nv_)]
    eps = 0.02

    # Pad-pad (same plated PTH pad across layers)
    by_pad = defaultdict(list)
    for i, p in enumerate(pads_n):
        if p.get('plated'):
            by_pad[(p['ref'], p['num'])].append(i)
    for idxs in by_pad.values():
        for a_i in range(len(idxs)):
            for b_i in range(a_i + 1, len(idxs)):
                adj[idxs[a_i]].add(idxs[b_i])
                adj[idxs[b_i]].add(idxs[a_i])
    # Track-track on same layer
    for i in range(nt_):
        ti = tracks_n[i]
        pi = np.array([ti['a'], ti['b']], float)
        ri = ti['w'] / 2
        for j in range(i + 1, nt_):
            tj = tracks_n[j]
            if ti['layer'] != tj['layer']:
                continue
            if poly_poly_dist(pi, ri, np.array([tj['a'], tj['b']], float), tj['w'] / 2) <= eps:
                adj[np_ + i].add(np_ + j)
                adj[np_ + j].add(np_ + i)
    # Pad-track and pad-via
    for i, p in enumerate(pads_n):
        pl = p['layer']
        pts, r = p['pts'], p['r']
        for j, t in enumerate(tracks_n):
            if t['layer'] != pl:
                continue
            if poly_poly_dist(pts, r, np.array([t['a'], t['b']], float), t['w'] / 2) <= eps:
                adj[i].add(np_ + j)
                adj[np_ + j].add(i)
        for j, v in enumerate(vias_n):
            if pl not in v['layers']:
                continue
            if poly_poly_dist(pts, r, np.array([v['pos']], float), v['d'] / 2) <= eps:
                adj[i].add(np_ + nt_ + j)
                adj[np_ + nt_ + j].add(i)
    # Track-via
    for i, t in enumerate(tracks_n):
        pi = np.array([t['a'], t['b']], float)
        ri = t['w'] / 2
        for j, v in enumerate(vias_n):
            if t['layer'] not in v['layers']:
                continue
            if poly_poly_dist(pi, ri, np.array([v['pos']], float), v['d'] / 2) <= eps:
                adj[np_ + i].add(np_ + nt_ + j)
                adj[np_ + nt_ + j].add(np_ + i)

    def reachable(starts, targets, blocked=()):
        blk = set(blocked)
        seen = set(s for s in starts if s not in blk)
        q = list(seen)
        tset = set(targets) - blk
        while q:
            u = q.pop()
            if u in tset:
                return True
            for w in adj[u]:
                if w not in blk and w not in seen:
                    seen.add(w)
                    q.append(w)
        return False

    if not reachable(pa, pc):
        return False
    # Block intermediate pad(s) AND their immediate VIP / BGA dogbone fanout via (<= 1.2 mm neck)
    # so inner-layer fly-by trunks that flow through an intermediate BGA's fanout via count as
    # flowing through that device, while any off-pad T-stub / Y-junction bypass still stays reachable.
    pm_set = set(pm)
    pa_pc = set(pa) | set(pc)
    blk = set(pm_set)
    blk_vias = []
    for i in pm_set:
        for w in adj[i]:
            if w >= np_ + nt_:
                # Via directly touching intermediate pad (via-in-pad)
                if not (adj[w] & pa_pc):
                    blk.add(w)
                    blk_vias.append(w)
            elif np_ <= w < np_ + nt_:
                ti = w - np_
                if seg_len(tracks_n[ti]) <= 1.2 and not (adj[w] & pa_pc):
                    # Short dogbone neck from pad to a fanout via (<= 1.2 mm)
                    other_pads = {u for u in adj[w] if u < np_ and u not in pm_set}
                    if not other_pads:
                        for v_node in adj[w]:
                            if v_node >= np_ + nt_ and not (adj[v_node] & pa_pc):
                                blk.add(v_node)
                                blk_vias.append(v_node)

    # Cut tracks/edges that pass directly through a blocked intermediate pad or dogbone via center
    cut_edges = set()
    for v_node in set(blk_vias):
        v = vias_n[v_node - np_ - nt_]
        vx, vy, vr = v['pos'][0], v['pos'][1], v['d'] / 2
        v_trks = [u for u in adj[v_node] if np_ <= u < np_ + nt_]
        for u in v_trks:
            t = tracks_n[u - np_]
            da = math.hypot(t['a'][0] - vx, t['a'][1] - vy)
            db = math.hypot(t['b'][0] - vx, t['b'][1] - vy)
            end_tol = vr + t['w'] / 2 + eps
            if da > end_tol and db > end_tol:
                # Single continuous track passing straight through the blocked via
                blk.add(u)
        for ia in range(len(v_trks)):
            ua = v_trks[ia]
            ta = tracks_n[ua - np_]
            for ib in range(ia + 1, len(v_trks)):
                ub = v_trks[ib]
                if ub not in adj[ua]:
                    continue
                tb = tracks_n[ub - np_]
                # Sever direct track-track hop when both tracks terminate inside the blocked via disk
                tol = vr + max(ta['w'], tb['w']) / 2 + eps
                a_at_v = min(math.hypot(ta['a'][0] - vx, ta['a'][1] - vy),
                             math.hypot(ta['b'][0] - vx, ta['b'][1] - vy)) <= tol
                b_at_v = min(math.hypot(tb['a'][0] - vx, tb['a'][1] - vy),
                             math.hypot(tb['b'][0] - vx, tb['b'][1] - vy)) <= tol
                if a_at_v and b_at_v:
                    cut_edges.add((ua, ub))
                    cut_edges.add((ub, ua))

    if cut_edges:
        seen = set(s for s in pa if s not in blk)
        q = list(seen)
        tset = set(pc) - blk
        while q:
            u = q.pop()
            if u in tset:
                return False
            for w in adj[u]:
                if w not in blk and w not in seen and (u, w) not in cut_edges:
                    seen.add(w)
                    q.append(w)
        return True
    # True iff removing the intermediate pad(s) (and immediate fanout via) breaks A <-> C.
    return not reachable(pa, pc, blocked=blk)


def check_roles_and_topology(B, R, kinds):
    ph, D = B.ph, B.ph.defaults
    xtal_max = float(D.get('xtal_max_mm', 15.0))
    xtal_keep = float(D.get('xtal_keep_mm', 1.0))
    fb_max = float(D.get('fb_max_mm', 15.0))
    xtal_nids = set()
    for n in sorted(B.net_name):
        if n <= 0:
            continue
        name = B.net_name[n]
        role = ph.role(name)
        segs = [t for t in B.tracks if t['net'] == n]
        tlen = sum(seg_len(t) for t in segs)
        if role == 'crystal':
            xtal_nids.add(n)
            if segs:
                R.add('si', 'crystal net trace length', 'WARN' if tlen > xtal_max else 'PASS',
                      f'{tlen:.2f} mm', f'<= {xtal_max:.1f} mm', name, 'S10 crystal layout')
        elif role == 'feedback':
            if segs:
                R.add('si', 'feedback net trace length', 'WARN' if tlen > fb_max else 'PASS',
                      f'{tlen:.2f} mm', f'<= {fb_max:.1f} mm', name, 'S9 regulator feedback')
        order = ph.net(name).get('order')
        if order and len(order) >= 3:
            fails = []
            checked = 0
            for idx in range(len(order) - 2):
                res = _net_flow_through(B, n, order[idx], order[idx + 1], order[idx + 2])
                if res is None:
                    continue
                checked += 1
                if not res:
                    fails.append(f'{order[idx]} -> {order[idx + 1]} -> {order[idx + 2]} bypassed')
            if checked:
                R.add('si', 'fly-by pin order', 'WARN' if fails else 'PASS',
                      f'{len(fails)} bypassed' if fails else ' -> '.join(map(str, order)),
                      'no T-stub bypass', name, 'S13 fly-by topology', fails)
    if xtal_nids and xtal_keep > 0:
        intr = []
        for L in B.layers:
            xprims = [p for p in B.prims(L, kinds=('pad', 'track')) if p[0] in xtal_nids]
            if not xprims:
                continue
            for t in B.tracks:
                if t['layer'] != L or t['net'] in xtal_nids:
                    continue
                if kinds.get(t['net']) not in ('fast', 'diff', 'rf', 'switch'):
                    continue
                tp = np.array([t['a'], t['b']], float)
                tr = t['w'] / 2
                for (xn, pts, r, kind, it) in xprims:
                    d = poly_poly_dist(tp, tr, pts, r)
                    if d < xtal_keep - 1e-4:
                        intr.append(f"{L} {B.net_name[t['net']]} {d:.2f} mm from {B.net_name[xn]}")
                        break
        R.add('si', 'crystal quiet zone (fast/diff/rf/switch)', 'WARN' if intr else 'PASS',
              f'{len(intr)} intrusions' if intr else '0', f'>= {xtal_keep:.2f} mm', 'crystal',
              'S10 crystal quiet zone', intr[:30])


def check_diff_and_length(B, R):
    bt = B.ph.stackup.get('board_t', 1.6)
    nl_tot = max(2, len(B.layers))

    def net_total_len(nid):
        tlen = sum(seg_len(t) for t in B.tracks if t['net'] == nid)
        vlen = sum(bt * max(1, len(v['layers']) - 1) / max(1, nl_tot - 1) for v in B.vias if v['net'] == nid)
        return tlen + vlen

    seen_pairs = set()
    for dp in B.d.get('diff_pairs') or []:
        pn, nn = B.net_id.get(dp['p']), B.net_id.get(dp['n'])
        if pn is None or nn is None:
            continue
        key = tuple(sorted((pn, nn)))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        lp, ln = net_total_len(pn), net_total_len(nn)
        skew = abs(lp - ln)
        lim = float(dp.get('max_skew_mm', B.ph.defaults['skew_mm']))
        R.add('si', 'diff-pair length skew', 'FAIL' if skew > lim + 1e-4 else 'PASS',
              f'{skew:.3f} mm (P {lp:.2f} / N {ln:.2f})', f'<= {lim:.3f} mm',
              dp.get('name') or f"{dp['p']}/{dp['n']}", 'S3 diff-pair geometry')
    for lg in B.d.get('length_groups') or []:
        lens = {nm: net_total_len(B.net_id[nm]) for nm in lg.get('nets', []) if nm in B.net_id}
        if not lens:
            continue
        lo, hi = min(lens.values()), max(lens.values())
        skew = hi - lo
        lim = float(lg.get('max_skew_mm', 0.25))
        bad_range = ((lg.get('min_mm') is not None and lo < float(lg['min_mm']) - 1e-3) or
                     (lg.get('max_mm') is not None and hi > float(lg['max_mm']) + 1e-3))
        st = 'FAIL' if (skew > lim + 1e-3 or bad_range) else 'PASS'
        R.add('si', 'length group skew', st,
              f'skew {skew:.3f} mm ({lo:.2f}..{hi:.2f} mm across {len(lens)} nets)',
              f'<= {lim:.3f} mm', lg.get('name', 'group'), 'S3 length-match')


def check_buses(B, R):
    from . import busmetrics
    from .problem import Problem
    P = Problem(B.d)
    tr = [dict(net=t['net'], layer=t['layer'], a=t['a'], b=t['b'], w=t['w']) for t in B.tracks]

    def pitch_of(net, w):
        c = P.nets[net]['cclass'] if net in P.nets else 0
        return w + float(P.cmat[c, c])
    pairs = frozenset(n['id'] for n in B.d['nets'] if n.get('matched'))
    summ, bs, wg = busmetrics.summary(tr, pitch_of, skip=pairs)
    uneven = [b for b in bs if len(b['members']) >= 3 and b['spread'] > 0.051]
    det = [f"{b['layer']} {b['dir']} deg, {len(b['members'])} tracks over {b['extent']:.1f} mm: edge gaps "
           f"{', '.join(f'{p:.2f}' for p in b['gaps'])}" for b in sorted(uneven, key=lambda b: -b['spread'])]
    R.add('si', 'bus spacing uniformity (spread of neighbour edge gaps, >= 3 tracks, pairs excluded)',
          'WARN' if uneven else 'PASS',
          f"{len(uneven)} of {summ['buses']} buses uneven; max spread {summ['spread_max']:.2f} mm, mean std "
          f"{summ['std_mean']:.3f} mm", '<= 0.05 mm (one grid step)', 'routed + fixed tracks',
          'S11 bus spacing uniformity', det)
    wb = [w for w in wg if w['in_bus']]
    R.add('si', 'wiggles in buses (lateral offset < 2 x pitch)', 'WARN' if wb else 'PASS',
          f"{len(wb)} in buses ({summ['wiggles']} overall)", '0', 'routed + fixed tracks',
          'S11 bus wiggle check', [f"{B.net_name.get(w['net'], w['net'])} {w['layer']} ({w['at'][0]:.2f}, "
                                            f"{w['at'][1]:.2f}) {w['offset']:.2f} mm" for w in wb])


def impedance_rf(B, n, segs, a, mask):
    from . import fieldsolve
    ph = B.ph
    out = defaultdict(float)
    gnd = {m for m in B.net_name if B.kind(m) == 'ground'}
    for t in segs:
        L = t['layer']
        H, er = ph.h_to_ref(L)
        g = None
        if B.has_fill and a.get('structure', 'gcpw') == 'gcpw':
            mid = ((t['a'][0] + t['b'][0]) / 2, (t['a'][1] + t['b'][1]) / 2)
            dmin = 1e9
            for (zn, reg, _) in B.fills.get(L, []):
                if zn in gnd:
                    d = float(geom.poly_region_dist(np.array(mid[0]), np.array(mid[1]), reg)[2])
                    dmin = min(dmin, d)
            g = round(dmin - t['w'] / 2, 3) if dmin < 2.0 else None
        out[(L, round(t['w'], 4), g)] += seg_len(t)
    rows = []
    for (L, w, g), ln in sorted(out.items(), key=lambda kv: -kv[1])[:4]:
        H, er = ph.h_to_ref(L)
        z = fieldsolve.impedance(H, ph.t_cu.get(L, 0.035), w, er, mask['t'], mask['er'], None,
                                 g if g and g > 0 else None)['z0']
        rows.append((L, w, g, z, ln))
    return rows


def check_pair(B, R, n, pn, a, mask, vf=0.0):
    from . import fieldsolve
    ph = B.ph
    P = [t for t in B.tracks if t['net'] == n]
    N = [t for t in B.tracks if t['net'] == pn]
    lp, ln = sum(map(seg_len, P)), sum(map(seg_len, N))
    name = f"{B.net_name[n]} / {B.net_name[pn]}"
    skew = abs(lp - ln)
    lim = a.get('max_skew_mm', ph.defaults['skew_mm'])
    R.add('si', 'pair P/N length skew', 'FAIL' if skew > lim else 'PASS', f'{skew:.3f} mm ({lp:.1f} / {ln:.1f})',
          f'<= {lim} mm', name, 'S5 skew limit')
    vp = sum(1 for v in B.vias if v['net'] == n)
    vn = sum(1 for v in B.vias if v['net'] == pn)
    R.add('si', 'pair P/N via count', 'PASS' if vp == vn else 'FAIL', f'{vp} / {vn}', 'equal', name,
          'S3 diff-pair geometry')
    # coupled gap: for each P segment, the nearest parallel N segment on its layer
    gaps = defaultdict(float)
    unc = 0.0
    for t in P:
        dx, dy = t['b'][0] - t['a'][0], t['b'][1] - t['a'][1]
        L = math.hypot(dx, dy)
        if L < 0.2:
            continue
        ux, uy = dx / L, dy / L
        best = None
        for s in N:
            if s['layer'] != t['layer']:
                continue
            ex, ey = s['b'][0] - s['a'][0], s['b'][1] - s['a'][1]
            Ls = math.hypot(ex, ey)
            if Ls < 0.2 or abs(ux * ey / Ls - uy * ex / Ls) > 0.02:
                continue
            mid = ((t['a'][0] + t['b'][0]) / 2, (t['a'][1] + t['b'][1]) / 2)
            d = abs((mid[0] - s['a'][0]) * uy - (mid[1] - s['a'][1]) * ux)
            # overlap along the direction
            ta = sorted([(s['a'][0] - t['a'][0]) * ux + (s['a'][1] - t['a'][1]) * uy,
                         (s['b'][0] - t['a'][0]) * ux + (s['b'][1] - t['a'][1]) * uy])
            ov = min(L, ta[1]) - max(0.0, ta[0])
            if ov > 0.5 * L and d < 3 * t['w'] + t['w'] and (best is None or d < best[0]):
                best = (d, ov)
        if best is None:
            unc += L
        else:
            gaps[(t['layer'], round(t['w'], 3), round(best[0] - t['w'], 3))] += L
    tot = lp or 1.0
    R.add('si', 'pair coupled length', 'WARN' if unc / tot > 0.2 else 'PASS',
          f'{100 * (1 - unc / tot):.0f} % coupled ({unc:.1f} mm uncoupled)', '>= 80 %', name,
          'S3 diff-pair geometry')
    for (L, w, s), ln_ in sorted(gaps.items(), key=lambda kv: -kv[1])[:3]:
        H, er = ph.h_to_ref(L)
        z = fieldsolve.impedance(H, ph.t_cu.get(L, 0.035), w, er, mask['t'], mask['er'], s=max(s, 0.02))['zdiff']
        err = abs(z - a['zdiff']) / a['zdiff']
        st = 'FAIL' if err > 0.15 or vf > 0.05 else ('WARN' if err > 0.10 else 'PASS')
        if ln_ < 2.0 and st != 'PASS':
            st = 'INFO'
        R.add('si', 'pair impedance (2-D field solve, as built)', st,
              f'{z:.1f} ohm ({L} w {w:.3f} s {s:.3f}, {ln_:.1f} mm)'
              + (f'; {100 * vf:.0f} % of the pair has no reference plane (value assumes one)' if vf > 0.05 else ''), f"{a['zdiff']:.0f} ohm +-10 %", name,
              'S2 2-D field solve')


def check_spacing_si(B, R, kinds):
    ph, D = B.ph, B.ph.defaults
    by_layer = defaultdict(list)
    for t in B.tracks:
        by_layer[t['layer']].append(t)
    xt = defaultdict(float)
    xt_det = defaultdict(list)
    sw = defaultdict(float)
    sw_det = defaultdict(list)
    for L, ts in by_layer.items():
        bk = Bucket(1.0)
        for t in ts:
            bk.add(geom.bbox([t['a'], t['b']], t['w'] / 2 + 1.5), t)
        sw_prims = [p for p in B.prims(L, kinds=('pad', 'track')) if kinds.get(p[0]) == 'switch']
        for t in ts:
            kt = kinds.get(t['net'], 'none')
            if kt not in ('fast', 'diff', 'rf'):
                continue
            keep = D['pair_keep_mm'] if kt in ('diff', 'rf') else D['xtalk_check_w'] * t['w']
            for s in bk.near(geom.bbox([t['a'], t['b']], t['w'] / 2)):
                if s['net'] == t['net'] or kinds.get(s['net']) in ('ground', 'none'):
                    continue
                if kt == 'diff' and ph.net(B.net_name[t['net']]).get('pair') == B.net_name.get(s['net']):
                    continue
                par = parallel_run(t, s, keep)
                if par > 1.0:
                    key = (B.net_name[t['net']], B.net_name[s['net']])
                    xt[key] += par
        # S9: sensitive nets near switch-node copper
        if not sw_prims:
            continue
        for t in ts:
            if kinds.get(t['net']) not in SENSITIVE:
                continue
            for (sn, pts, r, kind, it) in sw_prims:
                wsw = 2 * r if kind == 'track' else 0.5
                keep = D['sw_keep_w'] * max(wsw, 0.5)
                d = poly_poly_dist(np.array([t['a'], t['b']]), t['w'] / 2, pts, r)
                if d < keep:
                    sw[B.net_name[t['net']]] += seg_len(t)
                    sw_det[B.net_name[t['net']]].append(f"{L} ({t['a'][0]:.2f}, {t['a'][1]:.2f}) {d:.2f} mm from "
                                                        f"{B.net_name[sn]}")
                    break
    agg = defaultdict(list)
    for (a, b), par in sorted(xt.items(), key=lambda kv: -kv[1]):
        agg[a].append(f'{par:.1f} mm parallel to {b}')
    for a in sorted(agg):
        k = kinds[B.net_id[a]]
        R.add('si', 'crosstalk: parallel run inside the keep distance', 'WARN',
              f"{sum(float(x.split()[0]) for x in agg[a]):.1f} mm with {len(agg[a])} nets",
              '0.76 mm (pairs/RF) / 2W edge (fast)', a, 'S4 crosstalk spacing', agg[a])
    if not agg:
        R.add('si', 'crosstalk: parallel run inside the keep distance', 'PASS', '0 mm', '', 'fast/diff/rf',
              'S4 crosstalk spacing')
    for a in sorted(sw):
        R.add('si', 'sensitive net near a switch node', 'WARN', f'{sw[a]:.1f} mm within 3W', '>= 3W of the switch node',
              a, 'S9 switch-node isolation', sw_det[a])
    # edge distance for fast nets (S6): plane pull-back + 3W
    outline = B.d['outline']
    for n in sorted(k for k, v in kinds.items() if v in ('fast', 'diff', 'rf')):
        segs = [t for t in B.tracks if t['net'] == n]
        if not segs:
            continue
        dmin = 1e9
        for t in segs:
            for e in (t['a'], t['b'], ((t['a'][0] + t['b'][0]) / 2, (t['a'][1] + t['b'][1]) / 2)):
                for reg in outline:
                    d = float(geom.poly_region_dist(np.array(e[0]), np.array(e[1]),
                                                    dict(outer=reg['outer'], holes=[]))[2])
                    dmin = min(dmin, d - t['w'] / 2)
        need = D['edge_pour'] + D['ref_margin_w'] * segs[0]['w']
        R.add('si', 'fast net distance to the board edge', 'WARN' if dmin < need else 'PASS', f'{dmin:.2f} mm',
              f'>= {need:.2f} mm (pour pull-back 0.5 + 3W) [derived]', B.net_name[n], 'S6 edge / plane margin')


def parallel_run(t, s, keep):
    """Length over which segment s runs parallel (within 10 degrees) to t inside an edge gap < keep."""
    dx, dy = t['b'][0] - t['a'][0], t['b'][1] - t['a'][1]
    L = math.hypot(dx, dy)
    ex, ey = s['b'][0] - s['a'][0], s['b'][1] - s['a'][1]
    Ls = math.hypot(ex, ey)
    if L < 1e-6 or Ls < 1e-6:
        return 0.0
    ux, uy = dx / L, dy / L
    if abs(ux * ey / Ls - uy * ex / Ls) > 0.17:
        return 0.0
    mid = ((s['a'][0] + s['b'][0]) / 2, (s['a'][1] + s['b'][1]) / 2)
    d = abs((mid[0] - t['a'][0]) * uy - (mid[1] - t['a'][1]) * ux) - t['w'] / 2 - s['w'] / 2
    if d >= keep:
        return 0.0
    pa = sorted([(s['a'][0] - t['a'][0]) * ux + (s['a'][1] - t['a'][1]) * uy,
                 (s['b'][0] - t['a'][0]) * ux + (s['b'][1] - t['a'][1]) * uy])
    return max(0.0, min(L, pa[1]) - max(0.0, pa[0]))


# ====================================================================== thermal
def _isothermal_floor_c(total_w, area_m2, amb_c, hconv, eps_ir):
    """Exact steady-state equilibrium temperature (C) of an isothermal board dissipating `total_w` from both faces."""
    if total_w <= 0.0 or area_m2 <= 0.0:
        return float(amb_c)
    ta = amb_c + 273.15
    sig = 5.670374e-8
    two_a = 2.0 * area_m2
    t = ta + total_w / max(two_a * (hconv + 4.0 * eps_ir * sig * (ta ** 3)), 1e-12)
    for _ in range(10):
        f = two_a * (hconv * (t - ta) + eps_ir * sig * (t ** 4 - ta ** 4)) - total_w
        df = two_a * (hconv + 4.0 * eps_ir * sig * (t ** 3))
        dt = f / max(df, 1e-12)
        t -= dt
        if abs(dt) < 1e-6:
            break
    return float(t - 273.15)


def solve_thermal(B, h=0.25, backend='auto', log=print):
    """Solve the 3-D steady-state board thermal field (conduction + convection + radiation).

    Returns dict(T, x, net, raster, srcs, part_temps, t_max, hot_pos, hot_layer, total_w,
                 isothermal_floor_c, missing, info) or None when no part power annotations exist.
    """
    from . import sheet
    ph, D = B.ph, B.ph.defaults
    parts = {r: p for r, p in ph.parts.items() if p.get('power_w')}
    if not parts:
        return None
    Rr = Raster.around(B.bbox, h, 2, 0.0)
    win = Rr.full()
    Ls = B.layers
    inside_m = Rr.blank(win)
    Rr.add_polys(inside_m, win, B.d['outline'])
    inside = Rr.coverage(inside_m)
    net = sheet.Network(len(Ls), Rr.ny, Rr.nx)
    st = ph.stackup
    diel = {(d['above'], d['below']): d for d in st['dielectrics']}
    # half of each dielectric's in-plane conduction goes to the copper layer on either side
    share = defaultdict(float)
    for d in st['dielectrics']:
        share[d['above']] += d['h'] / 2
        share[d['below']] += d['h'] / 2
    hm = h * 1e-3
    for li, L in enumerate(Ls):
        m = Rr.blank(win)
        for (zn, reg, _) in B.fills.get(L, []):
            Rr.add_polys(m, win, [reg])
        for (_, p, r, kind, it) in B.prims(L):
            Rr.add_prim(m, win, p, r)
        f = Rr.coverage(m).astype(np.float64) * inside
        kt = ipc.K_CU * ph.t_cu.get(L, 0.035) * 1e-3 * f + ipc.K_FR4 * share[L] * 1e-3 * inside   # W/K per square
        net.gx[li, :, :-1] = 2 * kt[:, :-1] * kt[:, 1:] / np.maximum(kt[:, :-1] + kt[:, 1:], 1e-30)
        net.gy[li, :-1, :] = 2 * kt[:-1, :] * kt[1:, :] / np.maximum(kt[:-1, :] + kt[1:, :], 1e-30)
        net.active[li] = inside > 0.05
    for li in range(len(Ls) - 1):
        d = diel.get((Ls[li], Ls[li + 1]))
        hh = (d['h'] if d else 0.5) * 1e-3
        net.gz[li] = ipc.K_FR4 * hm * hm / hh * inside
    for (pos, drill, lays) in [(v['pos'], v['drill'], v['layers']) for v in B.vias] + \
            [(tuple(p['pos']), 2 * p['hole']['r'], p['layers']) for p in B.d['pads'] if p['hole'] and p['plated']]:
        i, j = int(round((pos[0] - Rr.x0) / h)), int(round((pos[1] - Rr.y0) / h))
        if not (0 <= i < Rr.nx and 0 <= j < Rr.ny):
            continue
        idx = sorted(Ls.index(L) for L in lays if L in Ls)
        if len(idx) < 2:
            continue
        a = ipc.via_barrel_area_mm2(drill, st.get('plating_um', 20.0)) * 1e-6
        for k in range(idx[0], idx[-1]):
            d = diel.get((Ls[k], Ls[k + 1]))
            hh = (d['h'] if d else 0.5) * 1e-3
            net.gz[k, j, i] += ipc.K_CU * a / hh
    hconv = float(D['h_conv'])
    eps_ir = float(D.get('emissivity', 0.9))
    amb = float(D['ambient_c'])
    # sources: the part's exposed pad when given, else its connected pads (skipping floating NC pads), by pad area
    srcs = {}
    missing = []
    total_w = 0.0
    for ref, pa in sorted(parts.items()):
        if pa.get('ep'):
            ps = B.pad_by_ref(f"{ref}.{pa['ep']}")
        else:
            ps_all = B.pad_by_ref(ref)
            ps = [p for p in ps_all if p.get('net', 0) > 0] or ps_all
        if not ps:
            missing.append(ref)
            continue
        cells = []
        for p in ps:
            li = Ls.index(p['layer'])
            for (j, i) in pad_cells(Rr, p):
                cells.append((li, j, i))
        pw = float(pa['power_w']) * float(pa.get('to_board', 1.0))
        for c in cells:
            net.b[c] += pw / len(cells)
        srcs[ref] = cells
        total_w += pw
    # convection + linearised radiation (h_rad = 4 eps sigma Tm^3, Tm = mean of surface and ambient), both faces;
    # the radiation term is re-linearised at the solved temperature (fixed point, 4 rounds)
    t0 = time.perf_counter()
    x = None
    hr = [np.full((Rr.ny, Rr.nx), 4 * eps_ir * 5.670374e-8 * (amb + 273.15) ** 3) for _ in range(2)]
    its = 0
    for rnd in range(4):
        net.gd[:] = 0.0
        net.gd[0] = (hconv + hr[0]) * hm * hm * inside
        net.gd[-1] += (hconv + hr[1]) * hm * hm * inside
        x, info = sheet.solve(net, tol=1e-9, backend=backend, x0=x)
        its += info['iters']
        for k, li in enumerate((0, len(Ls) - 1)):
            ts = amb + 273.15 + x[li]
            ta = amb + 273.15
            hr[k] = eps_ir * 5.670374e-8 * (ts * ts + ta * ta) * (ts + ta)
    info['iters'] = its
    log(f'thermal: {int(net.active.sum())} cells, {its} it, {time.perf_counter() - t0:.1f} s ({info["backend"]})')
    T = amb + x
    part_temps = {ref: max(float(T[c]) for c in cells) for ref, cells in srcs.items()}
    tb = float(T.max())
    k = int(np.argmax(T))
    li, rem = divmod(k, Rr.ny * Rr.nx)
    jj, ii = divmod(rem, Rr.nx)
    area_m2 = float(inside.sum()) * hm * hm
    iso_c = _isothermal_floor_c(total_w, area_m2, amb, hconv, eps_ir)
    res = dict(T=T, x=x, net=net, raster=Rr, srcs=srcs, part_temps=part_temps, t_max=tb,
               hot_pos=(Rr.x0 + ii * h, Rr.y0 + jj * h), hot_layer=Ls[li], total_w=total_w,
               isothermal_floor_c=iso_c, missing=missing, info=info)
    B.thermal = res
    return res


def check_thermal(B, R, h, backend, log):
    ph, D = B.ph, B.ph.defaults
    parts = {r: p for r, p in ph.parts.items() if p.get('power_w')}
    if not parts:
        R.add('thermal', 'board temperature', 'INFO', 'no part power annotations', '', 'all', 'T1')
        return
    res = solve_thermal(B, h=h, backend=backend, log=log)
    for ref in res['missing']:
        R.add('thermal', 'part power', 'WARN', f'{ref} not on the board', '', ref, 'T1')
    hconv = float(D['h_conv'])
    eps_ir = float(D.get('emissivity', 0.9))
    amb = float(D['ambient_c'])
    lim = ph.board_temp_limit()
    mb = D.get('max_board_c')
    lim_src = (f'max_board_c {float(mb):.0f} C'
               if mb is not None and float(mb) < float(D['tg_c']) - float(D['tg_margin_c'])
               else f'Tg {D["tg_c"]:.0f} - {D["tg_margin_c"]:.0f}')
    for ref, tp in res['part_temps'].items():
        pa = parts[ref]
        tj = tp + pa.get('theta_jb', 0.0) * pa['power_w'] if pa.get('theta_jb') else None
        lim_j = pa.get('tj_max_c')
        stt = 'PASS'
        val = f"{tp:.0f} C at the pads ({pa['power_w']} W)"
        if tj is not None:
            val += f', Tj ~{tj:.0f} C'
        if tp > lim:
            stt = 'FAIL'
        elif lim_j and (tj or tp) > 0.8 * lim_j:
            stt = 'WARN'
        R.add('thermal', 'part pad temperature (board conduction only)', stt, val,
              f'board <= {lim:.0f} C ({lim_src})'
              + (f'; 20 % margin to Tj {lim_j}' if lim_j else ''), ref, 'T3-T4 thermal limit')
    tb = res['t_max']
    hx, hy = res['hot_pos']
    info = res['info']
    iso_note = (f'; isothermal floor ~{res["isothermal_floor_c"]:.0f} C'
                if lim < res['isothermal_floor_c'] + 1.0 else '')
    R.add('thermal', 'board hot spot (steady state, still air both sides)', 'FAIL' if tb > lim else 'PASS',
          f'{tb:.0f} C at ({hx:.1f}, {hy:.1f}) {res["hot_layer"]}; ambient {amb:.0f} C',
          f'<= {lim:.0f} C ({lim_src}){iso_note}', f"{sum(p['power_w'] for p in parts.values()):.1f} W total",
          f"T3 ({info['backend']}, {info['iters']} it, h_conv {hconv} W/m2K + radiation eps {eps_ir})")
    # T2 thermal vias in exposed pads
    for ref, pa in sorted(parts.items()):
        if not pa.get('ep'):
            continue
        ps = B.pad_by_ref(f"{ref}.{pa['ep']}")
        if not ps:
            continue
        nv = 0
        for v in B.vias:
            if any(float(geom.prim_dist(np.array(v['pos'][0]), np.array(v['pos'][1]), p['pts'], p['r'])) <= 0
                   for p in ps):
                nv += 1
        nv += sum(1 for p in B.d['pads'] if p['ref'] == ref and p['num'] == pa['ep'] and p['hole'])
        need = 9 if pa['power_w'] >= 1.0 else (4 if pa['power_w'] >= 0.5 else 1)
        R.add('thermal', 'thermal vias in the exposed pad', 'WARN' if nv < need else 'PASS', f'{nv}',
              f">= {need} for {pa['power_w']} W", ref, 'T2 thermal vias')


# ====================================================================== DFM
def check_dfm(B, R, log):
    ph, D = B.ph, B.ph.defaults
    # M1 widths
    for L in B.layers:
        ts = [t for t in B.tracks if t['layer'] == L]
        if not ts:
            continue
        floor = D['min_track_floor'] if L in B.outer else 0.10
        tgt = D['min_track'] if L in B.outer else 0.10
        lo = [t for t in ts if t['w'] < floor - 1e-6]
        mid = [t for t in ts if floor - 1e-6 <= t['w'] < tgt - 1e-6]
        st = 'FAIL' if lo else ('WARN' if mid else 'PASS')
        R.add('dfm', 'min track width', st, f"{min(t['w'] for t in ts):.3f} mm; {len(mid)} seg < {tgt}, {len(lo)} < {floor}",
              f'{tgt} ({floor} floor at necks)', L, 'M1 min track width')
    # M1 spacing (tracks / vias / pads, different nets; fills are KiCad's)
    for L in B.layers:
        pr = [p for p in B.prims(L) if p[0] > 0 or p[3] != 'pad']
        bk = Bucket(1.0)
        for k, p in enumerate(pr):
            bk.add(geom.bbox(p[1], p[2] + 0.2), (k, p))
        worst, cnt_lo, cnt_mid, det = 1e9, 0, 0, []
        for k, p in enumerate(pr):
            for (k2, q) in bk.near(geom.bbox(p[1], p[2])):
                if k2 <= k or q[0] == p[0] or (p[0] <= 0 and q[0] <= 0):
                    continue
                d = poly_poly_dist(p[1], p[2], q[1], q[2])
                if d < D['min_space'] - 1e-6:
                    if d < D['min_space_floor'] - 1e-6:
                        cnt_lo += 1
                    else:
                        cnt_mid += 1
                    if len(det) < 30:
                        det.append(f"{d:.3f} mm {p[3]} {B.net_name.get(p[0], '?')} - {q[3]} {B.net_name.get(q[0], '?')} "
                                   f"near ({p[1][0][0]:.2f}, {p[1][0][1]:.2f})")
                worst = min(worst, d)
        if worst < 1e9:
            st = 'FAIL' if cnt_lo else ('WARN' if cnt_mid else 'PASS')
            R.add('dfm', 'min copper spacing (tracks, vias, pads)', st,
                  f'{worst:.3f} mm; {cnt_mid} pairs < {D["min_space"]}, {cnt_lo} < {D["min_space_floor"]}',
                  f"{D['min_space']} ({D['min_space_floor']} floor)", L, 'M1 min spacing', det)
    # H1 high-voltage spacing (IPC-2221B Table 6-1 / explicit hv_clearance_mm)
    hv_thr = float(D.get('hv_threshold_v', 60.0))
    hv_nids = {n for n, nm in B.net_name.items() if n > 0 and
               (ph.voltage(nm) >= hv_thr or float(ph.net(nm).get('hv_clearance_mm') or 0.0) > 0)}
    if hv_nids:
        max_req = max((ph.hv_spacing(B.net_name[n], '') for n in hv_nids), default=0.0)
        hv_bad, hv_worst, hv_req_w = [], 1e9, 0.0
        for L in B.layers:
            pr = [p for p in B.prims(L) if p[0] > 0 or p[3] != 'pad']
            hv_pr = [p for p in pr if p[0] in hv_nids]
            if not hv_pr:
                continue
            bk = Bucket(max(1.0, max_req + 0.5))
            for q in pr:
                bk.add(geom.bbox(q[1], q[2] + max_req + 0.2), q)
            for p in hv_pr:
                na = B.net_name.get(p[0], '')
                for q in bk.near(geom.bbox(p[1], p[2])):
                    if q[0] == p[0]:
                        continue
                    nb = B.net_name.get(q[0], '')
                    req = ph.hv_spacing(na, nb)
                    if req <= 0:
                        continue
                    d = poly_poly_dist(p[1], p[2], q[1], q[2])
                    if d < hv_worst:
                        hv_worst, hv_req_w = d, req
                    if d < req - 1e-4 and len(hv_bad) < 30:
                        hv_bad.append(f"{L} {d:.3f} mm < {req:.3f} mm ({na} - {nb or 'copper'})")
        if hv_worst < 1e9:
            R.add('dfm', 'high-voltage clearance (IPC-2221B)', 'FAIL' if hv_bad else 'PASS',
                  f'min {hv_worst:.3f} mm ({len(hv_bad)} under)',
                  f">= {hv_req_w:.3f} mm (col {D.get('hv_col', 'B4')})", 'HV nets', 'H1 HV clearance', hv_bad)
        elif max_req > 0:
            R.add('dfm', 'high-voltage clearance (IPC-2221B)', 'PASS',
                  f'> {max_req + 0.5:.2f} mm (0 under)',
                  f">= {max_req:.3f} mm (col {D.get('hv_col', 'B4')})", 'HV nets', 'H1 HV clearance', [])
    # M2 rings / aspect ratio (microvias checked separately from mechanical through/blind/buried vias)
    bad_v = [v for v in B.vias if v.get('via_type') != 'microvia' and (v['d'] - v['drill']) / 2 < D['via_ring'] - 1e-6]
    bad_uv = [v for v in B.vias if v.get('via_type') == 'microvia' and (v['d'] - v['drill']) / 2 < 0.05 - 1e-6]
    bt = ph.stackup.get('board_t', 1.6)
    mech_vias = [v for v in B.vias if v.get('via_type') != 'microvia' and v['drill'] > 0]
    uv_vias = [v for v in B.vias if v.get('via_type') == 'microvia' and v['drill'] > 0]
    nl_tot = max(2, len(B.layers))
    def _via_span_t(v):
        frac = max(1, len(v['layers']) - 1) / max(1, nl_tot - 1)
        return bt * frac
    ar = max((_via_span_t(v) / v['drill'] for v in mech_vias), default=0.0)
    R.add('dfm', 'via annular ring', 'FAIL' if (bad_v or bad_uv) else 'PASS',
          f"min {min(((v['d'] - v['drill']) / 2 for v in B.vias), default=0):.3f} mm; {len(bad_v) + len(bad_uv)} under",
          f">= {D['via_ring']} (microvia >= 0.05)", 'vias', 'M2 via annular ring')
    R.add('dfm', 'via aspect ratio', 'FAIL' if ar > 10 else ('WARN' if ar > 8 else 'PASS'), f'{ar:.1f}:1', '<= 8:1',
          'vias', 'M2 via aspect ratio')
    if uv_vias:
        diel_t = min((d.get('t', 0.08) for d in ph.stackup.get('diel', []) if d.get('t', 0) > 0), default=0.08)
        uar = max(diel_t / v['drill'] for v in uv_vias)
        R.add('dfm', 'microvia aspect ratio', 'FAIL' if uar > 1.0 + 1e-6 else ('WARN' if uar > 0.8 + 1e-6 else 'PASS'),
              f'{uar:.2f}:1 ({len(uv_vias)} microvias)', '<= 0.8:1 (1.0 max)', 'microvias', 'M2 IPC-2226 microvia')
    pth = [p for p in B.d['pads'] if p['hole'] and p['plated'] and p['shape']]
    bad_p = []
    for p in pth:
        hr = p['hole']['r']
        pts = np.asarray(p['shape']['pts'])
        # ring = smallest distance from the hole edge to the pad edge
        ring = -float(geom.prim_dist(np.array(p['pos'][0]), np.array(p['pos'][1]), pts, p['shape']['r'])) - hr
        if len(p['hole']['pts']) == 1 and ring < D['pth_ring'] - 1e-6:
            bad_p.append(f"{p['ref']}.{p['num']}: {ring:.3f} mm")
    R.add('dfm', 'PTH annular ring', 'WARN' if bad_p else 'PASS', f'{len(bad_p)} under', f">= {D['pth_ring']} mm",
          'PTH pads', 'M2 PTH annular ring', bad_p)
    # M3 hole to copper / hole to hole (per overlapping layer span for blind/buried/microvias)
    all_lays = frozenset(B.layers)
    holes = [(np.array([v['pos']]), v['drill'] / 2, v['net'], v.get('via_type', 'via'), frozenset(v['layers']))
             for v in B.vias]
    holes += [(np.asarray(p['hole']['pts']), p['hole']['r'], p['net'], 'npth' if not p['plated'] else 'pth', all_lays)
              for p in B.d['pads'] if p['hole']]
    hb = Bucket(1.0)
    for k, hh in enumerate(holes):
        hb.add(geom.bbox(hh[0], hh[1] + 0.3), (k, hh))
    h2h, h2h_det = 1e9, []
    for k, hh in enumerate(holes):
        for (k2, q) in hb.near(geom.bbox(hh[0], hh[1])):
            if k2 <= k:
                continue
            if not (hh[4] & q[4]):
                continue                                      # non-overlapping blind/buried drill spans
            d = poly_poly_dist(hh[0], hh[1], q[0], q[1])
            if hh[2] == q[2] and d < 0:
                continue
            if d < D['hole_hole'] - 1e-6:
                h2h_det.append(f'{d:.3f} mm {hh[3]} {B.net_name.get(hh[2], "")} - {q[3]} {B.net_name.get(q[2], "")}')
            h2h = min(h2h, d)
    R.add('dfm', 'hole to hole', 'FAIL' if any(float(x.split()[0]) < D['hole_hole_floor'] for x in h2h_det)
          else ('WARN' if h2h_det else 'PASS'), f'{h2h:.3f} mm min; {len(h2h_det)} under', f"{D['hole_hole']}",
          'all', 'M3 hole-to-hole', h2h_det)
    h2c, h2c_det = 1e9, []
    for L in B.layers:
        pr = B.prims(L)
        bk = Bucket(1.0)
        for p in pr:
            bk.add(geom.bbox(p[1], p[2]), p)
        for hh in holes:
            if L not in hh[4]:
                continue                                      # hole does not pass through layer L
            for q in bk.near(geom.bbox(hh[0], hh[1] + 0.3)):
                if q[0] == hh[2] and q[0] > 0:
                    continue
                if q[3] == 'via' and np.allclose(q[1][0], hh[0][0]):
                    continue
                if q[3] == 'pad' and q[4]['pad'].get('hole') and np.allclose(q[4]['pad']['pos'], hh[0][0]):
                    continue
                d = poly_poly_dist(hh[0], hh[1], q[1], q[2])
                if d < D['hole_cu'] - 1e-6:
                    h2c_det.append(f'{L} {d:.3f} mm {hh[3]} {B.net_name.get(hh[2], "")} - {q[3]} '
                                   f'{B.net_name.get(q[0], "")}')
                h2c = min(h2c, d)
    R.add('dfm', 'drill to other-net copper', 'FAIL' if any(float(x.split()[1]) < D['hole_cu_floor'] for x in h2c_det)
          else ('WARN' if h2c_det else 'PASS'), f'{h2c:.3f} mm min; {len(h2c_det)} under', f"{D['hole_cu']}",
          'all', 'M3 hole-to-copper', h2c_det)
    # M4 edge clearance (tracks, vias, pads, fills)
    outline = B.d['outline']
    for L in B.layers:
        lim = D['edge_outer'] if L in B.outer else D['edge_inner']
        worst, det = 1e9, []
        for (n, pts, r, kind, it) in B.prims(L):
            if kind == 'pad':
                continue      # edge-launch / connector pads are the documented exception (reported by KiCad DRC)
            for reg in outline:
                for ring in [reg['outer']] + reg.get('holes', []):
                    d = float(geom.boundary_dist(pts[:, 0], pts[:, 1], ring).min()) - r
                    if d < lim - 1e-6 and len(det) < 20:
                        det.append(f'{kind} {B.net_name.get(n, "")} {d:.3f} mm at ({pts[0][0]:.2f}, {pts[0][1]:.2f})')
                    worst = min(worst, d)
        fw = 1e9
        for (zn, reg, _) in B.fills.get(L, []):
            pts = np.asarray(reg['outer'])
            for oreg in outline:
                for ring in [oreg['outer']] + oreg.get('holes', []):
                    fw = min(fw, float(geom.boundary_dist(pts[:, 0], pts[:, 1], ring).min()))
        st = 'FAIL' if worst < lim - 0.05 else ('WARN' if (worst < lim - 1e-6 or fw < D['edge_pour'] - 0.01) else 'PASS')
        R.add('dfm', 'copper to board edge (tracks/vias; pours)', st,
              f'{worst:.3f} mm' + (f'; pours {fw:.3f} mm' if fw < 1e9 else ''),
              f"{lim} ({'outer' if L in B.outer else 'inner'}); pours {D['edge_pour']}", L, 'M4 copper-to-edge', det)
    # M5 acid traps: same-net segments meeting at an end at < 90 degrees (outside pads)
    acute, det = 0, []
    ends = defaultdict(list)
    for t in B.tracks:
        for e, o in ((t['a'], t['b']), (t['b'], t['a'])):
            ends[(t['layer'], t['net'], round(e[0], 3), round(e[1], 3))].append((t, o))
    pads_by = defaultdict(list)
    for p in B.pads:
        pads_by[(p['layer'], p['net'])].append(p)
    for (L, n, x, y), lst in ends.items():
        if len(lst) < 2:
            continue
        if any(float(geom.prim_dist(np.array(x), np.array(y), p['pts'], p['r'])) <= 0 for p in pads_by[(L, n)]):
            continue
        if any(v['net'] == n and math.dist(v['pos'], (x, y)) <= v['d'] / 2 for v in B.vias):
            continue
        dirs = []
        for t, o in lst:
            dx, dy = o[0] - x, o[1] - y
            ln = math.hypot(dx, dy)
            if ln > 1e-6:
                dirs.append((dx / ln, dy / ln))
        for i in range(len(dirs)):
            for j in range(i + 1, len(dirs)):
                c = dirs[i][0] * dirs[j][0] + dirs[i][1] * dirs[j][1]
                if c > 1e-6:          # angle < 90 degrees
                    acute += 1
                    if len(det) < 20:
                        det.append(f'{L} {B.net_name.get(n, "")} at ({x:.2f}, {y:.2f}): '
                                   f'{math.degrees(math.acos(min(1, c))):.0f} deg')
    R.add('dfm', 'acid traps (track joints < 90 deg outside pads/vias)', 'WARN' if acute else 'PASS', acute, '0',
          'all', 'M5 acid traps', det)
    # M5 slivers / floating fill islands
    if B.has_fill:
        from scipy.ndimage import distance_transform_edt, label
        h = 0.025
        for L in B.layers:
            fl = B.fills.get(L, [])
            if not fl:
                continue
            Rr = Raster.around(B.bbox, h, 1, 0.1)
            win = Rr.full()
            m = Rr.blank(win)
            Rr.add_polys(m, win, [reg for (_, reg, _) in fl])
            edt = distance_transform_edt(m) * h
            lab, nl = label(m)
            mx = np.zeros(nl + 1)
            np.maximum.at(mx, lab.reshape(-1), edt.reshape(-1))
            sl = [k for k in range(1, nl + 1) if mx[k] < 0.075]
            area = np.bincount(lab.reshape(-1), minlength=nl + 1) * h * h
            R.add('dfm', 'slivers in pours (fill pieces < 0.15 mm wide)', 'WARN' if sl else 'PASS',
                  f'{len(sl)} pieces, {sum(area[k] for k in sl):.3f} mm2', '0', L, 'M5 copper slivers')
        # floating: fill pieces (connected copper of one net's fill on a layer) touching no pad / via / track of
        # their net
        flo = []
        h = 0.05
        for L in B.layers:
            fl = B.fills.get(L, [])
            if not fl:
                continue
            Rr = Raster.around(B.bbox, h, 1, 0.1)
            win = Rr.full()
            for zn in sorted({zn for (zn, _, z) in fl if not z.get('teardrop')}):
                m = Rr.blank(win)
                Rr.add_polys(m, win, [reg for (n_, reg, z) in fl if n_ == zn and not z.get('teardrop')])
                lab, nl = label(m)
                if nl == 0:
                    continue
                own = Rr.blank(win)
                for (n_, pts, r, kind, it) in B.prims(L, nets={zn}):
                    Rr.add_prim(own, win, pts, r + h)
                hit = np.zeros(nl + 1, bool)
                hit[np.unique(lab[own & m])] = True
                area = np.bincount(lab.reshape(-1), minlength=nl + 1) * h * h
                for k in range(1, nl + 1):
                    if not hit[k]:
                        jj, ii = np.nonzero(lab == k)
                        flo.append(f"{L} {B.net_name.get(zn, '')} {area[k]:.2f} mm2 at "
                                   f"({Rr.x0 + ii[0] * h:.2f}, {Rr.y0 + jj[0] * h:.2f})")
        R.add('dfm', 'floating pour islands', 'WARN' if flo else 'PASS', len(flo), '0', 'all', 'M5 floating copper',
              flo)
    # M6 teardrops
    td = sum(1 for z in B.d['zones'] if z.get('teardrop'))
    R.add('dfm', 'teardrops', 'INFO' if td == 0 else 'PASS', f'{td} teardrop areas', 'on (KiCad teardrops)',
          'all', 'M6 teardrops (IPC Class 2)')
    # M7 mask: expansion and dams between pads of different nets
    smd = [p for p in B.d['pads'] if p['kind'] in ('smd', 'conn') and p['net'] > 0]
    mm_ = [p.get('mask_margin') for p in B.d['pads'] if p.get('mask_margin') is not None]
    if mm_:
        under = sum(1 for v in mm_ if v < D['mask_margin'] - 1e-6)
        R.add('dfm', 'solder-mask expansion per side', 'WARN' if under else 'PASS',
              f'{under} of {len(mm_)} pads below {D["mask_margin"]} (min {min(mm_):.3f})',
              f"{D['mask_margin']} mm", 'pads', 'M7 solder mask')
        dams = []
        by = defaultdict(list)
        for p in smd:
            for L in p['layers']:
                by[L].append(p)
        for L, ps in by.items():
            bk = Bucket(1.0)
            for p in ps:
                s = p['shape'] or p['shapes'][L]
                bk.add(geom.bbox(s['pts'], s['r'] + 0.2), p)
            for p in ps:
                s = p['shape'] or p['shapes'][L]
                for q in bk.near(geom.bbox(s['pts'], s['r'])):
                    if id(q) <= id(p) or q['net'] == p['net'] or q['ref'] != p['ref']:
                        continue
                    sq = q['shape'] or q['shapes'][L]
                    gap = poly_poly_dist(s['pts'], s['r'], sq['pts'], sq['r'])
                    dam = gap - p.get('mask_margin', 0) - q.get('mask_margin', 0)
                    if 0 < dam < D['mask_dam'] - 1e-6:
                        dams.append(f"{p['ref']} {p['num']}-{q['num']}: dam {dam:.3f} mm")
        R.add('dfm', 'solder-mask dams between pads', 'INFO' if dams else 'PASS',
              f'{len(dams)} dams under {D["mask_dam"]} mm (gang openings)', f">= {D['mask_dam']} or deliberate gang opening",
              'SMD pads', 'M7 solder-mask dam', sorted(set(dams)))
    # M8 via in pad (laser microvias and exposed thermal pads are deliberate VIP)
    vip = []
    for v in B.vias:
        is_uv = v.get('via_type') == 'microvia'
        for p in B.pads:
            if p['pad']['kind'] not in ('smd', 'conn') or p['layer'] not in v['layers']:
                continue
            if float(geom.prim_dist(np.array(v['pos'][0]), np.array(v['pos'][1]), p['pts'], p['r'])) <= v['d'] / 2 - 1e-6:
                ep = is_uv or ph.parts.get(p['ref'], {}).get('ep') == p['num']
                vip.append((ep, f"{p['ref']}.{p['num']} ({'microvia VIP' if is_uv else ('thermal pad' if ep else B.net_name.get(p['net'], ''))})"))
                break
    n_sig = sum(1 for ep, _ in vip if not ep)
    R.add('dfm', 'vias in SMD pads', 'WARN' if n_sig else 'PASS',
          f'{len(vip)} ({n_sig} outside thermal/microvia pads)', 'Type VII / microvia, or thermal pads', 'all',
          'M8 IPC-4761 via-in-pad', sorted({s for ep, s in vip if not ep}))
    # M8b via-to-pad wicking: non-microvia copper >= via_pad_gap from every SMD pad, own net included
    from .viapad import violations, gap_of
    gap = gap_of(B.d)
    vv = [dict(pos=v['pos'], diameter=v['d'], layers=[L for L in v['layers'] if L in B.outer])
          for v in B.vias]
    wick = [x for x in violations(B.d, vv, gap) if not x[3] and B.vias[x[0]].get('via_type') != 'microvia']
    from .viapad import exempt as vp_exempt
    exm = [(x, vp_exempt(B.d, B.vias[x[0]]['pos'], x[2])) for x in wick]
    wick = [x for x, why in exm if why is None]
    det = [f"exempt: {B.d['pads'][x[1]]['ref']}.{B.d['pads'][x[1]]['num']} via ({B.vias[x[0]]['pos'][0]:.2f}, "
           f"{B.vias[x[0]]['pos'][1]:.2f}) {x[2]:.3f} mm - {why}" for x, why in exm if why is not None]
    for (vi, k, d, _) in sorted(wick, key=lambda x: x[2]):
        v, p = B.vias[vi], B.d['pads'][k]
        det.append(f"{p['ref']}.{p['num']} {B.net_name.get(v['net'], '')} via ({v['pos'][0]:.2f}, {v['pos'][1]:.2f}) "
                   f"{d:.3f} mm{'' if v['routed'] else ' (fixed)'}")
    R.add('dfm', 'via-to-pad wicking (via copper to SMD pad copper, own net too)', 'FAIL' if wick else 'PASS',
          f"{len(wick)} vias under {gap} mm ({sum(1 for x in wick if B.vias[x[0]]['routed'])} routed)"
          + (f", {len(exm) - len(wick)} approved exemption(s)" if len(exm) > len(wick) else ''),
          f'>= {gap} mm', 'vias outside pads', 'FO-CLR-2 via-to-pad wicking', det)
    # M9 copper balance
    h = 0.2
    Rr = Raster.around(B.bbox, h, 2, 0.0)
    win = Rr.full()
    ins = Rr.blank(win)
    Rr.add_polys(ins, win, B.d['outline'])
    inside = Rr.coverage(ins)
    frac = {}
    for L in B.layers:
        m = Rr.blank(win)
        for (zn, reg, _) in B.fills.get(L, []):
            Rr.add_polys(m, win, [reg])
        for (_, p, r, kind, it) in B.prims(L):
            Rr.add_prim(m, win, p, r)
        frac[L] = 100.0 * float((Rr.coverage(m) * inside).sum() / max(inside.sum(), 1))
    n = len(B.layers)
    imb = max((abs(frac[B.layers[k]] - frac[B.layers[n - 1 - k]]) for k in range(n // 2)), default=0)
    R.add('dfm', 'copper balance (area %, layer order)', 'WARN' if imb > D['balance_warn_pts'] else 'PASS',
          ' / '.join(f'{frac[L]:.0f}' for L in B.layers) + f'; worst pair difference {imb:.0f} points',
          f"<= {D['balance_warn_pts']:.0f} points", 'all', 'M9 copper balance')


# ====================================================================== main
def run(prob_d, sol=None, groups=('current', 'si', 'thermal', 'dfm'), backend='auto', ir_pitch=0.05,
        th_pitch=0.25, log=print, placement_sidecar=None):
    B = Board(prob_d, sol)
    R = Report()
    t = {}
    for g in groups:
        t0 = time.perf_counter()
        if g == 'current':
            check_current(B, R, ir_pitch, backend, log)
        elif g == 'si':
            check_si(B, R, log)
        elif g == 'thermal':
            check_thermal(B, R, th_pitch, backend, log)
        elif g == 'dfm':
            check_dfm(B, R, log)
        elif g == 'placement':
            # placement / DFA checks (gpuroute/placecheck.py, rules PL-* in gpuroute/rules/placement.json); needs the
            # problem's footprints section (kicad/export.py --footprints)
            from .placecheck import check_placement
            if 'footprints' in prob_d:
                check_placement(prob_d, R, placement_sidecar, log)
            else:
                R.add('placement', 'placement checks', 'INFO', 'skipped', '', 'board',
                      'no footprints section (kicad/export.py --footprints)')
        t[g] = round(time.perf_counter() - t0, 1)
        log(f'signoff {g}: {t[g]} s')
    return B, R, t


def main():
    ap = argparse.ArgumentParser(
        description='Physics sign-off checker: DC IR drop, trace ampacity, impedance/SI, 3-D thermal, DFM, placement.')
    ap.add_argument('problem', help='input problem.json path')
    ap.add_argument('solution', nargs='?', help='optional routed solution.json path')
    ap.add_argument('--md', help='write Markdown sign-off report to this path (defaults to stdout)')
    ap.add_argument('--json', help='write structured JSON sign-off report to this path')
    ap.add_argument('--backend', default='auto', choices=('auto', 'cpu', 'cuda', 'hip'),
                    help='PDE solver backend for IR drop and thermal analysis (default: auto)')
    ap.add_argument('--only', default=None, help='comma-separated check groups (default: current,si,thermal,dfm and '
                    'placement when the problem has a footprints section)')
    ap.add_argument('--placement-sidecar', help='placement sidecar JSON path (gpuroute.placecheck)')
    ap.add_argument('--ir-pitch', type=float, default=0.05, help='2-D IR-drop grid pitch in mm (default: 0.05)')
    ap.add_argument('--th-pitch', type=float, default=0.25, help='3-D thermal grid pitch in mm (default: 0.25)')
    ap.add_argument('--title', default=None, help='custom report title')
    a = ap.parse_args()
    with open(a.problem) as f:
        prob = json.load(f)
    if 'physics' not in prob:
        from .physics import merge
        prob['physics'] = merge(prob)
        print('note: problem has no physics section; inferred only (no currents, no part power)', file=sys.stderr)
    if a.solution:
        with open(a.solution) as f:
            sol = json.load(f)
    else:
        sol = None
    only = a.only or ('current,si,thermal,dfm' + (',placement' if 'footprints' in prob else ''))
    if a.placement_sidecar:
        with open(a.placement_sidecar) as f:
            pside = json.load(f)
    else:
        pside = None
    B, R, t = run(prob, sol, only.split(','), a.backend, a.ir_pitch, a.th_pitch,
                  log=lambda s: print(s, file=sys.stderr), placement_sidecar=pside)
    meta = [f"Source: {prob.get('source')}" + (f' + {a.solution}' if a.solution else ''),
            f"Stack-up: {B.ph.stackup.get('source')}; fills: {'as built' if B.has_fill else 'none (outline model)'}; "
            f"sidecar: {prob['physics'].get('sidecar')}",
            f"Times (s): {t}"]
    if prob['physics'].get('notes'):
        meta.append(f"Annotation notes: {prob['physics']['notes']}")
    md = R.markdown(a.title or 'gpuroute physics sign-off', meta)
    if a.md:
        with open(a.md, 'w') as f:
            f.write(md)
    else:
        print(md)
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(dict(rows=R.rows, summary=R.summary(), times=t), f, indent=1)
    s = R.summary()
    print(f"signoff: {s}", file=sys.stderr)
    return 1 if s.get('FAIL') else 0


if __name__ == '__main__':
    raise SystemExit(main())
