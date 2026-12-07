#!/usr/bin/env python3
"""Placement checker: side assignment, DFA spacing, edge, fiducials, orientation, decoupling, thermal spacing,
grouping and keep-outs. Rules come from gpuroute/rules/placement.json (ids PL-*), every row cites its rule.

    python3 -m gpuroute.placecheck problem.json [--sidecar board.placement.json] [--md r.md] [--json r.json]

The problem needs the `footprints` section (kicad/export.py --footprints). A placement sidecar (same idea as the
physics sidecar) refines what the board file cannot say:
    {"board": {"double_sided": true, "assembler": "jlc", "rails": false, "wave_side": null, "fixture": false,
               "mount_keepout_d": 7.0},
     "parts": {"J4": {"height": 15.0, "mass_g": 6.0, "hand_solder": true, "heatsink": false, "power_w": 0.3,
                      "sensitive": false, "group": "usb", "class": "connector"}, ...},
     "zones": [{"name": "under CM4", "side": "F", "max_h": 0.0, "poly": [[x, y], ...]}],
     "flow": {"axis": "x", "groups": ["poe", "power", "cm4", "usb"]}}
Values from the class table (heights, masses) are ESTIMATES and are reported as such.

It also runs inside the sign-off: `python3 -m gpuroute.signoff problem.json --only placement` (or with the other
groups); the rows have group `placement`.
"""
import argparse
import json
import math
import re
import sys
from collections import defaultdict

import numpy as np

from . import geom
from . import rules as rules_mod
from .model import poly_poly_dist

LEADLESS = ('bga', 'leadless')
POLARISED_RE = re.compile(r'^(D|LED|U|Q|CP|BR|IC|T)\d', re.I)


def _area_prim(pts, r):
    pts = np.asarray(pts, float).reshape(-1, 2)
    if len(pts) == 1:
        return math.pi * r * r
    if len(pts) == 2:
        return 2 * r * float(np.linalg.norm(pts[1] - pts[0])) + math.pi * r * r
    x, y = pts[:, 0], pts[:, 1]
    a = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    per = float(np.sum(np.hypot(np.diff(np.r_[x, x[0]]), np.diff(np.r_[y, y[0]]))))
    return a + per * r + math.pi * r * r


def _bb_gap(a, b):
    """Gap between two boxes (x0, y0, x1, y1); negative = overlap depth (min of the two axes)."""
    dx = max(a[0] - b[2], b[0] - a[2])
    dy = max(a[1] - b[3], b[1] - a[3])
    if dx < 0 and dy < 0:
        return max(dx, dy)
    return math.hypot(max(dx, 0), max(dy, 0))


def parse_value(v):
    """'100n' / '10u' / '4.7uF' / '4u7' / '1n 2kV' -> farads (None if not a capacitance)."""
    s = (v or '').strip()
    m = re.match(r'^([0-9]+)\s*([pnuµm])([0-9]+)\b', s)
    if m:
        mult = {'p': 1e-12, 'n': 1e-9, 'u': 1e-6, 'µ': 1e-6, 'm': 1e-3}[m.group(2)]
        return float(f'{m.group(1)}.{m.group(3)}') * mult
    m = re.match(r'^([0-9]*\.?[0-9]+)\s*([pnuµm])(?:F|\b)', s, re.IGNORECASE)
    if not m:
        return None
    mult = {'p': 1e-12, 'n': 1e-9, 'u': 1e-6, 'µ': 1e-6, 'm': 1e-3}[m.group(2).lower()]
    return float(m.group(1)) * mult


class Part:
    def __init__(self, fp, pads):
        self.fp = fp
        self.ref = fp['ref']
        self.side = fp['side']
        self.pads = pads
        self.court = [np.asarray(r['outer'], float) for r in fp.get('courtyard') or []]
        self.court_holes = [np.asarray(h, float) for r in fp.get('courtyard') or [] for h in r.get('holes', [])]
        pts = [q for p in pads if p['layers'] for q in ((p['shape'] or p['shapes'][p['layers'][0]])['pts'])]
        rr = [((p['shape'] or p['shapes'][p['layers'][0]])['r']) for p in pads if p['layers']]
        if pts:
            P = np.asarray(pts, float)
            rmax = max(rr) if rr else 0.0
            self.pad_bb = (P[:, 0].min() - rmax, P[:, 1].min() - rmax, P[:, 0].max() + rmax, P[:, 1].max() + rmax)
        else:
            self.pad_bb = tuple(fp['bbox'])
        if not self.court:
            x0, y0, x1, y1 = self.pad_bb
            self.court = [np.array([[x0 - .25, y0 - .25], [x1 + .25, y0 - .25], [x1 + .25, y1 + .25], [x0 - .25, y1 + .25]])]
            self.court_src = 'pads + 0.25 (no courtyard)'
        else:
            self.court_src = 'library'
        allc = np.vstack(self.court)
        self.bb = (allc[:, 0].min(), allc[:, 1].min(), allc[:, 0].max(), allc[:, 1].max())
        self.area = (self.bb[2] - self.bb[0]) * (self.bb[3] - self.bb[1])
        self.pad_area = sum(_area_prim((p['shape'] or p['shapes'][p['layers'][0]])['pts'],
                                       (p['shape'] or p['shapes'][p['layers'][0]])['r'])
                            for p in pads if p['layers'] and p['kind'] in ('smd', 'pth', 'conn'))
        self.est = set()

    @property
    def center(self):
        return ((self.bb[0] + self.bb[2]) / 2, (self.bb[1] + self.bb[3]) / 2)


class Placement:
    def __init__(self, prob_d, R=None, sidecar=None, log=print):
        self.d = prob_d
        self.R = R or rules_mod.load('placement')
        self.side = sidecar or {}
        self.log = log
        if 'footprints' not in prob_d:
            raise ValueError('problem has no footprints section (kicad/export.py --footprints)')
        by_ref = defaultdict(list)
        for p in prob_d['pads']:
            by_ref[p['ref']].append(p)
        self.parts = {}
        sp = self.side.get('parts', {})
        phys = (prob_d.get('physics') or {}).get('parts', {})
        cls_rules = [(re.compile(rx), c, h, m) for rx, c, h, m in self.R.profiles['classes']['rules']]
        for fp in prob_d['footprints']:
            P = Part(fp, by_ref.get(fp['ref'], []))
            s = sp.get(fp['ref'], {})
            name = fp['lib'].split(':')[-1]
            P.cls, h0, m0 = 'other', 1.0, 0.1
            for rx, c, h, m in cls_rules:
                if rx.search(name):
                    P.cls, h0, m0 = c, h, m
                    break
            P.cls = s.get('class', P.cls)
            if fp['tht'] or (fp['n_pth'] > 0 and P.cls not in ('mechanical',)):
                P.tht = True
            else:
                P.tht = False
            P.height = s.get('height')
            if P.height is None:
                P.height = h0
                P.est.add('height')
            P.mass = s.get('mass_g')
            if P.mass is None:
                P.mass = m0
                P.est.add('mass')
            P.hand = bool(s.get('hand_solder', False))
            P.reflow_sensitive = bool(s.get('reflow_sensitive', P.cls == 'reflow_sensitive'))
            P.heatsink = bool(s.get('heatsink', False))
            P.power = float(s.get('power_w', phys.get(fp['ref'], {}).get('power_w', 0.0)) or 0.0)
            P.sensitive = bool(s.get('sensitive', P.cls in ('crystal', 'reflow_sensitive')))
            P.connector = P.cls == 'connector' or bool(s.get('connector', False))
            P.group = s.get('group')
            self.parts[fp['ref']] = P
        b = dict(self.R.profiles['board_defaults'])
        b.update(self.side.get('board', {}))
        if b['double_sided'] is None:
            b['double_sided'] = any(P.side == 'B' and P.cls != 'mechanical' for P in self.parts.values())
        self.board = b
        self.outline = prob_d['outline']
        self.nets = {n['id']: n for n in prob_d['nets']}
        try:
            from .physics import Physics
            self.ph = Physics(prob_d)
        except Exception:
            self.ph = None

    # ------------------------------------------------------------ helpers
    def real(self):
        return [P for P in sorted(self.parts.values(), key=lambda P: P.ref) if P.cls != 'mechanical' and P.pads]

    def kind(self, net):
        """Net kind for the checks: nets that own an inner-plane zone are references ('ground': GND, a PoE RTN), so a
        Y capacitor between two references is not taken for a decoupling cap."""
        if net <= 0:
            return 'none'
        if not hasattr(self, '_planes'):
            pl = {l['name'] for l in self.d['layers'] if l['type'] == 'plane'}
            self._planes = {z['net'] for z in self.d['zones'] if z['net'] > 0 and set(z['layers']) & pl}
        if net in self._planes:
            return 'ground'
        name = self.nets[net]['name']
        if self.ph is not None:
            return self.ph.kind(name)
        return 'ground' if 'GND' in name.upper() else 'signal'

    def court_gap(self, A, B):
        """Distance between two courtyards (0 or negative = touching / overlapping); a part inside the other's
        courtyard hole (a can's ring around the parts it covers) does not overlap it."""
        g = _bb_gap(A.bb, B.bb)
        if g > 0.0:
            return g
        best = math.inf
        for a in A.court:
            for b in B.court:
                best = min(best, poly_poly_dist(a, 0.0, b, 0.0))
        if best <= 0.0:
            for X, Y in ((A, B), (B, A)):
                for h in X.court_holes:
                    c = np.vstack(Y.court)
                    if np.all(geom.inside_polygon(c[:, 0], c[:, 1], h)):
                        d = min(float(np.min(geom.boundary_dist(c[:, 0], c[:, 1], h))), 1e9)
                        return d
            return min(-1e-6, g)       # overlapping: depth from the boxes (exact for rectangular courtyards)
        return best

    def edge_dist(self, P):
        c = np.vstack(P.court)
        best = math.inf
        inside = False
        for reg in self.outline:
            d, ins, db = geom.poly_region_dist(c[:, 0], c[:, 1], reg)
            if bool(np.all(ins)):
                inside = True
            best = min(best, float(np.min(db)))
        return best if inside else -best

    def cite(self, key):
        return self.R.cite(key)

    def allowed_sides(self, P):
        """Rule-based side assignment (PL-SIDE-*): (sides in preference order, reason). Single-sided boards: top only.
        Double-sided: top-only flags / classes (THT, hand-soldered, reflow-sensitive, connector, heat-sinked), parts
        taller than the bottom limit and parts heavier than the WARN mass ratio stay on top; small passives and small
        discretes may go to the bottom (top preferred: PL-SIDE-1)."""
        R = self.R
        if not self.board['double_sided']:
            return ['F'], 'single-sided board'
        top_only = set(R.v('place.side.top_only'))
        flags = [f for f, on in (('tht', P.tht), ('hand_solder', P.hand), ('reflow_sensitive', P.reflow_sensitive),
                                 ('connector', P.connector), ('heatsink', P.heatsink)) if on and f in top_only]
        if flags:
            return ['F'], ', '.join(flags)
        if P.height > R.v('place.side.bottom_max_h'):
            return ['F'], f'height {P.height:g} mm'
        lim = R.v('place.side.mass_per_area')
        if P.pad_area > 0 and P.mass / P.pad_area > lim['warn_g_per_mm2']:
            return ['F'], f'mass {P.mass / P.pad_area:.3f} g/mm2'
        if P.cls in set(R.v('place.side.bottom_ok_classes')):
            return ['F', 'B'], f'{P.cls} may go on the bottom'
        return ['F'], f'{P.cls}: top by default'

    # ------------------------------------------------------------ checks
    def run(self, Rep):
        for fn in (self.check_side, self.check_space, self.check_edge, self.check_fid, self.check_orient,
                   self.check_decap, self.check_therm, self.check_group, self.check_keep):
            fn(Rep)
        return Rep

    def add(self, Rep, check, status, value='', limit='', scope='', key=None, source=None, detail=None):
        Rep.add('placement', check, status, value, limit, scope, source or (self.cite(key) if key else ''), detail)

    # ---- side
    def check_side(self, Rep):
        R = self.R
        parts = self.real()
        bottom = [P for P in parts if P.side == 'B']
        top_only = set(R.v('place.side.top_only'))
        ok_cls = set(R.v('place.side.bottom_ok_classes'))
        if bottom:
            self.add(Rep, 'double-sided build', 'WARN' if self.board.get('assembler') == 'jlc_economic' else 'INFO',
                     f'{len(bottom)} bottom parts', 'single-sided preferred; bottom SMD = JLC Standard PCBA',
                     'board', 'place.side.prefer_single', detail=[P.ref for P in bottom][:40])
        fails, warns = [], []
        hmax = R.v('place.side.bottom_max_h')
        for P in bottom:
            why = []
            if P.tht and 'tht' in top_only:
                why.append('through-hole')
            if P.hand and 'hand_solder' in top_only:
                why.append('hand-soldered')
            if P.reflow_sensitive and 'reflow_sensitive' in top_only:
                why.append('reflow-sensitive')
            if P.connector and 'connector' in top_only:
                why.append('connector')
            if P.heatsink and 'heatsink' in top_only:
                why.append('heat-sinked')
            if why:
                fails.append(f'{P.ref} ({P.cls}): {", ".join(why)}')
                continue
            if P.height > hmax:
                (warns if 'height' in P.est else fails).append(
                    f"{P.ref} ({P.cls}) height {P.height:g} mm > {hmax:g}{' (estimate)' if 'height' in P.est else ''}")
            elif P.cls not in ok_cls:
                warns.append(f'{P.ref} ({P.cls}): not a small passive / discrete')
        self.add(Rep, 'side: top-only parts on the bottom', 'FAIL' if fails else 'PASS', f'{len(fails)}', '0',
                 'bottom parts', 'place.side.top_only', detail=fails)
        self.add(Rep, 'side: bottom part class / height', 'WARN' if warns else 'PASS', f'{len(warns)}',
                 f'small passives, h <= {hmax:g} mm', 'bottom parts', 'place.side.bottom_ok_classes', detail=warns)
        # mass per pad area on the first-pass (second reflow) side
        lim = R.v('place.side.mass_per_area')
        first = R.v('place.side.first_pass')
        fl, wl = [], []
        worst = 0.0
        for P in parts:
            if P.side != first or not self.board['double_sided'] or P.pad_area <= 0 or P.tht:
                continue
            q = P.mass / P.pad_area
            worst = max(worst, q)
            msg = f"{P.ref} {P.mass:g} g / {P.pad_area:.1f} mm2 = {q:.3f} g/mm2{' (mass estimate)' if 'mass' in P.est else ''}"
            if q > lim['fail_g_per_mm2']:
                (wl if 'mass' in P.est else fl).append(msg)
            elif q > lim['warn_g_per_mm2']:
                wl.append(msg)
        self.add(Rep, 'side: mass per pad area, second-reflow side', 'FAIL' if fl else ('WARN' if wl else 'PASS'),
                 f'worst {worst:.3f} g/mm2', f"<= {lim['warn_g_per_mm2']} warn / {lim['fail_g_per_mm2']} fail",
                 f'{first} side', 'place.side.mass_per_area', detail=fl + wl)
        # mirrored leadless / BGA opposite BGA
        top = [P for P in parts if P.side == 'F']
        mf, mw = [], []
        for A in top:
            for B in bottom:
                if _bb_gap(A.bb, B.bb) >= 0:
                    continue
                if A.cls == 'bga' and B.cls == 'bga':
                    mf.append(f'{A.ref} / {B.ref}: BGA opposite BGA')
                elif A.cls in LEADLESS and B.cls in LEADLESS:
                    mw.append(f'{A.ref} / {B.ref}: leadless parts mirrored')
        self.add(Rep, 'side: mirrored BGA / leadless parts', 'FAIL' if mf else ('WARN' if mw else 'PASS'),
                 f'{len(mf) + len(mw)}', '0', 'top vs bottom', source=R.by_id['PL-SIDE-7']['id'] + ' ' +
                 R.by_id['PL-SIDE-7']['source'], detail=mf + mw)
        # under top BGAs / heat-sinked or hot parts
        ub = R.v('place.side.under_bga')
        uf, uw = [], []
        hot_w = R.v('place.therm.hot_w')
        for A in top:
            hot = A.heatsink or A.power >= hot_w
            if A.cls != 'bga' and not hot:
                continue
            for B in bottom:
                if _bb_gap(A.bb, B.bb) >= 0 or self.court_gap(A, B) > 0:
                    continue
                sizes = ('01005', '0201', '0402', '0603', '0805', '1206', '1210')
                bs = next((k for k in sizes if f'_{k}_' in B.fp['lib']), None)
                too_big = bs is not None and sizes.index(bs) > sizes.index(ub['max_chip'])
                if A.cls == 'bga' and (B.cls not in ub['classes'] or too_big):
                    uf.append(f'{B.ref} ({B.cls}{" " + bs if bs else ""}) under BGA {A.ref}')
                elif hot:
                    uw.append(f"{B.ref} under {'heat-sinked' if A.heatsink else f'hot ({A.power:g} W)'} {A.ref}")
        self.add(Rep, 'side: parts under top BGAs / hot parts', 'FAIL' if uf else ('WARN' if uw else 'PASS'),
                 f'{len(uf) + len(uw)}', 'small passives only under a BGA', 'bottom parts', 'place.side.under_bga',
                 detail=uf + uw)

    # ---- spacing
    def check_space(self, Rep):
        R = self.R
        parts = self.real()
        pairs = []
        for i, A in enumerate(parts):
            for B in parts[i + 1:]:
                if A.side != B.side and not (A.tht or B.tht):
                    continue
                if _bb_gap(A.bb, B.bb) > 3.5:
                    continue
                pairs.append((A, B, self.court_gap(A, B)))
        ov = [f'{A.ref} / {B.ref} ({A.side}{"" if A.side == B.side else "/" + B.side}): {g:+.2f} mm'
              for A, B, g in pairs if g < -1e-3 and A.side == B.side]
        self.add(Rep, 'space: courtyard overlap', 'FAIL' if ov else 'PASS', f'{len(ov)}', '0 (same side)',
                 'all parts', 'place.space.courtyard_overlap', detail=ov)
        # courtyard excess (library courtyards tighter than the rule)
        cy = R.v('place.space.courtyard')
        tight = []
        for P in parts:
            need = cy['bga'] if P.cls == 'bga' else (cy['conn'] if P.cls in ('connector', 'crystal', 'can') else
                                                      (cy['small'] if P.cls == 'chip_small' and P.pad_area < 0.6 else
                                                       cy['default']))
            m = min(P.pad_bb[0] - P.bb[0], P.pad_bb[1] - P.bb[1], P.bb[2] - P.pad_bb[2], P.bb[3] - P.pad_bb[3])
            if m < need - 0.02 and P.court_src == 'library':
                tight.append(f'{P.ref} ({P.cls}): {m:.2f} < {need}')
        self.add(Rep, 'space: courtyard excess (library)', 'WARN' if tight else 'PASS', f'{len(tight)} tight',
                 '0.25 / 0.15 / 0.5 / BGA 1.0', 'footprints', 'place.space.courtyard', detail=tight)
        # chip-chip spacing (DFA table, pad to pad)
        tab = R.v('place.space.chip_a')
        size = lambda P: next((k for k in ('0201', '0402', '0603', '0805', '1206') if k in P.fp['lib']), None)  # noqa
        cf = []
        for A, B, g in pairs:
            if A.side != B.side or A.cls != 'chip_small' or B.cls != 'chip_small':
                continue
            sa, sb = size(A), size(B)
            if not sa or not sb:
                continue
            need = max(tab[sa], tab[sb])
            dmin = min(poly_poly_dist((p['shape'] or p['shapes'][p['layers'][0]])['pts'],
                                      (p['shape'] or p['shapes'][p['layers'][0]])['r'],
                                      (q['shape'] or q['shapes'][q['layers'][0]])['pts'],
                                      (q['shape'] or q['shapes'][q['layers'][0]])['r'])
                       for p in A.pads for q in B.pads if p['layers'] and q['layers'])
            if dmin < need - 1e-3:
                cf.append(f'{A.ref}-{B.ref} ({sa}/{sb}): pads {dmin:.2f} < {need}')
        self.add(Rep, 'space: chip-to-chip (DFA table)', 'FAIL' if cf else 'PASS', f'{len(cf)}', 'DFA chip table',
                 'chip pairs', 'place.space.chip_a', detail=cf)
        # rework access
        rw = R.v('place.space.rework')
        rl = []
        for A, B, g in pairs:
            if A.side != B.side or A.tht or B.tht:
                continue
            h = max(A.height, B.height) * rw['height_factor']
            if 0 <= g < min(h, 2.0) and max(A.height, B.height) >= 3.0:
                rl.append(f'{A.ref}/{B.ref}: gap {g:.2f} < height {h:g}')
        self.add(Rep, 'space: rework access (tall neighbours)', 'WARN' if rl else 'PASS', f'{len(rl)}',
                 'body gap >= height (>= 3 mm parts)', 'SMD pairs', 'place.space.rework', detail=rl[:60])
        # holes
        h2h = R.v('place.space.pth_h2h')
        ph = R.v('place.space.pad_hole')
        holes = [(P.ref, p) for P in parts for p in P.pads if p['hole']]
        hl, sl = [], []
        for i, (ra, a) in enumerate(holes):
            for rb, b in holes[i + 1:]:
                if ra == rb:
                    continue
                d = poly_poly_dist(a['hole']['pts'], a['hole']['r'], b['hole']['pts'], b['hole']['r'])
                if d < h2h - 1e-3:
                    hl.append(f'{ra}.{a["num"]} / {rb}.{b["num"]}: {d:.2f}')
        for P in parts:
            for p in P.pads:
                if p['kind'] not in ('smd', 'conn') or not p['layers']:
                    continue
                s = p['shape'] or p['shapes'][p['layers'][0]]
                for rb, b in holes:
                    if rb == P.ref:
                        continue
                    if abs(b['pos'][0] - p['pos'][0]) > 4 or abs(b['pos'][1] - p['pos'][1]) > 4:
                        continue
                    d = poly_poly_dist(s['pts'], s['r'], b['hole']['pts'], b['hole']['r'])
                    if d < ph['hole'] - 1e-3:
                        sl.append(f'{P.ref}.{p["num"]} to {rb}.{b["num"]} hole: {d:.2f}')
        self.add(Rep, 'space: PTH hole to hole (other parts)', 'WARN' if hl else 'PASS', f'{len(hl)}', f'>= {h2h}',
                 'component holes', 'place.space.pth_h2h', detail=hl)
        self.add(Rep, 'space: SMD pad to hole wall', 'FAIL' if sl else 'PASS', f'{len(sl)}', f">= {ph['hole']}",
                 'SMD pads', 'place.space.pad_hole', detail=sl)

    # ---- edge
    def check_edge(self, Rep):
        R = self.R
        e = R.v('place.edge.part')
        lg = R.v('place.edge.large')
        jlc = R.v('place.edge.jlc_body')
        fl, wl, il, jl = [], [], [], []
        for P in self.real():
            d = self.edge_dist(P)
            large = P.area >= lg['area'] or P.height >= lg['height']
            if d < 0 or (P.connector and d < 0.05):
                (il if P.connector else fl).append(f'{P.ref} ({P.cls}) at / over the edge ({d:.2f})')
                continue
            need = e['hand'] if P.hand else (e['large'] if large else e['small'])
            if d < need - 1e-3:
                (fl if d < (e['hand'] if P.hand else e['small']) else wl).append(
                    f"{P.ref} ({'large' if large else 'small'}{', ' + P.side if P.side == 'B' else ''}): {d:.2f} < {need}")
            if (not self.board.get('rails')) and self.board.get('assembler', '').startswith('jlc') and d < jlc - 1e-3:
                jl.append(f'{P.ref}: {d:.2f}')
        self.add(Rep, 'edge: part to board edge', 'FAIL' if fl else ('WARN' if wl else 'PASS'), f'{len(fl)} / {len(wl)}',
                 f"large {e['large']} / small {e['small']} / hand {e['hand']}", 'courtyards', 'place.edge.part',
                 detail=fl + wl)
        self.add(Rep, 'edge: JLC body to edge without rails', 'WARN' if jl else 'PASS', f'{len(jl)}', f'>= {jlc}',
                 'parts (rails declared: %s)' % self.board.get('rails'), 'place.edge.jlc_body', detail=jl[:60])
        if il:
            self.add(Rep, 'edge: connectors at / over the edge (exempt)', 'INFO', f'{len(il)}', '', 'connectors',
                     source='PL-EDGE-4 ' + R.by_id['PL-EDGE-4']['source'], detail=il)

    # ---- fiducials
    def check_fid(self, Rep):
        R = self.R
        fids = [P for P in self.parts.values() if 'Fiducial' in P.fp['lib']]
        g = R.v('place.fid.geom')
        need = R.v('place.fid.global')
        fe = R.v('place.fid.edge')
        sides = sorted({P.side for P in self.real()})
        for sd in sides:
            fs = [P for P in fids if P.side == sd]
            pts = np.array([P.fp['pos'] for P in fs]) if fs else np.zeros((0, 2))
            colin = False
            if len(fs) >= 3:
                a = 0.0
                for i in range(len(fs)):
                    for j in range(i + 1, len(fs)):
                        for k in range(j + 1, len(fs)):
                            u, v = pts[j] - pts[i], pts[k] - pts[i]
                            a = max(a, abs(u[0] * v[1] - u[1] * v[0]) / 2)
                colin = a < 1.0
            st = 'PASS' if len(fs) >= need and not colin else ('WARN' if len(fs) >= 2 else 'FAIL')
            self.add(Rep, f'fiducials: global, side {sd}', st, f'{len(fs)}' + (' (collinear)' if colin else ''),
                     f'{need} non-collinear', f'side {sd}', 'place.fid.global', detail=[P.ref for P in fs])
        # keep-out and edge distance
        kl, el = [], []
        for F in fids:
            c = F.fp['pos']
            for P in self.parts.values():
                if P is F or P.side != F.side:
                    continue
                for p in P.pads:
                    if not p['layers']:
                        continue
                    s = p['shape'] or p['shapes'][p['layers'][0]]
                    if abs(p['pos'][0] - c[0]) > 4 or abs(p['pos'][1] - c[1]) > 4:
                        continue
                    d = poly_poly_dist([c], 0.0, s['pts'], s['r'])
                    if d < g['keepout'] / 2 - 1e-3:
                        kl.append(f'{F.ref}: {P.ref}.{p["num"]} at {d:.2f} < {g["keepout"] / 2}')
            d = min(float(geom.poly_region_dist(np.array([c[0]]), np.array([c[1]]), reg)[2][0]) for reg in self.outline)
            if d < fe['jlc'] - 1e-3:
                el.append(f'{F.ref}: {d:.2f} mm')
        self.add(Rep, 'fiducials: copper keep-out', 'WARN' if kl else 'PASS', f'{len(kl)}', f"{g['keepout']} mm dia",
                 'fiducials', 'place.fid.geom', detail=kl)
        self.add(Rep, 'fiducials: distance to edge', 'WARN' if el else 'PASS', f'{len(el)}', f">= {fe['jlc']} (JLC)",
                 'fiducials', 'place.fid.edge', detail=el)
        # local fiducials at fine pitch
        from .fanout import classify
        from . import rules as rm
        FR = rm.load('fanout')
        lp = R.v('place.fid.local_pitch')
        lf, li = [], []
        for P in self.real():
            if len(P.pads) < 8:
                continue
            part = classify(P.ref, P.pads, [], FR)
            if part.kind in ('bga', 'rows') and part.pitch:
                pitch = min([r['pitch'] for r in part.rows] or [part.pitch])
                if pitch > lp + 1e-6:
                    continue
                near = [F for F in fids if F.side == P.side and _bb_gap(F.bb, P.bb) < 5.0]
                if len(near) < 2:
                    (lf if pitch < lp - 1e-6 else li).append(f'{P.ref}: pitch {pitch} mm, {len(near)} local fiducials')
        self.add(Rep, 'fiducials: local at fine pitch', 'FAIL' if lf else ('INFO' if li else 'PASS'),
                 f'{len(lf)} (< {lp}) / {len(li)} (= {lp})', '2 diagonal', 'fine-pitch parts', 'place.fid.local_pitch',
                 detail=lf + li)

    # ---- orientation
    def check_orient(self, Rep):
        R = self.R
        step = R.v('place.orient.step')
        mx = R.v('place.orient.max_per_family')
        odd = [f"{P.ref}: {P.fp['rot']:g} deg" for P in self.real() if abs((P.fp['rot'] / step) - round(P.fp['rot'] / step)) > 1e-6]
        self.add(Rep, 'orient: rotation steps', 'WARN' if odd else 'PASS', f'{len(odd)}', f'multiples of {step:g} deg',
                 'all parts', 'place.orient.step', detail=odd)
        fam = defaultdict(list)
        for P in self.real():
            fam[(P.side, P.fp['lib'])].append(P)
        many = []
        for (sd, lib), ps in sorted(fam.items()):
            if len(ps) < 3:
                continue
            pol = bool(POLARISED_RE.match(ps[0].ref))
            rots = sorted({round(P.fp['rot'] % (360 if pol else 180), 1) for P in ps})
            if len(rots) > mx:
                many.append(f"{sd} {lib.split(':')[-1]} x{len(ps)}{' (polarised)' if pol else ''}: {rots}")
        self.add(Rep, 'orient: orientations per part family', 'WARN' if many else 'PASS', f'{len(many)} families',
                 f'<= {mx} per family and side', 'families of >= 3', 'place.orient.max_per_family', detail=many)

    # ---- decoupling
    def check_decap(self, Rep):
        R = self.R
        lim = R.v('place.decap.dist')
        caps = []
        for P in self.real():
            if not P.ref.startswith('C') or len([p for p in P.pads if p['layers']]) != 2:
                continue
            ks = sorted(self.kind(p['net']) for p in P.pads)
            if 'ground' in ks and 'power' in ks:
                pw = [p for p in P.pads if self.kind(p['net']) == 'power'][0]
                caps.append((P, pw, parse_value(P.fp['value'])))
        ics = [P for P in self.real() if P.cls in ('ic', 'bga', 'leadless') or
               (P.ref.startswith('U') and len(P.pads) >= 4 and not P.connector)]
        fl, wl, ol = [], [], []
        n = 0
        for U in ics:
            seen = set()
            for p in U.pads:
                if not p['layers'] or self.kind(p['net']) != 'power' or (p['net'], U.ref) in seen:
                    continue
                cands = [(c, pw, v) for (c, pw, v) in caps if pw['net'] == p['net'] and c.side == U.side or
                         (pw['net'] == p['net'] and c.side != U.side)]
                if not cands:
                    continue
                seen.add((p['net'], U.ref))
                n += 1
                s = p['shape'] or p['shapes'][p['layers'][0]]
                dl = []
                for (c, pw, v) in cands:
                    t = pw['shape'] or pw['shapes'][pw['layers'][0]]
                    dl.append((poly_poly_dist(s['pts'], s['r'], t['pts'], t['r']), c.ref, v))
                dl.sort()
                d0, cref, v0 = dl[0]
                tag = f"{U.ref}.{p['num']} ({self.nets[p['net']]['name']}): nearest {cref} at {d0:.2f} mm"
                if d0 > lim['fail']:
                    fl.append(tag)
                elif d0 > lim['warn']:
                    wl.append(tag)
                close = [x for x in dl if x[0] <= lim['fail'] and x[2]]
                if len(close) >= 2 and close[0][2] is not None and close[0][2] > min(x[2] for x in close) * 1.0001:
                    ol.append(f"{U.ref}.{p['num']}: nearest {close[0][1]} ({close[0][2]:.3g} F) is not the smallest "
                              f"(min {min(x[2] for x in close):.3g} F)")
        self.add(Rep, 'decap: cap distance to IC power pin', 'FAIL' if fl else ('WARN' if wl else 'PASS'),
                 f'{n} pin nets, {len(fl)} > {lim["fail"]} / {len(wl)} > {lim["warn"]}',
                 f"<= {lim['warn']} mm (fail > {lim['fail']})", 'IC power pins with caps on their net',
                 'place.decap.dist', detail=fl + wl)
        self.add(Rep, 'decap: smallest value nearest', 'WARN' if ol else 'PASS', f'{len(ol)}', 'smallest at the pin',
                 'pins with several caps', source='PL-DECAP-2 ' + R.by_id['PL-DECAP-2']['source'], detail=ol)

    # ---- thermal (analytic plate model; superposition)
    def plate(self):
        """Effective in-plane conductance k t (W/K) and loss h (W/m2K, both faces) of the board, and the spreading
        length lambda = sqrt(k t / h). Copper sheets from the physics stack-up (or 2 x 35 + 2 x 15 um), FR-4 0.3 W/mK."""
        st = ((self.d.get('physics') or {}).get('stackup') or {})
        tcu = [l.get('t_cu', 0.035) for l in st.get('layers', [])] or [0.035, 0.0152, 0.0152, 0.035]
        kt = 390.0 * sum(tcu) * 1e-3 + 0.3 * float(st.get('board_t', 1.6)) * 1e-3
        h = 2 * 12.0
        return kt, h, math.sqrt(kt / h)

    def check_therm(self, Rep):
        R = self.R
        hot_w = R.v('place.therm.hot_w')
        mu = R.v('place.therm.mutual')
        hot = [P for P in self.real() if P.power >= hot_w]
        sens = [P for P in self.real() if P.sensitive]
        if not hot:
            self.add(Rep, 'therm: hot-part spacing', 'INFO', 'no part >= %g W declared' % hot_w, '', 'parts',
                     'place.therm.hot_w')
            return
        from scipy.special import k0
        kt, h, lam = self.plate()

        def rise(P, r):
            a = max(1e-3, math.sqrt(P.area / math.pi)) * 1e-3
            rr = max(r * 1e-3, a)
            return P.power / (2 * math.pi * kt) * float(k0(rr / lam))
        ml, sl = [], []
        for A in hot:
            self_rise = rise(A, 0.0)
            contrib = sorted(((rise(B, math.dist(A.center, B.center)), B) for B in hot if B is not A),
                             key=lambda x: -x[0])
            tot = sum(c for c, B in contrib)
            if tot > mu['mutual_frac'] * self_rise:
                ml.append(f'{A.ref} ({A.power:g} W, own {self_rise:.1f} C): neighbours add {tot:.1f} C '
                          f'({tot / self_rise:.0%}), most from ' + ', '.join(f'{B.ref} {c:.1f} C'
                                                                              for c, B in contrib[:3]))
            for S in sens:
                d = math.dist(A.center, S.center)
                dt = rise(A, d)
                if dt > mu['sensitive_dt']:
                    sl.append(f'{A.ref} ({A.power:g} W) heats sensitive {S.ref} by {dt:.1f} C ({d:.1f} mm)')
        self.add(Rep, 'therm: mutual heating of hot parts', 'WARN' if ml else 'PASS', f'{len(ml)}',
                 f"neighbours < {mu['mutual_frac']:.0%} of own rise", f'{len(hot)} parts >= {hot_w} W (plate model, '
                 f'lambda {lam * 1e3:.0f} mm)', 'place.therm.mutual', detail=ml)
        self.add(Rep, 'therm: heat at sensitive parts', 'WARN' if sl else 'PASS', f'{len(sl)}',
                 f"< {mu['sensitive_dt']} C", f'{len(sens)} sensitive parts', 'place.therm.mutual', detail=sl)

    # ---- grouping
    def check_group(self, Rep):
        R = self.R
        dmax = R.v('place.group.support_dist')
        owner = defaultdict(set)    # net -> ICs
        ics = {P.ref: P for P in self.real() if (P.ref.startswith('U') or P.cls in ('ic', 'bga', 'leadless'))}
        for P in ics.values():
            for p in P.pads:
                if p['net'] > 0 and self.kind(p['net']) not in ('ground', 'power'):
                    owner[p['net']].add(P.ref)
        far = []
        n = 0
        for P in self.real():
            if P.ref in ics or len(P.pads) != 2 or P.cls not in ('chip_small', 'discrete_small'):
                continue
            us = set()
            for p in P.pads:
                if p['net'] > 0 and self.kind(p['net']) not in ('ground', 'power'):
                    us |= owner.get(p['net'], set())
            if len(us) != 1:
                continue
            U = ics[next(iter(us))]
            n += 1
            g = self.court_gap(P, U) if P.side == U.side else _bb_gap(P.bb, U.bb)
            if g > dmax:
                far.append(f'{P.ref} -> {U.ref}: {g:.1f} mm')
        self.add(Rep, 'group: support parts near their IC', 'WARN' if far else 'PASS', f'{len(far)} of {n}',
                 f'<= {dmax} mm', 'passives tied to one IC', 'place.group.support_dist', detail=far)
        flow = self.side.get('flow')
        if flow:
            ax = 0 if flow.get('axis', 'x') == 'x' else 1
            cs = []
            for gname in flow['groups']:
                ps = [P for P in self.real() if P.group == gname]
                if ps:
                    cs.append((gname, float(np.mean([P.center[ax] for P in ps]))))
            mono = all(a[1] <= b[1] for a, b in zip(cs, cs[1:])) or all(a[1] >= b[1] for a, b in zip(cs, cs[1:]))
            self.add(Rep, 'group: signal-flow order', 'PASS' if mono else 'WARN', ' -> '.join(f'{g}@{c:.0f}' for g, c in cs),
                     'monotone along the flow axis', 'declared groups', source='PL-GROUP-4 ' +
                     R.by_id['PL-GROUP-4']['source'])

    # ---- keep-outs
    def check_keep(self, Rep):
        zl = []
        for z in self.side.get('zones', []):
            poly = np.asarray(z['poly'], float)
            for P in self.real():
                if (z.get('side') and P.side != z['side']) or P.ref in z.get('except', ()):
                    continue
                c = np.vstack(P.court)
                inside = geom.inside_polygon(c[:, 0], c[:, 1], poly).any() or \
                    geom.inside_polygon(np.array([P.center[0]]), np.array([P.center[1]]), poly).any()
                if inside and P.height > z.get('max_h', 0.0) + 1e-6:
                    zl.append(f"{P.ref} ({P.height:g} mm{' est.' if 'height' in P.est else ''}) in {z['name']} "
                              f"(max {z.get('max_h', 0.0):g})")
        mk = self.board.get('mount_keepout_d')
        if mk:
            for M in self.parts.values():
                if 'MountingHole' not in M.fp['lib']:
                    continue
                c = M.fp['pos']
                for P in self.real():
                    if P is M:
                        continue
                    for cc in P.court:
                        if poly_poly_dist([c], 0.0, cc, 0.0) < mk / 2 - 1e-3 and \
                                not geom.inside_polygon(np.array([c[0]]), np.array([c[1]]), cc).any():
                            zl.append(f'{P.ref} within the {mk} mm screw keep-out of {M.ref}')
                            break
        self.add(Rep, 'keep: parts in keep-out / height zones', 'FAIL' if zl else 'PASS', f'{len(zl)}', '0',
                 f"{len(self.side.get('zones', []))} zones" + (f', mount keep-out {mk} mm' if mk else ''),
                 source='PL-KEEP-1 ' + self.R.by_id['PL-KEEP-1']['source'], detail=zl)


def check_placement(prob_d, Rep, sidecar=None, log=print):
    return Placement(prob_d, sidecar=sidecar, log=log).run(Rep)


def main():
    from .signoff import Report
    ap = argparse.ArgumentParser(description='Rules-driven PCB placement checker (courtyards, keepouts, decaps, DFM).')
    ap.add_argument('problem', help='input problem.json path (exported with --footprints)')
    ap.add_argument('--sidecar', help='optional placement sidecar JSON path (zones, heights, power, classes)')
    ap.add_argument('--md', help='write Markdown report to this path (defaults to stdout)')
    ap.add_argument('--json', help='write structured JSON report to this path')
    a = ap.parse_args()
    with open(a.problem) as f:
        d = json.load(f)
    if a.sidecar:
        with open(a.sidecar) as f:
            side = json.load(f)
    else:
        side = None
    Rep = Report()
    check_placement(d, Rep, side)
    md = Rep.markdown('gpuroute placement check', [f"Source: {d.get('source')}", f'Sidecar: {a.sidecar}'])
    if a.md:
        with open(a.md, 'w') as f:
            f.write(md)
    else:
        print(md)
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(dict(rows=Rep.rows, summary=Rep.summary()), f, indent=1)
    s = Rep.summary()
    print(f'placecheck: {s}', file=sys.stderr)
    return 1 if s.get('FAIL') else 0


if __name__ == '__main__':
    raise SystemExit(main())
