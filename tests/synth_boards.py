"""SYNTHETIC test boards (hand-built problem dicts, not real designs) for the fanout and placement tests.

Every board: 4 layers SIG / GND / GND / SIG (owner's JLC04161H-7628 order), GND planes on In1 and In2 over the whole
board, one netclass (0.15 mm clearance, 0.15 mm track, 0.3 / 0.6 via), board rules as the carrier's .kicad_dru
(edge 0.3, hole clearance 0.25, hole to hole 0.25, min track 0.127).
"""
import math


def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


class Board:
    def __init__(self, w, h, min_track=0.127):
        self.w, self.h = w, h
        self.nets = [dict(id=0, name='', netclass='Default')]
        self.netid = {'': 0}
        self.pads = []
        self.min_track = min_track
        self.net('/GND')
        self.footprints = []

    def net(self, name):
        if name not in self.netid:
            self.netid[name] = len(self.nets)
            self.nets.append(dict(id=len(self.nets), name=name, netclass='Default'))
        return self.netid[name]

    def pad(self, ref, num, net, x, y, w, h, shape='rect', layer='F.Cu', kind='smd', r=None):
        nid = self.net(net) if isinstance(net, str) else net
        if shape == 'circle':
            s = dict(pts=[[round(x, 6), round(y, 6)]], r=round(w / 2, 6))
        elif shape == 'roundrect':
            rr = r if r is not None else 0.25 * min(w, h)
            s = dict(pts=rect(round(x - w / 2 + rr, 6), round(y - h / 2 + rr, 6), round(x + w / 2 - rr, 6),
                              round(y + h / 2 - rr, 6)), r=round(rr, 6))
        else:
            s = dict(pts=rect(round(x - w / 2, 6), round(y - h / 2, 6), round(x + w / 2, 6), round(y + h / 2, 6)),
                     r=0.0)
        self.pads.append(dict(ref=ref, num=str(num), net=nid, pos=[round(x, 6), round(y, 6)], layers=[layer], shape=s,
                              shapes=None, hole=None, plated=False, zone_conn=-1, spoke_angle=0.0, kind=kind,
                              local_clearance=0.0, mask_margin=0.05, fp_value=''))

    def problem(self):
        nets = []
        for n in self.nets:
            nets.append(dict(n, cclass=0, track_width=0.15, via_diameter=0.6, via_drill=0.3, clearance=0.15,
                             matched=False))
        layers = [dict(name='F.Cu', id=0, type='signal', routable=True),
                  dict(name='In1.Cu', id=1, type='plane', routable=False),
                  dict(name='In2.Cu', id=2, type='plane', routable=False),
                  dict(name='B.Cu', id=31, type='signal', routable=True)]
        plane = [dict(outer=rect(0.3, 0.3, self.w - 0.3, self.h - 0.3), holes=[])]
        zones = [dict(net=1, layers=[L], priority=0, clearance=0.2, min_width=0.2, thermal_gap=0.25, spoke_width=0.3,
                      thermal=True, outline=plane) for L in ('In1.Cu', 'In2.Cu')]
        d = dict(format='gpuroute-problem', version=1, source='synthetic', units='mm', layers=layers,
                 outline=[dict(outer=rect(0, 0, self.w, self.h), holes=[])],
                 rules=dict(min_track_width=self.min_track, edge_clearance=0.3, hole_clearance=0.25, hole_to_hole=0.25,
                            min_clearance=0.15, max_error=0.005, dru=None),
                 clearance=dict(signatures=[['Default', '']], matrix=[[0.15]], matrix_pad=[[0.15]], note='synthetic'),
                 netclasses=dict(Default=dict(name='Default', clearance=0.15, track_width=0.15, via_diameter=0.6,
                                              via_drill=0.3)),
                 nets=nets, pads=sorted(self.pads, key=lambda p: (p['ref'], p['num'], p['pos'])), tracks=[], vias=[],
                 zones=zones, keepouts=[], graphics=[])
        if self.footprints:
            d['footprints'] = self.footprints
        return d


def receivers(B, names, cx, cy, radius, ref='RX', size=0.6):
    """One destination pad per signal net on a circle around (cx, cy), in angular order of `names` (so a
    crossing-free escape exists when the names are given in the part's own angular order)."""
    n = len(names)
    for k, nm in enumerate(names):
        a = -math.pi + 2 * math.pi * (k + 0.5) / n      # names come sorted by atan2 (-pi .. pi]
        B.pad(ref, k + 1, nm, cx + radius * math.cos(a), cy + radius * math.sin(a), size, size)


def bga(B, ref, cx, cy, n, pitch, land, gnd_every=5, prefix='S'):
    """n x n BGA (full array) of circular NSMD lands; every gnd_every-th ball (and the centre 2 x 2) is GND, the
    rest signals named <prefix><row>_<col>. Returns the signal names in angular order about the centre."""
    sig = []
    for j in range(n):
        for i in range(n):
            x = cx + (i - (n - 1) / 2) * pitch
            y = cy + (j - (n - 1) / 2) * pitch
            k = j * n + i
            centre = abs(i - (n - 1) / 2) < 1 and abs(j - (n - 1) / 2) < 1
            nm = '/GND' if (k % gnd_every == 0 or centre) else f'/{prefix}{j}_{i}'
            B.pad(ref, f'{chr(65 + j)}{i + 1}', nm, x, y, land, land, shape='circle')
            if nm != '/GND':
                sig.append((math.atan2(y - cy, x - cx), nm))
    return [nm for a, nm in sorted(sig)]


def qfn(B, ref, cx, cy, n_side, pitch, pw, pl, body, ep, gnd_pins=(), prefix='Q'):
    """QFN: n_side pads per side (pw x pl, long axis across the side) with their outer ends at the body edge, and
    a square exposed pad (GND). Pins numbered counter-clockwise from the top of the left side."""
    names = []
    num = 1
    half = body / 2
    for side in range(4):
        for k in range(n_side):
            t = (k - (n_side - 1) / 2) * pitch
            if side == 0:      # left, top -> bottom
                x, y, w, h = cx - half + pl / 2, cy + t, pl, pw
            elif side == 1:    # bottom, left -> right
                x, y, w, h = cx + t, cy + half - pl / 2, pw, pl
            elif side == 2:    # right, bottom -> top
                x, y, w, h = cx + half - pl / 2, cy - t, pl, pw
            else:              # top, right -> left
                x, y, w, h = cx - t, cy - half + pl / 2, pw, pl
            nm = '/GND' if num in gnd_pins else f'/{prefix}{num}'
            B.pad(ref, num, nm, x, y, w, h, shape='roundrect', r=0.05)
            if nm != '/GND':
                names.append((math.atan2(y - cy, x - cx), nm))
            num += 1
    B.pad(ref, num, '/GND', cx, cy, ep, ep)
    return [nm for a, nm in sorted(names)]


def df40(B, ref, cx, cy, n=50, pitch=0.4, pw=0.2, pl=0.7, row_gap=3.08, gnd=None, prefix='C'):
    """Hirose DF40-style dual-row receptacle (CM4 carrier geometry: 0.2 x 0.7 mm pads at 0.4 mm, rows 3.08 mm apart,
    as on the adsb-receiver carrier's U2). Odd pins on the upper row, even on the lower. gnd(pin) -> bool."""
    gnd = gnd or (lambda p: p in (1, 2, 9, 10, 19, 20, 29, 30, 39, 40, 49, 50) or (p > 50 and (p - 51) % 10 in (0, 1)))
    names = {}
    for k in range(n):
        x = cx + (k - (n - 1) / 2) * pitch
        for row, y in ((0, cy - row_gap / 2), (1, cy + row_gap / 2)):
            pin = 2 * k + 1 + row
            nm = '/GND' if gnd(pin) else f'/{prefix}{pin}'
            B.pad(ref, pin, nm, x, y, pw, pl)
            names[pin] = (x, y, nm)
    return names


def footprint(B, ref, lib, x, y, w, h, side='F', rot=0.0, value='', tht=False, n_pth=0):
    """A footprints-section record (kicad/export.py --footprints) with a w x h courtyard centred on (x, y)."""
    B.footprints.append(dict(ref=ref, value=value, lib=lib, pos=[x, y], rot=rot, side=side, locked=False,
                             smd=not tht, tht=tht, board_only=False, no_pos=False, no_bom=False,
                             courtyard=[dict(outer=rect(x - w / 2, y - h / 2, x + w / 2, y + h / 2), holes=[])],
                             bbox=[x - w / 2, y - h / 2, x + w / 2, y + h / 2], n_pads=0, n_pth=n_pth, n_npth=0,
                             models=[]))
    B.footprints.sort(key=lambda f: f['ref'])


def chip(B, ref, size, x, y, n1, n2, side='F', rot=0.0, value=''):
    """Two-pad chip part (0402: pads 0.5 x 0.6 at +-0.5; 0603: 0.8 x 0.95 at +-0.775; 0805: 1.0 x 1.45 at +-0.95) and its
    footprint record (courtyard per IPC-7351B nominal)."""
    pw, ph, px, cw, ch = {'0402': (0.5, 0.6, 0.5, 1.86, 0.96), '0603': (0.8, 0.95, 0.775, 2.96, 1.46),
                          '0805': (1.0, 1.45, 0.95, 3.36, 1.96)}[size]
    layer = 'F.Cu' if side == 'F' else 'B.Cu'
    vert = rot % 180 == 90
    for num, sgn, net in ((1, -1, n1), (2, 1, n2)):
        if vert:
            B.pad(ref, num, net, x, y + sgn * px, ph, pw, layer=layer)
        else:
            B.pad(ref, num, net, x + sgn * px, y, pw, ph, layer=layer)
    lib = {'0402': 'C_0402_1005Metric', '0603': 'C_0603_1608Metric', '0805': 'C_0805_2012Metric'}[size]
    lib = ('Capacitor_SMD:' if ref.startswith('C') else 'Resistor_SMD:') + (lib if ref.startswith('C') else 'R' + lib[1:])
    footprint(B, ref, lib, x, y, ch if vert else cw, cw if vert else ch, side, rot, value)
