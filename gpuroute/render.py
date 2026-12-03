#!/usr/bin/env python3
"""Render problem.json (+ optional solution.json) to PNG with numpy only (no PIL needed).

    python3 -m gpuroute.render problem.json out.png [--solution s.json] [--layer F.Cu --mono] [--px-per-mm 20]
        [--bbox x0 y0 x1 y1]

--mono --layer L draws only that layer's copper, black on white, for pixel comparison with a KiCad SVG export.
--side F|B: review view of one side (as seen from that side: B is mirrored left-right): that side's routed tracks
bright, its pads and fixed (pre-routed) copper in a lighter tint, the other side faint, vias as white rings.
"""
import argparse
import struct
import zlib

import numpy as np

from . import geom
from .grid import Grid
from .problem import Problem, load_solution

COLORS = {
    'F.Cu': (200, 52, 52),
    'B.Cu': (77, 127, 196),
    'In1.Cu': (127, 200, 127),
    'In2.Cu': (206, 125, 44),
    'In3.Cu': (184, 172, 64),
    'In4.Cu': (158, 102, 196),
    'In5.Cu': (64, 184, 184),
    'In6.Cu': (210, 120, 165),
    'In7.Cu': (112, 188, 92),
    'In8.Cu': (224, 152, 74),
    'In9.Cu': (118, 148, 224),
    'In10.Cu': (208, 98, 134),
    'In11.Cu': (88, 198, 152),
    'In12.Cu': (182, 148, 86),
    'In13.Cu': (146, 118, 212),
    'In14.Cu': (218, 184, 82),
    'In15.Cu': (76, 162, 196),
    'In16.Cu': (198, 114, 96),
    'In17.Cu': (138, 194, 112),
    'In18.Cu': (186, 118, 184),
    'In19.Cu': (96, 178, 172),
    'In20.Cu': (214, 142, 116),
    'In21.Cu': (142, 164, 218),
    'In22.Cu': (176, 184, 96),
}
_EXTRA_COLORS = ((120, 180, 90), (210, 150, 80), (140, 140, 210), (190, 110, 140))


def _layer_color(name, idx=0):
    return COLORS.get(name, _EXTRA_COLORS[idx % len(_EXTRA_COLORS)])


def write_png(path, rgb):
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = arr.shape
    rows = np.empty((h, w * 3 + 1), dtype=np.uint8)
    rows[:, 0] = 0
    rows[:, 1:] = arr.reshape(h, w * 3)
    raw = rows.tobytes()

    def chunk(t, data):
        c = struct.pack('>I', len(data)) + t + data
        return c + struct.pack('>I', zlib.crc32(t + data) & 0xffffffff)
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
    png += chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b'')
    with open(path, 'wb') as f:
        f.write(png)


def stamp(mask, grid, pts, r):
    x0, y0, x1, y1 = geom.bbox(pts, r + grid.g)
    i0, j0, i1, j1 = grid.window(x0, y0, x1, y1)
    if i0 >= i1 or j0 >= j1:
        return
    X, Y = grid.coords(i0, j0, i1, j1)
    mask[j0:j1, i0:i1] |= geom.prim_dist(X, Y, pts, r) <= 0


def layer_mask(prob, grid, layer, sol=None, holes=True):
    m = np.zeros((grid.ny, grid.nx), dtype=bool)
    for c in prob.copper(layer):
        stamp(m, grid, c['pts'], c['r'])
    if sol:
        for t in sol['tracks']:
            if t['layer'] == layer:
                stamp(m, grid, [t['a'], t['b']], t['width'] / 2)
        for v in sol['vias']:
            if layer in prob.via_layers(v):
                stamp(m, grid, [v['pos']], v['diameter'] / 2)
    if holes:
        hm = np.zeros_like(m)
        pidx = prob.layer_idx.get(layer)
        for h in prob.holes():
            if pidx is None or (h.get('phys_mask', ~0) & (1 << pidx)):
                stamp(hm, grid, h['pts'], h['r'])
        if sol:
            for v in sol['vias']:
                if layer in prob.via_layers(v):
                    stamp(hm, grid, [v['pos']], v['drill'] / 2)
        m &= ~hm
    return m


def _make_grid(prob, ppm, box):
    if ppm <= 0:
        raise ValueError(f'ppm must be > 0 (got {ppm})')
    x0, y0, x1, y1 = box or prob.outline_bbox()
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f'invalid render box: ({x0}, {y0})..({x1}, {y1})')
    g = 1.0 / ppm
    return Grid(x0 + g / 2, y0 + g / 2, max(1, int(round((x1 - x0) * ppm))), max(1, int(round((y1 - y0) * ppm))), g)


def _hatch_keepouts(img, grid, keepouts, layers=None, period=3, alpha=0.6):
    for k in keepouts:
        if layers is not None and not any(L in k['layers'] for L in layers):
            continue
        for reg in k['outline']:
            i0, j0, i1, j1 = grid.window(*geom.bbox(reg['outer']))
            if i1 <= i0 or j1 <= j0:
                continue
            X, Y = grid.coords(i0, j0, i1, j1)
            inside = geom.inside_polygon(X, Y, reg['outer'])
            for h in reg.get('holes', ()):
                inside &= ~geom.inside_polygon(X, Y, h)
            hatch = ((np.round(X * 4) + np.round(Y * 4)) % period) == 0
            m = inside & hatch
            sub = img[j0:j1, i0:i1]
            sub[m] = sub[m] * (1.0 - alpha) + np.array([200, 200, 200]) * alpha


def render(prob, sol, ppm, layer=None, mono=False, box=None):
    grid = _make_grid(prob, ppm, box)
    g = grid.g
    if mono:
        if not layer:
            raise ValueError('--mono requires --layer')
        m = layer_mask(prob, grid, layer, sol)
        img = np.where(m[..., None], 0, 255).astype(np.uint8) * np.ones(3, dtype=np.uint8)
        return img, grid
    img = np.zeros((grid.ny, grid.nx, 3), dtype=np.float32) + 20
    order = [l for l in reversed(prob.layer_names)]
    for idx, lay in enumerate(order):
        if layer and lay != layer:
            continue
        m = layer_mask(prob, grid, lay, sol)
        a = 0.85 if lay in ('F.Cu', 'B.Cu') else 0.45
        img[m] = img[m] * (1 - a) + np.array(_layer_color(lay, idx)) * a
    _hatch_keepouts(img, grid, prob.d['keepouts'], period=3, alpha=0.6)
    X, Y = grid.coords(0, 0, grid.nx, grid.ny)
    for reg in prob.d['outline']:
        d = geom.boundary_dist(X, Y, reg['outer'])
        img[d < 1.5 * g] = (230, 230, 0)
        for h in reg.get('holes', ()):
            dh = geom.boundary_dist(X, Y, h)
            img[dh < 1.5 * g] = (230, 230, 0)
    return img.clip(0, 255).astype(np.uint8), grid


def side_view(prob, sol, ppm, side, box=None):
    """Review render of one side: (rgb uint8, grid). Colours: routed tracks = layer colour, fixed copper (pads,
    pre-routes) lighter, other routing layer faint, vias white rings, rule areas hatched."""
    grid = _make_grid(prob, ppm, box)
    g = grid.g
    me = 'F.Cu' if side.upper().startswith('F') else 'B.Cu'
    other = 'B.Cu' if me == 'F.Cu' else 'F.Cu'
    img = np.zeros((grid.ny, grid.nx, 3), dtype=np.float32) + 18

    def masks(layer):
        fixed = np.zeros((grid.ny, grid.nx), bool)
        pads = np.zeros_like(fixed)
        for c in prob.copper(layer):
            stamp(pads if c['kind'] == 'pad' else fixed, grid, c['pts'], c['r'])
        routed = np.zeros_like(fixed)
        if sol:
            for t in sol['tracks']:
                if t['layer'] == layer:
                    stamp(routed, grid, [t['a'], t['b']], t['width'] / 2)
        return pads, fixed, routed

    pads, fixed, routed = masks(other)
    m = pads | fixed | routed
    img[m] = img[m] * 0.75 + np.array(COLORS.get(other, (120, 120, 180))) * 0.25
    pads, fixed, routed = masks(me)
    base = np.array(COLORS.get(me, (200, 80, 80)), np.float32)
    light = base * 0.45 + 255 * 0.55
    img[fixed] = img[fixed] * 0.15 + light * 0.85
    img[routed] = img[routed] * 0.1 + base * 0.9
    img[pads] = img[pads] * 0.1 + np.array((214, 180, 90)) * 0.9
    _hatch_keepouts(img, grid, prob.d['keepouts'], layers=(me, other), period=4, alpha=0.5)
    vias = [(v['pos'], v['diameter'] / 2, v['drill'] / 2) for v in prob.d['vias'] if me in prob.via_layers(v)]
    if sol:
        vias += [(v['pos'], v['diameter'] / 2, v['drill'] / 2) for v in sol['vias'] if me in prob.via_layers(v)]
    ring = np.zeros((grid.ny, grid.nx), bool)
    hole = np.zeros_like(ring)
    for pos, r, dr in vias:
        stamp(ring, grid, [pos], r)
        stamp(hole, grid, [pos], dr)
    img[ring] = (235, 235, 235)
    img[hole] = (30, 30, 30)
    hm = np.zeros_like(ring)
    for h in prob.holes():
        stamp(hm, grid, h['pts'], h['r'])
    img[hm] = (30, 30, 30)
    X, Y = grid.coords(0, 0, grid.nx, grid.ny)
    for reg in prob.d['outline']:
        d = geom.boundary_dist(X, Y, reg['outer'])
        img[d < 1.5 * g] = (230, 230, 0)
        for h in reg.get('holes', ()):
            dh = geom.boundary_dist(X, Y, h)
            img[dh < 1.5 * g] = (230, 230, 0)
    img = img.clip(0, 255).astype(np.uint8)
    if me == 'B.Cu':
        img = img[:, ::-1]
    return img, grid


def main():
    ap = argparse.ArgumentParser(description='Render a gpuroute problem.json (and optional solution.json) to PNG.')
    ap.add_argument('problem', help='input problem.json path')
    ap.add_argument('out', help='output PNG image path')
    ap.add_argument('--solution', help='optional routed solution.json path to overlay')
    ap.add_argument('--layer', help='render only a single copper layer (e.g. F.Cu, B.Cu, In1.Cu)')
    ap.add_argument('--mono', action='store_true', help='monochrome copper mask output')
    ap.add_argument('--px-per-mm', type=float, default=20, help='output resolution in pixels per mm (default: 20)')
    ap.add_argument('--bbox', type=float, nargs=4, metavar=('X0', 'Y0', 'X1', 'Y1'),
                    help='crop bounding box in mm')
    ap.add_argument('--side', choices=('F', 'B'),
                    help='render single-side assembly view (F = front, B = back mirrored)')
    a = ap.parse_args()
    prob = Problem(a.problem)
    sol = load_solution(a.solution) if a.solution else None
    if a.side:
        img, _ = side_view(prob, sol, a.px_per_mm, a.side, a.bbox)
    else:
        img, _ = render(prob, sol, a.px_per_mm, a.layer, a.mono, a.bbox)
    write_png(a.out, img)
    print(a.out, img.shape)


if __name__ == '__main__':
    main()
