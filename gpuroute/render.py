#!/usr/bin/env python3
"""Render problem.json (+ optional solution.json) to PNG with numpy only (no PIL needed).

    python3 -m gpuroute.render problem.json out.png [--solution s.json] [--layer F.Cu --mono] [--px-per-mm 20]
        [--bbox x0 y0 x1 y1]

--mono --layer L draws only that layer's copper, black on white, for pixel comparison with a KiCad SVG export.
"""
import argparse
import struct
import zlib

import numpy as np

from . import geom
from .grid import Grid
from .problem import Problem, load_solution

COLORS = {'F.Cu': (200, 52, 52), 'B.Cu': (77, 127, 196), 'In1.Cu': (127, 200, 127), 'In2.Cu': (206, 125, 44)}


def write_png(path, rgb):
    h, w, _ = rgb.shape
    raw = b''.join(b'\x00' + rgb[y].astype(np.uint8).tobytes() for y in range(h))

    def chunk(t, data):
        c = struct.pack('>I', len(data)) + t + data
        return c + struct.pack('>I', zlib.crc32(t + data) & 0xffffffff)
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
    png += chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b'')
    open(path, 'wb').write(png)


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
            if layer in v.get('layers', prob.layer_names):
                stamp(m, grid, [v['pos']], v['diameter'] / 2)
    if holes:
        hm = np.zeros_like(m)
        for h in prob.holes():
            stamp(hm, grid, h['pts'], h['r'])
        if sol:
            for v in sol['vias']:
                stamp(hm, grid, [v['pos']], v['drill'] / 2)
        m &= ~hm
    return m


def render(prob, sol, ppm, layer=None, mono=False, box=None):
    x0, y0, x1, y1 = box or prob.outline_bbox()
    g = 1.0 / ppm
    grid = Grid(x0 + g / 2, y0 + g / 2, int(round((x1 - x0) * ppm)), int(round((y1 - y0) * ppm)), g)
    if mono:
        m = layer_mask(prob, grid, layer, sol)
        img = np.where(m[..., None], 0, 255).astype(np.uint8) * np.ones(3, dtype=np.uint8)
        return img, grid
    img = np.zeros((grid.ny, grid.nx, 3), dtype=np.float32) + 20
    order = [l for l in reversed(prob.layer_names)]
    for lay in order:
        if layer and lay != layer:
            continue
        if lay not in COLORS:
            continue
        m = layer_mask(prob, grid, lay, sol)
        a = 0.85 if lay in ('F.Cu', 'B.Cu') else 0.35
        img[m] = img[m] * (1 - a) + np.array(COLORS[lay]) * a
    X, Y = grid.coords(0, 0, grid.nx, grid.ny)
    for k in prob.d['keepouts']:
        for reg in k['outline']:
            inside = geom.inside_polygon(X, Y, reg['outer'])
            hatch = ((np.round(X * 4) + np.round(Y * 4)) % 3) == 0
            img[inside & hatch] = img[inside & hatch] * 0.4 + np.array([200, 200, 200]) * 0.6
    for reg in prob.d['outline']:
        d = geom.boundary_dist(X, Y, reg['outer'])
        img[d < 1.5 * g] = (230, 230, 0)
    return img.clip(0, 255).astype(np.uint8), grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('problem')
    ap.add_argument('out')
    ap.add_argument('--solution')
    ap.add_argument('--layer')
    ap.add_argument('--mono', action='store_true')
    ap.add_argument('--px-per-mm', type=float, default=20)
    ap.add_argument('--bbox', type=float, nargs=4)
    a = ap.parse_args()
    prob = Problem(a.problem)
    sol = load_solution(a.solution) if a.solution else None
    img, _ = render(prob, sol, a.px_per_mm, a.layer, a.mono, a.bbox)
    write_png(a.out, img)
    print(a.out, img.shape)


if __name__ == '__main__':
    main()
