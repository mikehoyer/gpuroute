"""Anti-aliased copper rasters for the physics sign-off (numpy only).

A Raster is a uniform cell grid (cell (i, j) centred at (x0 + i h, y0 + j h), arrays [j, i]). Shapes are drawn into
a supersampled boolean mask (ss x ss samples per cell) of a window, then reduced to per-cell area fractions:
- polygons with holes (zone fills, outlines): even-odd scanline with a parity difference array (exact per sample,
  any number of vertices, linear in samples + crossings);
- primitives (pts, r) = point / segment / convex polygon dilated by r (pads, tracks, vias): exact signed distance.
"""
import math

import numpy as np

from . import geom


class Raster:
    def __init__(self, x0, y0, nx, ny, h, ss=3):
        self.x0, self.y0, self.nx, self.ny, self.h, self.ss = x0, y0, nx, ny, h, ss

    @classmethod
    def around(cls, bbox, h, ss=3, pad=0.5):
        x0 = math.floor((bbox[0] - pad) / h) * h
        y0 = math.floor((bbox[1] - pad) / h) * h
        nx = int(math.ceil((bbox[2] + pad - x0) / h)) + 1
        ny = int(math.ceil((bbox[3] + pad - y0) / h)) + 1
        return cls(x0, y0, nx, ny, h, ss)

    # -------------------------------------------------------------- windows
    def window(self, xmin, ymin, xmax, ymax):
        h = self.h
        i0 = max(0, int(math.floor((xmin - self.x0) / h + 0.5)))
        j0 = max(0, int(math.floor((ymin - self.y0) / h + 0.5)))
        i1 = min(self.nx, int(math.ceil((xmax - self.x0) / h + 0.5)) + 1)
        j1 = min(self.ny, int(math.ceil((ymax - self.y0) / h + 0.5)) + 1)
        return i0, j0, max(i0, i1), max(j0, j1)

    def full(self):
        return 0, 0, self.nx, self.ny

    def blank(self, win):
        i0, j0, i1, j1 = win
        return np.zeros(((j1 - j0) * self.ss, (i1 - i0) * self.ss), bool)

    def sample_coords(self, win, sub=None):
        """x, y of the supersample columns / rows of a window (or of a sub-window inside it)."""
        i0, j0, i1, j1 = win
        h, s = self.h, self.ss
        xs = self.x0 + (np.arange((i1 - i0) * s) / s + i0 - 0.5 + 0.5 / s) * h
        ys = self.y0 + (np.arange((j1 - j0) * s) / s + j0 - 0.5 + 0.5 / s) * h
        return xs, ys

    def coverage(self, mask, win=None):
        s = self.ss
        H, W = mask.shape
        return mask.reshape(H // s, s, W // s, s).mean(axis=(1, 3)).astype(np.float32)

    def cell_xy(self, win):
        i0, j0, i1, j1 = win
        return np.meshgrid(self.x0 + np.arange(i0, i1) * self.h, self.y0 + np.arange(j0, j1) * self.h)

    # -------------------------------------------------------------- drawing
    def _sub(self, win, bb):
        """Sample index box of the bbox bb inside the window's sample array."""
        xs, ys = self.sample_coords(win)
        a0 = int(np.searchsorted(xs, bb[0], 'left'))
        a1 = int(np.searchsorted(xs, bb[2], 'right'))
        b0 = int(np.searchsorted(ys, bb[1], 'left'))
        b1 = int(np.searchsorted(ys, bb[3], 'right'))
        return a0, a1, b0, b1, xs, ys

    def add_prim(self, mask, win, pts, r, value=True):
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        bb = geom.bbox(pts, r)
        a0, a1, b0, b1, xs, ys = self._sub(win, bb)
        if a1 <= a0 or b1 <= b0:
            return
        X, Y = np.meshgrid(xs[a0:a1], ys[b0:b1])
        if len(pts) == 2:
            d = geom.seg_dist(X, Y, pts[0, 0], pts[0, 1], pts[1, 0], pts[1, 1]) - r
        else:
            d = geom.prim_dist(X, Y, pts, r)
        sub = mask[b0:b1, a0:a1]
        if value:
            sub |= d <= 0
        else:
            sub &= ~(d <= 0)

    def add_polys(self, mask, win, regions, value=True):
        """Even-odd fill of regions [{outer, holes}] (all rings of all regions together)."""
        rings = []
        for reg in regions:
            rings.append(np.asarray(reg['outer'], np.float64))
            rings += [np.asarray(h, np.float64) for h in reg.get('holes', [])]
        if not rings:
            return
        xs, ys = self.sample_coords(win)
        H, W = mask.shape
        par = np.zeros((H, W + 1), np.int32)
        dy_s = ys[1] - ys[0] if len(ys) > 1 else self.h
        dx_s = xs[1] - xs[0] if len(xs) > 1 else self.h
        for ring in rings:
            if len(ring) < 3:
                continue
            a = ring
            b = np.roll(ring, -1, axis=0)
            y1, y2 = a[:, 1], b[:, 1]
            keep = y1 != y2
            a, b, y1, y2 = a[keep], b[keep], y1[keep], y2[keep]
            lo, hi = np.minimum(y1, y2), np.maximum(y1, y2)
            # sample rows with lo <= y < hi
            r0 = np.clip(np.ceil((lo - ys[0]) / dy_s - 1e-12).astype(np.int64), 0, H)
            r1 = np.clip(np.ceil((hi - ys[0]) / dy_s - 1e-12).astype(np.int64), 0, H)
            cnt = r1 - r0
            m = cnt > 0
            if not m.any():
                continue
            a, b, r0, cnt = a[m], b[m], r0[m], cnt[m]
            e = np.repeat(np.arange(len(a)), cnt)
            rows = r0[e] + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
            yv = ys[rows]
            xa, ya, xb, yb = a[e, 0], a[e, 1], b[e, 0], b[e, 1]
            xc = xa + (yv - ya) * (xb - xa) / (yb - ya)
            # samples with x > xc are toggled (even-odd: inside = odd number of crossings left of the sample)
            k = np.clip(np.floor((xc - xs[0]) / dx_s).astype(np.int64) + 1, 0, W)
            np.add.at(par, (rows, k), 1)
        ins = (np.cumsum(par, axis=1)[:, :W] & 1).astype(bool)
        if value:
            mask |= ins
        else:
            mask &= ~ins
