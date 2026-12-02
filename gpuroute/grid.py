"""Uniform routing grid. Grid point (i, j) = cell centre at (x0 + i*g, y0 + j*g); arrays are indexed [j, i]."""
import math

import numpy as np


class Grid:
    def __init__(self, x0, y0, nx, ny, g):
        self.x0, self.y0, self.nx, self.ny, self.g = x0, y0, nx, ny, g

    @classmethod
    def around(cls, xmin, ymin, xmax, ymax, g, pad=0.0):
        if g <= 0:
            raise ValueError(f'grid pitch g must be > 0 (got {g})')
        if xmax < xmin or ymax < ymin:
            raise ValueError(f'invalid bounding box: ({xmin}, {ymin})..({xmax}, {ymax})')
        x0 = math.floor((xmin - pad) / g) * g
        y0 = math.floor((ymin - pad) / g) * g
        nx = int(math.ceil((xmax + pad - x0) / g)) + 1
        ny = int(math.ceil((ymax + pad - y0) / g)) + 1
        return cls(x0, y0, nx, ny, g)

    def window(self, xmin, ymin, xmax, ymax):
        """Index box (i0, j0, i1, j1) clipped to the grid (half-open) covering the rectangle."""
        i0 = max(0, min(self.nx, int(math.floor((xmin - self.x0) / self.g))))
        j0 = max(0, min(self.ny, int(math.floor((ymin - self.y0) / self.g))))
        i1 = max(i0, min(self.nx, int(math.ceil((xmax - self.x0) / self.g)) + 1))
        j1 = max(j0, min(self.ny, int(math.ceil((ymax - self.y0) / self.g)) + 1))
        return i0, j0, i1, j1

    def coords(self, i0, j0, i1, j1):
        xs = self.x0 + np.arange(i0, i1) * self.g
        ys = self.y0 + np.arange(j0, j1) * self.g
        return np.meshgrid(xs, ys)

    def xy(self, i, j):
        return self.x0 + i * self.g, self.y0 + j * self.g

    def ij(self, x, y):
        return int(round((x - self.x0) / self.g)), int(round((y - self.y0) / self.g))
