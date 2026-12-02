"""Exact distances from grid points to copper primitives (numpy only).

A primitive is (pts, r): the Minkowski sum of a point / segment / polygon with a disk of radius r.
dist(P, prim) = max(0, dist(P, polygon)) - r, i.e. <= 0 inside the copper. The polygon may be concave
(KiCad fallback shapes, rule areas, board outline); the inside test is even-odd.
"""
import numpy as np


def seg_dist(X, Y, ax, ay, bx, by):
    """Distance from points (X, Y) to segment a-b."""
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 <= 0:
        return np.hypot(X - ax, Y - ay)
    t = np.clip(((X - ax) * dx + (Y - ay) * dy) / L2, 0.0, 1.0)
    return np.hypot(X - (ax + t * dx), Y - (ay + t * dy))


def inside_polygon(X, Y, pts):
    """Even-odd point-in-polygon for an array of points."""
    pts = np.asarray(pts, dtype=np.float64)
    inside = np.zeros(np.broadcast(X, Y).shape, dtype=bool)
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        if y1 == y2:
            continue
        cond = (Y >= min(y1, y2)) & (Y < max(y1, y2))
        xc = x1 + (Y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cond & (X < xc)
    return inside


def boundary_dist(X, Y, pts, closed=True):
    pts = np.asarray(pts, dtype=np.float64)
    d = np.full(np.broadcast(X, Y).shape, np.inf)
    n = len(pts)
    if n == 1:
        return np.hypot(X - pts[0, 0], Y - pts[0, 1])
    m = n if closed and n > 2 else n - 1
    for i in range(m):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % n]
        d = np.minimum(d, seg_dist(X, Y, ax, ay, bx, by))
    return d


def prim_dist(X, Y, pts, r):
    """Signed distance from points to the primitive (pts, r): negative inside (depth below the surface)."""
    pts = np.asarray(pts, dtype=np.float64)
    d = boundary_dist(X, Y, pts)
    if len(pts) >= 3:
        d = np.where(inside_polygon(X, Y, pts), -d, d)
    return d - r


def poly_region_dist(X, Y, region):
    """Signed-free distance to a polygon-with-holes region {outer, holes}: 0 inside, else distance to boundary."""
    inside = inside_polygon(X, Y, region['outer'])
    d = boundary_dist(X, Y, region['outer'])
    for h in region.get('holes', []):
        inside &= ~inside_polygon(X, Y, h)
        d = np.minimum(d, boundary_dist(X, Y, h))
    return np.where(inside, 0.0, d), inside, d


def bbox(pts, r=0.0):
    pts = np.asarray(pts, dtype=np.float64)
    if pts.size == 0:
        raise ValueError('bbox requires at least one point')
    return pts[:, 0].min() - r, pts[:, 1].min() - r, pts[:, 0].max() + r, pts[:, 1].max() + r
