#!/usr/bin/env python3
"""M0 check: compare the copper of one layer rendered from problem.json (+ solution.json) with a KiCad SVG export
rasterised by headless Chrome (trogdor; needs PIL).

    python3 tools/svg_compare.py problem.json kicad_F.Cu.png F.Cu --ppm 20 [--solution s.json] [--diff diff.png]

The SVG page origin is unknown (page-size-mode 2 = board area plus margins), so the offset is found by FFT
cross-correlation; then the pixel masks are compared. Reports IoU and the mismatched area in mm^2. Mismatch is
expected only along edges (anti-aliasing, at most ~1 px wide) unless something is missing or misplaced.
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpuroute import render  # noqa: E402
from gpuroute.problem import Problem, load_solution  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('problem')
    ap.add_argument('kicad_png')
    ap.add_argument('layer')
    ap.add_argument('--ppm', type=float, default=20)
    ap.add_argument('--solution')
    ap.add_argument('--diff')
    a = ap.parse_args()
    prob = Problem(a.problem)
    sol = load_solution(a.solution) if a.solution else None
    k = np.asarray(Image.open(a.kicad_png).convert('L'), dtype=np.float32) < 128
    x0, y0, x1, y1 = prob.outline_bbox()
    img, grid = render.render(prob, sol, a.ppm, a.layer, True, (x0 - 1, y0 - 1, x1 + 1, y1 + 1))
    m = img[..., 0] < 128
    H, W = max(k.shape[0], m.shape[0]), max(k.shape[1], m.shape[1])
    K = np.zeros((H, W), np.float32)
    K[:k.shape[0], :k.shape[1]] = k
    M = np.zeros((H, W), np.float32)
    M[:m.shape[0], :m.shape[1]] = m
    c = np.fft.irfft2(np.fft.rfft2(K) * np.conj(np.fft.rfft2(M)), s=(H, W))
    dy, dx = np.unravel_index(np.argmax(c), c.shape)
    Ms = np.roll(np.roll(M, dy, 0), dx, 1) > 0.5
    Kb = K > 0.5
    inter, union = (Ms & Kb).sum(), (Ms | Kb).sum()
    only_k, only_m = (Kb & ~Ms), (Ms & ~Kb)
    # erode-tolerant mismatch: pixels that differ and are not within 1 px of the other mask's edge
    def dil(x):
        y = x.copy()
        for sy in (-1, 0, 1):
            for sx in (-1, 0, 1):
                y |= np.roll(np.roll(x, sy, 0), sx, 1)
        return y
    hard_k = only_k & ~dil(Ms)
    hard_m = only_m & ~dil(Kb)
    px = 1.0 / a.ppm ** 2
    print(f'{a.layer}: offset ({dx}, {dy}) px; copper KiCad {Kb.sum() * px:.2f} mm2, problem {Ms.sum() * px:.2f} mm2, '
          f'IoU {inter / max(union, 1):.4f}; differing {only_k.sum() * px:.3f} / {only_m.sum() * px:.3f} mm2 '
          f'(KiCad-only / problem-only); beyond 1 px of an edge {hard_k.sum() * px:.3f} / {hard_m.sum() * px:.3f} mm2')
    if a.diff:
        rgb = np.full((H, W, 3), 255, np.uint8)
        rgb[Kb & Ms] = (150, 150, 150)
        rgb[only_k] = (220, 0, 0)
        rgb[only_m] = (0, 0, 220)
        Image.fromarray(rgb).save(a.diff)
    return 0 if hard_k.sum() * px < 0.05 and hard_m.sum() * px < 0.05 else 1


if __name__ == '__main__':
    sys.exit(main())
