#!/usr/bin/env python3
"""Before / after renders of the two carrier areas the PCB owner flagged (24 Oct 2026):
  bottom: around the GPS can SH1, the test-point row TP1-TP10, U3, U4, Q1 (B.Cu, seen from below: mirrored)
  top:    between the CM4's two DF40 connectors (F.Cu)

    python3 tools/render_areas.py problem.json before.json after.json out_prefix [--ppm 30] [--labels A B]

Writes <out_prefix>_bottom.png and <out_prefix>_top.png: before | after side by side, with a title strip.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpuroute.problem import Problem, load_solution  # noqa: E402
from gpuroute.render import side_view, write_png  # noqa: E402

AREAS = {'bottom': ('B', (158.0, 82.0, 198.0, 118.0)), 'top': ('F', (160.0, 80.0, 200.0, 120.0))}

# 5x7 bitmap font for the title strip (digits, upper case, a few marks)
FONT = {
    'A': '01110100011000111111100011000110001', 'B': '11110100011000111110100011000111110',
    'C': '01110100011000010000100001000101110', 'D': '11110100011000110001100011000111110',
    'E': '11111100001000011110100001000011111', 'F': '11111100001000011110100001000010000',
    'G': '01110100011000010111100011000101111', 'H': '10001100011000111111100011000110001',
    'I': '01110001000010000100001000010001110', 'J': '00111000100001000010000101001001100',
    'K': '10001100101010011000101001001010001', 'L': '10000100001000010000100001000011111',
    'M': '10001110111010110101100011000110001', 'N': '10001100011100110101100111000110001',
    'O': '01110100011000110001100011000101110', 'P': '11110100011000111110100001000010000',
    'Q': '01110100011000110001101011001001101', 'R': '11110100011000111110101001001010001',
    'S': '01111100001000001110000010000111110', 'T': '11111001000010000100001000010000100',
    'U': '10001100011000110001100011000101110', 'V': '10001100011000110001100010101000100',
    'W': '10001100011000110101101011010101010', 'X': '10001100010101000100010101000110001',
    'Y': '10001100010101000100001000010000100', 'Z': '11111000010001000100010001000011111',
    '0': '01110100011001110101110011000101110', '1': '00100011000010000100001000010001110',
    '2': '01110100010000100010001000100011111', '3': '11111000100010000010000011000101110',
    '4': '00010001100101010010111110001000010', '5': '11111100001111000001000011000101110',
    '6': '00110010001000011110100011000101110', '7': '11111000010001000100010000100001000',
    '8': '01110100011000101110100011000101110', '9': '01110100011000101111000010001001100',
    ' ': '0' * 35, '-': '00000000000000011111000000000000000', '.': '00000000000000000000000000110001100',
    '/': '00001000010001000100010001000010000', ':': '00000011000110000000011000110000000',
    '(': '00010001000100001000010000010000010', ')': '01000001000001000010000100010001000',
    '+': '00000001000010011111001000010000000', '=': '00000000001111100000111110000000000',
}


def text(img, x, y, s, scale=3, color=(235, 235, 235)):
    for ch in s.upper():
        bits = FONT.get(ch, FONT[' '])
        for r in range(7):
            for c in range(5):
                if bits[r * 5 + c] == '1':
                    img[y + r * scale:y + (r + 1) * scale, x + c * scale:x + (c + 1) * scale] = color
        x += 6 * scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('problem')
    ap.add_argument('before')
    ap.add_argument('after')
    ap.add_argument('out')
    ap.add_argument('--ppm', type=float, default=30)
    ap.add_argument('--labels', nargs=2, default=['BEFORE', 'AFTER'])
    a = ap.parse_args()
    prob = Problem(a.problem)
    sols = [load_solution(a.before), load_solution(a.after)]
    for name, (side, box) in AREAS.items():
        imgs = [side_view(prob, s, a.ppm, side, box)[0] for s in sols]
        h, w, _ = imgs[0].shape
        gap, head = 12, 36
        out = np.full((h + head, 2 * w + gap, 3), 40, np.uint8)
        for k, im in enumerate(imgs):
            out[head:, k * (w + gap):k * (w + gap) + w] = im
            text(out, k * (w + gap) + 8, 8, f'{a.labels[k]}  {name} ({side}.CU)')
        path = f'{a.out}_{name}.png'
        write_png(path, out)
        print(path, out.shape)


if __name__ == '__main__':
    main()
