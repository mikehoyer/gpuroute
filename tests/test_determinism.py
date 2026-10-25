#!/usr/bin/env python3
"""Determinism: the same board gives a byte-identical problem.json, and the same problem + parameters give a
byte-identical solution.json.

Regression (24 Oct 2026, adsb-receiver hw/carrier): every route_pcb.py invocation regenerates the board, and KiCad
gives every item a fresh random UUID and saves the item lists in an order that follows them. export.py wrote pads,
tracks, vias, zones and rule areas in board-list order, so the same board content gave a differently ordered
problem.json on every invocation; the router's island / net / job order follows those lists, so each invocation
routed a different problem (best-of-3 scores 3280 / 4283 / 9574, one run with I2C staircases).

    python3 tests/test_determinism.py [--board tests/carrier24/carrier.kicad_pcb] [--backend hip|cuda|cpu]
        [--no-route]

1. export twice under different PYTHONHASHSEEDs -> identical bytes
2. export the board with its top-level items shuffled and every UUID replaced (what a regeneration does) -> identical
3. route the problem twice (carrier settings of hw/carrier/tools/route_pcb.py; HIP when available) -> identical
   solution.json bytes (timings go to the .timing.json sidecar) and digest
"""
import argparse
import hashlib
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import uuid

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARRIER_ARGS = ('--param max_iter=200 --param hist_inc=2.0 --param pref=-,v --param wrong_way=1.3 --param diag_cost=1.6 '
                '--param pour_penalty=3.0 --pour-net /+5V --param via_cost=2.0 --param b45=0.8 --param b90=2.0 '
                '--param bexit=0.8 --param polish=1 --param polish_passes=3 --param polish_via_cost=10 '
                '--param polish_wchange=1.0 --param clean=1').split()


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def top_level_blocks(txt):
    """Split '(kicad_pcb ... )' into head, [top-level child s-expressions], tail (quote-aware)."""
    i = txt.index('(', 1)
    head, blocks, depth, start, q, k = txt[:i], [], 0, None, False, i
    while k < len(txt):
        c = txt[k]
        if q:
            if c == '\\':
                k += 1
            elif c == '"':
                q = False
        elif c == '"':
            q = True
        elif c == '(':
            if depth == 0:
                start = k
            depth += 1
        elif c == ')':
            if depth == 0:
                break                       # the closing paren of kicad_pcb
            depth -= 1
            if depth == 0:
                blocks.append(txt[start:k + 1])
        k += 1
    return head, blocks, txt[k:]


def scrambled(txt, seed):
    """The same board as a regeneration would save it: new random UUIDs, item blocks in another order (nets,
    layers, setup and the like keep their place: KiCad requires them first)."""
    rng = random.Random(seed)
    head, blocks, tail = top_level_blocks(txt)
    movable = ('(footprint', '(segment', '(via', '(arc', '(zone', '(gr_', '(group', '(dimension', '(target')
    fixed = [b for b in blocks if not b.startswith(movable)]
    mov = [b for b in blocks if b.startswith(movable)]
    rng.shuffle(mov)
    out = head + '\n  '.join(fixed + mov) + '\n' + tail
    ids = {}

    def new(m):
        return ids.setdefault(m.group(0), str(uuid.UUID(int=rng.getrandbits(128), version=4)))
    return re.sub(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', new, out)


def export(pcb, out, hashseed):
    env = dict(os.environ, PYTHONHASHSEED=str(hashseed))
    r = subprocess.run([sys.executable, os.path.join(HERE, 'kicad', 'export.py'), pcb, out], capture_output=True,
                       text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr


def route(prob, sol, backend):
    env = dict(os.environ)
    if backend == 'hip':
        env.setdefault('HIP_VISIBLE_DEVICES', '1')     # trogdor: GPU 1 (PCI 23:00); GPU 0 drives the desktop
    r = subprocess.run([sys.executable, '-m', 'gpuroute.route', prob, sol, '--backend', backend] + CARRIER_ARGS,
                       cwd=HERE, capture_output=True, text=True, env=env)
    assert r.returncode in (0, 1), r.stdout + r.stderr
    return r.stdout.strip().splitlines()[-1]


def have_hip():
    try:
        sys.path.insert(0, HERE)
        from gpuroute.gpu import find_hipcc
        find_hipcc()
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--board', default=os.path.join(HERE, 'tests', 'carrier24', 'carrier.kicad_pcb'))
    ap.add_argument('--backend', default=None)
    ap.add_argument('--no-route', action='store_true')
    a = ap.parse_args()
    base = os.path.splitext(a.board)[0]
    with tempfile.TemporaryDirectory() as d:
        # the board's own path goes into problem.json (source): every export runs on the same temporary path
        pcb = os.path.join(d, 'board.kicad_pcb')
        for ext in ('.kicad_pro', '.kicad_dru'):
            if os.path.exists(base + ext):
                shutil.copy(base + ext, os.path.join(d, 'board' + ext))
        orig = open(a.board).read()
        open(pcb, 'w').write(orig)
        p1, p2, p3 = (os.path.join(d, f'p{k}.json') for k in (1, 2, 3))
        export(pcb, p1, 0)
        export(pcb, p2, 4242)
        assert sha(p1) == sha(p2), 'export depends on PYTHONHASHSEED'
        print(f'export x2 (PYTHONHASHSEED 0 / 4242): identical, sha256 {sha(p1)[:16]}')
        s = scrambled(orig, 7)
        assert s != orig
        open(pcb, 'w').write(s)
        export(pcb, p3, 99)
        assert sha(p1) == sha(p3), 'export depends on item order / UUIDs'
        print(f'export of the scrambled board (new UUIDs, shuffled items): identical, sha256 {sha(p3)[:16]}')
        if a.no_route:
            print('test_determinism: PASS (export only)')
            return
        backend = a.backend or ('hip' if have_hip() else 'cpu')
        s1, s2 = os.path.join(d, 's1.json'), os.path.join(d, 's2.json')
        print(f'route 1 ({backend}):', route(p1, s1, backend))
        print(f'route 2 ({backend}):', route(p1, s2, backend))
        assert sha(s1) == sha(s2), 'routing the same problem twice gave different solutions'
        print(f'route x2: identical solution.json, sha256 {sha(s1)[:16]}')
    print('test_determinism: PASS')


if __name__ == '__main__':
    main()
