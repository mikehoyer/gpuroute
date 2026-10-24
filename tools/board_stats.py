#!/usr/bin/env python3
"""Routed copper statistics of a KiCad board: unlocked track length per layer, vias, segments (trogdor)."""
import sys
import pcbnew
for path in sys.argv[1:]:
    b = pcbnew.LoadBoard(path)
    L, n, v = {}, 0, 0
    for t in b.GetTracks():
        if t.IsLocked():
            continue
        if t.GetClass() == 'PCB_VIA':
            v += 1
        else:
            n += 1
            L[b.GetLayerName(t.GetLayer())] = L.get(b.GetLayerName(t.GetLayer()), 0) + t.GetLength() / 1e6
    print(f'{path}: {n} segments, {sum(L.values()):.0f} mm ({", ".join(f"{k} {x:.0f}" for k, x in sorted(L.items()))}), {v} vias')
