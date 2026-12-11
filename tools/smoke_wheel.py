#!/usr/bin/env python3
"""Cross-platform smoke test for prebuilt native CPU wheels (used by cibuildwheel)."""
import os
import gpuroute.core as core
from gpuroute import Model, Params, Problem, Router
from gpuroute.core import CpuCore


def main():
    p = core._find_prebuilt_cpu()
    assert p and os.path.isfile(p), f'prebuilt lib missing: {p}'
    assert core.cpu_lib().gr_version() == 1
    prob = Problem({
        'format': 'gpuroute-problem',
        'version': 1,
        'source': 'smoke',
        'layers': [{'name': 'F.Cu', 'id': 0, 'type': 'signal', 'routable': True}],
        'outline': [{'outer': [[0, 0], [10, 0], [10, 10], [0, 10]], 'holes': []}],
        'nets': [
            {'id': 0, 'name': '', 'netclass': 'Default', 'cclass': 0,
             'track_width': 0.2, 'via_diameter': 0.6, 'via_drill': 0.3, 'clearance': 0.2},
            {'id': 1, 'name': 'N1', 'netclass': 'Default', 'cclass': 0,
             'track_width': 0.2, 'via_diameter': 0.6, 'via_drill': 0.3, 'clearance': 0.2},
        ],
        'pads': [
            {'ref': 'R1', 'num': '1', 'net': 1, 'pos': [2.0, 5.0], 'kind': 'smd',
             'layers': ['F.Cu'], 'shape': {'pts': [[2.0, 5.0]], 'r': 0.3}, 'shapes': {},
             'hole': None, 'plated': False, 'local_clearance': 0.0, 'zone_conn': 1},
            {'ref': 'R2', 'num': '1', 'net': 1, 'pos': [8.0, 5.0], 'kind': 'smd',
             'layers': ['F.Cu'], 'shape': {'pts': [[8.0, 5.0]], 'r': 0.3}, 'shapes': {},
             'hole': None, 'plated': False, 'local_clearance': 0.0, 'zone_conn': 1},
        ],
        'tracks': [],
        'vias': [],
        'zones': [],
        'keepouts': [],
        'graphics': [],
        'clearance': {'signatures': [['Default', '']], 'matrix': [[0.2]], 'matrix_pad': [[0.2]]},
        'rules': {
            'min_track_width': 0.15, 'min_clearance': 0.15,
            'min_via_diameter': 0.5, 'min_via_drill': 0.25,
            'edge_clearance': 0.3, 'hole_clearance': 0.25, 'hole_to_hole': 0.25, 'dru': False,
        },
    })
    r = Router(Model(prob, 0.1), CpuCore(1), Params(max_iter=10, polish=1, clean=1), log=lambda s: None)
    assert r.run() and len(r.solution()['tracks']) >= 1
    print('PREBUILT CPU WHEEL OK:', p)


if __name__ == '__main__':
    main()
