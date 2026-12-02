"""problem.json / solution.json access helpers: copper primitives per layer, nets, islands."""
import json
import os

import numpy as np


class Problem:
    def __init__(self, path_or_dict):
        if isinstance(path_or_dict, (str, os.PathLike)):
            with open(path_or_dict) as f:
                d = json.load(f)
        else:
            d = path_or_dict
        if d.get('format') != 'gpuroute-problem':
            raise ValueError('not a gpuroute problem file')
        self.d = d
        self.layers = d['layers']
        self.layer_names = [l['name'] for l in self.layers]
        self.routable = [l['name'] for l in self.layers if l['routable']]
        self.nets = {n['id']: n for n in d['nets']}
        self.net_by_name = {n['name']: n for n in d['nets']}
        self.cmat = np.array(d['clearance']['matrix'], dtype=np.float64)
        # against pads (older problem files: one matrix for everything)
        self.cmat_pad = np.array(d['clearance'].get('matrix_pad', d['clearance']['matrix']), dtype=np.float64)
        self.rules = d['rules']

    def outline_bbox(self):
        if not self.d.get('outline'):
            raise ValueError('problem has no board outline')
        pts = np.concatenate([np.asarray(p['outer'], dtype=np.float64) for p in self.d['outline']])
        return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()

    def clearance(self, net_a, net_b):
        return float(self.cmat[self.nets[net_a]['cclass'], self.nets[net_b]['cclass']])

    def copper(self, layer):
        """Fixed copper on a layer: list of dict(kind, net, pts, r, src). Pads, tracks, vias, copper graphics."""
        out = []
        for k, p in enumerate(self.d['pads']):
            if layer in p['layers']:
                s = p['shape'] or p['shapes'][layer]
                out.append(dict(kind='pad', net=p['net'], pts=s['pts'], r=s['r'], src=k,
                                smd=p['kind'] in ('smd', 'conn'), lc=p['local_clearance']))
        for k, t in enumerate(self.d['tracks']):
            if t['layer'] == layer:
                out.append(dict(kind='track', net=t['net'], pts=[t['a'], t['b']], r=t['width'] / 2, src=k, lc=0.0))
        for k, v in enumerate(self.d['vias']):
            if layer in v['layers']:
                out.append(dict(kind='via', net=v['net'], pts=[v['pos']], r=v['diameter'] / 2, src=k, lc=0.0))
        for k, g in enumerate(self.d.get('graphics', [])):
            if g['layer'] == layer:
                out.append(dict(kind='graphic', net=g['net'], pts=g['polygon']['outer'], r=g['r'], src=k, lc=0.0))
        return out

    def holes(self):
        """All drilled holes: dict(net, pts, r, plated). Pads and fixed vias."""
        out = []
        for p in self.d['pads']:
            if p['hole']:
                out.append(dict(net=p['net'], pts=p['hole']['pts'], r=p['hole']['r'], plated=p['plated'],
                                lc=p['local_clearance'], kind='npth' if p['kind'] == 'npth' else 'pth'))
        for v in self.d['vias']:
            out.append(dict(net=v['net'], pts=[v['pos']], r=v['drill'] / 2, plated=True, lc=0.0, kind='via'))
        return out


def load_solution(path):
    with open(path) as f:
        d = json.load(f)
    if d.get('format') != 'gpuroute-solution':
        raise ValueError('not a gpuroute solution file')
    return d
