"""problem.json / solution.json access helpers: copper primitives per layer, nets, via spans, islands."""
import json
import os

import numpy as np

MAX_LAYERS = 24
MAX_VIA_TYPES = 16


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
        if len(self.layers) > MAX_LAYERS:
            raise ValueError(f'gpuroute supports at most {MAX_LAYERS} copper layers (got {len(self.layers)})')
        self.layer_names = [l['name'] for l in self.layers]
        self.layer_idx = {l['name']: i for i, l in enumerate(self.layers)}
        self.routable = [l['name'] for l in self.layers if l['routable']]
        self.rl_phys = [self.layer_idx[L] for L in self.routable]
        self.plane_phys_mask = sum(1 << i for i, l in enumerate(self.layers) if l['type'] == 'plane')
        self.nets = {n['id']: n for n in d['nets']}
        self.net_by_name = {n['name']: n for n in d['nets']}
        self.cmat = np.array(d['clearance']['matrix'], dtype=np.float64)
        # against pads (older problem files: one matrix for everything)
        self.cmat_pad = np.array(d['clearance'].get('matrix_pad', d['clearance']['matrix']), dtype=np.float64)
        self.rules = d['rules']
        self.via_types = self._normalize_via_types(d.get('via_types'))
        ph = d.get('physics') or {}
        dps = list(d.get('diff_pairs') or [])
        seen_dp = {tuple(sorted((dp.get('p', ''), dp.get('n', '')))) for dp in dps if isinstance(dp, dict) and dp.get('p') and dp.get('n')}
        for dp in (ph.get('diff_pairs') or ()):
            if not isinstance(dp, dict) or not (dp.get('p') and dp.get('n')):
                continue
            k_dp = tuple(sorted((dp['p'], dp['n'])))
            if k_dp not in seen_dp:
                seen_dp.add(k_dp)
                dps.append(dp)
        self.diff_pairs = dps
        sdps = list(d.get('series_diff_pairs') or [])
        seen_sdp = {(tuple(s.get('p_chain', ())), tuple(s.get('n_chain', ()))) for s in sdps if isinstance(s, dict)}
        for sdp in (ph.get('series_diff_pairs') or ()):
            if not isinstance(sdp, dict) or not (sdp.get('p_chain') and sdp.get('n_chain')):
                continue
            k_sdp = (tuple(sdp['p_chain']), tuple(sdp['n_chain']))
            if k_sdp not in seen_sdp:
                seen_sdp.add(k_sdp)
                sdps.append(sdp)
        self.series_diff_pairs = sdps
        buses = list(d.get('buses') or [])
        seen_bus = {tuple(b.get('nets', ())) for b in buses if isinstance(b, dict)}
        for b in (ph.get('buses') or ()):
            if not isinstance(b, dict) or not b.get('nets'):
                continue
            kb = tuple(b['nets'])
            if kb not in seen_bus:
                seen_bus.add(kb)
                buses.append(b)
        self.buses = buses
        self.length_groups = list(d.get('length_groups') or [])

    def span_bounds(self, span=None, layers=None):
        """Return (l_lo, l_hi) inclusive physical copper layer indices for a via's span or layer list."""
        nl = len(self.layer_names)
        if nl == 0:
            return 0, 0
        if span and len(span) >= 2 and span[0] in self.layer_idx and span[-1] in self.layer_idx:
            a, b = self.layer_idx[span[0]], self.layer_idx[span[-1]]
            return (a, b) if a <= b else (b, a)
        if layers:
            idxs = [self.layer_idx[L] for L in layers if L in self.layer_idx]
            if idxs:
                return min(idxs), max(idxs)
        return 0, nl - 1

    def via_layers(self, via):
        """List of physical copper layer names spanned by a via dict (from 'span' or 'layers')."""
        lo, hi = self.span_bounds(via.get('span'), via.get('layers'))
        return self.layer_names[lo:hi + 1]

    def via_phys_mask(self, via):
        lo, hi = self.span_bounds(via.get('span'), via.get('layers'))
        return sum(1 << p for p in range(lo, hi + 1))

    def _normalize_via_types(self, raw):
        nl = len(self.layer_names)
        if nl == 0:
            return []
        if not raw:
            raw = [dict(name='through', kind='through', span=[self.layer_names[0], self.layer_names[-1]],
                        diameter=None, drill=None, cost=1.0, allow_in_pad=False, allow_stacked=False)]
        if len(raw) > MAX_VIA_TYPES:
            raise ValueError(f'at most {MAX_VIA_TYPES} via_types supported (got {len(raw)})')
        out = []
        for idx, vt in enumerate(raw):
            lo, hi = self.span_bounds(vt.get('span'), vt.get('layers'))
            span = [self.layer_names[lo], self.layer_names[hi]]
            layers = self.layer_names[lo:hi + 1]
            phys_mask = sum(1 << p for p in range(lo, hi + 1))
            rl_mask = sum(1 << li for li, p in enumerate(self.rl_phys) if lo <= p <= hi)
            plane_mask = phys_mask & self.plane_phys_mask
            kind = vt.get('kind')
            if not kind:
                if lo == 0 and hi == nl - 1:
                    kind = 'through'
                elif (hi - lo == 1) and (lo == 0 or hi == nl - 1):
                    kind = 'microvia'
                elif lo == 0 or hi == nl - 1:
                    kind = 'blind'
                else:
                    kind = 'buried'
            allow_in_pad = bool(vt['allow_in_pad']) if 'allow_in_pad' in vt else (kind == 'microvia')
            allow_stacked = bool(vt.get('allow_stacked', False))
            diam = float(vt['diameter']) if vt.get('diameter') is not None else None
            drill = float(vt['drill']) if vt.get('drill') is not None else None
            out.append(dict(
                id=idx,
                name=str(vt.get('name') or f'{kind}_{span[0]}_{span[1]}'),
                kind=kind,
                span=span,
                l_lo=lo,
                l_hi=hi,
                layers=layers,
                phys_mask=phys_mask,
                rl_mask=rl_mask,
                plane_mask=plane_mask,
                diameter=diam,
                drill=drill,
                cost=float(vt.get('cost', 1.0)),
                allow_in_pad=allow_in_pad,
                allow_stacked=allow_stacked,
                stagger_min=float(vt.get('stagger_min', 0.0)),
            ))
        return out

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
            if layer in self.via_layers(v):
                out.append(dict(kind='via', net=v['net'], pts=[v['pos']], r=v['diameter'] / 2, src=k, lc=0.0))
        for k, g in enumerate(self.d.get('graphics', [])):
            if g['layer'] == layer:
                rec = dict(kind='graphic', net=g['net'], pts=g['polygon']['outer'], r=g['r'], src=k, lc=0.0)
                if g.get('allow_nets'):
                    rec['allow_nets'] = list(g['allow_nets'])
                    rec['ref'] = g.get('ref')
                out.append(rec)
        return out

    def holes(self):
        """All drilled holes: dict(net, pts, r, plated, phys_mask, l_lo, l_hi, is_microvia). Pads and fixed vias."""
        nl = len(self.layer_names)
        full_mask = (1 << nl) - 1
        out = []
        for p in self.d['pads']:
            if p['hole']:
                out.append(dict(net=p['net'], pts=p['hole']['pts'], r=p['hole']['r'], plated=p['plated'],
                                lc=p['local_clearance'], kind='npth' if p['kind'] == 'npth' else 'pth',
                                phys_mask=full_mask, l_lo=0, l_hi=max(0, nl - 1), is_microvia=False))
        for v in self.d['vias']:
            lo, hi = self.span_bounds(v.get('span'), v.get('layers'))
            pm = sum(1 << i for i in range(lo, hi + 1))
            is_uv = v.get('via_type') == 'microvia'
            out.append(dict(net=v['net'], pts=[v['pos']], r=v['drill'] / 2, plated=True, lc=0.0, kind='via',
                            phys_mask=pm, l_lo=lo, l_hi=hi, is_microvia=is_uv))
        return out

    def baseline_pad_shorts(self):
        """Fast pre-route check detecting physically overlapping different-net fixed pads (baseline shorts).

        Uses per-layer X-sorted bbox sweep-and-prune followed by exact primitive distance (`poly_poly_dist`),
        returning a deterministic list of dicts: `{pad_a, net_a, pad_b, net_b, layers, pos, overlap_mm}`.
        """
        from . import geom
        from .model import poly_poly_dist

        by_layer = {}
        for idx, p in enumerate(self.d.get('pads') or ()):
            nid = int(p.get('net', 0) or 0)
            if nid <= 0:
                continue
            for L in (p.get('layers') or ()):
                sh = p.get('shape') or (p.get('shapes') or {}).get(L)
                if not sh or not sh.get('pts'):
                    continue
                pts = sh['pts']
                r = float(sh.get('r', 0.0))
                x0, y0, x1, y1 = geom.bbox(pts, r)
                by_layer.setdefault(L, []).append((x0, y0, x1, y1, idx, nid, pts, r, p))

        found = {}
        for L in sorted(by_layer):
            items = by_layer[L]
            items.sort(key=lambda t: (t[0], t[1], t[4]))
            n = len(items)
            for i in range(n):
                ax0, ay0, ax1, ay1, ia, na, pts_a, ra, pa = items[i]
                for j in range(i + 1, n):
                    bx0, by0, bx1, by1, ib, nb, pts_b, rb, pb = items[j]
                    if bx0 > ax1 + 1e-4:
                        break
                    if na == nb:
                        continue
                    if by1 < ay0 - 1e-4 or by0 > ay1 + 1e-4:
                        continue
                    d = float(poly_poly_dist(pts_a, ra, pts_b, rb))
                    if d <= 1e-6:
                        ov = (-d) if d < 0.0 else max(0.0, min(min(ax1, bx1) - max(ax0, bx0), min(ay1, by1) - max(ay0, by0)))
                        if ov <= 1e-4:
                            continue
                        la = f"{pa.get('ref', '?')}.{pa.get('num', '?')}"
                        lb = f"{pb.get('ref', '?')}.{pb.get('num', '?')}"
                        nma = self.nets[na]['name'] if na in self.nets else str(na)
                        nmb = self.nets[nb]['name'] if nb in self.nets else str(nb)
                        if (la, nma) <= (lb, nmb):
                            key = (la, nma, lb, nmb)
                        else:
                            key = (lb, nmb, la, nma)
                            pa, pb = pb, pa
                        mx = 0.5 * (float(pa['pos'][0]) + float(pb['pos'][0]))
                        my = 0.5 * (float(pa['pos'][1]) + float(pb['pos'][1]))
                        rec = found.get(key)
                        ov = round(ov, 4)
                        if rec is None:
                            found[key] = dict(
                                pad_a=key[0], net_a=key[1], pad_b=key[2], net_b=key[3],
                                layers=[L], pos=[round(mx, 3), round(my, 3)], overlap_mm=ov,
                            )
                        else:
                            if L not in rec['layers']:
                                rec['layers'].append(L)
                            if ov > rec['overlap_mm']:
                                rec['overlap_mm'] = ov
        return [found[k] for k in sorted(found)]


def load_solution(path):
    with open(path) as f:
        d = json.load(f)
    if d.get('format') != 'gpuroute-solution':
        raise ValueError('not a gpuroute solution file')
    return d
