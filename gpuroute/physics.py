"""Per-net physical constraints (problem.json `physics` section): format, defaults, inference, and the
preparation of a problem for routing (widths from current, impedance widths, crossstalk spacing).

See docs/physics-aware-routing.md for the requirement ids (C*, S*, T*, M*) and their sources.
"""
import copy
import fnmatch
import math
import re

from . import ipc

# owner's standing stack-up: JLCPCB JLC04161H-7628 (pcb-design-guides section 0.2)
DEFAULT_STACKUP = dict(
    source='default JLC04161H-7628 (owner)', board_t=1.6, plating_um=20.0,
    layers=[dict(name='F.Cu', t_cu=0.035), dict(name='In1.Cu', t_cu=0.0152), dict(name='In2.Cu', t_cu=0.0152),
            dict(name='B.Cu', t_cu=0.035)],
    dielectrics=[dict(above='F.Cu', below='In1.Cu', h=0.2104, er=4.4),
                 dict(above='In1.Cu', below='In2.Cu', h=1.065, er=4.6),
                 dict(above='In2.Cu', below='B.Cu', h=0.2104, er=4.4)],
    mask=dict(t=0.015, er=3.8))

DEFAULTS = dict(
    max_dt_c=10.0,          # C1: high-reliability rise (HP p.11)
    current_derate=1.2,     # C3: 20-30 % (HP p.8)
    inner_worst=False,      # C2: IPC-2152 inner ~= outer
    neck_max_mm=1.0,        # C5: [unsourced] neck length at a pad
    neck_far_cost=20.0,     # router: extra cost per mm of neck beyond neck_max_mm (current nets)
    via_dt_c=20.0,          # C6: via rating rise (1 A per 0.3 mm via, VIA p.40 [derived])
    via_min_hc=4,           # C6: >= 4 vias per high-current transition (HP p.70)
    via_hc_a=1.0,           # C6: what counts as high current [unsourced]
    max_drop_pct=2.0,       # C7 (HP p.14)
    warn_drop_pct=1.0,
    ambient_c=25.0,         # T: worst-case ambient (sidecar should set the enclosure's)
    tg_c=170.0,             # owner: high-Tg FR-4
    tg_margin_c=25.0,       # T3: board <= Tg - 20..25 C (HP p.11, p.21-22)
    h_conv=10.0,            # W/m^2K natural convection, each side [unsourced: textbook still-air value]
    fast_rise_ns=None,      # S1: nets with rise_ns <= this count as fast (None: only kind='fast')
    ref_margin_w=3.0,       # S6: plane >= 3W beyond each side (HS p.35; CI p.33)
    ref_cost=4.0,           # router: extra cost per mm over a thin plane margin (fast/diff/rf)
    ref_void_cost=30.0,     # ... over no reference plane
    sw_keep_w=3.0,          # S9: sensitive copper >= 3W of the switch-node width (HP p.70-71)
    sw_cost=6.0,
    xtalk_edge_w=0.0,       # S4: single-ended fast nets, hard edge gap >= x W to other signals (CI p.31; SI p.16: 2W);
                            # opt-in: as a hard rule over the whole board it stopped the carrier's negotiation
                            # converging (PPS through the DF40 field); the sign-off checks 2W either way
    xtalk_check_w=2.0,      # sign-off: parallel-run check distance for fast single-ended nets (2W edge gap)
    pair_keep_mm=0.76,      # S4: pairs to any other signal (HS p.34, p.89)
    pair_keep_cost=3.0,     # router: soft cost inside pair_keep_mm of fixed pair / RF copper
    return_via_gap=0.5,     # S7: GND via pad edge within 0.5 mm (VIA p.51)
    return_via_max=1.0,     # ... 1.0 mm absolute
    return_via_scope='signal',   # 'signal' = every signal via that changes reference; 'fast' = fast/diff/rf only
    skew_mm=0.127,          # S5 (SI p.19; HS p.42)
    min_track=0.15,         # M1 (CT p.7, p.15; DFM p.51)
    min_track_floor=0.127,
    min_space=0.15,
    min_space_floor=0.127,
    via_ring=0.15,          # M2 owner 0.3/0.6
    pth_ring=0.25,          # DFM 9.2 (THT ring >= 0.25)
    hole_cu=0.25, hole_cu_floor=0.20,      # M3
    hole_hole=0.25, hole_hole_floor=0.20,
    edge_outer=0.30, edge_inner=0.40, edge_pour=0.50,   # M4
    mask_margin=0.05, mask_dam=0.10,       # M7
    balance_warn_pts=25.0,  # M9 [unsourced]
    cap_switch_mm=5.0,      # C9 (HP p.46)
    hot_min_w=0.5,          # T1: parts dissipating >= this keep their spreading copper (router)
    hot_keep_mm=3.0,        # ... other nets pay hot_cost within this distance of the part's pads [unsourced radius;
    hot_cost=3.0,           #     HP p.49: hot pads into large pours, HP p.56: spread heat in solid copper]
)

KINDS = ('power', 'ground', 'switch', 'rf', 'diff', 'fast', 'signal')
SENSITIVE = ('signal', 'fast', 'rf', 'diff')
CONTROLLED = ('rf', 'diff')


def default_stackup(layer_names):
    """The owner's default stack, mapped onto the board's copper layer names (2-layer: F/B 35 um over 1.5 mm)."""
    st = copy.deepcopy(DEFAULT_STACKUP)
    if len(layer_names) == 4:
        st['layers'] = [dict(name=n, t_cu=t['t_cu']) for n, t in zip(layer_names, DEFAULT_STACKUP['layers'])]
        for d, (a, b) in zip(st['dielectrics'], zip(layer_names, layer_names[1:])):
            d['above'], d['below'] = a, b
        return st
    n = len(layer_names)
    st['source'] = f'default {n}-layer FR-4 1.6 mm (assumed)'
    st['layers'] = [dict(name=l, t_cu=0.035 if k in (0, n - 1) else 0.0152) for k, l in enumerate(layer_names)]
    h = 1.5 / max(n - 1, 1)
    st['dielectrics'] = [dict(above=a, below=b, h=h, er=4.5) for a, b in zip(layer_names, layer_names[1:])]
    return st


def _voltage_from_name(name):
    s = name.lstrip('/').upper()
    m = re.match(r'^\+?(\d+)V(\d+)?', s)
    if m:
        return float(m.group(1) + ('.' + m.group(2) if m.group(2) else ''))
    m = re.match(r'^\+?(\d+(?:\.\d+)?)V', s)
    return float(m.group(1)) if m else None


def infer(prob_d):
    """Inferred per-net attributes from names, netclasses and planes (never currents). {name: dict}."""
    out = {}
    plane_layers = {l['name'] for l in prob_d['layers'] if l['type'] == 'plane'}
    plane_nets = {z['net'] for z in prob_d['zones'] if set(z['layers']) & plane_layers}
    names = {n['name'] for n in prob_d['nets']}
    for n in prob_d['nets']:
        name, nc = n['name'], n.get('netclass', 'Default')
        if not name or n['id'] == 0:
            continue
        base = name.lstrip('/').upper()
        d = {}
        m = re.match(r'^(DIFF|LINE|USB|ETH|LVDS)?(\d+)$', nc.upper())
        if re.match(r'^(D?GND|AGND|PGND|GND\w*|VSS)$', base) and (n['id'] in plane_nets or base.startswith('GND')):
            d['kind'] = 'ground'
        elif nc.upper().startswith('RF'):
            d['kind'] = 'rf'
            z = re.findall(r'\d+', nc)
            if z:
                d['z0'] = float(z[0])
        elif m and m.group(1):
            d['kind'] = 'diff'
            d['zdiff'] = float(m.group(2))
            for a, b in (('_P', '_N'), ('_N', '_P'), ('+', '-'), ('-', '+')):
                if name.endswith(a) and name[:-len(a)] + b in names:
                    d['pair'] = name[:-len(a)] + b
                    d['skew_group'] = name[:-len(a)]
        elif nc.lower() == 'switch':
            d['kind'] = 'switch'
        elif nc.lower() in ('power', 'poe', 'pwr') or base.startswith(('+', 'VBUS', 'VIN', 'VCC', 'VDD')):
            d['kind'] = 'power'
        else:
            d['kind'] = 'signal'
        v = _voltage_from_name(name)
        if v is not None and d['kind'] == 'power':
            d['voltage_v'] = v
        d['src'] = 'inferred'
        out[name] = d
    return out


def merge(prob_d, sidecar=None, stackup=None):
    """Build the physics section: inferred < sidecar (net keys may be fnmatch patterns, applied in file order)."""
    ph = dict(version=1, stackup=stackup or default_stackup([l['name'] for l in prob_d['layers']]),
              defaults={}, nets=infer(prob_d), parts={}, loops=[])
    if sidecar:
        if 'stackup' in sidecar:
            ph['stackup'] = sidecar['stackup']
        ph['defaults'].update(sidecar.get('defaults', {}))
        names = [n['name'] for n in prob_d['nets'] if n['name']]
        for key, val in sidecar.get('nets', {}).items():
            hits = [nm for nm in names if fnmatch.fnmatchcase(nm, key)] if any(c in key for c in '*?[') else \
                ([key] if key in names else [])
            for nm in hits:
                d = ph['nets'].setdefault(nm, {})
                d.update(copy.deepcopy(val))
                d['src'] = 'sidecar'
        ph['parts'] = copy.deepcopy(sidecar.get('parts', {}))
        ph['loops'] = copy.deepcopy(sidecar.get('loops', []))
        for k in ('notes', 'via_pad_exempt'):
            if k in sidecar:
                ph[k] = sidecar[k]
    return ph


class Physics:
    """Resolved view of a problem's physics section."""

    def __init__(self, prob_d):
        ph = prob_d.get('physics') or merge(prob_d)
        self.d = ph
        self.defaults = dict(DEFAULTS)
        self.defaults.update(ph.get('defaults', {}))
        self.stackup = ph.get('stackup') or default_stackup([l['name'] for l in prob_d['layers']])
        self.nets_by_name = {n['name']: n for n in prob_d['nets']}
        self.nets_by_id = {n['id']: n for n in prob_d['nets']}
        self.t_cu = {l['name']: l['t_cu'] for l in self.stackup['layers']}
        self.layer_order = [l['name'] for l in self.stackup['layers']]
        self.layer_type = {l['name']: l['type'] for l in prob_d['layers']}
        self.parts = ph.get('parts', {})
        self.loops = ph.get('loops', [])

    def net(self, name_or_id):
        name = self.nets_by_id[name_or_id]['name'] if isinstance(name_or_id, int) else name_or_id
        d = dict(kind='signal')
        d.update(self.d.get('nets', {}).get(name, {}))
        return d

    def kind(self, net):
        d = self.net(net)
        k = d.get('kind', 'signal')
        fr = self.defaults.get('fast_rise_ns')
        if k == 'signal' and fr and d.get('rise_ns') and d['rise_ns'] <= fr:
            return 'fast'
        return k

    def current(self, net):
        """Design current (A) = annotated current x derate, or 0."""
        d = self.net(net)
        i = d.get('current_a') or 0.0
        return float(i) * float(d.get('derate', self.defaults['current_derate']))

    def dt(self, net):
        return float(self.net(net).get('max_dt_c', self.defaults['max_dt_c']))

    def is_inner(self, layer):
        return layer not in (self.layer_order[0], self.layer_order[-1])

    def width_req(self, net, layer):
        """C2: minimum width (mm) of a trace of `net` on `layer` for its design current (0 = no requirement)."""
        i = self.current(net)
        if i <= 0:
            return 0.0
        return ipc.width_for_current(i, self.dt(net), self.t_cu.get(layer, 0.035), inner=self.is_inner(layer),
                                     inner_worst=bool(self.defaults['inner_worst']))

    def via_amp(self, drill):
        return ipc.via_current(drill, self.stackup.get('plating_um', 20.0), self.defaults['via_dt_c'])

    def vias_needed(self, net, drill):
        D = self.defaults
        return ipc.vias_needed(self.current(net), drill, self.stackup.get('plating_um', 20.0), D['via_dt_c'],
                               int(D['via_min_hc']), float(D['via_hc_a']))

    def ref_planes(self, layer):
        """Adjacent plane-type layers (the reference(s) of a routing layer), nearest first."""
        if layer not in self.layer_order:
            return []
        k = self.layer_order.index(layer)
        out = []
        for j in (k - 1, k + 1):
            if 0 <= j < len(self.layer_order) and self.layer_type.get(self.layer_order[j]) == 'plane':
                out.append(self.layer_order[j])
        return out

    def h_to_ref(self, layer):
        """Dielectric height (mm) and er between a routing layer and its nearest plane."""
        for d in self.stackup['dielectrics']:
            if layer in (d['above'], d['below']):
                other = d['below'] if d['above'] == layer else d['above']
                if self.layer_type.get(other) == 'plane':
                    return d['h'], d['er']
        d = next((d for d in self.stackup['dielectrics'] if layer in (d['above'], d['below'])), None)
        return (d['h'], d['er']) if d else (0.2, 4.4)


def prepare(prob_d, log=print):
    """Apply the physics section to a problem dict in place, before the Model is built (see section 2.2 of the
    design): widths from current, crosstalk spacing. Returns a list of report lines. No-op without `physics`."""
    if not prob_d.get('physics'):
        return []
    ph = Physics(prob_d)
    rep = []
    routable = [l['name'] for l in prob_d['layers'] if l['routable']]
    min_track = prob_d['rules'].get('min_track_width', 0.1)
    for n in prob_d['nets']:
        if not n['name'] or n['id'] == 0:
            continue
        wr = max([ph.width_req(n['name'], L) for L in routable] + [0.0])
        if wr > n['track_width'] + 1e-9:
            w = math.ceil(wr * 200 - 1e-6) / 200        # 5 um steps
            rep.append(f"width {n['name']}: {n['track_width']:.3f} -> {w:.3f} mm "
                       f"(I {ph.current(n['name']):.2f} A design, dT {ph.dt(n['name']):.0f} C)")
            n['track_width'] = round(w, 6)
        n['phys_kind'] = ph.kind(n['name'])
        # C6: a layer change of a current net is an array of nv vias; the router places it as one via whose pad is
        # the array's footprint (k x k at pitch p), so the space is reserved during negotiation; the post-route pass
        # (physroute.expand_via_arrays) puts the real vias in
        nv = ph.vias_needed(n['name'], n['via_drill']) if ph.current(n['name']) > 0 else 1
        if nv > 1 and ph.defaults.get('via_arrays', True):
            k = math.ceil(math.sqrt(nv) - 1e-9)
            pitch = round(max(2 * n['via_drill'], n['via_drill'] + prob_d['rules']['hole_to_hole'] + 0.01), 4)
            d1 = n['via_diameter']
            fp = 2 * (pitch * (k - 1) / math.sqrt(2) + d1 / 2)
            n.update(via_array=dict(n=nv, k=k, pitch=pitch, diameter=d1), via_diameter=round(fp, 4))
            rep.append(f"via array {n['name']}: {nv} x {n['via_drill']} mm vias ({k} x {k} at {pitch} mm), "
                       f"footprint {fp:.2f} mm")
    # S4 crosstalk: fast single-ended nets keep an edge gap of xtalk_edge_w * W to other signal copper (routed copper
    # matrix only; the pad matrix keeps fine-pitch pins reachable). A fast net gets its own clearance signature.
    D = ph.defaults
    fast = [n for n in prob_d['nets'] if n.get('phys_kind') == 'fast']
    if fast and D['xtalk_edge_w'] > 0:
        C = prob_d['clearance']
        sigs, mat, matp = C['signatures'], C['matrix'], C['matrix_pad']
        sig_kinds = {}
        for n in prob_d['nets']:
            sig_kinds.setdefault(n['cclass'], set()).add(n.get('phys_kind', 'signal'))
        for n in sorted(fast, key=lambda n: n['id']):
            gap = D['xtalk_edge_w'] * n['track_width']
            old = n['cclass']
            new = len(sigs)
            sigs.append(list(sigs[old][:1]) + [f"{n['name']}#xtalk"])
            for row in mat:
                row.append(row[old])
            mat.append(list(mat[old]))
            for row in matp:
                row.append(row[old])
            matp.append(list(matp[old]))
            n['cclass'] = new
            sig_kinds[new] = {'fast'}
            for j in range(len(sigs)):
                if j == new or not (sig_kinds.get(j, set()) & set(SENSITIVE)):
                    continue
                v = max(mat[new][j], gap)
                mat[new][j] = mat[j][new] = round(v, 6)
            mat[new][new] = mat[old][old]
            rep.append(f"xtalk {n['name']}: edge gap {gap:.3f} mm to other signal tracks / vias")
    for line in rep:
        log('physics: ' + line)
    return rep


def load_prepared(path, log=print):
    """problem.json -> dict with prepare() applied (what route.py routes)."""
    import json
    d = json.load(open(path))
    prepare(d, log)
    return d
