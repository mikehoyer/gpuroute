"""Per-net physical constraints (problem.json `physics` section): format, defaults, inference, and the
preparation of a problem for routing (widths from current, impedance widths, crossstalk spacing).

See docs/physics-aware-routing.md for the requirement ids (C*, S*, T*, M*) and their sources.
"""
import copy
import fnmatch
import math
import re

from . import ipc

# Default 4-layer stack-up: JLCPCB JLC04161H-7628
DEFAULT_STACKUP = dict(
    source='default JLC04161H-7628', board_t=1.6, plating_um=20.0,
    layers=[dict(name='F.Cu', t_cu=0.035), dict(name='In1.Cu', t_cu=0.0152), dict(name='In2.Cu', t_cu=0.0152),
            dict(name='B.Cu', t_cu=0.035)],
    dielectrics=[dict(above='F.Cu', below='In1.Cu', h=0.2104, er=4.4),
                 dict(above='In1.Cu', below='In2.Cu', h=1.065, er=4.6),
                 dict(above='In2.Cu', below='B.Cu', h=0.2104, er=4.4)],
    mask=dict(t=0.015, er=3.8))

DEFAULTS = dict(
    max_dt_c=10.0,          # C1: high-reliability temperature rise
    current_derate=1.2,     # C3: 20% current derating
    inner_worst=False,      # C2: IPC-2152 inner ~= outer
    neck_max_mm=1.0,        # C5: max neck length at a pad
    neck_far_cost=20.0,     # router: extra cost per mm of neck beyond neck_max_mm (current nets)
    via_dt_c=20.0,          # C6: via rating rise (~1 A per 0.3 mm via)
    via_min_hc=4,           # C6: >= 4 vias per high-current transition
    via_hc_a=1.0,           # C6: high-current threshold (A)
    max_drop_pct=2.0,       # C7: IR drop FAIL threshold (%)
    warn_drop_pct=1.0,
    ambient_c=25.0,         # T: worst-case ambient (sidecar should set the enclosure's)
    tg_c=170.0,             # default: high-Tg FR-4
    tg_margin_c=25.0,       # T3: board <= Tg - 25 C
    max_board_c=None,       # T3: optional explicit max board temperature (C); caps min(tg_c - tg_margin_c, max_board_c)
    thermal_via_pitch=0.95, # T2: nominal centre-to-centre pitch (mm) for thermal via arrays
    h_conv=10.0,            # W/m^2K natural convection, each side (still air)
    fast_rise_ns=None,      # S1: nets with rise_ns <= this count as fast (None: only kind='fast')
    ref_margin_w=3.0,       # S6: plane >= 3W beyond each side
    ref_cost=4.0,           # router: extra cost per mm over a thin plane margin (fast/diff/rf)
    ref_void_cost=30.0,     # ... over no reference plane
    sw_keep_w=3.0,          # S9: sensitive copper >= 3W of the switch-node width
    sw_cost=6.0,
    xtalk_edge_w=0.0,       # S4: single-ended fast nets, hard edge gap >= x W to other signals (2W default check);
                            # opt-in: as a hard rule over the whole board it can over-constrain dense pin fields;
                            # the sign-off checks 2W either way
    xtalk_check_w=2.0,      # sign-off: parallel-run check distance for fast single-ended nets (2W edge gap)
    pair_keep_mm=0.76,      # S4: pairs to any other signal
    pair_keep_cost=3.0,     # router: soft cost inside pair_keep_mm of fixed pair / RF copper
    return_via_gap=0.5,     # S7: GND via pad edge within 0.5 mm
    return_via_max=1.0,     # ... 1.0 mm absolute
    return_via_scope='signal',   # 'signal' = every signal via that changes reference; 'fast' = fast/diff/rf only
    skew_mm=0.127,          # S5: diff-pair / group skew limit
    min_track=0.15,         # M1: outer copper min width
    min_track_floor=0.127,
    min_space=0.15,
    min_space_floor=0.127,
    via_ring=0.15,          # M2: default 0.3/0.6 via annular ring
    pth_ring=0.25,          # M2: THT annular ring >= 0.25
    hole_cu=0.25, hole_cu_floor=0.20,      # M3
    hole_hole=0.25, hole_hole_floor=0.20,
    edge_outer=0.30, edge_inner=0.40, edge_pour=0.50,   # M4
    mask_margin=0.05, mask_dam=0.10,       # M7
    balance_warn_pts=25.0,  # M9: copper balance warning threshold (percentage points)
    cap_switch_mm=5.0,      # C9: switching converter input cap distance
    hot_min_w=0.5,          # T1: parts dissipating >= this keep their spreading copper (router)
    hot_keep_mm=3.0,        # ... other nets pay hot_cost within this radius of hot-part pads
    hot_cost=3.0,
    xtal_keep_mm=1.0,       # S10: quiet zone around crystal / oscillator pads & traces (mm)
    xtal_cost=4.0,          # router: extra cost per mm inside xtal_keep_mm for fast/diff/rf/switch nets
    xtal_max_mm=15.0,       # sign-off: warn if a crystal net exceeds this length (mm)
    fb_max_mm=15.0,         # sign-off: warn if a regulator feedback net exceeds this length (mm)
    hv_threshold_v=60.0,    # H1: inter-net voltage difference (V) above which IPC-2221B spacing applies
    hv_col='B4',            # IPC-2221B Table 6-1 column ('B1' inner, 'B2' outer bare, 'B4' outer masked)
)

KINDS = ('power', 'ground', 'switch', 'rf', 'diff', 'fast', 'signal')
SENSITIVE = ('signal', 'fast', 'rf', 'diff')
CONTROLLED = ('rf', 'diff')


def default_stackup(layer_names):
    """Default stack-up mapped onto the board's copper layer names (2-layer: F/B 35 um over 1.5 mm)."""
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


def _infer_diff_from_name(name, base, names):
    """Infer differential pair (zdiff, mate_name, skew_group) from net name alone when netclass is Default."""
    # (prefix_regex, default_zdiff, suffix_pairs)
    specs = (
        (r'^(USB\w*|D[+-])$', 90.0,
         (('_DP', '_DM'), ('_DM', '_DP'), ('_D+', '_D-'), ('_D-', '_D+'),
          ('D+', 'D-'), ('D-', 'D+'), ('DP', 'DM'), ('DM', 'DP'),
          ('_P', '_N'), ('_N', '_P'), ('+', '-'), ('-', '+'))),
        (r'^(ETH|MDI|LVDS|HDMI|TMDS|MIPI|DSI|CSI|PCIE|SATA|SGMII)\w*$', 100.0,
         (('_P', '_N'), ('_N', '_P'), ('+', '-'), ('-', '+'))),
        (r'^(CAN|RS485|RS422)\w*$', 120.0,
         (('_P', '_N'), ('_N', '_P'), ('+', '-'), ('-', '+'),
          ('_H', '_L'), ('_L', '_H'), ('H', 'L'), ('L', 'H'))),
    )
    for pat, zdiff, pairs in specs:
        if not re.match(pat, base):
            continue
        for a, b in pairs:
            if name.upper().endswith(a) and len(name) > len(a):
                stem = name[:-len(a)]
                # preserve case of original suffix when looking up mate
                cand = stem + (b.lower() if name[-len(a):].islower() else b)
                if cand in names and cand != name:
                    return zdiff, cand, stem.rstrip('_') or stem
                cand_u = stem + b
                if cand_u in names and cand_u != name:
                    return zdiff, cand_u, stem.rstrip('_') or stem
        if base in ('D+', 'D-'):
            mate = name[:-1] + ('-' if base == 'D+' else '+')
            if mate in names and mate != name:
                return 90.0, mate, name[:-1]
    return None


_RE_SWITCH = re.compile(
    r'^(SW\d*|LX\d*|VSW\d*|PHASE\d*|BST\d*|VBST\d*|BOOT_SW\d*'
    r'|SW_[A-Z0-9]+|LX_[A-Z0-9]+|BST_[A-Z0-9]+'
    r'|[A-Z0-9_]+_(?:SW|LX|VSW|BST|PHASE)\d*)$'
)
_RE_FEEDBACK = re.compile(r'^(V?FB\d*|VSENSE\d*|V?FB_[A-Z0-9]+|[A-Z0-9_]+_V?FB)$')
_RE_CRYSTAL = re.compile(r'^(XTAL\w*|XIN\d*|XOUT\d*|OSC_?(IN|OUT|32|HSE|LSE)\w*|HSE_(IN|OUT)|LSE_(IN|OUT))$')
_RE_XTAL_REF = re.compile(r'^Y\d+$')


def infer(prob_d):
    """Inferred per-net attributes from names, netclasses, pads and planes (never currents). {name: dict}."""
    out = {}
    names = {n['name'] for n in prob_d['nets']}
    net_refs = {}
    for p in prob_d.get('pads', ()):
        nid = p.get('net', 0)
        if nid > 0 and p.get('ref'):
            net_refs.setdefault(nid, set()).add(p['ref'])
    for n in prob_d['nets']:
        name, nc = n['name'], n.get('netclass', 'Default')
        if not name or n['id'] == 0:
            continue
        base = name.lstrip('/').upper()
        if base.startswith('UNCONNECTED-'):
            out[name] = dict(kind='signal', src='inferred')
            continue
        d = {}
        m = re.match(r'^(DIFF|LINE|USB|ETH|LVDS)?(\d+)$', nc.upper())
        if re.match(r'^(D?GND|AGND|PGND|GND\w*|VSS)$', base):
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
            dm = _infer_diff_from_name(name, base, names)
            if dm:
                d['kind'] = 'diff'
                d['zdiff'], d['pair'], d['skew_group'] = dm
            elif _RE_SWITCH.match(base):
                d['kind'] = 'switch'
            else:
                d['kind'] = 'signal'
        if d['kind'] == 'signal':
            refs = net_refs.get(n['id'], ())
            if _RE_CRYSTAL.match(base) or any(_RE_XTAL_REF.match(r) for r in refs):
                d['role'] = 'crystal'
            elif _RE_FEEDBACK.match(base):
                d['role'] = 'feedback'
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
            ph['stackup'] = copy.deepcopy(sidecar['stackup'])
        ph['defaults'].update(sidecar.get('defaults', {}))
        names = [n['name'] for n in prob_d['nets'] if n['name']]
        names_set = set(names)
        by_bare = {}
        for nm in names:
            by_bare.setdefault(nm.lstrip('/'), []).append(nm)

        def _match_net_key(k):
            if any(c in k for c in '*?['):
                hits_ = [nm for nm in names if fnmatch.fnmatchcase(nm, k)]
                if not hits_ and not k.startswith('/'):
                    hits_ = [nm for nm in names if fnmatch.fnmatchcase(nm.lstrip('/'), k)]
                return hits_
            if k in names_set:
                return [k]
            if ('/' + k) in names_set:
                return ['/' + k]
            bare = k.lstrip('/')
            if bare in by_bare:
                return list(by_bare[bare])
            return []

        unmatched = []
        for key, val in sidecar.get('nets', {}).items():
            hits = _match_net_key(key)
            if not hits:
                unmatched.append(key)
                continue
            for nm in hits:
                d = ph['nets'].setdefault(nm, {})
                d.update(copy.deepcopy(val))
                d['src'] = 'sidecar'
        # Promote sidecar or problem diff_pairs (and chained series_diff_pairs) into physics net entries
        raw_side_dps = list(sidecar.get('diff_pairs') or [])
        side_series = list(sidecar.get('series_diff_pairs') or [])
        norm_side_dps = []
        for dp in raw_side_dps:
            if not isinstance(dp, dict):
                continue
            if dp.get('p_chain') and dp.get('n_chain'):
                side_series.append(dp)
                # Also register paired legs (p_chain[i], n_chain[i]) when equal length
                pc, nc = list(dp['p_chain']), list(dp['n_chain'])
                if len(pc) == len(nc):
                    for idx_c, (pa, na) in enumerate(zip(pc, nc)):
                        leg = dict(dp)
                        leg.pop('p_chain', None)
                        leg.pop('n_chain', None)
                        leg['p'] = pa
                        leg['n'] = na
                        leg['name'] = f"{dp.get('name', pa)}_seg{idx_c}" if len(pc) > 1 else dp.get('name', pa)
                        norm_side_dps.append(leg)
            else:
                norm_side_dps.append(dp)

        def _resolve_dp_name(raw_nm):
            hits_ = _match_net_key(str(raw_nm))
            return hits_[0] if hits_ else None

        resolved_dps = []
        dp_seen = set()
        for dp in norm_side_dps:
            p_raw, n_raw = dp.get('p') or dp.get('pos'), dp.get('n') or dp.get('neg')
            if not (p_raw and n_raw):
                continue
            pn, nn = _resolve_dp_name(p_raw), _resolve_dp_name(n_raw)
            if not (pn and nn) or pn == nn:
                continue
            k_dp = tuple(sorted((pn, nn)))
            if k_dp in dp_seen:
                continue
            dp_seen.add(k_dp)
            rec = copy.deepcopy(dp)
            rec['p'], rec['n'] = pn, nn
            rec.setdefault('name', dp.get('name') or pn)
            resolved_dps.append(rec)
        if resolved_dps:
            ph['diff_pairs'] = resolved_dps

        resolved_series = []
        for sdp in side_series:
            if not isinstance(sdp, dict):
                continue
            pc_raw = sdp.get('p_chain') or sdp.get('p')
            nc_raw = sdp.get('n_chain') or sdp.get('n')
            if not (isinstance(pc_raw, list) and isinstance(nc_raw, list) and pc_raw and nc_raw):
                continue
            p_chain = [nm for nm in (_resolve_dp_name(x) for x in pc_raw) if nm]
            n_chain = [nm for nm in (_resolve_dp_name(x) for x in nc_raw) if nm]
            if not (p_chain and n_chain):
                continue
            rec = copy.deepcopy(sdp)
            rec['p_chain'] = p_chain
            rec['n_chain'] = n_chain
            rec.setdefault('name', sdp.get('name') or p_chain[0])
            resolved_series.append(rec)
            # Ensure all legs in a series chain carry diff kind
            for nm in p_chain + n_chain:
                d = ph['nets'].setdefault(nm, {})
                if d.get('src') != 'sidecar' or d.get('kind') in (None, 'signal'):
                    d['kind'] = 'diff'
                d.setdefault('skew_group', rec['name'])
        if resolved_series:
            ph['series_diff_pairs'] = resolved_series

        dp_sources = resolved_dps + list(prob_d.get('diff_pairs') or [])
        for dp in dp_sources:
            if not isinstance(dp, dict):
                continue
            p_raw, n_raw = dp.get('p') or dp.get('pos'), dp.get('n') or dp.get('neg')
            if not (p_raw and n_raw):
                continue
            p_hits, n_hits = _match_net_key(str(p_raw)), _match_net_key(str(n_raw))
            if not (p_hits and n_hits):
                continue
            pn, nn = p_hits[0], n_hits[0]
            grp = dp.get('name') or pn
            for a_nm, b_nm in ((pn, nn), (nn, pn)):
                d = ph['nets'].setdefault(a_nm, {})
                if d.get('src') != 'sidecar' or d.get('kind') in (None, 'signal'):
                    d['kind'] = 'diff'
                d.setdefault('pair', b_nm)
                d.setdefault('skew_group', grp)
                if dp.get('zdiff') and 'zdiff' not in d:
                    d['zdiff'] = float(dp['zdiff'])
        # Resolve optional declared buses (list of {name, nets} or dict {name: [nets]})
        raw_buses = sidecar.get('buses')
        if raw_buses:
            resolved_buses = []
            items_b = (raw_buses.items() if isinstance(raw_buses, dict)
                       else ((b.get('name', f'bus_{i}'), b.get('nets', [])) for i, b in enumerate(raw_buses)
                             if isinstance(b, dict)))
            for bname, bnets in items_b:
                r_nets = []
                for pat in (bnets or ()):
                    for nm in _match_net_key(str(pat)):
                        if nm not in r_nets:
                            r_nets.append(nm)
                if len(r_nets) >= 2:
                    resolved_buses.append(dict(name=str(bname), nets=r_nets))
            if resolved_buses:
                ph['buses'] = resolved_buses
        if unmatched:
            ph['unmatched_nets'] = sorted(set(unmatched))
        ph['parts'] = copy.deepcopy(sidecar.get('parts', {}))
        ph['loops'] = copy.deepcopy(sidecar.get('loops', []))
        for k in ('notes', 'via_pad_exempt', 'rules', 'vias'):
            if k in sidecar:
                ph[k] = copy.deepcopy(sidecar[k])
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

    def board_temp_limit(self):
        """Effective maximum board temperature limit (C): min(tg_c - tg_margin_c, max_board_c)."""
        D = self.defaults
        tg_lim = float(D['tg_c']) - float(D['tg_margin_c'])
        mb = D.get('max_board_c')
        return min(tg_lim, float(mb)) if mb is not None else tg_lim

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

    def role(self, net):
        """Optional specialized net role ('crystal', 'feedback', etc.) or None."""
        return self.net(net).get('role')

    def voltage(self, net):
        """Working / peak voltage (V) annotated or inferred for `net`, or 0.0."""
        v = self.net(net).get('voltage_v')
        return float(v) if v is not None else 0.0

    def hv_spacing(self, net_a, net_b):
        """H1: required IPC-2221B / explicit clearance (mm) between two nets, or 0.0 if within low-voltage threshold."""
        D = self.defaults
        thr = float(D.get('hv_threshold_v', 60.0))
        col = D.get('hv_col', 'B4')
        da, db = self.net(net_a), self.net(net_b)
        va = float(da['voltage_v']) if da.get('voltage_v') is not None else 0.0
        vb = float(db['voltage_v']) if db.get('voltage_v') is not None else 0.0
        dv = abs(va - vb)
        req = ipc.ipc2221b_spacing(dv, col) if dv >= thr else 0.0
        ea = float(da.get('hv_clearance_mm') or 0.0)
        eb = float(db.get('hv_clearance_mm') or 0.0)
        if ea > 0 and (vb < thr or dv >= thr):
            req = max(req, ea)
        if eb > 0 and (va < thr or dv >= thr):
            req = max(req, eb)
        return req

    def current(self, net):
        """Design current (A) = annotated current x derate, or 0."""
        d = self.net(net)
        i = d.get('current_a') or 0.0
        return float(i) * float(d.get('derate', self.defaults['current_derate']))

    def dt(self, net):
        return float(self.net(net).get('max_dt_c', self.defaults['max_dt_c']))

    def is_inner(self, layer):
        if len(self.layer_order) < 2:
            return False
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
    """Apply the physics section to a problem dict in place, before the Model is built: widths from current,
    via-array footprints, crosstalk spacing, POFV / via rules. Idempotent; returns a list of report lines. No-op without `physics`."""
    if not prob_d.get('physics') or prob_d['physics'].get('_prepared'):
        return []
    ph = Physics(prob_d)
    rep = []
    # Apply declarative POFV / via rules from physics sidecar (rules / vias / defaults)
    ph_d = prob_d['physics']
    v_srcs = [ph_d.get('defaults') or {}, ph_d.get('vias') or {}, ph_d.get('rules') or {}]

    def _ph_rule(*keys):
        val = None
        for src in v_srcs:
            if isinstance(src, dict):
                for k in keys:
                    if k in src and src[k] is not None:
                        val = src[k]
        return val

    vpg = _ph_rule('via_pad_gap')
    if vpg is not None and 'via_pad_gap' not in prob_d.get('rules', {}):
        prob_d.setdefault('rules', {})['via_pad_gap'] = round(float(vpg), 6)
        rep.append(f"via_pad_gap: {float(vpg):.3f} mm")
    vd = _ph_rule('via_diameter', 'via_diameter_mm')
    vh = _ph_rule('via_drill', 'via_drill_mm')
    if vd is not None or vh is not None:
        nc_def = (prob_d.get('netclasses') or {}).get('Default')
        old_vd = float(nc_def['via_diameter']) if (nc_def and 'via_diameter' in nc_def) else None
        old_vh = float(nc_def['via_drill']) if (nc_def and 'via_drill' in nc_def) else None
        if nc_def is not None:
            if vd is not None:
                nc_def['via_diameter'] = round(float(vd), 6)
            if vh is not None:
                nc_def['via_drill'] = round(float(vh), 6)
        for n in prob_d.get('nets', ()):
            if n.get('id', 0) <= 0:
                continue
            if vd is not None and (n.get('netclass') == 'Default' or (old_vd is not None and abs(n.get('via_diameter', 0.0) - old_vd) < 1e-5)):
                n['via_diameter'] = round(float(vd), 6)
            if vh is not None and (n.get('netclass') == 'Default' or (old_vh is not None and abs(n.get('via_drill', 0.0) - old_vh) < 1e-5)):
                n['via_drill'] = round(float(vh), 6)
        rep.append(f"via rule: diameter={vd}, drill={vh}")
    aip = _ph_rule('allow_in_pad')
    if aip is not None:
        aip_b = bool(aip)
        lnames = [l['name'] for l in prob_d.get('layers', ())]
        if not prob_d.get('via_types') and aip_b and lnames:
            prob_d['via_types'] = [dict(
                name='through', kind='through', span=[lnames[0], lnames[-1]],
                diameter=round(float(vd), 6) if vd is not None else None,
                drill=round(float(vh), 6) if vh is not None else None,
                cost=1.0, allow_in_pad=True,
            )]
        elif prob_d.get('via_types'):
            for vt in prob_d['via_types']:
                if vt.get('kind') == 'through':
                    vt['allow_in_pad'] = aip_b
        rep.append(f"allow_in_pad: {aip_b}")
    routable = [l['name'] for l in prob_d['layers'] if l['routable']]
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
        nv = ph.vias_needed(n['name'], n['via_drill']) if ph.current(n['name']) > 0 else 1
        if nv > 1 and ph.defaults.get('via_arrays', True) and 'via_array' not in n:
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
        sigs, mat = C['signatures'], C['matrix']
        matp = C.setdefault('matrix_pad', [list(row) for row in mat])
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
    # H1 high-voltage clearance: nets with voltage_v >= hv_threshold_v (or explicit hv_clearance_mm) get their own
    # clearance signature and IPC-2221B Table 6-1 spacing to lower-voltage / different-domain nets.
    hv_thr = float(D.get('hv_threshold_v', 60.0))
    hv_nets = [n for n in prob_d['nets'] if n['name'] and n['id'] > 0 and
               (ph.voltage(n['name']) >= hv_thr or float(ph.net(n['name']).get('hv_clearance_mm') or 0.0) > 0)]
    if hv_nets:
        C = prob_d['clearance']
        sigs, mat = C['signatures'], C['matrix']
        matp = C.setdefault('matrix_pad', [list(row) for row in mat])
        hv_ids = {n['id'] for n in hv_nets}
        # First isolate every HV net into its own signature so low-voltage signatures never mix with HV.
        hv_sigs = {}
        for n in sorted(hv_nets, key=lambda n: n['id']):
            old = n['cclass']
            new = len(sigs)
            sigs.append(list(sigs[old][:1]) + [f"{n['name']}#hv"])
            for row in mat:
                row.append(row[old])
            mat.append(list(mat[old]))
            for row in matp:
                row.append(row[old])
            matp.append(list(matp[old]))
            n['cclass'] = new
            hv_sigs[new] = n['name']
        # Collect member net names for every signature after isolation.
        sig_nets = {}
        for n in prob_d['nets']:
            if n['id'] > 0 and n['name']:
                sig_nets.setdefault(n['cclass'], []).append(n['name'])
        for new, name in sorted(hv_sigs.items()):
            max_gap = 0.0
            for j in range(len(sigs)):
                if j == new:
                    continue
                other_names = sig_nets.get(j, [])
                if not other_names:
                    # Empty/unassigned signature (e.g. unnamed copper / GND-like 0 V): treat as 0 V domain
                    gap = ph.hv_spacing(name, '')
                else:
                    gap = max((ph.hv_spacing(name, on) for on in other_names), default=0.0)
                if gap > 0:
                    mat[new][j] = mat[j][new] = round(max(mat[new][j], gap), 6)
                    matp[new][j] = matp[j][new] = round(max(matp[new][j], gap), 6)
                    max_gap = max(max_gap, gap)
            if max_gap > 0:
                rep.append(f"hv clearance {name}: {max_gap:.3f} mm to low-voltage domains "
                           f"(V={ph.voltage(name):.0f} V, IPC-2221B {D.get('hv_col', 'B4')})")
    prob_d['physics']['_prepared'] = True
    for line in rep:
        log('physics: ' + line)
    return rep


def load_prepared(path, log=print):
    """problem.json -> dict with prepare() applied (what route.py routes)."""
    import json
    with open(path) as f:
        d = json.load(f)
    prepare(d, log)
    return d
