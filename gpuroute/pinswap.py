"""Pre-route DDR bit/byte swapping and FPGA pin/diff-pair swapping for gpuroute.

Optimizes legal pad-to-net permutations *before* fanout and routing to untangle ratsnest
crossings, minimize wirelength, and reduce via count and inter-net skew.

Supported swap group kinds (in `problem['swap_groups']` or auto-detected via `auto_ddr_swap_groups`):
  - `bytes`: atomic byte-lane bundle swap on a component (`{DQ[0:7], DQS_P/N, DM/DBI}` move together).
  - `bits` / `pins`: arbitrary single-pin permutation within a group on a component (e.g. DDR DQ bits
    within a byte lane or FPGA IO bank pins). Supports `locked_pins` and `keep_nibble`.
  - `diff_pairs`: atomic differential pair bundle swap on a component, with optional `allow_polarity_invert`.

Every swap is emitted in a deterministic, machine-readable manifest (`pin_swaps`) suitable for:
  - `kicad/import_solution.py` (updates pad nets on `.kicad_pcb` automatically during import), and
  - `kicad/backannotate_swaps.py` (atomically updates stub net labels in `.kicad_sch`).
"""
import copy
import math
import re
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


# ====================================================================== geometry helpers
def _ccw(ax, ay, bx, by, cx, cy):
    return (cy - ay) * (bx - ax) - (by - ay) * (cx - ax)


def _segs_cross(a, b, c, d, eps=1e-9):
    """Return True if open line segments AB and CD strictly intersect (non-collinear crossing)."""
    if (max(a[0], b[0]) < min(c[0], d[0]) - eps or max(c[0], d[0]) < min(a[0], b[0]) - eps or
            max(a[1], b[1]) < min(c[1], d[1]) - eps or max(c[1], d[1]) < min(a[1], b[1]) - eps):
        return False
    d1 = _ccw(a[0], a[1], b[0], b[1], c[0], c[1])
    d2 = _ccw(a[0], a[1], b[0], b[1], d[0], d[1])
    d3 = _ccw(c[0], c[1], d[0], d[1], a[0], a[1])
    d4 = _ccw(c[0], c[1], d[0], d[1], b[0], b[1])
    return (d1 * d2 < -eps) and (d3 * d4 < -eps)


def count_crossings(pairs):
    """Count strict 2D crossings among a sequence of `((x1, y1), (x2, y2))` ratsnest segments."""
    n = len(pairs)
    cnt = 0
    for i in range(n):
        a, b = pairs[i]
        for j in range(i + 1, n):
            c, d = pairs[j]
            if _segs_cross(a, b, c, d):
                cnt += 1
    return cnt


def total_wirelength(pairs):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in pairs)


def _solve_assignment(local_pts, remote_pts, cross_weight=2.0):
    """Deterministic globally optimal Euclidean matching with 2-opt crossing untangling.

    Given `m` local pin positions `local_pts[j]` and `m` remote partner centroids `remote_pts[i]`,
    returns permutation `assign` of length `m` where `assign[j] = i` means local pin `j` receives
    the net from original slot `i`.
    """
    m = len(local_pts)
    if m <= 1:
        return list(range(m))
    # Euclidean distance matrix (optimal Euclidean assignment is provably crossing-free in general position)
    C = np.zeros((m, m), dtype=np.float64)
    for j in range(m):
        lx, ly = local_pts[j]
        for i in range(m):
            rx, ry = remote_pts[i]
            # Tiny deterministic tie-breaker favouring identity when distances are identical
            C[j, i] = math.hypot(lx - rx, ly - ry) + (0.0 if i == j else 1e-7 * (i + 1))
    row_ind, col_ind = linear_sum_assignment(C)
    assign = [0] * m
    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        assign[r] = c

    # Deterministic 2-opt pass: untangle any collinear/near-degenerate crossings without increasing cost
    def _obj(a):
        segs = [(local_pts[j], remote_pts[a[j]]) for j in range(m)]
        return total_wirelength(segs) + cross_weight * count_crossings(segs)

    cur_obj = _obj(assign)
    for _ in range(4 * m):
        improved = False
        for j1 in range(m):
            for j2 in range(j1 + 1, m):
                trial = list(assign)
                trial[j1], trial[j2] = trial[j2], trial[j1]
                o = _obj(trial)
                if o < cur_obj - 1e-6:
                    assign = trial
                    cur_obj = o
                    improved = True
        if not improved:
            break
    return assign


# ====================================================================== pad & peer helpers
def _pad_index(prob_d):
    """Build deterministic maps: (ref, num) -> list of pad indices, and net_id -> list of pad dicts."""
    by_ref_num = defaultdict(list)
    by_net = defaultdict(list)
    for idx, p in enumerate(prob_d.get('pads', ())):
        by_ref_num[(p['ref'], str(p['num']))].append(idx)
        if p.get('net', 0) > 0:
            by_net[p['net']].append(p)
    return by_ref_num, by_net


def _sync_concentric_vias(prob_d, pad_changes, net_name, tol_mm=0.05):
    """Keep pre-placed via-in-pad (VIPPO) microvias synchronized when their host pad swaps nets.

    Only updates vias concentric with a swapped pad (within `tol_mm`) whose existing net matches the
    pad's previous net, so unrelated neighboring vias are never modified.
    """
    vias = prob_d.get('vias')
    if not vias or not pad_changes:
        return 0
    tol2 = tol_mm * tol_mm
    updated = 0
    for v in vias:
        vp = v.get('pos')
        if not vp or len(vp) < 2:
            continue
        vx, vy = float(vp[0]), float(vp[1])
        vn = v.get('net', 0)
        for px, py, old_id, new_id in pad_changes:
            if vn == old_id and (vx - px) ** 2 + (vy - py) ** 2 <= tol2:
                v['net'] = new_id
                if 'net_name' in v:
                    v['net_name'] = net_name.get(new_id, '')
                updated += 1
                break
    return updated


def _pin_pos(prob_d, by_ref_num, ref, num):
    idxs = by_ref_num.get((ref, str(num)))
    if not idxs:
        return None
    pts = [prob_d['pads'][k]['pos'] for k in idxs]
    return (sum(q[0] for q in pts) / len(pts), sum(q[1] for q in pts) / len(pts))


def _remote_centroid(by_net, nid, own_ref, fallback_pos):
    others = [p['pos'] for p in by_net.get(nid, ()) if p['ref'] != own_ref]
    if not others:
        return fallback_pos
    return (sum(q[0] for q in others) / len(others), sum(q[1] for q in others) / len(others))


# ====================================================================== DDR auto-detection
# Matches standard DDR3 / DDR4 / DDR5 / LPDDR4 / LPDDR5 net names with optional channel/prefix:
#   DQ0, /DQ15, DDR_DQ7, /DDR0_A_DQ12, ECC3, DQS0_P, DQS0_N, DQS0+, DQS0-, DM0, DBI0, UDM, LDM
_RE_DQ = re.compile(r'^(?P<pfx>.*?)(?:(?P<ecc>ECC)|DQ)(?P<idx>\d+)$', re.IGNORECASE)
_RE_DQS = re.compile(r'^(?P<pfx>.*?)DQS(?P<lane>\d+)(?:_?(?P<pol>P|N|\+|-|T|C))$', re.IGNORECASE)
_RE_DM = re.compile(r'^(?P<pfx>.*?)(?:DM|DBI|DQM)(?P<lane>\d+)$', re.IGNORECASE)


def _strip_slash(name):
    return name.lstrip('/')


def _parse_ddr_net(name):
    """Return `(channel_prefix, lane_id, role, bit_in_lane)` for a DDR data/strobe/mask net, or None."""
    clean = _strip_slash(name)
    m = _RE_DQ.match(clean)
    if m:
        pfx = m.group('pfx').upper()
        idx = int(m.group('idx'))
        if m.group('ecc'):
            return (pfx, 'ECC', 'dq', idx)
        lane = idx // 8
        bit = idx % 8
        return (pfx, lane, 'dq', bit)
    m = _RE_DQS.match(clean)
    if m:
        pfx = m.group('pfx').upper()
        lane = int(m.group('lane'))
        pol = m.group('pol').upper()
        role = 'dqs_p' if pol in ('P', '+', 'T') else 'dqs_n'
        return (pfx, lane, role, None)
    m = _RE_DM.match(clean)
    if m:
        pfx = m.group('pfx').upper()
        lane = int(m.group('lane'))
        return (pfx, lane, 'dm', None)
    return None


def auto_ddr_swap_groups(prob_d, refs=None, allow_byte_swap=True, lock_dq0=False, keep_nibble=False):
    """Auto-detect legal DDR bit-swap (and optional byte-lane swap) groups from net names and connectivity.

    To avoid swapping both ends of the same net, when `refs` is None the function picks the memory/target
    component(s) (components with smaller total pad count than their peer controller, breaking ties by
    reference designator) and emits:
      1. `bytes` swap groups per memory device when >= 2 complete 8-bit lanes exist on the same component
         (and `allow_byte_swap=True`).
      2. `bits` swap groups per byte lane (or per 4-bit nibble when `keep_nibble=True`), skipping bit 0
         when `lock_dq0=True`.
    """
    net_name = {n['id']: n['name'] for n in prob_d.get('nets', ()) if n.get('id', 0) > 0}
    pad_counts = defaultdict(int)
    ref_ddr = defaultdict(list)       # ref -> [(pin_num, nid, pfx, lane, role, bit)]
    net_refs = defaultdict(set)
    seen_pin = set()

    for p in prob_d.get('pads', ()):
        pad_counts[p['ref']] += 1
        nid = p.get('net', 0)
        if nid <= 0:
            continue
        net_refs[nid].add(p['ref'])
        key = (p['ref'], str(p['num']))
        if key in seen_pin:
            continue
        seen_pin.add(key)
        nm = net_name.get(nid, '')
        parsed = _parse_ddr_net(nm)
        if parsed is not None:
            pfx, lane, role, bit = parsed
            ref_ddr[p['ref']].append((str(p['num']), nid, pfx, lane, role, bit))

    # Choose which refs to swap on: explicit `refs` or auto-pick the memory side of each point-to-point lane
    chosen_refs = set(refs) if refs else None
    groups = []

    # Group by (pfx, lane) -> {ref -> entries}
    lane_by_ref = defaultdict(lambda: defaultdict(list))
    for ref, entries in sorted(ref_ddr.items()):
        for e in entries:
            _, _, pfx, lane, _, _ = e
            lane_by_ref[(pfx, lane)][ref].append(e)

    # Determine the single target ref per (pfx, lane) so we never swap both controller and DRAM simultaneously
    lane_target = {}
    for (pfx, lane), by_r in sorted(lane_by_ref.items()):
        cands = [r for r, es in by_r.items() if sum(1 for x in es if x[4] == 'dq') >= 2]
        if len(cands) < 2 and chosen_refs is None:
            continue
        if chosen_refs is not None:
            cands = [r for r in cands if r in chosen_refs]
            if not cands:
                continue
            lane_target[(pfx, lane)] = sorted(cands)[0]
        else:
            # Prefer memory chip over larger SoC/FPGA controller (smaller total pad count, tie-break reverse ref)
            cands.sort(key=lambda r: (pad_counts[r], r))
            # If equal pad count, pick higher ref name (e.g. U2 over U1)
            if len(cands) >= 2 and pad_counts[cands[0]] == pad_counts[cands[1]]:
                cands.sort(reverse=True)
            lane_target[(pfx, lane)] = cands[0]

    # 1. Byte-lane swaps: group multiple numeric byte lanes residing on the SAME target component & channel prefix
    if allow_byte_swap:
        by_ref_pfx = defaultdict(list)
        for (pfx, lane), tref in sorted(lane_target.items()):
            if lane == 'ECC':
                continue
            es = lane_by_ref[(pfx, lane)][tref]
            # Require identical role signature across swappable byte bundles (e.g. 8 DQs + optional DQS_P/N + DM)
            role_map = {}
            for (pin, nid, _, _, role, bit) in es:
                rkey = (role, bit)
                role_map[rkey] = pin
            if sum(1 for rk in role_map if rk[0] == 'dq') >= 4:
                by_ref_pfx[(tref, pfx, tuple(sorted(role_map.keys())))].append((lane, role_map))

        for (tref, pfx, rkeys), lane_list in sorted(by_ref_pfx.items()):
            if len(lane_list) < 2:
                continue
            lane_list.sort(key=lambda x: x[0])
            bundles = []
            for lane, rmap in lane_list:
                bundles.append(dict(
                    name=f'{pfx}BYTE{lane}',
                    pins=[rmap[rk] for rk in rkeys],
                ))
            groups.append(dict(
                name=f'AUTO_{tref}_{pfx}BYTES',
                kind='bytes',
                ref=tref,
                bundles=bundles,
            ))

    # 2. Intra-byte bit swaps (or 4-bit nibbles when keep_nibble=True)
    for (pfx, lane), tref in sorted(lane_target.items()):
        es = [e for e in lane_by_ref[(pfx, lane)][tref] if e[4] == 'dq']
        if keep_nibble:
            subgroups = [
                (f'NIB0', [e for e in es if e[5] is not None and e[5] < 4]),
                (f'NIB1', [e for e in es if e[5] is not None and e[5] >= 4]),
            ]
        else:
            subgroups = [('', es)]
        for stag, sub in subgroups:
            sub = sorted(sub, key=lambda e: (e[5] if e[5] is not None else 999, e[0]))
            if lock_dq0:
                sub = [e for e in sub if e[5] != 0]
            if len(sub) < 2:
                continue
            gname = f'AUTO_{tref}_{pfx}LANE{lane}' + (f'_{stag}' if stag else '')
            groups.append(dict(
                name=gname,
                kind='bits',
                ref=tref,
                pins=[e[0] for e in sub],
            ))
    return groups


# ====================================================================== main optimizer
def optimize_swaps(prob_d, swap_groups=None, mode='auto', refs=None,
                   allow_byte_swap=True, lock_dq0=False, keep_nibble=False,
                   apply=True, log=print):
    """Optimize pin/bit/byte/diff-pair swaps on `prob_d` and return `(new_prob_d, manifest)`.

    `mode`:
      - `'off'`: no-op.
      - `'explicit'`: use only `swap_groups` (or `prob_d.get('swap_groups', [])`).
      - `'ddr'` / `'auto'`: use explicit `swap_groups` plus auto-detected DDR groups for any ref/pins not
        already covered by explicit groups.

    Returns `(out_prob_d, manifest)` where `manifest` is a JSON-serializable dict containing:
      - `format`: `'gpuroute-pin-swaps'`, `version`: `1`
      - `swaps`: canonical sorted list of `{ref, pin, old_net, new_net, group, kind}` (only pins that changed)
      - `groups`: per-group before/after crossing & wirelength summary
      - `stats`: aggregate totals (`swaps_count`, `crossings_before`, `crossings_after`, `wl_before_mm`, `wl_after_mm`)
    """
    out = copy.deepcopy(prob_d) if apply else prob_d
    if mode == 'off':
        return out, dict(format='gpuroute-pin-swaps', version=1, swaps=[], groups=[],
                         stats=dict(swaps_count=0, crossings_before=0, crossings_after=0,
                                    wl_before_mm=0.0, wl_after_mm=0.0))

    explicit = list(swap_groups if swap_groups is not None else (prob_d.get('swap_groups') or []))
    groups = list(explicit)
    if mode in ('auto', 'ddr'):
        # Track pins already covered by explicit groups so auto-detection never conflicts with user rules
        covered_bits = set()
        covered_bytes = set()
        for g in explicit:
            ref = g.get('ref')
            kind = g.get('kind', 'bits')
            if kind == 'bytes':
                for b in g.get('bundles', ()):
                    for pn in b.get('pins', ()):
                        covered_bytes.add((ref, str(pn)))
            elif kind in ('bits', 'pins'):
                for pn in g.get('pins', ()):
                    covered_bits.add((ref, str(pn)))
        auto_g = auto_ddr_swap_groups(prob_d, refs=refs, allow_byte_swap=allow_byte_swap,
                                      lock_dq0=lock_dq0, keep_nibble=keep_nibble)
        for g in auto_g:
            ref = g['ref']
            if g['kind'] == 'bytes':
                pins = [str(pn) for b in g['bundles'] for pn in b['pins']]
                if not any((ref, pn) in covered_bytes for pn in pins):
                    groups.append(g)
            else:
                pins = [str(pn) for pn in g['pins']]
                if not any((ref, pn) in covered_bits for pn in pins):
                    groups.append(g)

    # Order: byte-lane swaps FIRST, then diff-pair swaps, then intra-byte bit / FPGA pin swaps!
    kind_rank = {'bytes': 0, 'diff_pairs': 1, 'bits': 2, 'pins': 2}
    groups.sort(key=lambda g: (kind_rank.get(g.get('kind', 'bits'), 2), str(g.get('ref', '')), str(g.get('name', ''))))

    net_name = {n['id']: n['name'] for n in out.get('nets', ()) if n.get('id', 0) > 0}
    orig_pin_net = {}
    for p in out.get('pads', ()):
        orig_pin_net.setdefault((p['ref'], str(p['num'])), p.get('net', 0))

    # Work on a mutable copy of pads so stage 2 (bit swap) sees the byte-swapped net assignments from stage 1!
    work = out if apply else copy.deepcopy(out)
    pin_group_tag = {}      # (ref, pin) -> (group_name, kind)
    group_summaries = []
    tot_cr_before = tot_cr_after = 0
    tot_wl_before = tot_wl_after = 0.0

    for g in groups:
        kind = g.get('kind', 'bits')
        ref = g.get('ref')
        gname = g.get('name', f'{ref}_{kind}')
        if not ref:
            continue
        by_ref_num, by_net = _pad_index(work)

        if kind == 'bytes':
            bundles = g.get('bundles') or []
            if len(bundles) < 2:
                continue
            k_len = len(bundles[0].get('pins', ()))
            if k_len == 0 or any(len(b.get('pins', ())) != k_len for b in bundles):
                continue
            # Build local & remote centroids + individual pin nets per bundle
            b_local, b_remote, b_nets, b_pins = [], [], [], []
            valid = True
            for b in bundles:
                pins = [str(x) for x in b['pins']]
                lpts, rpts, nids = [], [], []
                for pn in pins:
                    idxs = by_ref_num.get((ref, pn))
                    if not idxs:
                        valid = False
                        break
                    nid = work['pads'][idxs[0]].get('net', 0)
                    lp = _pin_pos(work, by_ref_num, ref, pn)
                    rp = _remote_centroid(by_net, nid, ref, lp)
                    lpts.append(lp)
                    rpts.append(rp)
                    nids.append(nid)
                if not valid:
                    break
                b_local.append((sum(q[0] for q in lpts) / len(lpts), sum(q[1] for q in lpts) / len(lpts)))
                b_remote.append((sum(q[0] for q in rpts) / len(rpts), sum(q[1] for q in rpts) / len(rpts)))
                b_nets.append(nids)
                b_pins.append(pins)
            if not valid:
                continue
            segs_before = [(b_local[j], b_remote[j]) for j in range(len(bundles))]
            cr0, wl0 = count_crossings(segs_before), total_wirelength(segs_before)
            assign = _solve_assignment(b_local, b_remote, cross_weight=5.0)
            segs_after = [(b_local[j], b_remote[assign[j]]) for j in range(len(bundles))]
            cr1, wl1 = count_crossings(segs_after), total_wirelength(segs_after)
            # Only commit if strictly fewer crossings or meaningfully shorter wirelength
            if (cr1 < cr0) or (cr1 == cr0 and wl1 < wl0 - 1e-3):
                for j, src_b in enumerate(assign):
                    if src_b == j:
                        continue
                    for slot_k, pn in enumerate(b_pins[j]):
                        new_nid = b_nets[src_b][slot_k]
                        for pidx in by_ref_num[(ref, pn)]:
                            work['pads'][pidx]['net'] = new_nid
                        pin_group_tag[(ref, pn)] = (gname, 'bytes')
            else:
                cr1, wl1 = cr0, wl0
            tot_cr_before += cr0
            tot_cr_after += cr1
            tot_wl_before += wl0
            tot_wl_after += wl1
            group_summaries.append(dict(
                name=gname, ref=ref, kind='bytes', size=len(bundles),
                crossings_before=cr0, crossings_after=cr1,
                wl_before_mm=round(wl0, 3), wl_after_mm=round(wl1, 3),
            ))

        elif kind in ('bits', 'pins'):
            locked = {str(x) for x in (g.get('locked_pins') or ())}
            pins = [str(x) for x in (g.get('pins') or ()) if str(x) not in locked]
            lpts, rpts, nids, ok_pins = [], [], [], []
            for pn in pins:
                idxs = by_ref_num.get((ref, pn))
                if not idxs:
                    continue
                nid = work['pads'][idxs[0]].get('net', 0)
                if nid <= 0:
                    continue
                lp = _pin_pos(work, by_ref_num, ref, pn)
                rp = _remote_centroid(by_net, nid, ref, lp)
                ok_pins.append(pn)
                lpts.append(lp)
                rpts.append(rp)
                nids.append(nid)
            if len(ok_pins) < 2:
                continue
            segs_before = [(lpts[j], rpts[j]) for j in range(len(ok_pins))]
            cr0, wl0 = count_crossings(segs_before), total_wirelength(segs_before)
            assign = _solve_assignment(lpts, rpts, cross_weight=2.0)
            segs_after = [(lpts[j], rpts[assign[j]]) for j in range(len(ok_pins))]
            cr1, wl1 = count_crossings(segs_after), total_wirelength(segs_after)
            if (cr1 < cr0) or (cr1 == cr0 and wl1 < wl0 - 1e-3):
                for j, src_i in enumerate(assign):
                    if src_i == j:
                        continue
                    pn = ok_pins[j]
                    new_nid = nids[src_i]
                    for pidx in by_ref_num[(ref, pn)]:
                        work['pads'][pidx]['net'] = new_nid
                    pin_group_tag.setdefault((ref, pn), (gname, kind))
            else:
                cr1, wl1 = cr0, wl0
            tot_cr_before += cr0
            tot_cr_after += cr1
            tot_wl_before += wl0
            tot_wl_after += wl1
            group_summaries.append(dict(
                name=gname, ref=ref, kind=kind, size=len(ok_pins),
                crossings_before=cr0, crossings_after=cr1,
                wl_before_mm=round(wl0, 3), wl_after_mm=round(wl1, 3),
            ))

        elif kind == 'diff_pairs':
            pairs_spec = g.get('pairs') or []
            allow_pol = bool(g.get('allow_polarity_invert', False))
            p_local, p_remote, p_nets, p_pins = [], [], [], []
            for pair in pairs_spec:
                if len(pair) != 2:
                    continue
                pa, pb = str(pair[0]), str(pair[1])
                ia, ib = by_ref_num.get((ref, pa)), by_ref_num.get((ref, pb))
                if not ia or not ib:
                    continue
                na, nb = work['pads'][ia[0]].get('net', 0), work['pads'][ib[0]].get('net', 0)
                if na <= 0 or nb <= 0:
                    continue
                lpa, lpb = _pin_pos(work, by_ref_num, ref, pa), _pin_pos(work, by_ref_num, ref, pb)
                rpa, rpb = _remote_centroid(by_net, na, ref, lpa), _remote_centroid(by_net, nb, ref, lpb)
                p_local.append(((lpa[0] + lpb[0]) * 0.5, (lpa[1] + lpb[1]) * 0.5))
                p_remote.append(((rpa[0] + rpb[0]) * 0.5, (rpa[1] + rpb[1]) * 0.5))
                p_nets.append((na, nb, rpa, rpb))
                p_pins.append((pa, pb, lpa, lpb))
            if len(p_pins) < 2 and not allow_pol:
                continue
            segs_before = [(p_local[j], p_remote[j]) for j in range(len(p_pins))]
            cr0, wl0 = count_crossings(segs_before), total_wirelength(segs_before)
            assign = _solve_assignment(p_local, p_remote, cross_weight=3.0) if len(p_pins) >= 2 else [0]
            segs_after = [(p_local[j], p_remote[assign[j]]) for j in range(len(p_pins))]
            cr1, wl1 = count_crossings(segs_after), total_wirelength(segs_after)
            if not ((cr1 < cr0) or (cr1 == cr0 and wl1 < wl0 - 1e-3)):
                assign = list(range(len(p_pins)))
                cr1, wl1 = cr0, wl0
            for j, src_i in enumerate(assign):
                pa, pb, lpa, lpb = p_pins[j]
                na, nb, rpa, rpb = p_nets[src_i]
                # Choose non-crossing polarity within the pair if allow_polarity_invert is enabled
                if allow_pol:
                    d_keep = math.hypot(lpa[0] - rpa[0], lpa[1] - rpa[1]) + math.hypot(lpb[0] - rpb[0], lpb[1] - rpb[1])
                    d_flip = math.hypot(lpa[0] - rpb[0], lpa[1] - rpb[1]) + math.hypot(lpb[0] - rpa[0], lpb[1] - rpa[1])
                    c_keep = int(_segs_cross(lpa, rpa, lpb, rpb))
                    c_flip = int(_segs_cross(lpa, rpb, lpb, rpa))
                    if (c_flip < c_keep) or (c_flip == c_keep and d_flip < d_keep - 1e-4):
                        na, nb = nb, na
                for pidx in by_ref_num[(ref, pa)]:
                    work['pads'][pidx]['net'] = na
                for pidx in by_ref_num[(ref, pb)]:
                    work['pads'][pidx]['net'] = nb
                if src_i != j or allow_pol:
                    pin_group_tag.setdefault((ref, pa), (gname, 'diff_pairs'))
                    pin_group_tag.setdefault((ref, pb), (gname, 'diff_pairs'))
            tot_cr_before += cr0
            tot_cr_after += cr1
            tot_wl_before += wl0
            tot_wl_after += wl1
            group_summaries.append(dict(
                name=gname, ref=ref, kind='diff_pairs', size=len(p_pins),
                crossings_before=cr0, crossings_after=cr1,
                wl_before_mm=round(wl0, 3), wl_after_mm=round(wl1, 3),
            ))

    # Build canonical swap manifest by diffing final pad nets against original pad nets
    swaps = []
    pad_changes = []
    seen = set()
    for p in work.get('pads', ()):
        key = (p['ref'], str(p['num']))
        old_id = orig_pin_net.get(key, 0)
        new_id = p.get('net', 0)
        if old_id != new_id:
            pos = p.get('pos')
            if pos and len(pos) >= 2:
                pad_changes.append((float(pos[0]), float(pos[1]), old_id, new_id))
        if key in seen:
            continue
        seen.add(key)
        if old_id != new_id:
            gname, kind = pin_group_tag.get(key, ('swap', 'bits'))
            swaps.append(dict(
                ref=key[0],
                pin=key[1],
                old_net=net_name.get(old_id, ''),
                new_net=net_name.get(new_id, ''),
                group=gname,
                kind=kind,
            ))
    swaps.sort(key=lambda s: (s['ref'], s['pin']))
    if apply and pad_changes:
        _sync_concentric_vias(work, pad_changes, net_name)

    manifest = dict(
        format='gpuroute-pin-swaps',
        version=1,
        swaps=swaps,
        groups=group_summaries,
        stats=dict(
            swaps_count=len(swaps),
            crossings_before=tot_cr_before,
            crossings_after=tot_cr_after,
            wl_before_mm=round(tot_wl_before, 3),
            wl_after_mm=round(tot_wl_after, 3),
        ),
    )
    if swaps:
        log(f"pin swap: {len(swaps)} pins reassigned across {len(group_summaries)} group(s); "
            f"ratsnest crossings {tot_cr_before} -> {tot_cr_after}, "
            f"wirelength {tot_wl_before:.1f} -> {tot_wl_after:.1f} mm")
    return (work if apply else out), manifest


def apply_swap_manifest(prob_d, manifest):
    """Apply an existing `gpuroute-pin-swaps` manifest to a problem dict (returns a new copy)."""
    out = copy.deepcopy(prob_d)
    name_to_id = {n['name']: n['id'] for n in out.get('nets', ()) if n.get('id', 0) > 0}
    net_name = {n['id']: n['name'] for n in out.get('nets', ()) if n.get('id', 0) > 0}
    swap_map = {(s['ref'], str(s['pin'])): s['new_net'] for s in manifest.get('swaps', ())}
    pad_changes = []
    for p in out.get('pads', ()):
        key = (p['ref'], str(p['num']))
        if key in swap_map:
            new_nm = swap_map[key]
            if new_nm not in name_to_id:
                raise ValueError(f"swap net {new_nm!r} not found in problem nets")
            old_id = p.get('net', 0)
            new_id = name_to_id[new_nm]
            if old_id != new_id:
                pos = p.get('pos')
                if pos and len(pos) >= 2:
                    pad_changes.append((float(pos[0]), float(pos[1]), old_id, new_id))
            p['net'] = new_id
    if pad_changes:
        _sync_concentric_vias(out, pad_changes, net_name)
    return out
