"""High-speed reference-plane antipad cutouts, GSSG differential via launches, exact-span via
minimization, and IPC-4761 backdrill table export for gpuroute.

Provides:
  1. `generate_pad_antipads`: computes copper-pour void keepout polygons on the immediately adjacent
     reference plane (`In1.Cu` / `In18.Cu`) under high-speed SMT pads (e.g. 0402 AC-coupling caps,
     PCIe edge gold fingers, QSFP28 connector pads), verifying pad impedance uplift via `gpuroute.fieldsolve`.
  2. `generate_diff_via_antipads`: generates shared stadium/oval antipad keepouts on spanned internal
     planes around differential via pairs.
  3. `add_gssg_return_vias`: places symmetric twin GND stitching vias straddling differential
     layer-transition via pairs (GSSG geometry) with exact copper and drill clearance checks.
  4. `minimize_via_spans`: shrinks signal vias to the tightest legal `via_type` covering their
     actual connected copper layers, eliminating unnecessary via stubs.
  5. `export_backdrill_table`: emits an IPC-4761 backdrill table (CSV/JSON) for any remaining
     through-via stubs exceeding length or quarter-wave resonance thresholds.
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from . import fieldsolve as fs

_C0 = fs.C0


def _pt_seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _layer_names(problem_d):
    ls = problem_d.get('layers') or []
    return [x['name'] if isinstance(x, dict) else str(x) for x in ls] or ['F.Cu', 'B.Cu']


def _plane_layers(problem_d):
    explicit = set(problem_d.get('plane_layers') or ())
    for item in problem_d.get('layers') or ():
        if isinstance(item, dict) and item.get('type') == 'plane':
            explicit.add(item['name'])
    for z in problem_d.get('zones') or ():
        for L in z.get('layers', ()):
            explicit.add(L)
    return explicit


def _pad_bbox(pad):
    """Return (x0, y0, x1, y1) bounding box of a problem.json pad."""
    px, py = float(pad['pos'][0]), float(pad['pos'][1])
    sh = pad.get('shape')
    if isinstance(sh, dict):
        if 'pts' in sh and sh['pts']:
            r = float(sh.get('r', 0.0))
            xs = [float(q[0]) for q in sh['pts']]
            ys = [float(q[1]) for q in sh['pts']]
            return min(xs) - r, min(ys) - r, max(xs) + r, max(ys) + r
        if 'w' in sh and 'h' in sh:
            hw, hh = 0.5 * float(sh['w']), 0.5 * float(sh['h'])
            return px - hw, py - hh, px + hw, py + hh
    elif isinstance(sh, (list, tuple)) and len(sh) >= 2 and isinstance(sh[0], (int, float)):
        hw, hh = 0.5 * float(sh[0]), 0.5 * float(sh[1])
        return px - hw, py - hh, px + hw, py + hh
    return px - 0.25, py - 0.25, px + 0.25, py + 0.25


def _stadium_polygon(p0, p1, radius, n_arc=8):
    """Return a clean closed stadium/oval polygon around segment `(p0, p1)` with half-width `radius`."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy)
    if L < 1e-6:
        return [[round(p0[0] + radius * math.cos(2.0 * math.pi * k / (2 * n_arc)), 5),
                 round(p0[1] + radius * math.sin(2.0 * math.pi * k / (2 * n_arc)), 5)]
                for k in range(2 * n_arc)]
    ang = math.atan2(dy, dx)
    pts = []
    # Semicircle around p1 from ang - pi/2 to ang + pi/2
    for k in range(n_arc + 1):
        a = ang - 0.5 * math.pi + math.pi * k / n_arc
        pts.append([round(p1[0] + radius * math.cos(a), 5), round(p1[1] + radius * math.sin(a), 5)])
    # Semicircle around p0 from ang + pi/2 to ang + 3*pi/2
    for k in range(n_arc + 1):
        a = ang + 0.5 * math.pi + math.pi * k / n_arc
        pts.append([round(p0[0] + radius * math.cos(a), 5), round(p0[1] + radius * math.sin(a), 5)])
    return pts


def _rect_poly(x0, y0, x1, y1):
    return [
        [round(x0, 5), round(y0, 5)],
        [round(x1, 5), round(y0, 5)],
        [round(x1, 5), round(y1, 5)],
        [round(x0, 5), round(y1, 5)],
    ]


def _extract_stackup(problem_d, stackup=None):
    st = dict(problem_d.get('stackup') or ((problem_d.get('physics') or {}).get('stackup') or {}))
    if stackup:
        st.update(stackup)
    return dict(
        er=float(st.get('er', st.get('epsilon_r', 3.25))),
        board_t=float(st.get('board_t', 1.66)),
        h_outer=float(st.get('h_outer', st.get('h_mm', 0.060))),
        h_inner=float(st.get('h_inner1', st.get('h_inner', 0.065))),
        t_outer=float(st.get('t_outer', 0.035)),
        t_inner=float(st.get('t_inner', 0.018)),
        tm=float(st.get('tm', 0.015)),
        er_m=float(st.get('er_m', 3.4)),
    )


def _sample_arc_chords(seg, n=6):
    """Sample a curved PCB_ARC segment `(a, mid, b)` into `n` chord tuples `(ax, ay, bx, by)`."""
    a, m, b = seg['a'], seg.get('mid'), seg['b']
    if m is None:
        return [(float(a[0]), float(a[1]), float(b[0]), float(b[1]))]
    ax, ay = float(a[0]), float(a[1])
    mx, my = float(m[0]), float(m[1])
    bx, by = float(b[0]), float(b[1])
    d = 2.0 * (ax * (my - by) + mx * (by - ay) + bx * (ay - my))
    if abs(d) < 1e-10:
        return [(ax, ay, mx, my), (mx, my, bx, by)]
    a2, m2, b2 = ax * ax + ay * ay, mx * mx + my * my, bx * bx + by * by
    ux = (a2 * (my - by) + m2 * (by - ay) + b2 * (ay - my)) / d
    uy = (a2 * (bx - mx) + m2 * (ax - bx) + b2 * (mx - ax)) / d
    r = math.hypot(ax - ux, ay - uy)
    ta = math.atan2(ay - uy, ax - ux)
    tm = math.atan2(my - uy, mx - ux)
    tb = math.atan2(by - uy, bx - ux)

    def _norm(ang):
        while ang <= -math.pi:
            ang += 2.0 * math.pi
        while ang > math.pi:
            ang -= 2.0 * math.pi
        return ang

    dab = _norm(tb - ta)
    dam = _norm(tm - ta)
    if (dab >= 0.0 and not (0.0 <= dam <= dab)) or (dab < 0.0 and not (dab <= dam <= 0.0)):
        dab = dab - 2.0 * math.pi if dab > 0.0 else dab + 2.0 * math.pi

    pts = [(ux + r * math.cos(ta + dab * k / n), uy + r * math.sin(ta + dab * k / n)) for k in range(n + 1)]
    return [(pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1]) for k in range(n)]


def merge_rect_antipads(antipads, gap_merge=0.18, avoid_pts=None):
    """Merge adjacent rectangular pad antipads on the same layer whose gap <= `gap_merge`,
    refusing any merge that would swallow a point in `avoid_pts` (e.g. GND/power microvias or pads)."""
    if not antipads or gap_merge <= 0.0:
        return list(antipads)
    avoid_pts = list(avoid_pts or ())

    def _contains_avoid(x0, y0, x1, y1, pad=0.08):
        for px, py in avoid_pts:
            if (x0 - pad) <= px <= (x1 + pad) and (y0 - pad) <= py <= (y1 + pad):
                return True
        return False

    by_layer = defaultdict(list)
    other = []
    for ap in antipads:
        poly = ap.get('polygon') or ()
        if ap.get('kind') == 'pad_antipad' and len(poly) == 4:
            xs = [q[0] for q in poly]
            ys = [q[1] for q in poly]
            by_layer[ap['layer']].append([min(xs), min(ys), max(xs), max(ys), dict(ap)])
        else:
            other.append(ap)

    merged_out = list(other)
    for layer in sorted(by_layer):
        rects = by_layer[layer]
        changed = True
        while changed:
            changed = False
            out = []
            used = [False] * len(rects)
            for i in range(len(rects)):
                if used[i]:
                    continue
                x0, y0, x1, y1, meta = rects[i]
                used[i] = True
                for j in range(i + 1, len(rects)):
                    if used[j]:
                        continue
                    ax0, ay0, ax1, ay1, _ = rects[j]
                    gx = max(0.0, max(x0, ax0) - min(x1, ax1))
                    gy = max(0.0, max(y0, ay0) - min(y1, ay1))
                    if gx <= gap_merge and gy <= gap_merge:
                        nx0, ny0, nx1, ny1 = min(x0, ax0), min(y0, ay0), max(x1, ax1), max(y1, ay1)
                        if not _contains_avoid(nx0, ny0, nx1, ny1):
                            x0, y0, x1, y1 = nx0, ny0, nx1, ny1
                            used[j] = True
                            changed = True
                out.append([x0, y0, x1, y1, meta])
            rects = out
        for k, (x0, y0, x1, y1, meta) in enumerate(rects):
            m = dict(meta)
            m['polygon'] = _rect_poly(x0, y0, x1, y1)
            m['name'] = f"{meta.get('name', 'antipad')}_m{k}"
            merged_out.append(m)
    return merged_out


def generate_pad_antipads(problem_d, pad_refs=None, pad_nets=None, margin_mm=0.08,
                          stackup=None, target_z_ohm=42.5, exclude_power_gnd=True,
                          merge_gap_mm=0.0):
    """Generate reference-plane copper-pour keepout voids under high-speed outer-layer SMT pads.

    Selects pads matching `pad_refs` (set/list of component refs, e.g. `['C101', ..., 'J1']`),
    `pad_nets` (set/list of net names), or all pads belonging to `problem_d['diff_pairs']` when
    both are None. Places keepout cutouts on the immediately adjacent inner plane layer
    (`In1.Cu` for `F.Cu` pads, second-from-bottom layer for `B.Cu` pads) whenever the pad's
    native impedance over `h_outer` drops below `0.90 * target_z_ohm` (verified via `gpuroute.fieldsolve`).

    When `exclude_power_gnd=True` (default), pads on GND or inner power-plane nets are never voided
    so connector GND microvias remain solidly stitched to the reference plane. When `merge_gap_mm > 0`,
    adjacent signal-pad antipads within `merge_gap_mm` are safely merged without swallowing any
    GND/power pad or via.

    Returns list of antipad dicts:
      `dict(name, layer, polygon, kind='pad_antipad', ref, net_name, z_before_ohm, z_after_ohm)`
    """
    lnames = _layer_names(problem_d)
    if len(lnames) < 3:
        return []
    f_name, b_name = lnames[0], lnames[-1]
    adj_plane = {f_name: lnames[1], b_name: lnames[-2]}
    st = _extract_stackup(problem_d, stackup)
    id2nm = {n['id']: n['name'] for n in problem_d.get('nets', ())}

    # Identify GND / plane power nets so antipads never disconnect plane-stitching microvias
    plane_set = _plane_layers(problem_d)
    pwr_gnd_nets = {'GND', 'DGND', 'AGND', 'PGND', 'VSS', 'GND_CHASSIS'}
    for z in problem_d.get('zones', ()):
        if z.get('layer') in plane_set:
            zn = id2nm.get(z.get('net', 0), '')
            if zn:
                pwr_gnd_nets.add(zn)

    ref_set = set(pad_refs) if pad_refs is not None else None
    net_set = set(pad_nets) if pad_nets is not None else None
    if ref_set is None and net_set is None:
        net_set = set()
        for dp in problem_d.get('diff_pairs', ()):
            net_set.add(dp['p'])
            net_set.add(dp['n'])

    # Deep reference depth when immediately adjacent plane is voided: h_outer + t_inner + h_inner + t_inner + h_inner
    h_deep = st['h_outer'] + st['t_inner'] + st['h_inner'] + st['t_inner'] + st['h_inner']

    avoid_pts = []
    if exclude_power_gnd:
        for p in problem_d.get('pads', ()):
            nm = id2nm.get(p.get('net', 0), '')
            if nm in pwr_gnd_nets or nm.upper().lstrip('/').startswith(('GND', 'PGND', 'AGND', 'DGND')):
                avoid_pts.append((float(p['pos'][0]), float(p['pos'][1])))
        for v in problem_d.get('vias', ()):
            nm = v.get('net_name') or id2nm.get(v.get('net', 0), '')
            if nm in pwr_gnd_nets or nm.upper().lstrip('/').startswith(('GND', 'PGND', 'AGND', 'DGND')):
                avoid_pts.append((float(v['pos'][0]), float(v['pos'][1])))

    antipads = []
    for p in problem_d.get('pads', ()):
        if p.get('kind', p.get('type', 'smd')) != 'smd':
            continue
        nm = id2nm.get(p.get('net', 0), '')
        ref = p.get('ref', '')
        if not nm:
            continue
        if exclude_power_gnd and (nm in pwr_gnd_nets or nm.upper().lstrip('/').startswith(('GND', 'PGND', 'AGND', 'DGND'))):
            continue
        if ref_set is not None and ref not in ref_set:
            continue
        if net_set is not None and nm not in net_set:
            continue
        layers = [L for L in p.get('layers', ()) if L in adj_plane]
        if not layers:
            continue
        x0, y0, x1, y1 = _pad_bbox(p)
        pw, ph = max(0.05, x1 - x0), max(0.05, y1 - y0)
        w_eff = min(pw, ph)
        z_before = fs.impedance(st['h_outer'], st['t_outer'], w_eff, st['er'],
                                tm=st['tm'], er_m=st['er_m'])['z0']
        z_after = fs.impedance(h_deep, st['t_outer'], w_eff, st['er'],
                               tm=st['tm'], er_m=st['er_m'])['z0']
        if z_before >= 0.90 * target_z_ohm:
            continue
        for L in layers:
            void_layer = adj_plane[L]
            poly = _rect_poly(x0 - margin_mm, y0 - margin_mm, x1 + margin_mm, y1 + margin_mm)
            antipads.append(dict(
                name=f"antipad_{ref}_{p.get('num', '')}_{void_layer}",
                layer=void_layer,
                polygon=poly,
                kind='pad_antipad',
                ref=ref,
                net_name=nm,
                z_before_ohm=round(z_before, 2),
                z_after_ohm=round(z_after, 2),
            ))
    if merge_gap_mm and merge_gap_mm > 0.0:
        antipads = merge_rect_antipads(antipads, gap_merge=merge_gap_mm, avoid_pts=avoid_pts)
    return antipads


def _find_diff_via_pairs(problem_d, solution_d, max_pair_dist=1.4):
    """Return list of matched differential via pairs `(dp_name, vp, vn)` from problem + solution."""
    lnames = _layer_names(problem_d)
    l_idx = {nm: i for i, nm in enumerate(lnames)}
    id2nm = {n['id']: n['name'] for n in problem_d.get('nets', ())}
    vias_by_net = defaultdict(list)

    for src in (problem_d.get('vias', ()), (solution_d or {}).get('vias', ())):
        for v in src:
            nm = v.get('net_name') or id2nm.get(v.get('net'), '')
            if not nm:
                continue
            sp = v.get('span') or v.get('layers') or [lnames[0], lnames[-1]]
            if len(sp) >= 2 and sp[0] in l_idx and sp[-1] in l_idx:
                span = [sp[0], sp[-1]]
            else:
                span = [lnames[0], lnames[-1]]
            vias_by_net[nm].append(dict(
                net_name=nm, pos=[float(v['pos'][0]), float(v['pos'][1])],
                diameter=float(v.get('diameter', 0.30)),
                drill=float(v.get('drill', 0.15)),
                span=span,
            ))

    pairs = []
    for dp in problem_d.get('diff_pairs', ()):
        vp_list = vias_by_net.get(dp['p'], [])
        vn_list = vias_by_net.get(dp['n'], [])
        used_n = set()
        for vp in vp_list:
            i0, i1 = sorted((l_idx[vp['span'][0]], l_idx[vp['span'][-1]]))
            best = None
            for j, vn in enumerate(vn_list):
                if j in used_n:
                    continue
                j0, j1 = sorted((l_idx[vn['span'][0]], l_idx[vn['span'][-1]]))
                if i1 < j0 or j1 < i0:
                    continue
                d = math.hypot(vp['pos'][0] - vn['pos'][0], vp['pos'][1] - vn['pos'][1])
                if 0.12 <= d <= max_pair_dist and (best is None or d < best[0]):
                    best = (d, j, vn)
            if best is not None:
                used_n.add(best[1])
                pairs.append((dp.get('name', dp['p']), vp, best[2]))
    return pairs


def generate_diff_via_antipads(problem_d, solution_d, margin_mm=0.14):
    """Generate shared oval/stadium antipads on spanned internal plane layers around diff via pairs."""
    lnames = _layer_names(problem_d)
    l_idx = {nm: i for i, nm in enumerate(lnames)}
    planes = _plane_layers(problem_d)
    pairs = _find_diff_via_pairs(problem_d, solution_d)
    antipads = []
    for k, (dp_name, vp, vn) in enumerate(pairs):
        i0, i1 = sorted((l_idx[vp['span'][0]], l_idx[vp['span'][-1]]))
        j0, j1 = sorted((l_idx[vn['span'][0]], l_idx[vn['span'][-1]]))
        lo, hi = min(i0, j0), max(i1, j1)
        rad = 0.5 * max(vp['diameter'], vn['diameter']) + margin_mm
        poly = _stadium_polygon(vp['pos'], vn['pos'], rad, n_arc=8)
        for li in range(lo, hi + 1):
            L = lnames[li]
            if L in planes:
                antipads.append(dict(
                    name=f'via_antipad_{dp_name}_{k}_{L}',
                    layer=L,
                    polygon=poly,
                    kind='diff_via_antipad',
                    diff_pair=dp_name,
                ))
    return antipads


def add_gssg_return_vias(problem_d, solution_d, gnd_net='GND', via_d=0.35, via_drill=0.15,
                         offsets=(0.55, 0.70, 0.85, 1.05), cu_cl=0.115, hole_cl=0.195,
                         via_pad_gap=None):
    """Place symmetric twin GND stitching vias straddling every differential layer-transition via pair.

    Tries inline GSSG (`vp - off*u, vn + off*u`) and broadside coplanar (`mid +/- off*n`) twin placements
    at ascending `offsets`, committing symmetric twin pairs whenever both sites pass exact clearance
    against all tracks, vias, pads (including FO-CLR-2 solder-mask dam `via_pad_gap` against same-net
    GND SMD pads), and board edges.

    Mutates `solution_d['vias']` by appending the placed GND vias and returns `(added_vias, stats)`.
    """
    from . import viapad as _viapad
    vp_gap = _viapad.gap_of(problem_d) if via_pad_gap is None else float(via_pad_gap)
    lnames = _layer_names(problem_d)
    l_idx = {nm: i for i, nm in enumerate(lnames)}
    id2nm = {n['id']: n['name'] for n in problem_d.get('nets', ())}

    # Resolve board bounding box from outline
    bx0, by0, bx1, by1 = 1e9, 1e9, -1e9, -1e9
    for poly in problem_d.get('outline', ()):
        for q in poly.get('outer', ()):
            bx0, by0 = min(bx0, q[0]), min(by0, q[1])
            bx1, by1 = max(bx1, q[0]), max(by1, q[1])
    if bx0 >= bx1:
        bx0, by0, bx1, by1 = 0.0, 0.0, 200.0, 200.0

    # Collect obstacle tracks (including sampled PCB_ARC curved chords), vias, and pads
    obs_tracks = []
    for src in (problem_d.get('tracks', ()), solution_d.get('tracks', ())):
        for t in src:
            nm = t.get('net_name') or id2nm.get(t.get('net'), '')
            if nm == gnd_net:
                continue
            w_t = float(t['width'])
            if t.get('arc') and 'mid' in t:
                for (cx0, cy0, cx1, cy1) in _sample_arc_chords(t, n=6):
                    obs_tracks.append((t['layer'], cx0, cy0, cx1, cy1, w_t))
            else:
                obs_tracks.append((t['layer'], float(t['a'][0]), float(t['a'][1]),
                                   float(t['b'][0]), float(t['b'][1]), w_t))

    obs_vias = []
    gnd_vias = []
    for src in (problem_d.get('vias', ()), solution_d.get('vias', ())):
        for v in src:
            nm = v.get('net_name') or id2nm.get(v.get('net'), '')
            sp = v.get('span') or v.get('layers') or [lnames[0], lnames[-1]]
            rec = (float(v['pos'][0]), float(v['pos'][1]),
                   float(v.get('diameter', 0.35)), float(v.get('drill', 0.15)),
                   sp[0] if sp[0] in l_idx else lnames[0],
                   sp[-1] if sp[-1] in l_idx else lnames[-1], nm)
            if nm == gnd_net:
                gnd_vias.append(rec)
            else:
                obs_vias.append(rec)

    obs_pads = []
    smd_pads = []
    for p in problem_d.get('pads', ()):
        nm = id2nm.get(p.get('net', 0), '')
        x0, y0, x1, y1 = _pad_bbox(p)
        kind = p.get('kind') or ('smd' if not p.get('hole') else 'thru')
        if kind in ('smd', 'conn'):
            smd_pads.append((x0, y0, x1, y1))
        if nm == gnd_net:
            continue
        obs_pads.append((x0, y0, x1, y1, set(p.get('layers', ()))))

    r_cu, r_dr = 0.5 * via_d, 0.5 * via_drill

    def _clear(vx, vy):
        if not (bx0 + 1.2 <= vx <= bx1 - 1.2 and by0 + 1.2 <= vy <= by1 - 1.2):
            return False
        for (_, ax, ay, bx, by, w) in obs_tracks:
            d = _pt_seg_dist(vx, vy, ax, ay, bx, by)
            if d < r_cu + 0.5 * w + cu_cl or d < r_dr + 0.5 * w + hole_cl:
                return False
        for (ox, oy, od, odr, *_) in obs_vias:
            d = math.hypot(vx - ox, vy - oy)
            if d < r_cu + 0.5 * od + cu_cl or d < r_dr + 0.5 * odr + hole_cl:
                return False
        for (ox, oy, od, odr, *_) in gnd_vias:
            d = math.hypot(vx - ox, vy - oy)
            if d < r_dr + 0.5 * odr + hole_cl:
                return False
        for (x0, y0, x1, y1, _) in obs_pads:
            dx = max(x0 - vx, 0.0, vx - x1)
            dy = max(y0 - vy, 0.0, vy - y1)
            d = math.hypot(dx, dy)
            if d < r_cu + cu_cl or d < r_dr + hole_cl:
                return False
        if vp_gap > 0.0:
            for (x0, y0, x1, y1) in smd_pads:
                dx = max(x0 - vx, 0.0, vx - x1)
                dy = max(y0 - vy, 0.0, vy - y1)
                if math.hypot(dx, dy) < r_cu + vp_gap - 1e-6:
                    return False
        return True

    pairs = _find_diff_via_pairs(problem_d, solution_d)
    added = []
    twins_placed = 0
    singles_placed = 0

    for (dp_name, vp, vn) in pairs:
        px, py = vp['pos']
        nx_, ny_ = vn['pos']
        dx, dy = nx_ - px, ny_ - py
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            continue
        ux, uy = dx / dist, dy / dist
        qx, qy = -uy, ux
        mx, my = 0.5 * (px + nx_), 0.5 * (py + ny_)

        # Skip if twin GND return vias already straddle this pair within 1.1 mm
        near_g = [g for g in gnd_vias if math.hypot(g[0] - mx, g[1] - my) <= 1.1]
        if len(near_g) >= 2:
            continue

        placed_twin = False
        for off in offsets:
            # Candidate 1: inline GSSG (flanking vp and vn along pair axis)
            # Candidate 2: broadside coplanar (flanking midpoint perpendicular to pair axis)
            cand_pairs = [
                ((round(px - off * ux, 4), round(py - off * uy, 4)),
                 (round(nx_ + off * ux, 4), round(ny_ + off * uy, 4))),
                ((round(mx + off * qx, 4), round(my + off * qy, 4)),
                 (round(mx - off * qx, 4), round(my - off * qy, 4))),
            ]
            for (g1, g2) in cand_pairs:
                if math.hypot(g1[0] - g2[0], g1[1] - g2[1]) < 2.0 * r_dr + hole_cl:
                    continue
                if _clear(g1[0], g1[1]) and _clear(g2[0], g2[1]):
                    for gx, gy in (g1, g2):
                        gv = dict(net_name=gnd_net, pos=[gx, gy], diameter=via_d, drill=via_drill,
                                  span=[lnames[0], lnames[-1]], via_type='through', gssg_pair=dp_name)
                        solution_d.setdefault('vias', []).append(gv)
                        added.append(gv)
                        gnd_vias.append((gx, gy, via_d, via_drill, lnames[0], lnames[-1], gnd_net))
                    twins_placed += 1
                    placed_twin = True
                    break
            if placed_twin:
                break

        if not placed_twin and len(near_g) == 0:
            # Fallback: place a single clean guard via on whichever side fits
            for off in offsets:
                for gx, gy in (
                    (round(px - off * ux, 4), round(py - off * uy, 4)),
                    (round(nx_ + off * ux, 4), round(ny_ + off * uy, 4)),
                    (round(mx + off * qx, 4), round(my + off * qy, 4)),
                    (round(mx - off * qx, 4), round(my - off * qy, 4)),
                ):
                    if _clear(gx, gy):
                        gv = dict(net_name=gnd_net, pos=[gx, gy], diameter=via_d, drill=via_drill,
                                  span=[lnames[0], lnames[-1]], via_type='through', gssg_pair=dp_name)
                        solution_d.setdefault('vias', []).append(gv)
                        added.append(gv)
                        gnd_vias.append((gx, gy, via_d, via_drill, lnames[0], lnames[-1], gnd_net))
                        singles_placed += 1
                        break
                else:
                    continue
                break

    stats = dict(diff_via_pairs=len(pairs), twins_placed=twins_placed,
                 singles_placed=singles_placed, total_added=len(added))
    return added, stats


def minimize_via_spans(problem_d, solution_d, via_types=None, exact=False, gnd_nets=('GND', 'DGND', 'AGND', 'PGND')):
    """Shrink every signal via in `solution_d['vias']` to the tightest legal via span covering its
    actually connected layers (`[min_connected_layer, max_connected_layer]`), eliminating unnecessary stubs.

    When `exact=True`, allows synthesizing exact `[min_layer, max_layer]` blind/buried spans even if not
    enumerated in `via_types`. Mutates `solution_d['vias']` in place and returns a summary dict.
    """
    lnames = _layer_names(problem_d)
    l_idx = {nm: i for i, nm in enumerate(lnames)}
    nl_tot = max(2, len(lnames))
    st = _extract_stackup(problem_d)
    id2nm = {n['id']: n['name'] for n in problem_d.get('nets', ())}
    gnd_set = {g.upper() for g in gnd_nets}

    # Build legal via spans from via_types
    vtypes = list(via_types or problem_d.get('via_types') or (problem_d.get('rules') or {}).get('via_types') or ())
    legal_spans = []
    for vt in vtypes:
        sp = vt.get('span') or vt.get('layers')
        if isinstance(sp, (list, tuple)) and len(sp) >= 2 and sp[0] in l_idx and sp[-1] in l_idx:
            i0, i1 = sorted((l_idx[sp[0]], l_idx[sp[-1]]))
            legal_spans.append((i1 - i0, i0, i1, [lnames[i0], lnames[i1]], vt))
    legal_spans.sort(key=lambda x: x[0])

    # Index tracks and pads per net for fast connectivity lookup
    tracks_by_net = defaultdict(list)
    for src in (problem_d.get('tracks', ()), solution_d.get('tracks', ())):
        for t in src:
            nm = t.get('net_name') or id2nm.get(t.get('net'), '')
            if nm and t['layer'] in l_idx:
                tracks_by_net[nm].append((l_idx[t['layer']], float(t['a'][0]), float(t['a'][1]),
                                          float(t['b'][0]), float(t['b'][1])))
    pads_by_net = defaultdict(list)
    for p in problem_d.get('pads', ()):
        nm = id2nm.get(p.get('net', 0), '')
        if nm:
            x0, y0, x1, y1 = _pad_bbox(p)
            ls = [l_idx[L] for L in p.get('layers', ()) if L in l_idx]
            if ls:
                pads_by_net[nm].append((x0, y0, x1, y1, ls))

    shrunk = 0
    stub_before_tot = 0.0
    stub_after_tot = 0.0
    max_stub_before = 0.0
    max_stub_after = 0.0

    for v in solution_d.get('vias', ()):
        nm = v.get('net_name') or id2nm.get(v.get('net'), '')
        if not nm or nm.upper() in gnd_set:
            continue
        sp = v.get('span') or [lnames[0], lnames[-1]]
        if sp[0] not in l_idx or sp[-1] not in l_idx:
            continue
        cur_lo, cur_hi = sorted((l_idx[sp[0]], l_idx[sp[-1]]))
        vx, vy = float(v['pos'][0]), float(v['pos'][1])
        conn = set()
        for (li, ax, ay, bx, by) in tracks_by_net.get(nm, ()):
            if cur_lo <= li <= cur_hi and _pt_seg_dist(vx, vy, ax, ay, bx, by) < 0.06:
                conn.add(li)
        for (x0, y0, x1, y1, ls) in pads_by_net.get(nm, ()):
            if x0 - 0.05 <= vx <= x1 + 0.05 and y0 - 0.05 <= vy <= y1 + 0.05:
                for li in ls:
                    if cur_lo <= li <= cur_hi:
                        conn.add(li)
        if len(conn) < 2:
            continue
        req_lo, req_hi = min(conn), max(conn)
        stub_b = st['board_t'] * max(req_lo - cur_lo, cur_hi - req_hi) / (nl_tot - 1)
        stub_before_tot += stub_b
        max_stub_before = max(max_stub_before, stub_b)

        best_lo, best_hi = cur_lo, cur_hi
        if exact:
            best_lo, best_hi = req_lo, req_hi
        else:
            for (_span_len, i0, i1, _sp, _vt) in legal_spans:
                if i0 <= req_lo and req_hi <= i1:
                    if (i1 - i0) < (best_hi - best_lo):
                        best_lo, best_hi = i0, i1
                    break

        if (best_lo, best_hi) != (cur_lo, cur_hi):
            v['span'] = [lnames[best_lo], lnames[best_hi]]
            if best_lo == 0 and best_hi == nl_tot - 1:
                v['via_type'] = 'through'
            elif best_lo == 0 or best_hi == nl_tot - 1:
                v['via_type'] = 'microvia' if (best_hi - best_lo) == 1 else 'blind'
            else:
                v['via_type'] = 'buried'
            shrunk += 1

        stub_a = st['board_t'] * max(req_lo - best_lo, best_hi - req_hi) / (nl_tot - 1)
        stub_after_tot += stub_a
        max_stub_after = max(max_stub_after, stub_a)

    return dict(
        vias_shrunk=shrunk,
        total_stub_before_mm=round(stub_before_tot, 3),
        total_stub_after_mm=round(stub_after_tot, 3),
        max_stub_before_mm=round(max_stub_before, 3),
        max_stub_after_mm=round(max_stub_after, 3),
    )


def export_backdrill_table(problem_d, solution_d, f_nyquist_ghz=16.0, stub_threshold_mm=0.25,
                           stackup=None, overdrill_mm=0.20, keepback_mm=0.10,
                           csv_path=None, json_path=None):
    """Export IPC-4761 backdrill table for remaining through-vias with stubs > `stub_threshold_mm`
    or quarter-wave resonance `< 2 * f_nyquist_ghz`.

    Returns list of backdrill records (and writes CSV/JSON if paths are given).
    """
    lnames = _layer_names(problem_d)
    l_idx = {nm: i for i, nm in enumerate(lnames)}
    nl_tot = max(2, len(lnames))
    st = _extract_stackup(problem_d, stackup)
    id2nm = {n['id']: n['name'] for n in problem_d.get('nets', ())}

    tracks_by_net = defaultdict(list)
    for src in (problem_d.get('tracks', ()), solution_d.get('tracks', ())):
        for t in src:
            nm = t.get('net_name') or id2nm.get(t.get('net'), '')
            if nm and t['layer'] in l_idx:
                tracks_by_net[nm].append((l_idx[t['layer']], float(t['a'][0]), float(t['a'][1]),
                                          float(t['b'][0]), float(t['b'][1])))

    hs_nets = set()
    for dp in problem_d.get('diff_pairs', ()):
        hs_nets.add(dp['p'])
        hs_nets.add(dp['n'])
    for lg in problem_d.get('length_groups', ()):
        hs_nets.update(lg.get('nets', ()))

    rows = []
    for src in (problem_d.get('vias', ()), solution_d.get('vias', ())):
        for v in src:
            nm = v.get('net_name') or id2nm.get(v.get('net'), '')
            if hs_nets and nm not in hs_nets:
                continue
            sp = v.get('span') or [lnames[0], lnames[-1]]
            if sp[0] not in l_idx or sp[-1] not in l_idx:
                continue
            lo, hi = sorted((l_idx[sp[0]], l_idx[sp[-1]]))
            # Only through-vias (reaching outer surface) can be mechanically backdrilled
            if not (lo == 0 and hi == nl_tot - 1):
                continue
            vx, vy = float(v['pos'][0]), float(v['pos'][1])
            conn = {li for (li, ax, ay, bx, by) in tracks_by_net.get(nm, ())
                    if _pt_seg_dist(vx, vy, ax, ay, bx, by) < 0.06}
            if not conn:
                continue
            c_min, c_max = min(conn), max(conn)
            stub_top = st['board_t'] * c_min / (nl_tot - 1)
            stub_bot = st['board_t'] * ((nl_tot - 1) - c_max) / (nl_tot - 1)
            for side, stub_mm, mnc_idx in (('Top', stub_top, c_min), ('Bottom', stub_bot, c_max)):
                if stub_mm <= 0.05:
                    continue
                f_res = (_C0 / (4.0 * (stub_mm * 1e-3) * math.sqrt(st['er']))) / 1e9
                if stub_mm >= stub_threshold_mm or f_res < 2.0 * f_nyquist_ghz:
                    depth = max(0.0, stub_mm - keepback_mm)
                    rows.append(dict(
                        net=nm, x_mm=round(vx, 4), y_mm=round(vy, 4),
                        side=side, must_not_cut_layer=lnames[mnc_idx],
                        stub_mm=round(stub_mm, 3), f_res_ghz=round(f_res, 2),
                        backdrill_depth_mm=round(depth, 3),
                        backdrill_diameter_mm=round(float(v.get('drill', 0.15)) + overdrill_mm, 3),
                    ))
    if csv_path and rows:
        p = Path(csv_path)
        with p.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    elif csv_path:
        Path(csv_path).write_text('net,x_mm,y_mm,side,must_not_cut_layer,stub_mm,f_res_ghz,backdrill_depth_mm,backdrill_diameter_mm\n')
    if json_path:
        Path(json_path).write_text(json.dumps(rows, indent=2))
    return rows
