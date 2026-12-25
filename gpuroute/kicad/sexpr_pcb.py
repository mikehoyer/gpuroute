"""Pure-Python S-expression reader and writer for KiCad 7 / 8 / 9 / 10 / 11 `.kicad_pcb` files.

Enables full headless export (`export_problem_sexpr`) and solution import (`import_solution_sexpr`)
without requiring SWIG `pcbnew`, remaining forward-compatible with KiCad 10 and KiCad 11 (where
SWIG `pcbnew` is removed).
"""
import hashlib
import json
import math
import os
import re
import sys

try:
    from . import dru, export as _exp
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import dru  # noqa: E402
    import export as _exp  # noqa: E402


# ====================================================================== fast iterative S-expression parser
_TOK_RE = re.compile(
    r'\s*(?:(\()|(\))|"((?:\\.|[^"\\])*)"|([^\s()"]+))',
    re.DOTALL,
)

_UNESC_MAP = {'n': '\n', 'r': '\r', 't': '\t', '"': '"', '\\': '\\'}


def _unescape(s):
    if '\\' not in s:
        return s
    out = []
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c == '\\' and i + 1 < n:
            out.append(_UNESC_MAP.get(s[i + 1], s[i + 1]))
            i += 2
        else:
            out.append(c)
            i += 1
    return ''.join(out)


def parse_sexpr(text):
    """Iterative, non-recursive KiCad S-expression parser -> nested Python lists/strings."""
    stack = [[]]
    pos = 0
    n = len(text)
    while pos < n:
        m = _TOK_RE.match(text, pos)
        if not m:
            break
        pos = m.end()
        op, cl, qs, bare = m.groups()
        if op is not None:
            lst = []
            stack[-1].append(lst)
            stack.append(lst)
        elif cl is not None:
            if len(stack) > 1:
                stack.pop()
        elif qs is not None:
            stack[-1].append(_unescape(qs))
        elif bare is not None:
            stack[-1].append(bare)
    return stack[0]


def _tag(node):
    return node[0] if isinstance(node, list) and node and isinstance(node[0], str) else None


def _child(node, name):
    for item in node[1:]:
        if _tag(item) == name:
            return item
    return None


def _children(node, name):
    return [item for item in node[1:] if _tag(item) == name]


def _has_flag(node, name):
    """Handle both KiCad 7 `(locked)` / bare `locked` and KiCad 8/9/10 `(locked yes)`."""
    for item in node[1:]:
        if item == name:
            return True
        if isinstance(item, list) and item and item[0] == name:
            if len(item) == 1:
                return True
            if str(item[1]).lower() in ('yes', 'true', '1'):
                return True
            return False
    return False


def _flt(val, default=0.0):
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _r6(v):
    return round(float(v), 6)


def _xy(x, y):
    return [_r6(x), _r6(y)]


def _quote(s):
    s = str(s)
    esc = s.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n')
    return f'"{esc}"'


def _fmt_num(v):
    s = f'{float(v):.6f}'.rstrip('0').rstrip('.')
    return '0' if s in ('', '-0') else s


# ====================================================================== geometry & outline helpers
def _pts_from_node(pts_node):
    if not pts_node:
        return []
    out = []
    for item in pts_node[1:]:
        t = _tag(item)
        if t == 'xy' and len(item) >= 3:
            out.append(_xy(_flt(item[1]), _flt(item[2])))
        elif t == 'arc':
            s = _child(item, 'start')
            m = _child(item, 'mid')
            e = _child(item, 'end')
            if s and m and e:
                ap = _exp.arc_points(
                    [_flt(s[1]), _flt(s[2])],
                    [_flt(m[1]), _flt(m[2])],
                    [_flt(e[1]), _flt(e[2])],
                    0.01,
                )
                for p in ap[:-1]:
                    out.append(_xy(p[0], p[1]))
    return out


def _point_in_ring(pt, ring):
    x, y = pt
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-30) + xi):
            inside = not inside
        j = i
    return inside


def _ring_area(ring):
    return abs(0.5 * sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(ring, ring[1:] + ring[:1])))


def _chain_open_polylines(chains, tol=0.02):
    """Chain open edge polylines (from Edge.Cuts gr_line/gr_arc) into closed rings."""
    rem = [list(c) for c in chains if len(c) >= 2]
    rings = []
    while rem:
        cur = rem.pop(0)
        progressed = True
        while progressed:
            progressed = False
            if len(cur) >= 3 and math.hypot(cur[0][0] - cur[-1][0], cur[0][1] - cur[-1][1]) <= tol:
                break
            ex, ey = cur[-1]
            best_i, best_rev, best_d = -1, False, tol + 1.0
            for idx, seg in enumerate(rem):
                d0 = math.hypot(seg[0][0] - ex, seg[0][1] - ey)
                if d0 < best_d:
                    best_d, best_i, best_rev = d0, idx, False
                d1 = math.hypot(seg[-1][0] - ex, seg[-1][1] - ey)
                if d1 < best_d:
                    best_d, best_i, best_rev = d1, idx, True
            if best_i >= 0 and best_d <= tol:
                seg = rem.pop(best_i)
                if best_rev:
                    seg = list(reversed(seg))
                cur.extend(seg[1:])
                progressed = True
            else:
                # Also try prepending to cur[0]
                sx, sy = cur[0]
                best_i, best_rev, best_d = -1, False, tol + 1.0
                for idx, seg in enumerate(rem):
                    d1 = math.hypot(seg[-1][0] - sx, seg[-1][1] - sy)
                    if d1 < best_d:
                        best_d, best_i, best_rev = d1, idx, False
                    d0 = math.hypot(seg[0][0] - sx, seg[0][1] - sy)
                    if d0 < best_d:
                        best_d, best_i, best_rev = d0, idx, True
                if best_i >= 0 and best_d <= tol:
                    seg = rem.pop(best_i)
                    if best_rev:
                        seg = list(reversed(seg))
                    cur = seg[:-1] + cur
                    progressed = True
        if len(cur) >= 3:
            if math.hypot(cur[0][0] - cur[-1][0], cur[0][1] - cur[-1][1]) <= tol:
                cur = cur[:-1]
            if len(cur) >= 3:
                rings.append(_exp.canon_ring([_xy(p[0], p[1]) for p in cur]))
    return rings


def _nest_rings(rings):
    """Group closed rings into [{outer: [...], holes: [[...], ...]}] matching KiCad SHAPE_POLY_SET."""
    if not rings:
        return []
    # Sort descending by area so enclosing outer rings come before inner holes
    ordered = sorted(rings, key=_ring_area, reverse=True)
    parents = [-1] * len(ordered)
    depths = [0] * len(ordered)
    for i, r in enumerate(ordered):
        pt = r[0]
        # Tightest enclosing larger ring (last one in area-descending order that contains pt)
        for j in range(i - 1, -1, -1):
            if _point_in_ring(pt, ordered[j]):
                parents[i] = j
                depths[i] = depths[j] + 1
                break
    outers = {}
    for i, r in enumerate(ordered):
        if depths[i] % 2 == 0:
            outers[i] = dict(outer=r, holes=[])
    for i, r in enumerate(ordered):
        if depths[i] % 2 == 1:
            p = parents[i]
            if p in outers:
                outers[p]['holes'].append(r)
    res = []
    for entry in outers.values():
        entry['holes'] = sorted(entry['holes'])
        res.append(entry)
    return sorted(res, key=lambda r: (r['outer'], r['holes']))


def _circle_ring(cx, cy, radius, max_err):
    r = max(float(radius), 1e-6)
    err = max(float(max_err), 1e-4)
    step = 2.0 * math.acos(max(-1.0, min(1.0, 1.0 - err / r))) if r > err else math.pi / 4.0
    n = max(8, int(math.ceil(2.0 * math.pi / step)))
    pts = [_xy(cx + r * math.cos(2.0 * math.pi * k / n), cy + r * math.sin(2.0 * math.pi * k / n)) for k in range(n)]
    return _exp.canon_ring(pts)


def _expand_layer_specs(specs, cu_names):
    """Expand KiCad layer specs ('*.Cu', 'F&B.Cu', 'F.Cu', ...) to ordered copper layer names."""
    cu_set = set(cu_names)
    found = set()
    for sp in specs:
        if sp == '*.Cu':
            found.update(cu_names)
        elif sp == 'F&B.Cu' and cu_names:
            found.add(cu_names[0])
            found.add(cu_names[-1])
        elif sp in cu_set:
            found.add(sp)
    return [c for c in cu_names if c in found]


# ====================================================================== S-expression -> gpuroute problem.json
def _extract_edge_cuts(root, max_err):
    closed_rings = []
    open_chains = []

    def _collect_item(item, xf=None):
        tag = _tag(item)
        if tag not in ('gr_line', 'gr_arc', 'gr_rect', 'gr_poly', 'gr_circle',
                       'fp_line', 'fp_arc', 'fp_rect', 'fp_poly', 'fp_circle'):
            return
        lay = _child(item, 'layer')
        if not lay or len(lay) < 2 or lay[1] != 'Edge.Cuts':
            return

        def _p(x, y):
            if xf is not None:
                return xf(x, y)
            return _xy(x, y)

        if tag in ('gr_line', 'fp_line'):
            s, e = _child(item, 'start'), _child(item, 'end')
            if s and e:
                open_chains.append([_p(_flt(s[1]), _flt(s[2])), _p(_flt(e[1]), _flt(e[2]))])
        elif tag in ('gr_arc', 'fp_arc'):
            s, m, e = _child(item, 'start'), _child(item, 'mid'), _child(item, 'end')
            if s and m and e:
                p0 = _p(_flt(s[1]), _flt(s[2]))
                pm = _p(_flt(m[1]), _flt(m[2]))
                p1 = _p(_flt(e[1]), _flt(e[2]))
                ap = _exp.arc_points(p0, pm, p1, max_err)
                open_chains.append([_xy(q[0], q[1]) for q in ap])
        elif tag in ('gr_rect', 'fp_rect'):
            s, e = _child(item, 'start'), _child(item, 'end')
            if s and e:
                x0, y0 = _flt(s[1]), _flt(s[2])
                x1, y1 = _flt(e[1]), _flt(e[2])
                closed_rings.append(_exp.canon_ring([_p(x0, y0), _p(x1, y0), _p(x1, y1), _p(x0, y1)]))
        elif tag in ('gr_poly', 'fp_poly'):
            pts = _pts_from_node(_child(item, 'pts'))
            if len(pts) >= 3:
                closed_rings.append(_exp.canon_ring([_p(q[0], q[1]) for q in pts]))
        elif tag in ('gr_circle', 'fp_circle'):
            c, e = _child(item, 'center'), _child(item, 'end')
            if c and e:
                cp = _p(_flt(c[1]), _flt(c[2]))
                ep = _p(_flt(e[1]), _flt(e[2]))
                r = math.hypot(ep[0] - cp[0], ep[1] - cp[1])
                closed_rings.append(_circle_ring(cp[0], cp[1], r, max_err))

    for item in root[1:]:
        t = _tag(item)
        if t in ('gr_line', 'gr_arc', 'gr_rect', 'gr_poly', 'gr_circle'):
            _collect_item(item)
        elif t == 'footprint':
            at = _child(item, 'at')
            fx = _flt(at[1]) if at and len(at) >= 3 else 0.0
            fy = _flt(at[2]) if at and len(at) >= 3 else 0.0
            fang = _flt(at[3]) if at and len(at) >= 4 else 0.0

            def _xf(lx, ly, fx_=fx, fy_=fy, fa_=fang):
                rx, ry = _exp.rot(lx, ly, fa_)
                return _xy(fx_ + rx, fy_ + ry)

            for sub in item[1:]:
                _collect_item(sub, xf=_xf)

    all_rings = closed_rings + _chain_open_polylines(open_chains)
    return _nest_rings(all_rings)


def _pad_shape_sexpr(shape_kind, pos, sx, sy, ang, ox, oy, rratio, pad_node, max_err):
    px, py = pos

    def place(local):
        pts = []
        for (x, y) in local:
            rx, ry = _exp.rot(x + ox, y + oy, ang)
            pts.append(_xy(px + rx, py + ry))
        return pts

    if shape_kind == 'circle':
        return place([(0.0, 0.0)]), _r6(sx / 2.0)
    if shape_kind == 'oval':
        if abs(sx - sy) < 1e-9:
            return place([(0.0, 0.0)]), _r6(sx / 2.0)
        if sx > sy:
            h = (sx - sy) / 2.0
            return place([(-h, 0.0), (h, 0.0)]), _r6(sy / 2.0)
        h = (sy - sx) / 2.0
        return place([(0.0, -h), (0.0, h)]), _r6(sx / 2.0)
    if shape_kind == 'rect':
        return place([(-sx / 2.0, -sy / 2.0), (sx / 2.0, -sy / 2.0),
                      (sx / 2.0, sy / 2.0), (-sx / 2.0, sy / 2.0)]), 0.0
    if shape_kind == 'roundrect':
        r = min(sx, sy) * min(max(rratio, 0.0), 0.5)
        a, b = sx / 2.0 - r, sy / 2.0 - r
        return place([(-a, -b), (a, -b), (a, b), (-a, b)]), _r6(r)
    if shape_kind == 'trapezoid':
        # Check optional (rect_delta dx dy)
        rd = _child(pad_node, 'rect_delta')
        dx = _flt(rd[1]) if rd and len(rd) >= 3 else 0.0
        dy = _flt(rd[2]) if rd and len(rd) >= 3 else 0.0
        hx, hy = sx / 2.0, sy / 2.0
        local = [(-hx - dx / 2.0, -hy + dy / 2.0), (hx + dx / 2.0, -hy - dy / 2.0),
                 (hx - dx / 2.0, hy + dy / 2.0), (-hx + dx / 2.0, hy - dy / 2.0)]
        return _exp.canon_ring(place(local)), _r6(max_err)
    if shape_kind == 'custom':
        prim = _child(pad_node, 'primitives')
        if prim:
            for sub in prim[1:]:
                if _tag(sub) == 'gr_poly':
                    pts = _pts_from_node(_child(sub, 'pts'))
                    if len(pts) >= 3:
                        return _exp.canon_ring(place([(q[0], q[1]) for q in pts])), _r6(max_err)
        return place([(-sx / 2.0, -sy / 2.0), (sx / 2.0, -sy / 2.0),
                      (sx / 2.0, sy / 2.0), (-sx / 2.0, sy / 2.0)]), _r6(max_err)
    return place([(-sx / 2.0, -sy / 2.0), (sx / 2.0, -sy / 2.0),
                  (sx / 2.0, sy / 2.0), (-sx / 2.0, sy / 2.0)]), 0.0


def _hole_shape_sexpr(drill_node, pos, ang):
    if not drill_node or len(drill_node) < 2:
        return None
    oblong = False
    nums = []
    ox = oy = 0.0
    for item in drill_node[1:]:
        if item == 'oval':
            oblong = True
        elif isinstance(item, list) and _tag(item) == 'offset' and len(item) >= 3:
            ox, oy = _flt(item[1]), _flt(item[2])
        elif isinstance(item, str):
            try:
                nums.append(float(item))
            except ValueError:
                pass
    if not nums:
        return None
    dx = nums[0]
    dy = nums[1] if len(nums) >= 2 else dx
    if dx <= 0.0 or dy <= 0.0:
        return None
    px, py = pos
    if not oblong or abs(dx - dy) < 1e-9:
        rx, ry = _exp.rot(ox, oy, ang)
        return dict(pts=[_xy(px + rx, py + ry)], r=_r6(min(dx, dy) / 2.0))
    if dx > dy:
        h = (dx - dy) / 2.0
        loc = [(-h, 0.0), (h, 0.0)]
    else:
        h = (dy - dx) / 2.0
        loc = [(0.0, -h), (0.0, h)]
    pts = []
    for (x, y) in loc:
        rx, ry = _exp.rot(x + ox, y + oy, ang)
        pts.append(_xy(px + rx, py + ry))
    return dict(pts=pts, r=_r6(min(dx, dy) / 2.0))


def _fp_ref_val(fp_node):
    """Extract (reference, value) supporting both KiCad 7 `(fp_text ...)` and KiCad 8/9/10 `(property ...)`."""
    ref = ''
    val = ''
    for item in fp_node[1:]:
        t = _tag(item)
        if t == 'property' and len(item) >= 3:
            if item[1] == 'Reference' and not ref:
                ref = str(item[2])
            elif item[1] == 'Value' and not val:
                val = str(item[2])
        elif t == 'fp_text' and len(item) >= 3:
            if item[1] == 'reference' and not ref:
                ref = str(item[2])
            elif item[1] == 'value' and not val:
                val = str(item[2])
    return ref, val


def export_problem_sexpr(pcb_path, pro_path=None, dru_path=None, with_fill=False,
                         physics_path=None, footprints=False, reroute_unlocked=False,
                         allow_in_pad=None, via_pad_gap=None, via_diameter=None, via_drill=None):
    """Pure-Python equivalent of `gpuroute.kicad.export.build_problem` directly from `.kicad_pcb`."""
    with open(pcb_path, 'r', encoding='utf-8') as f:
        text = f.read()
    parsed = parse_sexpr(text)
    if not parsed or _tag(parsed[0]) != 'kicad_pcb':
        raise ValueError(f'{pcb_path}: not a valid KiCad .kicad_pcb S-expression file')
    root = parsed[0]

    # ---------------- layers ----------------
    layers_node = _child(root, 'layers')
    layers = []
    if layers_node:
        for entry in layers_node[1:]:
            if not isinstance(entry, list) or len(entry) < 3:
                continue
            try:
                lid = int(entry[0])
            except ValueError:
                continue
            lname = str(entry[1])
            ltype = str(entry[2]).lower()
            if (0 <= lid <= 31 and ltype in ('signal', 'power', 'mixed', 'jumper')) or lname.endswith('.Cu'):
                typ = 'plane' if ltype == 'power' else 'signal'
                layers.append(dict(name=lname, id=lid, type=typ, routable=(typ == 'signal')))
    # Preserve canonical top-to-bottom stack order (F.Cu=0, In1.Cu..In30.Cu, B.Cu=31)
    layers.sort(key=lambda l: l['id'])
    cu_names = [l['name'] for l in layers]
    if not cu_names:
        raise ValueError(f'{pcb_path}: no copper layers found')

    # ---------------- rules / project / DRU ----------------
    max_err = 0.005  # KiCad default m_MaxError = 5 um
    if pro_path and os.path.exists(pro_path):
        with open(pro_path, 'r', encoding='utf-8') as f:
            pro = json.load(f)
        ns = pro.get('net_settings', {})
        classes = {c['name']: c for c in ns.get('classes', [])}
        patterns = ns.get('netclass_patterns') or []
        assignments = ns.get('netclass_assignments') or {}
        ds_obj = pro.get('board', {}).get('design_settings', {}) or {}
        rules_pro = ds_obj.get('rules', {}) or {}
    else:
        pro = None
        classes, patterns, assignments, ds_obj, rules_pro = {}, [], {}, {}, {}

    if 'Default' not in classes:
        classes['Default'] = dict(
            name='Default',
            clearance=float(rules_pro.get('min_clearance', 0.2)),
            track_width=float(rules_pro.get('min_track_width', 0.25)),
            via_diameter=float(rules_pro.get('min_via_diameter', 0.6)),
            via_drill=float(rules_pro.get('min_through_hole_diameter', 0.3)),
        )
    rules = dru.load(dru_path) if dru_path and os.path.exists(dru_path) else []

    # ---------------- outline ----------------
    outline = _extract_edge_cuts(root, max_err)

    # ---------------- nets ----------------
    # KiCad 7/8/9 declare top-level `(net <id> "<name>")` and reference numeric IDs on items;
    # KiCad 10+ (version >= 20260000) omits top-level `(net ...)` declarations and uses
    # name-only `(net "<name>")` directly on pads, segments, arcs, vias, and zones.
    ver_node = _child(root, 'version')
    file_version = int(_flt(ver_node[1], 0)) if ver_node and len(ver_node) >= 2 else 0

    def _collect_item_net_names(root_node):
        found = set()
        for fp in _children(root_node, 'footprint'):
            for pad in _children(fp, 'pad'):
                nn = _child(pad, 'net')
                if nn:
                    if len(nn) >= 3:
                        found.add(str(nn[2]))
                    elif len(nn) == 2 and isinstance(nn[1], str):
                        found.add(str(nn[1]))
            for z in _children(fp, 'zone'):
                nn = _child(z, 'net')
                zn = _child(z, 'net_name')
                if zn and len(zn) >= 2:
                    found.add(str(zn[1]))
                elif nn and len(nn) == 2 and isinstance(nn[1], str):
                    found.add(str(nn[1]))
        for tag in ('segment', 'arc', 'via', 'zone'):
            for item in _children(root_node, tag):
                nn = _child(item, 'net')
                zn = _child(item, 'net_name') if tag == 'zone' else None
                if zn and len(zn) >= 2:
                    found.add(str(zn[1]))
                elif nn and len(nn) >= 3:
                    found.add(str(nn[2]))
                elif nn and len(nn) == 2 and isinstance(nn[1], str):
                    found.add(str(nn[1]))
        return found

    names_in_rules = set()
    for r in rules:
        if r['condition']:
            names_in_rules.update(
                x.strip("'\"") for x in re.findall(r"NetName\s*[!=]=\s*('[^']*'|\"[^\"]*\")", r['condition'])
            )
    nets = []
    seen_net_ids = set()
    name_to_id = {'': 0}
    has_numeric_top_nets = False
    for item in _children(root, 'net'):
        if len(item) >= 3:
            try:
                code = int(item[1])
            except ValueError:
                continue
            has_numeric_top_nets = True
            name = str(item[2])
            if code in seen_net_ids:
                continue
            seen_net_ids.add(code)
            name_to_id[name] = code
            ncn = _exp.netclass_for(name, classes, patterns, assignments) if code else 'Default'
            nets.append(dict(id=code, name=name, netclass=ncn))
    if 0 not in seen_net_ids:
        seen_net_ids.add(0)
        nets.insert(0, dict(id=0, name='', netclass='Default'))

    # KiCad 10 name-only mode (or hybrid): synthesize deterministic internal IDs for any net
    # referenced by name that was not declared via top-level `(net <id> "<name>")`.
    name_only_mode = (file_version >= 20260000) or (not has_numeric_top_nets)
    if name_only_mode:
        next_id = (max(seen_net_ids) + 1) if seen_net_ids else 1
        for nm in sorted(_collect_item_net_names(root)):
            if not nm or nm in name_to_id:
                continue
            # Guard against legacy numeric token slipping in when a hybrid board mixes forms
            if has_numeric_top_nets and nm.isdigit() and int(nm) in seen_net_ids:
                continue
            name_to_id[nm] = next_id
            seen_net_ids.add(next_id)
            ncn = _exp.netclass_for(nm, classes, patterns, assignments)
            nets.append(dict(id=next_id, name=nm, netclass=ncn))
            next_id += 1
    nets.sort(key=lambda n: n['id'])

    def _resolve_net_id(net_node, net_name_node=None):
        """Resolve `(net <id> ["<name>"])` (KiCad 7/8/9) or `(net "<name>")` (KiCad 10+) -> int ID."""
        if not net_node or len(net_node) < 2:
            if net_name_node and len(net_name_node) >= 2:
                return name_to_id.get(str(net_name_node[1]), 0)
            return 0
        tok = str(net_node[1])
        if len(net_node) >= 3:
            try:
                return int(tok)
            except ValueError:
                return name_to_id.get(str(net_node[2]), 0)
        # 2-token `(net X)`: in KiCad 10+ (or when no numeric top-level nets exist) X is a net name;
        # in KiCad 7/8/9 X is a numeric ID. Check name_only_mode first so purely numeric net names work!
        if name_only_mode:
            if tok in name_to_id:
                return name_to_id[tok]
            return 0
        try:
            return int(tok)
        except ValueError:
            return name_to_id.get(tok, 0)

    def sig(n):
        return (n['netclass'], n['name'] if n['name'] in names_in_rules else '')

    sigs = sorted({sig(n) for n in nets})
    min_clear = max(float(rules_pro.get('min_clearance', 0.0) or 0.0), 0.0)
    mat, mat_pad = [], []
    via_smd = 0.0
    for sa in sigs:
        row, row_p = [], []
        for sb in sigs:
            c0 = max(_exp._nc_val(classes, sa[0], 'clearance', min_clear),
                     _exp._nc_val(classes, sb[0], 'clearance', min_clear), min_clear)
            c, cp = c0, c0
            for ta in ('Track', 'Via'):
                for tb in ('Pad', 'Track', 'Via'):
                    A = dict(NetClass=sa[0], NetName=sa[1] or '<other>', Type=ta)
                    B = dict(NetClass=sb[0], NetName=sb[1] or '<other>', Type=tb)
                    if tb == 'Pad':
                        m_t = dru.matching_min(rules, 'clearance', A, dict(B, Pad_Type='Through-hole'))
                        m_s = dru.matching_min(rules, 'clearance', A, dict(B, Pad_Type='SMD'))
                        if ta == 'Via' and m_s is not None and (m_t is None or m_s > m_t):
                            via_smd = max(via_smd, m_s)
                            m = m_t
                        else:
                            m = m_s if m_t is None else (m_t if m_s is None else max(m_t, m_s))
                    else:
                        m = dru.matching_min(rules, 'clearance', A, B)
                    if m is not None:
                        if tb == 'Pad':
                            cp = max(cp, m)
                        else:
                            c = max(c, m)
            row.append(_r6(c))
            row_p.append(_r6(cp))
        mat.append(row)
        mat_pad.append(row_p)
    sig_index = {s: i for i, s in enumerate(sigs)}

    def glob_min(ctype, default):
        m = dru.matching_min(rules, ctype, dict(Type='Track'), dict(Type='Pad'))
        return max(default, m) if m is not None else default

    edge_cl = glob_min('edge_clearance', float(rules_pro.get('min_copper_edge_clearance', 0.5) or 0.0))
    m_v = dru.matching_min(rules, 'edge_clearance', dict(Type='Via'), dict(Type='Track'))
    via_edge_cl = max(edge_cl, m_v) if m_v is not None else edge_cl
    hole_cl = glob_min('hole_clearance', float(rules_pro.get('min_hole_clearance', 0.25) or 0.0))
    h2h = glob_min('hole_to_hole', float(rules_pro.get('min_hole_to_hole', 0.25) or 0.0))

    min_track = float(rules_pro.get('min_track_width', 0.0) or 0.0)
    for r in rules:
        c = r['constraints'].get('track_width')
        if r['condition'] is None and c and 'min' in c:
            min_track = max(min_track, c['min'])

    min_via_d = float(rules_pro.get('min_via_diameter', 0.0) or 0.0)
    min_via_h = float(rules_pro.get('min_through_hole_diameter', 0.0) or 0.0)
    for n in nets:
        A = dict(NetClass=n['netclass'], NetName=n['name'], Type='Track')
        w = _exp._nc_val(classes, n['netclass'], 'track_width', 0.2)
        tw = dru.matching_opt(rules, 'track_width', A)
        if tw:
            w = tw.get('opt', max(w, tw.get('min', w)))
            if 'max' in tw:
                w = min(w, tw['max'])
        V = dict(NetClass=n['netclass'], NetName=n['name'], Type='Via')
        vd = max(_exp._nc_val(classes, n['netclass'], 'via_diameter', 0.6), min_via_d)
        vh = max(_exp._nc_val(classes, n['netclass'], 'via_drill', 0.3), min_via_h)
        m = dru.matching_opt(rules, 'via_diameter', V)
        if m and 'min' in m:
            vd = max(vd, m['min'])
        m = dru.matching_opt(rules, 'hole_size', V)
        if m and 'min' in m:
            vh = max(vh, m['min'])
        m = dru.matching_opt(rules, 'annular_width', V)
        if m and 'min' in m:
            vd = max(vd, vh + 2.0 * m['min'])
        matched = any(
            r['condition'] is None or dru.evaluate(r['condition'], A, {}) is not False
            for r in rules
            if set(r['constraints']) & {'skew', 'length', 'diff_pair_gap', 'diff_pair_uncoupled'}
        )
        n.update(
            cclass=sig_index[sig(n)],
            track_width=_r6(w),
            via_diameter=_r6(vd),
            via_drill=_r6(vh),
            clearance=_exp._nc_val(classes, n['netclass'], 'clearance', min_clear),
            matched=bool(matched),
        )

    # ---------------- footprints, pads, embedded zones & copper graphics ----------------
    pad_kind_map = {'thru_hole': 'pth', 'smd': 'smd', 'connect': 'conn', 'np_thru_hole': 'npth'}
    pads = []
    fp_records = []
    raw_zones = list(_children(root, 'zone'))
    graphics = []

    for fp in _children(root, 'footprint'):
        lib_id = str(fp[1]) if len(fp) >= 2 and isinstance(fp[1], str) else ''
        fp_layer_node = _child(fp, 'layer')
        fp_layer = str(fp_layer_node[1]) if fp_layer_node and len(fp_layer_node) >= 2 else 'F.Cu'
        is_back = (fp_layer == 'B.Cu')
        at = _child(fp, 'at')
        fx = _flt(at[1]) if at and len(at) >= 3 else 0.0
        fy = _flt(at[2]) if at and len(at) >= 3 else 0.0
        fang = _flt(at[3]) if at and len(at) >= 4 else 0.0
        ref, val = _fp_ref_val(fp)
        fp_zc_node = _child(fp, 'zone_connect')
        fp_zc = int(_flt(fp_zc_node[1], -1)) if fp_zc_node and len(fp_zc_node) >= 2 else -1

        # Net-tie detection
        net_tie_groups = _children(fp, 'net_tie_pad_groups')
        is_net_tie = bool(net_tie_groups)
        fp_pad_nets = set()
        fp_pads = _children(fp, 'pad')

        xs_bb, ys_bb = [], []
        n_pth = n_npth = 0
        for pad in fp_pads:
            if len(pad) < 4:
                continue
            pnum = str(pad[1])
            pattr = str(pad[2])
            pshape = str(pad[3])
            pat = _child(pad, 'at')
            lx = _flt(pat[1]) if pat and len(pat) >= 3 else 0.0
            ly = _flt(pat[2]) if pat and len(pat) >= 3 else 0.0
            pang = _flt(pat[3]) if pat and len(pat) >= 4 else 0.0
            rx, ry = _exp.rot(lx, ly, fang)
            bpos = _xy(fx + rx, fy + ry)

            psz = _child(pad, 'size')
            sx = _flt(psz[1]) if psz and len(psz) >= 3 else 0.0
            sy = _flt(psz[2]) if psz and len(psz) >= 3 else sx

            # Optional pad offset (KiCad 7/8/9/10: `(rect_delta ...)` or `(offset x y)`)
            off_node = _child(pad, 'offset')
            ox = _flt(off_node[1]) if off_node and len(off_node) >= 3 else 0.0
            oy = _flt(off_node[2]) if off_node and len(off_node) >= 3 else 0.0

            rr_node = _child(pad, 'roundrect_rratio')
            rratio = _flt(rr_node[1], 0.25) if rr_node and len(rr_node) >= 2 else 0.25

            pl_node = _child(pad, 'layers')
            pl_specs = [str(x) for x in pl_node[1:]] if pl_node else []
            kind = pad_kind_map.get(pattr, 'smd')
            if kind == 'npth':
                lays = []
            else:
                lays = _expand_layer_specs(pl_specs, cu_names)
                if _has_flag(pad, 'remove_unused_layers') and len(lays) > 2:
                    if _has_flag(pad, 'keep_end_layers'):
                        lays = [c for c in lays if c in (cu_names[0], cu_names[-1])]

            pnet_node = _child(pad, 'net')
            pnet = _resolve_net_id(pnet_node)
            if pnet > 0:
                fp_pad_nets.add(pnet)

            pzc_node = _child(pad, 'zone_connect')
            pzc = int(_flt(pzc_node[1], -1)) if pzc_node and len(pzc_node) >= 2 else -1
            eff_zc = pzc if pzc != -1 else (fp_zc if fp_zc != -1 else 1)

            cl_node = _child(pad, 'clearance')
            loc_cl = _flt(cl_node[1], 0.0) if cl_node and len(cl_node) >= 2 else 0.0
            sm_node = _child(pad, 'solder_mask_margin')
            mask_m = _flt(sm_node[1], 0.0) if sm_node and len(sm_node) >= 2 else 0.0

            pts, rad = _pad_shape_sexpr(pshape, bpos, sx, sy, pang, ox, oy, rratio, pad, max_err)
            shape_rec = dict(pts=pts, r=_r6(rad)) if lays else None
            hole = _hole_shape_sexpr(_child(pad, 'drill'), bpos, pang)
            if kind == 'pth':
                n_pth += 1
            elif kind == 'npth':
                n_npth += 1

            for qx, qy in pts:
                xs_bb.extend((qx - rad, qx + rad))
                ys_bb.extend((qy - rad, qy + rad))

            pads.append(dict(
                ref=ref, num=pnum, net=pnet, pos=bpos, layers=lays,
                shape=shape_rec, shapes=None, hole=hole,
                plated=(kind == 'pth'),
                zone_conn=int(eff_zc),
                spoke_angle=round((45.0 + pang) % 180.0, 3),
                kind=kind,
                local_clearance=_r6(loc_cl),
                mask_margin=_r6(mask_m),
                fp_value=val,
            ))

        # Footprint embedded zones (transform local polygon to board coordinates)
        for z in _children(fp, 'zone'):
            raw_zones.append((z, (fx, fy, fang)))

        # Footprint copper polygons (e.g. PCB inverted-F antennas / net-ties)
        allow_nets = sorted(fp_pad_nets) if (is_net_tie and fp_pad_nets) else None
        for sub in fp[1:]:
            st = _tag(sub)
            if st == 'fp_poly':
                sl = _child(sub, 'layer')
                slname = str(sl[1]) if sl and len(sl) >= 2 else ''
                if slname in cu_names:
                    lpts = _pts_from_node(_child(sub, 'pts'))
                    if len(lpts) >= 3:
                        bpts = []
                        for lx, ly in lpts:
                            rx, ry = _exp.rot(lx, ly, fang)
                            bpts.append(_xy(fx + rx, fy + ry))
                        rec = dict(net=0, layer=slname, polygon=dict(outer=_exp.canon_ring(bpts), holes=[]), r=max_err)
                        if allow_nets:
                            rec['allow_nets'] = allow_nets
                            rec['ref'] = ref
                        graphics.append(rec)

        if footprints:
            attr_node = _child(fp, 'attr')
            attrs = {str(x) for x in attr_node[1:]} if attr_node else set()
            models = []
            for mnode in _children(fp, 'model'):
                if len(mnode) >= 2 and isinstance(mnode[1], str):
                    models.append(os.path.basename(mnode[1]))
            court_rings = []
            court_chains = []
            clayer = 'B.CrtYd' if is_back else 'F.CrtYd'
            for sub in fp[1:]:
                st = _tag(sub)
                sl = _child(sub, 'layer')
                if not sl or len(sl) < 2 or sl[1] != clayer:
                    continue
                if st == 'fp_rect':
                    s, e = _child(sub, 'start'), _child(sub, 'end')
                    if s and e:
                        x0, y0, x1, y1 = _flt(s[1]), _flt(s[2]), _flt(e[1]), _flt(e[2])
                        rpts = [_xy(fx + _exp.rot(x, y, fang)[0], fy + _exp.rot(x, y, fang)[1])
                                for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
                        court_rings.append(_exp.canon_ring(rpts))
                elif st == 'fp_poly':
                    lpts = _pts_from_node(_child(sub, 'pts'))
                    if len(lpts) >= 3:
                        rpts = [_xy(fx + _exp.rot(x, y, fang)[0], fy + _exp.rot(x, y, fang)[1]) for x, y in lpts]
                        court_rings.append(_exp.canon_ring(rpts))
                elif st == 'fp_line':
                    s, e = _child(sub, 'start'), _child(sub, 'end')
                    if s and e:
                        a = _exp.rot(_flt(s[1]), _flt(s[2]), fang)
                        b = _exp.rot(_flt(e[1]), _flt(e[2]), fang)
                        court_chains.append([_xy(fx + a[0], fy + a[1]), _xy(fx + b[0], fy + b[1])])
            court = _nest_rings(court_rings + _chain_open_polylines(court_chains))
            bbox = [_r6(min(xs_bb)), _r6(min(ys_bb)), _r6(max(xs_bb)), _r6(max(ys_bb))] if xs_bb else [fx, fy, fx, fy]
            fp_records.append(dict(
                ref=ref, value=val, lib=lib_id, pos=_xy(fx, fy),
                rot=round(fang % 360.0, 4), side=('B' if is_back else 'F'),
                locked=_has_flag(fp, 'locked'),
                smd=('smd' in attrs), tht=('through_hole' in attrs),
                board_only=('board_only' in attrs),
                no_pos=('exclude_from_pos_files' in attrs),
                no_bom=('exclude_from_bom' in attrs),
                courtyard=court, bbox=bbox,
                n_pads=len(fp_pads), n_pth=n_pth, n_npth=n_npth,
                models=sorted(models),
            ))

    # ---------------- tracks / arcs / vias ----------------
    tracks, vias = [], []
    cu_idx = {nm: i for i, nm in enumerate(cu_names)}

    for seg in _children(root, 'segment'):
        s, e = _child(seg, 'start'), _child(seg, 'end')
        w_n = _child(seg, 'width')
        l_n = _child(seg, 'layer')
        n_n = _child(seg, 'net')
        if not (s and e and w_n and l_n):
            continue
        lname = str(l_n[1])
        if lname not in cu_idx:
            continue
        tracks.append(dict(
            net=_resolve_net_id(n_n),
            layer=lname,
            a=_xy(_flt(s[1]), _flt(s[2])),
            b=_xy(_flt(e[1]), _flt(e[2])),
            width=_r6(_flt(w_n[1])),
            locked=_has_flag(seg, 'locked'),
        ))

    for arc in _children(root, 'arc'):
        s, m, e = _child(arc, 'start'), _child(arc, 'mid'), _child(arc, 'end')
        w_n = _child(arc, 'width')
        l_n = _child(arc, 'layer')
        n_n = _child(arc, 'net')
        if not (s and m and e and w_n and l_n):
            continue
        lname = str(l_n[1])
        if lname not in cu_idx:
            continue
        pts = _exp.arc_points(
            [_flt(s[1]), _flt(s[2])],
            [_flt(m[1]), _flt(m[2])],
            [_flt(e[1]), _flt(e[2])],
            max_err,
        )
        aw = _r6(_flt(w_n[1]) + 2.0 * max_err)
        anet = _resolve_net_id(n_n)
        alock = _has_flag(arc, 'locked')
        for p0, p1 in zip(pts, pts[1:]):
            tracks.append(dict(
                net=anet, layer=lname, a=_xy(p0[0], p0[1]), b=_xy(p1[0], p1[1]),
                width=aw, locked=alock, arc=True,
            ))

    for via in _children(root, 'via'):
        at = _child(via, 'at')
        sz = _child(via, 'size')
        dr = _child(via, 'drill')
        ly = _child(via, 'layers')
        nn = _child(via, 'net')
        if not (at and sz):
            continue
        vpos = _xy(_flt(at[1]), _flt(at[2]))
        vdia = _r6(_flt(sz[1]))
        vdrl = _r6(_flt(dr[1])) if dr and len(dr) >= 2 else _r6(vdia * 0.5)
        lpair = [str(x) for x in ly[1:]] if ly else [cu_names[0], cu_names[-1]]
        if len(lpair) >= 2 and lpair[0] in cu_idx and lpair[1] in cu_idx:
            i0, i1 = sorted((cu_idx[lpair[0]], cu_idx[lpair[1]]))
            span = cu_names[i0:i1 + 1]
        else:
            span = list(cu_names)
        # Check via type token (`(via blind ...)` / `(via buried ...)` / `(via micro ...)`)
        raw_kind = via[1] if len(via) >= 2 and isinstance(via[1], str) else None
        if raw_kind == 'micro':
            vkind = 'microvia'
        elif raw_kind == 'buried':
            vkind = 'buried'
        elif raw_kind == 'blind' or (span[0] != cu_names[0] or span[-1] != cu_names[-1]):
            vkind = 'blind' if (span[0] == cu_names[0] or span[-1] == cu_names[-1]) else 'buried'
        else:
            vkind = 'through'
        vrec = dict(
            net=_resolve_net_id(nn),
            pos=vpos, diameter=vdia, drill=vdrl,
            layers=list(span), span=list(span),
            locked=_has_flag(via, 'locked'),
        )
        if vkind != 'through':
            vrec['via_type'] = vkind
        vias.append(vrec)

    # ---------------- zones & rule areas ----------------
    zones, keepouts = [], []
    for entry in raw_zones:
        if isinstance(entry, tuple):
            z, pose = entry
        else:
            z, pose = entry, None

        def _zxf(pts):
            if pose is None:
                return pts
            fx_, fy_, fa_ = pose
            out = []
            for lx, ly in pts:
                rx, ry = _exp.rot(lx, ly, fa_)
                out.append(_xy(fx_ + rx, fy_ + ry))
            return out

        zl_specs = []
        ln = _child(z, 'layer')
        if ln and len(ln) >= 2:
            zl_specs.append(str(ln[1]))
        lsn = _child(z, 'layers')
        if lsn:
            zl_specs.extend(str(x) for x in lsn[1:])
        zl = _expand_layer_specs(zl_specs, cu_names)

        poly_node = _child(z, 'polygon')
        ol_pts = _zxf(_pts_from_node(_child(poly_node, 'pts'))) if poly_node else []
        ol = [dict(outer=_exp.canon_ring(ol_pts), holes=[])] if len(ol_pts) >= 3 else []

        ko = _child(z, 'keepout')
        if ko is not None:
            def _disallowed(key):
                sub = _child(ko, key)
                return bool(sub and len(sub) >= 2 and str(sub[1]) == 'not_allowed')

            zn_node = _child(z, 'name')
            keepouts.append(dict(
                name=str(zn_node[1]) if zn_node and len(zn_node) >= 2 else '',
                layers=zl,
                no_tracks=_disallowed('tracks'),
                no_vias=_disallowed('vias'),
                no_pads=_disallowed('pads'),
                no_pour=_disallowed('copperpour'),
                outline=ol,
            ))
        elif zl:
            nnet = _child(z, 'net')
            prio = _child(z, 'priority')
            cp = _child(z, 'connect_pads')
            zcl = 0.0
            thermal = True
            if cp:
                cl_sub = _child(cp, 'clearance')
                if cl_sub and len(cl_sub) >= 2:
                    zcl = _flt(cl_sub[1])
                if len(cp) >= 2 and isinstance(cp[1], str) and cp[1] in ('yes', 'no', 'thru_hole_only'):
                    thermal = (cp[1] == 'thru_hole_only')
            mt = _child(z, 'min_thickness')
            fill = _child(z, 'fill')
            tgap = 0.5
            tbrg = 0.5
            if fill:
                tg = _child(fill, 'thermal_gap')
                tb = _child(fill, 'thermal_bridge_width')
                if tg and len(tg) >= 2:
                    tgap = _flt(tg[1])
                if tb and len(tb) >= 2:
                    tbrg = _flt(tb[1])
            zrec = dict(
                net=_resolve_net_id(nnet, _child(z, 'net_name')),
                layers=zl,
                priority=int(_flt(prio[1], 0)) if prio and len(prio) >= 2 else 0,
                clearance=_r6(zcl),
                min_width=_r6(_flt(mt[1], 0.25)) if mt and len(mt) >= 2 else 0.25,
                thermal_gap=_r6(tgap),
                spoke_width=_r6(tbrg),
                thermal=thermal,
                outline=ol,
            )
            if _child(z, 'teardrop') is not None:
                zrec['teardrop'] = True
            if with_fill:
                by_l = {}
                for fp_node in _children(z, 'filled_polygon'):
                    fl = _child(fp_node, 'layer')
                    flname = str(fl[1]) if fl and len(fl) >= 2 else (zl[0] if zl else '')
                    fpts = _zxf(_pts_from_node(_child(fp_node, 'pts')))
                    if flname in cu_idx and len(fpts) >= 3:
                        by_l.setdefault(flname, []).append(_exp.canon_ring(fpts))
                zrec['fill'] = {ln_: _nest_rings(rings_) for ln_, rings_ in by_l.items()}
            zones.append(zrec)

    zone_layers = {L for z in zones for L in z['layers']}
    for lay in layers:
        if lay['type'] == 'plane' and lay['name'] not in zone_layers:
            lay['type'] = 'signal'
            lay['routable'] = True

    # Board-level copper gr_poly graphics
    for gp in _children(root, 'gr_poly'):
        gl = _child(gp, 'layer')
        glname = str(gl[1]) if gl and len(gl) >= 2 else ''
        if glname in cu_idx:
            gpts = _pts_from_node(_child(gp, 'pts'))
            if len(gpts) >= 3:
                graphics.append(dict(
                    net=0, layer=glname,
                    polygon=dict(outer=_exp.canon_ring(gpts), holes=[]),
                    r=max_err,
                ))

    # ---------------- canonical sort & assemble problem dict ----------------
    pads.sort(key=lambda p: (p['ref'], p['num'], p['pos'], _exp.jkey(p)))
    tracks.sort(key=lambda t: (t['net'], t['layer'], t['a'], t['b'], _exp.jkey(t)))
    vias.sort(key=lambda v: (v['net'], v['pos'], _exp.jkey(v)))
    zones.sort(key=lambda z: (z['net'], z['priority'], z['layers'], _exp.jkey(z)))
    keepouts.sort(key=lambda k: (k['name'], k['layers'], _exp.jkey(k)))
    graphics.sort(key=lambda g: (g['layer'], g['net'], _exp.jkey(g)))

    prob = dict(
        format='gpuroute-problem', version=1, source=os.path.basename(pcb_path), units='mm',
        layers=layers, outline=outline,
        rules=dict(
            min_track_width=_r6(min_track), edge_clearance=_r6(edge_cl),
            via_edge_clearance=_r6(via_edge_cl),
            **({'via_pad_gap': _r6(via_smd)} if via_smd else {}),
            hole_clearance=_r6(hole_cl), hole_to_hole=_r6(h2h),
            min_clearance=min_clear, max_error=max_err,
            dru=os.path.basename(dru_path) if rules else None,
        ),
        clearance=dict(
            signatures=[list(s) for s in sigs], matrix=mat, matrix_pad=mat_pad,
            note='clearance[i][j] (mm) between copper of nets with signature i and j; '
                 'max of netclass clearances, board minimum and every matching custom rule',
        ),
        netclasses=classes, nets=nets, pads=pads, tracks=tracks, vias=vias,
        zones=zones, keepouts=keepouts, graphics=graphics,
    )

    # HDI via_types & predefined via sizes
    uv_allowed = bool(rules_pro.get('microvias_allowed', False)) or any(v.get('via_type') == 'microvia' for v in vias)
    bb_allowed = (bool(rules_pro.get('blind_buried_vias_allowed', False))
                  or any(v.get('via_type') in ('blind', 'buried') for v in vias))
    min_ann = float(rules_pro.get('min_via_annular_width', 0.0) or 0.0)
    predef_vias = []
    def_vd = _exp._nc_val(classes, 'Default', 'via_diameter', 0.6)
    def_vh = _exp._nc_val(classes, 'Default', 'via_drill', 0.3)
    for vd_ent in (ds_obj.get('via_dimensions') or []):
        d_ = float(vd_ent.get('diameter', 0.0) or 0.0)
        h_ = float(vd_ent.get('drill', 0.0) or 0.0)
        if d_ <= 0.0 or h_ <= 0.0:
            continue
        if d_ + 1e-6 < min_via_d or h_ + 1e-6 < min_via_h:
            continue
        if (d_ - h_) * 0.5 + 1e-6 < min_ann:
            continue
        if abs(d_ - def_vd) < 1e-4 and abs(h_ - def_vh) < 1e-4:
            continue
        predef_vias.append((_r6(d_), _r6(h_)))
    predef_vias = sorted(set(predef_vias), key=lambda x: (-x[0], -x[1]))

    if ((uv_allowed or bb_allowed) and len(layers) >= 4) or (predef_vias and len(layers) >= 2):
        vtypes = [dict(name='through', kind='through', span=[cu_names[0], cu_names[-1]],
                       diameter=None, drill=None, cost=1.0, allow_in_pad=False)]
        seen_spans = {(cu_names[0], cu_names[-1], 'through', None, None)}
        for ti, (d_, h_) in enumerate(predef_vias):
            if len(vtypes) >= 16:
                break
            key_p = (cu_names[0], cu_names[-1], 'through', d_, h_)
            if key_p not in seen_spans:
                seen_spans.add(key_p)
                vtypes.append(dict(
                    name=f'through_{int(round(d_ * 1000))}_{int(round(h_ * 1000))}',
                    kind='through', span=[cu_names[0], cu_names[-1]],
                    diameter=d_, drill=h_, cost=round(1.15 + 0.05 * ti, 3), allow_in_pad=False,
                ))
        if uv_allowed and len(layers) >= 4:
            uv_h = max(float(rules_pro.get('min_microvia_drill', 0.0) or 0.0),
                       _exp._nc_val(classes, 'Default', 'microvia_drill', 0.10))
            uv_d = max(float(rules_pro.get('min_microvia_diameter', 0.0) or 0.0),
                       _exp._nc_val(classes, 'Default', 'microvia_diameter', 0.25),
                       uv_h + 2.0 * min_ann)
            for nm_uv, sp_uv in (('u_top', [cu_names[0], cu_names[1]]), ('u_bot', [cu_names[-2], cu_names[-1]])):
                key_uv = (sp_uv[0], sp_uv[1], 'microvia', _r6(uv_d), _r6(uv_h))
                if key_uv not in seen_spans and len(vtypes) < 16:
                    seen_spans.add(key_uv)
                    vtypes.append(dict(name=nm_uv, kind='microvia', span=sp_uv,
                                       diameter=_r6(uv_d), drill=_r6(uv_h), cost=1.0, allow_in_pad=True))
        for v in vias:
            vk = v.get('via_type')
            sp_v = v.get('span') or []
            if vk in ('blind', 'buried', 'microvia') and len(sp_v) >= 2 and len(vtypes) < 16:
                key_v = (sp_v[0], sp_v[-1], vk, _r6(v['diameter']), _r6(v['drill']))
                if key_v not in seen_spans:
                    seen_spans.add(key_v)
                    vtypes.append(dict(
                        name=f'{vk}_{sp_v[0]}_{sp_v[-1]}', kind=vk, span=[sp_v[0], sp_v[-1]],
                        diameter=_r6(v['diameter']), drill=_r6(v['drill']),
                        cost=1.0, allow_in_pad=(vk == 'microvia'),
                    ))
        prob['via_types'] = vtypes

    diff_pairs = _exp._extract_diff_pairs(nets, classes, rules)
    if diff_pairs:
        prob['diff_pairs'] = diff_pairs
    length_groups = _exp._extract_length_groups(nets, rules)
    if length_groups:
        prob['length_groups'] = length_groups
    if footprints:
        fp_records.sort(key=lambda f: (f['ref'], f['pos'], _exp.jkey(f)))
        prob['footprints'] = fp_records
    if physics_path is not None:
        from gpuroute import physics as phys
        if physics_path and os.path.exists(physics_path):
            with open(physics_path, 'r', encoding='utf-8') as f:
                side = json.load(f)
        else:
            side = None
        st = _exp.read_stackup(pcb_path, cu_names)
        prob['physics'] = phys.merge(prob, side, st)
        prob['physics']['sidecar'] = os.path.basename(physics_path) if side else None
    if reroute_unlocked:
        prob['unlocked_tracks'] = [t for t in prob['tracks'] if not t.get('locked', False)]
        prob['unlocked_vias'] = [v for v in prob['vias'] if not v.get('locked', False)]
        prob['tracks'] = [t for t in prob['tracks'] if t.get('locked', False)]
        prob['vias'] = [v for v in prob['vias'] if v.get('locked', False)]
    _exp._apply_via_and_pofv_rules(prob, allow_in_pad=allow_in_pad, via_pad_gap=via_pad_gap,
                                   via_diameter=via_diameter, via_drill=via_drill)
    _exp._warn_keepout_opposite_smd(prob)
    return prob


# ====================================================================== gpuroute solution.json -> S-expression writer
def _det_uuid(seed_bytes, counter):
    h = hashlib.sha256(seed_bytes + str(counter).encode('ascii')).hexdigest()
    # RFC 4122 v4-formatted deterministic UUID
    return f'{h[0:8]}-{h[8:12]}-4{h[13:16]}-8{h[17:20]}-{h[20:32]}'


def _top_level_blocks(text):
    """Find (tag, start_idx, end_idx) for every direct child S-expression of `(kicad_pcb ...)`."""
    n = len(text)
    i = text.find('(')
    if i < 0:
        return [], -1
    # Advance past opening '(' of root `(kicad_pcb`
    i += 1
    depth = 1
    blocks = []
    block_start = -1
    root_end = -1
    in_str = False
    while i < n:
        c = text[i]
        if in_str:
            if c == '\\':
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            i += 1
        elif c == '(':
            if depth == 1:
                block_start = i
            depth += 1
            i += 1
        elif c == ')':
            depth -= 1
            if depth == 1 and block_start >= 0:
                end = i + 1
                m = re.match(r'\(\s*([^\s()"]+)', text[block_start:min(block_start + 48, end)])
                tag = m.group(1) if m else ''
                blocks.append((tag, block_start, end))
                block_start = -1
            elif depth == 0:
                root_end = i
                break
            i += 1
        else:
            i += 1
    return blocks, root_end


def _block_is_locked(snippet):
    return bool(re.search(r'(?:\(\s*locked(?:\s+yes)?\s*\)|\blocked\b)', snippet))


def _apply_pin_swaps_text(text, swaps_list, name_to_id, name_only_nets=False):
    """Update `(net ...)` inside swapped footprint pads in raw `.kicad_pcb` text."""
    if not swaps_list:
        return text
    by_ref_pin = {(s['ref'], str(s['pin'])): s['new_net'] for s in swaps_list}
    blocks, _ = _top_level_blocks(text)
    edits = []
    for tag, bs, be in blocks:
        if tag != 'footprint':
            continue
        chunk = text[bs:be]
        m_ref = (re.search(r'\(\s*property\s+"Reference"\s+"([^"]*)"', chunk)
                 or re.search(r'\(\s*fp_text\s+reference\s+"([^"]*)"', chunk))
        if not m_ref:
            continue
        ref = m_ref.group(1)
        if not any(r == ref for r, _ in by_ref_pin):
            continue
        # Walk each `(pad ...)` inside this footprint chunk
        p_idx = 0
        while True:
            k = chunk.find('(pad ', p_idx)
            if k < 0:
                break
            # Find matching closing paren of `(pad ...)`
            depth, j, in_s = 0, k, False
            while j < len(chunk):
                ch = chunk[j]
                if in_s:
                    if ch == '\\':
                        j += 2
                        continue
                    if ch == '"':
                        in_s = False
                elif ch == '"':
                    in_s = True
                elif ch == '(':
                    depth += 1
                elif ch == ')':
                    depth -= 1
                    if depth == 0:
                        j += 1
                        break
                j += 1
            pad_txt = chunk[k:j]
            p_idx = j
            pm = re.match(r'\(\s*pad\s+(?:"([^"]*)"|([^\s()"]+))', pad_txt)
            if not pm:
                continue
            pnum = pm.group(1) if pm.group(1) is not None else pm.group(2)
            new_nm = by_ref_pin.get((ref, str(pnum)))
            if not new_nm or new_nm not in name_to_id:
                continue
            new_id = name_to_id[new_nm]
            nm_m = (re.search(r'\(\s*net\s+\d+\s+"(?:\\.|[^"\\])*"\s*\)', pad_txt)
                    or re.search(r'\(\s*net\s+"(?:\\.|[^"\\])*"\s*\)', pad_txt))
            if nm_m:
                rep = f'(net {_quote(new_nm)})' if name_only_nets else f'(net {new_id} {_quote(new_nm)})'
                edits.append((bs + k + nm_m.start(), bs + k + nm_m.end(), rep))
    if not edits:
        return text
    edits.sort(key=lambda e: e[0], reverse=True)
    out = text
    for s, e, rep in edits:
        out = out[:s] + rep + out[e:]
    return out


def import_solution_sexpr(pcb_path, sol, out_pcb, replace_unlocked=False, seed_bytes=None):
    """Apply a gpuroute solution dict directly to a `.kicad_pcb` S-expression file without `pcbnew`.

    Preserves all existing board content, formatting, and KiCad 7/8/9/10/11 version semantics
    (including KiCad 10+ `(version 20260206)` name-only `(net "NAME")` references and `(via buried ...)`).
    Returns `(n_removed, n_tracks_added, n_vias_added, missing_nets)`.
    """
    with open(pcb_path, 'r', encoding='utf-8') as f:
        text = f.read()

    m_ver = re.search(r'\(\s*version\s+(\d+)\s*\)', text[:512])
    version = int(m_ver.group(1)) if m_ver else 20240108
    use_uuid = (version >= 20230601)  # KiCad 8/9/10/11 use `(uuid "...")`; KiCad 7 uses `(tstamp ...)`

    # Parse layers and nets quickly from top-level blocks
    parsed = parse_sexpr(text)
    if not parsed or _tag(parsed[0]) != 'kicad_pcb':
        raise ValueError(f'{pcb_path}: not a valid KiCad .kicad_pcb file')
    root = parsed[0]

    cu_names = []
    layers_node = _child(root, 'layers')
    if layers_node:
        cu_pairs = []
        for entry in layers_node[1:]:
            if isinstance(entry, list) and len(entry) >= 3:
                try:
                    lid = int(entry[0])
                except ValueError:
                    continue
                lname = str(entry[1])
                ltype = str(entry[2]).lower()
                if (0 <= lid <= 31 and ltype in ('signal', 'power', 'mixed', 'jumper')) or lname.endswith('.Cu'):
                    cu_pairs.append((lid, lname))
        cu_pairs.sort(key=lambda x: x[0])
        cu_names = [nm for _, nm in cu_pairs]
    f_name = cu_names[0] if cu_names else 'F.Cu'
    b_name = cu_names[-1] if cu_names else 'B.Cu'
    cu_set = set(cu_names)

    name_to_id = {}
    has_numeric_top_nets = False
    for item in _children(root, 'net'):
        if len(item) >= 3:
            try:
                name_to_id[str(item[2])] = int(item[1])
                has_numeric_top_nets = True
            except ValueError:
                pass

    # Detect KiCad 10+ name-only `(net "NAME")` schema (version >= 20260000 or no top-level numeric `(net id name)`)
    name_only_nets = (version >= 20260000) or (not has_numeric_top_nets)
    if name_only_nets:
        # Collect all net names referenced on footprints/pads, zones, and existing tracks/vias
        item_names = set()
        for fp in _children(root, 'footprint'):
            for pad in _children(fp, 'pad'):
                nn = _child(pad, 'net')
                if nn and len(nn) >= 3:
                    item_names.add(str(nn[2]))
                elif nn and len(nn) == 2:
                    item_names.add(str(nn[1]))
            for z in _children(fp, 'zone'):
                nn = _child(z, 'net')
                zn = _child(z, 'net_name')
                if zn and len(zn) >= 2:
                    item_names.add(str(zn[1]))
                elif nn and len(nn) == 2:
                    item_names.add(str(nn[1]))
        for tag in ('segment', 'arc', 'via', 'zone'):
            for item in _children(root, tag):
                nn = _child(item, 'net')
                zn = _child(item, 'net_name') if tag == 'zone' else None
                if zn and len(zn) >= 2:
                    item_names.add(str(zn[1]))
                elif nn and len(nn) >= 3:
                    item_names.add(str(nn[2]))
                elif nn and len(nn) == 2:
                    item_names.add(str(nn[1]))
        next_id = (max(name_to_id.values()) + 1) if name_to_id else 1
        for nm in sorted(item_names):
            if nm and nm not in name_to_id:
                name_to_id[nm] = next_id
                next_id += 1

    # Optional pin swaps on pads
    ps = sol.get('pin_swaps')
    swaps_list = ps.get('swaps', []) if isinstance(ps, dict) else (ps if isinstance(ps, list) else [])
    if swaps_list:
        text = _apply_pin_swaps_text(text, swaps_list, name_to_id, name_only_nets=name_only_nets)

    blocks, root_end = _top_level_blocks(text)
    if root_end < 0:
        raise ValueError(f'{pcb_path}: unterminated (kicad_pcb ...) root block')

    # Optionally strip existing unlocked tracks/arcs/vias
    n_removed = 0
    if replace_unlocked:
        remove_spans = []
        for tag, bs, be in blocks:
            if tag in ('segment', 'arc', 'via') and not _block_is_locked(text[bs:be]):
                # Include leading horizontal whitespace and trailing newline cleanly
                s = bs
                while s > 0 and text[s - 1] in ' \t':
                    s -= 1
                e = be
                if e < len(text) and text[e] == '\r':
                    e += 1
                if e < len(text) and text[e] == '\n':
                    e += 1
                remove_spans.append((s, e))
                n_removed += 1
        if remove_spans:
            parts = []
            cur = 0
            for s, e in remove_spans:
                parts.append(text[cur:s])
                cur = e
            parts.append(text[cur:])
            text = ''.join(parts)
            _, root_end = _top_level_blocks(text)

    base_seed = hashlib.sha256(
        (seed_bytes or b'') + json.dumps([sol.get('tracks', []), sol.get('vias', [])], sort_keys=True).encode('utf-8')
    ).digest()
    uid_counter = 0

    def next_uid_token():
        nonlocal uid_counter
        uid_counter += 1
        u = _det_uuid(base_seed, uid_counter)
        return f'(uuid {_quote(u)})' if use_uuid else f'(tstamp {u})'

    def net_tok(nm):
        if name_only_nets:
            return f'(net {_quote(nm)})'
        return f'(net {name_to_id[nm]})'

    missing = set()
    lines = []
    nt = nv = 0

    for t in sol.get('tracks', ()):
        nm = t['net_name']
        if nm not in name_to_id:
            missing.add(nm)
            continue
        lay = t['layer']
        w = _fmt_num(t['width'])
        ax, ay = _fmt_num(t['a'][0]), _fmt_num(t['a'][1])
        bx, by = _fmt_num(t['b'][0]), _fmt_num(t['b'][1])
        if t.get('arc') and 'mid' in t:
            mx, my = _fmt_num(t['mid'][0]), _fmt_num(t['mid'][1])
            lines.append(
                f'  (arc (start {ax} {ay}) (mid {mx} {my}) (end {bx} {by}) '
                f'(width {w}) (layer {_quote(lay)}) {net_tok(nm)} {next_uid_token()})'
            )
        else:
            lines.append(
                f'  (segment (start {ax} {ay}) (end {bx} {by}) '
                f'(width {w}) (layer {_quote(lay)}) {net_tok(nm)} {next_uid_token()})'
            )
        nt += 1

    for v in sol.get('vias', ()):
        nm = v['net_name']
        if nm not in name_to_id:
            missing.add(nm)
            continue
        vx, vy = _fmt_num(v['pos'][0]), _fmt_num(v['pos'][1])
        vd = _fmt_num(v['diameter'])
        vdr = _fmt_num(v['drill'])
        span = v.get('span') or [f_name, b_name]
        s0, s1 = span[0], span[-1]
        vkind = v.get('via_type')
        if vkind == 'microvia':
            kind_tok = ' micro'
        elif (s0, s1) == (f_name, b_name) and vkind in (None, 'through'):
            kind_tok = ''
        elif name_only_nets and (vkind == 'buried' or (s0 != f_name and s1 != b_name)):
            kind_tok = ' buried'
        else:
            kind_tok = ' blind'
        lines.append(
            f'  (via{kind_tok} (at {vx} {vy}) (size {vd}) (drill {vdr}) '
            f'(layers {_quote(s0)} {_quote(s1)}) {net_tok(nm)} {next_uid_token()})'
        )
        nv += 1

    for ap_item in sol.get('antipads', ()):
        lname = ap_item.get('layer')
        pts = ap_item.get('polygon') or ()
        if lname not in cu_set or len(pts) < 3:
            continue
        zname = f' (name {_quote(ap_item["name"])})' if ap_item.get('name') else ''
        pts_s = ' '.join(f'(xy {_fmt_num(q[0])} {_fmt_num(q[1])})' for q in pts)
        z_head = f'(layer {_quote(lname)})' if name_only_nets else f'(net 0) (net_name "") (layer {_quote(lname)})'
        lines.append(
            f'  (zone {z_head} {next_uid_token()}{zname}\n'
            f'    (hatch edge 0.5)\n'
            f'    (connect_pads (clearance 0))\n'
            f'    (min_thickness 0.25)\n'
            f'    (keepout (tracks allowed) (vias allowed) (pads allowed) '
            f'(copperpour not_allowed) (footprints allowed))\n'
            f'    (fill (thermal_gap 0.5) (thermal_bridge_width 0.5))\n'
            f'    (polygon (pts {pts_s}))\n'
            f'  )'
        )

    for pp in sol.get('power_pours', ()):
        nm = pp.get('net_name', '')
        lname = pp.get('layer')
        pts = pp.get('polygon') or ()
        if nm not in name_to_id or lname not in cu_set or len(pts) < 3:
            continue
        prio = int(pp.get('priority', 2))
        cl = _fmt_num(float(pp.get('clearance', 0.15)))
        mw = _fmt_num(float(pp.get('min_width', 0.12)))
        cp_mode = ' yes' if bool(pp.get('solid_pads', True)) else ''
        pts_s = ' '.join(f'(xy {_fmt_num(q[0])} {_fmt_num(q[1])})' for q in pts)
        z_net = f'(net {_quote(nm)})' if name_only_nets else f'(net {name_to_id[nm]}) (net_name {_quote(nm)})'
        lines.append(
            f'  (zone {z_net} (layer {_quote(lname)}) {next_uid_token()}\n'
            f'    (hatch edge 0.5)\n'
            f'    (priority {prio})\n'
            f'    (connect_pads{cp_mode} (clearance {cl}))\n'
            f'    (min_thickness {mw})\n'
            f'    (fill (thermal_gap 0.25) (thermal_bridge_width 0.3) (island_removal_mode 0))\n'
            f'    (polygon (pts {pts_s}))\n'
            f'  )'
        )

    insert_block = ('\n' + '\n'.join(lines) + '\n') if lines else ''
    prefix = text[:root_end]
    if prefix and not prefix.endswith('\n') and insert_block:
        prefix += '\n'
    new_text = prefix + insert_block.lstrip('\n') + text[root_end:]

    with open(out_pcb, 'w', encoding='utf-8') as f:
        f.write(new_text)
    return n_removed, nt, nv, sorted(missing)
