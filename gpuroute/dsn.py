#!/usr/bin/env python3
"""Clean-room Specctra DSN/SES bridge for gpuroute.

Converts Specctra Design (.dsn) files into gpuroute problem dicts and emits Specctra Session (.ses)
files from gpuroute solutions, enabling drop-in routing for KiCad (without pcbnew) and other EDA tools.

    gpuroute-dsn input.dsn output.ses [--preset balanced] [--pitch 0.05] [--backend auto|cpu|cuda|hip]
"""
import argparse
import json
import math
import os
import re
import sys
import time

from . import __version__
from .devices import detect_backend
from .model import Model
from .problem import Problem
from .route import PRESETS, _parse_param, parse_region, prepare_problem_options
from .router import Params, Router

UNIT_TO_MM = {
    'mm': 1.0,
    'um': 1e-3,
    'mil': 0.0254,
    'inch': 25.4,
    'cm': 10.0,
}


# --------------------------------------------------------------------------- S-expression parser
def parse_sexp(text):
    """Parse Specctra S-expression text into nested Python lists/strings (honours parser string_quote)."""
    quote = '"'
    m = re.search(r'\(\s*string_quote\s+(\S)\s*\)', text[:2048])
    if m:
        quote = m.group(1)
    tokens = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in ' \t\r\n':
            i += 1
        elif c == '#':
            j = text.find('\n', i)
            i = n if j < 0 else j + 1
        elif c in '()':
            tokens.append(c)
            i += 1
        elif c == quote:
            # Handle literal `(string_quote ")` directive where the quote char itself is the token
            if tokens and tokens[-1] == 'string_quote':
                tokens.append(c)
                i += 1
                continue
            j = i + 1
            buf = []
            while j < n and text[j] != quote:
                if text[j] == '\\' and j + 1 < n:
                    j += 1
                buf.append(text[j])
                j += 1
            tokens.append(''.join(buf))
            i = j + 1
        else:
            j = i
            while j < n and text[j] not in ' \t\r\n()':
                j += 1
            tokens.append(text[i:j])
            i = j

    stack = [[]]
    for tok in tokens:
        if tok == '(':
            lst = []
            stack[-1].append(lst)
            stack.append(lst)
        elif tok == ')':
            if len(stack) > 1:
                stack.pop()
        else:
            stack[-1].append(tok)
    return stack[0][0] if stack[0] else []


def _find(node, tag):
    for ch in node[1:]:
        if isinstance(ch, list) and ch and ch[0] == tag:
            return ch
    return None


def _findall(node, tag):
    return [ch for ch in node[1:] if isinstance(ch, list) and ch and ch[0] == tag]


def _quote_ses(s):
    if not s or any(c in s for c in ' \t\r\n()"'):
        return '"' + s.replace('\\', '\\\\').replace('"', '\\"') + '"'
    return s


def _transform_pt(x, y, px, py, side, rot_deg):
    """Transform component-local (x, y) into Specctra board coordinates (Y-up)."""
    lx = -x if side == 'back' else x
    ly = y
    rad = math.radians(rot_deg)
    c, s = math.cos(rad), math.sin(rad)
    bx = px + lx * c - ly * s
    by = py + lx * s + ly * c
    return bx, by


def _flip_layer(layer_name, layer_names):
    if layer_name in layer_names:
        idx = layer_names.index(layer_name)
        return layer_names[len(layer_names) - 1 - idx]
    return layer_name


def _parse_via_name_drill(name, fallback_diam, unit_scale):
    """Extract drill diameter in mm from KiCad-style via padstack names like Via[0-3]_600:300_um."""
    m = re.search(r'_(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)_([a-zA-Z]+)', name)
    if m:
        u = UNIT_TO_MM.get(m.group(3).lower(), unit_scale)
        return float(m.group(1)) * u, float(m.group(2)) * u
    return fallback_diam, max(0.15, fallback_diam * 0.5)


def _shape_to_geom(shape_node, px, py, side, rot_deg, scale, flip_y=True):
    """Convert a Specctra shape (circle|rect|polygon|path) to (layer, {'pts': [...], 'r': r})."""
    kind = shape_node[0]
    layer = shape_node[1]

    def to_board(x, y):
        bx, by = _transform_pt(x * scale, y * scale, px, py, side, rot_deg)
        return [round(bx, 6), round(-by if flip_y else by, 6)]

    if kind == 'circle':
        diam = float(shape_node[2]) * scale
        cx = float(shape_node[3]) if len(shape_node) > 4 else 0.0
        cy = float(shape_node[4]) if len(shape_node) > 4 else 0.0
        return layer, dict(pts=[to_board(cx, cy)], r=round(diam / 2.0, 6))
    if kind == 'rect':
        x0, y0, x1, y1 = (float(shape_node[k]) for k in (2, 3, 4, 5))
        pts = [to_board(x0, y0), to_board(x1, y0), to_board(x1, y1), to_board(x0, y1)]
        return layer, dict(pts=pts, r=0.0)
    if kind == 'polygon':
        # (polygon layer aperture_width x0 y0 x1 y1 ...)
        coords = [float(v) for v in shape_node[3:]]
        pts = [to_board(coords[k], coords[k + 1]) for k in range(0, len(coords) - 1, 2)]
        if len(pts) > 1 and pts[0] == pts[-1]:
            pts = pts[:-1]
        return layer, dict(pts=pts, r=0.0)
    if kind == 'path':
        ap_w = float(shape_node[2]) * scale
        coords = [float(v) for v in shape_node[3:]]
        pts = [to_board(coords[k], coords[k + 1]) for k in range(0, len(coords) - 1, 2)]
        if len(pts) == 2 and pts[0] == pts[1]:
            pts = [pts[0]]
        return layer, dict(pts=pts, r=round(ap_w / 2.0, 6))
    return layer, dict(pts=[to_board(0.0, 0.0)], r=0.1)


def _coords_to_poly(coords, scale, flip_y=True):
    pts = [[round(float(coords[k]) * scale, 6), round((-float(coords[k + 1]) if flip_y else float(coords[k + 1])) * scale, 6)]
           for k in range(0, len(coords) - 1, 2)]
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    return pts


def dsn_to_problem(dsn_path):
    """Parse a Specctra .dsn file into (problem_dict, dsn_meta) for gpuroute routing and .ses export."""
    with open(dsn_path, encoding='utf-8', errors='replace') as f:
        root = parse_sexp(f.read())
    if not root or root[0] != 'pcb':
        raise ValueError(f'{dsn_path}: not a Specctra DSN (pcb ...) file')
    pcb_name = str(root[1]) if len(root) > 1 else os.path.basename(dsn_path)

    # Units & resolution
    res_node = _find(root, 'resolution')
    unit_node = _find(root, 'unit')
    res_unit = str(res_node[1]).lower() if res_node and len(res_node) >= 2 else 'um'
    res_val = int(res_node[2]) if res_node and len(res_node) >= 3 else 10
    unit_name = str(unit_node[1]).lower() if unit_node and len(unit_node) >= 2 else res_unit
    scale = UNIT_TO_MM.get(unit_name, 1e-3)
    # Flip Y from Specctra Y-up to KiCad/gpuroute Y-down
    flip_y = True

    struct = _find(root, 'structure') or ['structure']
    place = _find(root, 'placement') or ['placement']
    lib = _find(root, 'library') or ['library']
    netw = _find(root, 'network') or ['network']
    wiring = _find(root, 'wiring') or ['wiring']

    # 1. Copper layers
    layers = []
    for idx, ln in enumerate(_findall(struct, 'layer')):
        lname = str(ln[1])
        t_node = _find(ln, 'type')
        ltype = str(t_node[1]).lower() if t_node and len(t_node) >= 2 else 'signal'
        is_plane = ltype in ('power', 'plane')
        layers.append(dict(name=lname, id=idx, type='plane' if is_plane else 'signal', routable=not is_plane))
    layer_names = [l['name'] for l in layers]
    if not layers:
        layers = [dict(name='F.Cu', id=0, type='signal', routable=True)]
        layer_names = ['F.Cu']

    # 2. Board outline (boundary + interior cutouts if any)
    outers, holes = [], []
    for bn in _findall(struct, 'boundary'):
        for ch in bn[1:]:
            if not isinstance(ch, list) or not ch:
                continue
            if ch[0] == 'path':
                pts = _coords_to_poly(ch[3:], scale, flip_y)
                if len(pts) >= 3:
                    outers.append(pts)
            elif ch[0] == 'rect':
                x0, y0, x1, y1 = (float(ch[k]) * scale for k in (2, 3, 4, 5))
                if flip_y:
                    y0, y1 = -y0, -y1
                outers.append([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
            elif ch[0] == 'polygon':
                pts = _coords_to_poly(ch[3:], scale, flip_y)
                if len(pts) >= 3:
                    outers.append(pts)
    if len(outers) > 1:
        def _area(poly):
            a = 0.0
            for k in range(len(poly)):
                x0, y0 = poly[k]
                x1, y1 = poly[(k + 1) % len(poly)]
                a += x0 * y1 - x1 * y0
            return abs(a) * 0.5
        outers.sort(key=_area, reverse=True)
        outline = [dict(outer=outers[0], holes=outers[1:])]
    elif outers:
        outline = [dict(outer=outers[0], holes=[])]
    else:
        outline = [dict(outer=[[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]], holes=[])]

    # 3. Structure rules & default via padstacks
    def_width, def_clear = 0.2, 0.2
    for rn in _findall(struct, 'rule'):
        wn = _find(rn, 'width')
        if wn and len(wn) >= 2:
            def_width = float(wn[1]) * scale
        for cn in _findall(rn, 'clearance'):
            if len(cn) >= 2 and not _find(cn, 'type'):
                def_clear = float(cn[1]) * scale

    struct_vias = []
    for vn in _findall(struct, 'via'):
        for item in vn[1:]:
            if isinstance(item, str):
                struct_vias.append(item)

    # 4. Library padstacks & images
    padstacks = {}
    for ps in _findall(lib, 'padstack'):
        ps_name = str(ps[1])
        shapes = []
        for sh in _findall(ps, 'shape'):
            if len(sh) >= 2 and isinstance(sh[1], list):
                shapes.append(sh[1])
        padstacks[ps_name] = shapes

    via_padstack_name = struct_vias[0] if struct_vias else None
    def_via_d, def_via_h = 0.6, 0.3
    via_padstacks = {}
    for vname in struct_vias:
        shapes = padstacks.get(vname, [])
        vd = def_via_d
        vlays = []
        for sh in shapes:
            if sh[0] == 'circle' and len(sh) >= 3:
                vd = float(sh[2]) * scale
                vlays.append(str(sh[1]))
            elif len(sh) >= 2:
                vlays.append(str(sh[1]))
        d_p, h_p = _parse_via_name_drill(vname, vd, scale)
        via_padstacks[vname] = dict(name=vname, diameter=round(d_p, 6), drill=round(h_p, 6),
                                    layers=vlays or list(layer_names))
    if via_padstack_name and via_padstack_name in via_padstacks:
        def_via_d = via_padstacks[via_padstack_name]['diameter']
        def_via_h = via_padstacks[via_padstack_name]['drill']

    images = {}
    for im in _findall(lib, 'image'):
        im_name = str(im[1])
        pins = []
        for pn in _findall(im, 'pin'):
            # (pin padstack [(rotate deg)] pin_id x y)
            ps_id = str(pn[1])
            pin_rot = 0.0
            rest = []
            for el in pn[2:]:
                if isinstance(el, list) and el and el[0] == 'rotate':
                    pin_rot = float(el[1])
                else:
                    rest.append(el)
            if len(rest) >= 3:
                pins.append((ps_id, str(rest[0]), float(rest[1]), float(rest[2]), pin_rot))
        images[im_name] = pins

    # 5. Network: nets, pin->net mapping, and netclasses
    nets = [dict(id=0, name='', netclass='Default', cclass=0, track_width=def_width,
                 via_diameter=def_via_d, via_drill=def_via_h, clearance=def_clear)]
    net_id_by_name = {'': 0}
    pin_to_net = {}
    for nn in _findall(netw, 'net'):
        nname = str(nn[1])
        if nname not in net_id_by_name:
            nid = len(nets)
            net_id_by_name[nname] = nid
            nets.append(dict(id=nid, name=nname, netclass='Default', cclass=0, track_width=def_width,
                             via_diameter=def_via_d, via_drill=def_via_h, clearance=def_clear))
        nid = net_id_by_name[nname]
        pnode = _find(nn, 'pins')
        if pnode:
            for refpin in pnode[1:]:
                if isinstance(refpin, str) and '-' in refpin:
                    # Split at last '-' to handle component refs with hyphens if needed; KiCad uses REF-PIN
                    r_, p_ = refpin.rsplit('-', 1)
                    pin_to_net[(r_, p_)] = nid

    # Netclasses
    sigs = [['Default', '']]
    sig_idx = {'Default': 0}
    sig_clr = [def_clear]
    for cn in _findall(netw, 'class'):
        cname = str(cn[1])
        c_nets = [str(el) for el in cn[2:] if isinstance(el, str)]
        c_w, c_clr, c_vd, c_vh = def_width, def_clear, def_via_d, def_via_h
        rn = _find(cn, 'rule')
        if rn:
            wn = _find(rn, 'width')
            if wn and len(wn) >= 2:
                c_w = float(wn[1]) * scale
            for cl in _findall(rn, 'clearance'):
                if len(cl) >= 2 and not _find(cl, 'type'):
                    c_clr = float(cl[1]) * scale
        circ = _find(cn, 'circuit')
        if circ:
            uv = _find(circ, 'use_via')
            if uv and len(uv) >= 2 and str(uv[1]) in via_padstacks:
                vp = via_padstacks[str(uv[1])]
                c_vd, c_vh = vp['diameter'], vp['drill']
        if cname not in sig_idx:
            sig_idx[cname] = len(sigs)
            sigs.append([cname, ''])
            sig_clr.append(c_clr)
        ci = sig_idx[cname]
        for nm in c_nets:
            nid = net_id_by_name.get(nm)
            if nid:
                nets[nid]['netclass'] = cname
                nets[nid]['cclass'] = ci
                nets[nid]['track_width'] = round(c_w, 6)
                nets[nid]['clearance'] = round(c_clr, 6)
                nets[nid]['via_diameter'] = round(c_vd, 6)
                nets[nid]['via_drill'] = round(c_vh, 6)

    nsig = len(sigs)
    cmat = [[round(max(sig_clr[i], sig_clr[j]), 6) for j in range(nsig)] for i in range(nsig)]

    # 6. Component placements -> Pads
    pads = []
    for comp in _findall(place, 'component'):
        im_name = str(comp[1])
        pins = images.get(im_name, [])
        for pl in _findall(comp, 'place'):
            ref = str(pl[1])
            px, py = float(pl[2]) * scale, float(pl[3]) * scale
            side = str(pl[4]).lower() if len(pl) > 4 else 'front'
            rot = float(pl[5]) if len(pl) > 5 else 0.0
            for ps_id, pnum, lx, ly, pin_rot in pins:
                shapes = padstacks.get(ps_id, [])
                if not shapes:
                    continue
                bx, by = _transform_pt(lx * scale, ly * scale, px, py, side, rot)
                pos = [round(bx, 6), round(-by if flip_y else by, 6)]
                pl_shapes = {}
                pl_layers = []
                tot_rot = (rot - pin_rot) if side == 'back' else (rot + pin_rot)
                for sh in shapes:
                    raw_layer, g = _shape_to_geom(sh, bx, by, side, tot_rot, scale, flip_y=flip_y)
                    L = _flip_layer(raw_layer, layer_names) if side == 'back' else raw_layer
                    if L in layer_names and L not in pl_shapes:
                        pl_shapes[L] = g
                        pl_layers.append(L)
                if not pl_layers:
                    continue
                is_pth = len(pl_layers) == len(layer_names) and len(layer_names) >= 2
                nid = pin_to_net.get((ref, pnum), 0)
                first_sh = pl_shapes[pl_layers[0]]
                uniform = all(pl_shapes[L] == first_sh for L in pl_layers)
                hole_r = 0.0
                if is_pth:
                    # Estimate conservative drill radius from pad size (DSN padstacks omit drill diameter)
                    pts = first_sh['pts']
                    if len(pts) == 1 and first_sh['r'] > 0:
                        hole_r = round(first_sh['r'] * 0.5, 6)
                    else:
                        xs = [q[0] for q in pts]
                        ys = [q[1] for q in pts]
                        span_min = min(max(xs) - min(xs), max(ys) - min(ys)) + 2 * first_sh['r']
                        hole_r = round(max(0.15, span_min * 0.25), 6)
                pads.append(dict(
                    ref=ref, num=pnum, net=nid, pos=pos,
                    kind='pth' if is_pth else 'smd',
                    layers=pl_layers,
                    shape=first_sh if uniform else None,
                    shapes={} if uniform else pl_shapes,
                    hole=dict(pts=[pos], r=hole_r) if is_pth else None,
                    plated=is_pth,
                    local_clearance=0.0,
                    zone_conn=1,
                ))

    # 7. Planes / Zones & Keepouts
    zones = []
    for pln in _findall(struct, 'plane'):
        nname = str(pln[1])
        nid = net_id_by_name.get(nname, 0)
        for ch in pln[2:]:
            if isinstance(ch, list) and ch and ch[0] == 'polygon':
                L = str(ch[1])
                pts = _coords_to_poly(ch[3:], scale, flip_y)
                if L in layer_names and len(pts) >= 3:
                    zones.append(dict(net=nid, layers=[L], priority=0, clearance=def_clear, min_width=def_width,
                                      thermal_gap=def_clear, spoke_width=def_width, thermal=True,
                                      outline=[dict(outer=pts, holes=[])]))

    # Keep empty LT_POWER layers routable if no plane zone exists on them
    zone_layers = {L for z in zones for L in z['layers']}
    for lay in layers:
        if lay['type'] == 'plane' and lay['name'] not in zone_layers:
            lay['type'] = 'signal'
            lay['routable'] = True

    keepouts = []
    for tag, nt_flag, nv_flag in (('keepout', True, True), ('via_keepout', False, True),
                                  ('wire_keepout', True, False)):
        for ko in _findall(struct, tag):
            kname = str(ko[1]) if len(ko) > 1 and isinstance(ko[1], str) else ''
            for ch in ko[1:]:
                if isinstance(ch, list) and ch and ch[0] in ('polygon', 'rect'):
                    L = str(ch[1])
                    klays = list(layer_names) if L in ('signal', 'pcb') else ([L] if L in layer_names else [])
                    if not klays:
                        continue
                    if ch[0] == 'polygon':
                        pts = _coords_to_poly(ch[3:], scale, flip_y)
                    else:
                        x0, y0, x1, y1 = (float(ch[k]) * scale for k in (2, 3, 4, 5))
                        if flip_y:
                            y0, y1 = -y0, -y1
                        pts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                    if len(pts) >= 3:
                        keepouts.append(dict(name=kname, layers=klays, no_tracks=nt_flag, no_vias=nv_flag,
                                             no_pads=False, no_pour=False, outline=[dict(outer=pts, holes=[])]))

    # 8. Existing wiring (locked or unlocked wires & vias)
    tracks, vias = [], []
    for wn in _findall(wiring, 'wire'):
        nnode = _find(wn, 'net')
        nname = str(nnode[1]) if nnode and len(nnode) >= 2 else ''
        nid = net_id_by_name.get(nname, 0)
        tnode = _find(wn, 'type')
        locked = (str(tnode[1]).lower() in ('fix', 'protect')) if tnode and len(tnode) >= 2 else False
        pnode = _find(wn, 'path')
        if pnode and len(pnode) >= 7:
            L = str(pnode[1])
            w = float(pnode[2]) * scale
            coords = [float(v) for v in pnode[3:]]
            pts = [[round(coords[k] * scale, 6), round((-coords[k + 1] if flip_y else coords[k + 1]) * scale, 6)]
                   for k in range(0, len(coords) - 1, 2)]
            if L in layer_names:
                for a_, b_ in zip(pts, pts[1:]):
                    if a_ != b_:
                        tracks.append(dict(net=nid, layer=L, a=a_, b=b_, width=round(w, 6), locked=locked))
    for vn in _findall(wiring, 'via'):
        if len(vn) < 4:
            continue
        vname = str(vn[1])
        vx = round(float(vn[2]) * scale, 6)
        vy = round((-float(vn[3]) if flip_y else float(vn[3])) * scale, 6)
        nnode = _find(vn, 'net')
        nname = str(nnode[1]) if nnode and len(nnode) >= 2 else ''
        nid = net_id_by_name.get(nname, 0)
        tnode = _find(vn, 'type')
        locked = (str(tnode[1]).lower() in ('fix', 'protect')) if tnode and len(tnode) >= 2 else False
        vp = via_padstacks.get(vname)
        vd = vp['diameter'] if vp else def_via_d
        vh = vp['drill'] if vp else def_via_h
        vlays = vp['layers'] if vp else list(layer_names)
        vias.append(dict(net=nid, pos=[vx, vy], diameter=vd, drill=vh, layers=vlays,
                         span=[vlays[0], vlays[-1]], locked=locked))

    prob_d = dict(
        format='gpuroute-problem', version=1, source=os.path.basename(dsn_path),
        layers=layers, outline=outline, nets=nets, pads=pads,
        tracks=tracks, vias=vias, zones=zones, keepouts=keepouts, graphics=[],
        clearance=dict(signatures=sigs, matrix=cmat, matrix_pad=cmat),
        rules=dict(min_track_width=round(min(def_width, 0.15), 6),
                   min_clearance=round(def_clear, 6),
                   min_via_diameter=round(def_via_d, 6),
                   min_via_drill=round(def_via_h, 6),
                   edge_clearance=round(max(def_clear, 0.25), 6),
                   hole_clearance=round(def_clear, 6),
                   hole_to_hole=round(def_clear, 6),
                   dru=False),
    )
    meta = dict(
        pcb_name=pcb_name,
        res_unit=res_unit,
        res_val=res_val,
        flip_y=flip_y,
        via_padstacks=via_padstacks,
        default_via_name=via_padstack_name or f'Via[0-{len(layers) - 1}]_{int(round(def_via_d * 1000))}:{int(round(def_via_h * 1000))}_um',
    )
    return prob_d, meta


def solution_to_ses(meta, sol, ses_path):
    """Emit a Specctra Session (.ses) file from a gpuroute solution dict and DSN metadata."""
    res_unit = meta.get('res_unit', 'um')
    res_val = int(meta.get('res_val', 10))
    flip_y = bool(meta.get('flip_y', True))
    # Specctra resolution: (resolution <unit> <multiplier>) means <multiplier> session units == 1 <unit>
    mm_to_ses = res_val / UNIT_TO_MM.get(res_unit, 1e-3)

    def sc(v):
        return int(round(v * mm_to_ses))

    def sy(v):
        return sc(-v if flip_y else v)

    # Pick matching DSN via padstack name for each emitted via
    vps = list((meta.get('via_padstacks') or {}).values())
    def_vname = meta.get('default_via_name', 'Via[0-1]_600:300_um')

    def via_name_for(v):
        vd = v.get('diameter', 0.6)
        vh = v.get('drill', 0.3)
        if vps:
            best = min(vps, key=lambda p: abs(p['diameter'] - vd) + abs(p['drill'] - vh))
            return best['name']
        return def_vname

    by_net_t = {}
    for t in sol.get('tracks', ()):
        by_net_t.setdefault(t['net_name'], []).append(t)
    by_net_v = {}
    for v in sol.get('vias', ()):
        by_net_v.setdefault(v['net_name'], []).append(v)

    all_nets = sorted(set(by_net_t) | set(by_net_v))
    used_vias = {}
    for v in sol.get('vias', ()):
        vn = via_name_for(v)
        if vn not in used_vias:
            vp = (meta.get('via_padstacks') or {}).get(vn)
            vlays = vp['layers'] if vp else (v.get('span') or ['F.Cu', 'B.Cu'])
            vd = vp['diameter'] if vp else float(v.get('diameter', 0.6))
            used_vias[vn] = (vd, vlays)

    lines = [
        f'(session {_quote_ses(meta.get("pcb_name", "board.dsn"))}',
        f'  (base_design {_quote_ses(meta.get("pcb_name", "board.dsn"))})',
        '  (placement',
        f'    (resolution {res_unit} {res_val})',
        '  )',
        '  (was_is',
        '  )',
        '  (routes',
        f'    (resolution {res_unit} {res_val})',
        '    (parser',
        '      (host_cad "gpuroute")',
        f'      (host_version "{__version__}")',
        '    )',
        '    (library_out',
    ]
    for vn, (vd, vlays) in sorted(used_vias.items()):
        lines.append(f'      (padstack {_quote_ses(vn)}')
        for L in vlays:
            lines.append(f'        (shape (circle {_quote_ses(L)} {max(1, sc(vd))}))')
        lines.append('      )')
    lines += [
        '    )',
        '    (network_out',
    ]
    for nm in all_nets:
        lines.append(f'      (net {_quote_ses(nm)}')
        for t in by_net_t.get(nm, ()):
            ax, ay = sc(t['a'][0]), sy(t['a'][1])
            bx, by = sc(t['b'][0]), sy(t['b'][1])
            w = max(1, sc(t['width']))
            lines.append(f'        (wire (path {_quote_ses(t["layer"])} {w} {ax} {ay} {bx} {by}))')
        for v in by_net_v.get(nm, ()):
            vx, vy = sc(v['pos'][0]), sy(v['pos'][1])
            lines.append(f'        (via {_quote_ses(via_name_for(v))} {vx} {vy})')
        lines.append('      )')
    lines += [
        '    )',
        '  )',
        ')',
    ]
    with open(ses_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return ses_path


def ses_to_solution(ses_path, flip_y=True):
    """Parse a Specctra Session (.ses) file back into a gpuroute-solution dict."""
    with open(ses_path, encoding='utf-8', errors='replace') as f:
        root = parse_sexp(f.read())
    if not root or root[0] != 'session':
        raise ValueError(f'{ses_path}: not a Specctra SES (session ...) file')
    routes = _find(root, 'routes') or ['routes']
    res = _find(routes, 'resolution')
    res_unit = str(res[1]).lower() if res and len(res) >= 2 else 'um'
    res_val = float(res[2]) if res and len(res) >= 3 else 10.0
    ses_to_mm = UNIT_TO_MM.get(res_unit, 1e-3) / res_val

    lib_out = _find(routes, 'library_out') or ['library_out']
    pad_info = {}
    for ps in _findall(lib_out, 'padstack'):
        vname = str(ps[1])
        vd, vlays = 0.6, []
        for sh in _findall(ps, 'shape'):
            if len(sh) >= 2 and isinstance(sh[1], list) and sh[1][0] == 'circle':
                vlays.append(str(sh[1][1]))
                vd = float(sh[1][2]) * ses_to_mm
        d_p, h_p = _parse_via_name_drill(vname, vd, 1e-3)
        pad_info[vname] = (round(d_p, 6), round(h_p, 6), vlays or ['F.Cu', 'B.Cu'])

    net_out = _find(routes, 'network_out') or ['network_out']
    tracks, vias = [], []
    for nn in _findall(net_out, 'net'):
        nname = str(nn[1])
        for wn in _findall(nn, 'wire'):
            pn = _find(wn, 'path')
            if not pn or len(pn) < 7:
                continue
            L = str(pn[1])
            w = round(float(pn[2]) * ses_to_mm, 6)
            coords = [float(v) for v in pn[3:]]
            pts = [[round(coords[k] * ses_to_mm, 6),
                    round((-coords[k + 1] if flip_y else coords[k + 1]) * ses_to_mm, 6)]
                   for k in range(0, len(coords) - 1, 2)]
            for a_, b_ in zip(pts, pts[1:]):
                if a_ != b_:
                    tracks.append(dict(net_name=nname, layer=L, a=a_, b=b_, width=w))
        for vn in _findall(nn, 'via'):
            if len(vn) < 4:
                continue
            vname = str(vn[1])
            vx = round(float(vn[2]) * ses_to_mm, 6)
            vy = round((-float(vn[3]) if flip_y else float(vn[3])) * ses_to_mm, 6)
            vd, vh, vlays = pad_info.get(vname, (0.6, 0.3, ['F.Cu', 'B.Cu']))
            vias.append(dict(net_name=nname, pos=[vx, vy], diameter=vd, drill=vh, span=[vlays[0], vlays[-1]]))
    return dict(format='gpuroute-solution', version=1, tracks=tracks, vias=vias, unrouted=[], conflicts={})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dsn', help='input Specctra .dsn file')
    ap.add_argument('ses', help='output Specctra .ses session file')
    ap.add_argument('--preset', choices=tuple(PRESETS), default='balanced',
                    help='routing preset (default: balanced)')
    ap.add_argument('--pitch', type=float, default=0.05, help='routing grid pitch in mm (default: 0.05)')
    ap.add_argument('--backend', default='auto', choices=('auto', 'cpu', 'cuda', 'hip'))
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--device', type=int, default=None)
    ap.add_argument('--skip-net', action='append', default=[])
    ap.add_argument('--only-net', action='append', default=[])
    ap.add_argument('--only-netclass', action='append', default=[])
    ap.add_argument('--region', default=None)
    ap.add_argument('--disable-layer', action='append', default=[])
    ap.add_argument('--no-vias', nargs='*', default=None)
    ap.add_argument('--pour-net', action='append', default=[])
    ap.add_argument('--auto-pour', action='store_true')
    ap.add_argument('--reroute-unlocked', action='store_true')
    ap.add_argument('--best-effort', action='store_true')
    ap.add_argument('--param', action='append', default=[])
    ap.add_argument('--save-problem', default=None, help='optional path to dump intermediate problem.json')
    ap.add_argument('--save-solution', default=None, help='optional path to dump intermediate solution.json')
    ap.add_argument('--version', action='version', version=f'%(prog)s {__version__}')
    a = ap.parse_args()

    t0 = time.perf_counter()
    prob_d, meta = dsn_to_problem(a.dsn)
    kw = dict(PRESETS[a.preset])
    if a.best_effort:
        kw['best_effort'] = 1
    kw.update(dict(_parse_param(s) for s in a.param))
    no_vias = (a.preset == 'single-sided') if a.no_vias is None else (True if len(a.no_vias) == 0 else list(a.no_vias))
    region = parse_region(a.region) if a.region else None
    skip_nets, pour_nets, _ = prepare_problem_options(
        prob_d, skip_nets=a.skip_net, only_nets=a.only_net, only_netclasses=a.only_netclass,
        region=region, disable_layers=a.disable_layer, pour_nets=a.pour_net,
        auto_pour=a.auto_pour, reroute_unlocked=a.reroute_unlocked,
    )
    if a.save_problem:
        with open(a.save_problem, 'w') as f:
            json.dump(prob_d, f)
    prob = Problem(prob_d)
    model = Model(prob, a.pitch, skip_nets=skip_nets, pour_nets=pour_nets, no_vias=no_vias)
    backend = detect_backend() if a.backend == 'auto' else a.backend
    if backend == 'cpu':
        from .core import CpuCore
        core = CpuCore(a.threads)
    else:
        from .gpu import GpuCore
        core = GpuCore(backend, a.device)
    r = Router(model, core, Params(**kw))
    ok = r.run()
    sol = r.solution()
    if a.save_solution:
        with open(a.save_solution, 'w') as f:
            json.dump(sol, f)
    solution_to_ses(meta, sol, a.ses)
    dt = time.perf_counter() - t0
    print(f"{a.ses}: {len(sol['tracks'])} tracks, {len(sol['vias'])} vias, {len(sol['unrouted'])} unrouted, "
          f"{len(sol['conflicts'])} conflicts ({dt:.1f} s, backend={backend})")
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
