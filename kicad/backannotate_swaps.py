#!/usr/bin/env python3
"""Back-annotate gpuroute pin/bit/byte swaps into KiCad 7/8/9/10 schematic (.kicad_sch) files.

    python3 kicad/backannotate_swaps.py swaps_or_solution.json sheet.kicad_sch [more.kicad_sch ...]
        [--in-place] [--no-backup] [--dry-run] [--eco-report eco.md]

How it works (lossless, span-preserving):
  1. Parses `(lib_symbols ...)` and placed `(symbol ...)` instances in each `.kicad_sch` file to compute
     the exact schematic connection point `(x, y)` of every swapped `(ref, pin)` (supporting multi-unit
     symbols, 0/90/180/270-degree rotations, and `(mirror x)` / `(mirror y)`).
  2. Follows connected stub `(wire ...)` chains from each pin to locate an attached `(label ...)`,
     `(global_label ...)`, or `(hierarchical_label ...)`.
  3. Verifies the label matches `old_net` (normalized for leading `/` and sheet prefixes) and performs an
     atomic parallel replacement of the exact quoted string spans in the `.kicad_sch` text, leaving all
     formatting, UUIDs, and unrelated sheets byte-for-byte untouched.
  4. Any pin wired point-to-point without a dedicated stub label (or with an ambiguous multi-branch net)
     is never mangled: it is left untouched and reported clearly in the manual ECO list.
"""
import argparse
import json
import math
import os
import shutil
import sys
from collections import defaultdict


# ====================================================================== span-preserving S-expression parser
class Atom:
    __slots__ = ('val', 'start', 'end', 'quoted')

    def __init__(self, val, start, end, quoted=False):
        self.val = val
        self.start = start
        self.end = end
        self.quoted = quoted


def parse_sexpr_spans(text):
    """Parse KiCad S-expression text into nested lists of `Atom(val, start, end, quoted)`."""
    n = len(text)
    i = 0
    stack = [[]]
    while i < n:
        c = text[i]
        if c in ' \t\r\n':
            i += 1
        elif c == '(':
            lst = []
            stack[-1].append(lst)
            stack.append(lst)
            i += 1
        elif c == ')':
            if len(stack) > 1:
                stack.pop()
            i += 1
        elif c == '"':
            start = i
            i += 1
            buf = []
            while i < n:
                ch = text[i]
                if ch == '\\' and i + 1 < n:
                    nxt = text[i + 1]
                    buf.append({'n': '\n', 'r': '\r', 't': '\t', '"': '"', '\\': '\\'}.get(nxt, nxt))
                    i += 2
                elif ch == '"':
                    i += 1
                    break
                else:
                    buf.append(ch)
                    i += 1
            stack[-1].append(Atom(''.join(buf), start, i, quoted=True))
        else:
            start = i
            while i < n and text[i] not in ' \t\r\n()':
                i += 1
            stack[-1].append(Atom(text[start:i], start, i, quoted=False))
    return stack[0]


def _tag(node):
    if isinstance(node, list) and node and isinstance(node[0], Atom):
        return node[0].val
    return None


def _child(node, name):
    for item in node[1:]:
        if _tag(item) == name:
            return item
    return None


def _children(node, name):
    return [item for item in node[1:] if _tag(item) == name]


def _atom_str(node, idx=1):
    if isinstance(node, list) and len(node) > idx and isinstance(node[idx], Atom):
        return node[idx].val
    return None


def _atom_float(node, idx=1, default=0.0):
    s = _atom_str(node, idx)
    return float(s) if s is not None else default


def _quote_kicad(s):
    esc = s.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n')
    return f'"{esc}"'


# ====================================================================== KiCad schematic coordinate & connectivity model
def _pt_key(x, y):
    return (int(round(x * 100.0)), int(round(y * 100.0)))   # 0.01 mm snapping (KiCad grid is 0.0254–2.54 mm)


def _pin_sheet_xy(px, py, sx, sy, sang, mirror):
    """Transform library symbol pin `(px, py)` into schematic sheet `(x, y)` (KiCad +Y down convention)."""
    x, y = float(px), float(py)
    if mirror == 'x':
        y = -y
    elif mirror == 'y':
        x = -x
    rad = math.radians(float(sang))
    c, s = math.cos(rad), math.sin(rad)
    rx = x * c - y * s
    ry = x * s + y * c
    return (sx + rx, sy - ry)


def _extract_lib_pins(root):
    """Return `{lib_id: {unit_num_int: {pin_num_str: (px, py)}}}` from `(lib_symbols ...)`."""
    lib_pins = defaultdict(lambda: defaultdict(dict))
    lib_sec = _child(root, 'lib_symbols')
    if not lib_sec:
        return lib_pins
    for sym in _children(lib_sec, 'symbol'):
        lib_id = _atom_str(sym, 1)
        if not lib_id:
            continue
        # Sub-symbols are named `<name>_<unit>_<style>`, where unit 0 applies to all units
        for sub in _children(sym, 'symbol'):
            sname = _atom_str(sub, 1) or ''
            parts = sname.rsplit('_', 2)
            unit = int(parts[1]) if len(parts) == 3 and parts[1].isdigit() else 0
            for pin in _children(sub, 'pin'):
                at = _child(pin, 'at')
                num = _child(pin, 'number')
                if at and num:
                    pnum = _atom_str(num, 1)
                    if pnum is not None:
                        lib_pins[lib_id][unit][str(pnum)] = (_atom_float(at, 1), _atom_float(at, 2))
    return lib_pins


def _norm_net(name):
    """Strip leading slash / sheet path so `/DQ3` and `DQ3` match cleanly."""
    if not name:
        return ''
    s = name.strip()
    if '/' in s:
        s = s.rsplit('/', 1)[-1]
    return s


def _label_with_style(old_label_text, new_net):
    """Preserve hierarchical/leading-slash style of the existing schematic label when writing `new_net`."""
    clean_new = _norm_net(new_net)
    if old_label_text.startswith('/') and not clean_new.startswith('/'):
        return '/' + clean_new
    return clean_new


def _parse_sheet(text):
    """Extract placed symbol pins, wire graph, and labels (with exact Atom spans) from one `.kicad_sch`."""
    top = parse_sexpr_spans(text)
    if not top or _tag(top[0]) != 'kicad_sch':
        raise ValueError('not a valid KiCad .kicad_sch S-expression file')
    root = top[0]
    lib_pins = _extract_lib_pins(root)

    # 1. Placed symbols: map (ref, pin_num) -> list of (x, y) sheet endpoints
    pin_locs = defaultdict(list)
    all_pin_pts = defaultdict(list)   # pt_key -> [(ref, pin_num)]
    for sym in _children(root, 'symbol'):
        lib_id = _atom_str(_child(sym, 'lib_id'), 1)
        at = _child(sym, 'at')
        if not lib_id or not at:
            continue
        sx, sy, sang = _atom_float(at, 1), _atom_float(at, 2), _atom_float(at, 3, 0.0)
        mir_node = _child(sym, 'mirror')
        mirror = _atom_str(mir_node, 1) if mir_node else None
        unit_node = _child(sym, 'unit')
        unit = int(_atom_float(unit_node, 1, 1)) if unit_node else 1
        ref = None
        for prop in _children(sym, 'property'):
            if _atom_str(prop, 1) == 'Reference':
                ref = _atom_str(prop, 2)
                break
        if not ref:
            continue
        # Combine shared unit-0 pins and this unit's pins
        upins = {}
        upins.update(lib_pins.get(lib_id, {}).get(0, {}))
        upins.update(lib_pins.get(lib_id, {}).get(unit, {}))
        for pnum, (px, py) in upins.items():
            wx, wy = _pin_sheet_xy(px, py, sx, sy, sang, mirror)
            pin_locs[(ref, pnum)].append((wx, wy))
            all_pin_pts[_pt_key(wx, wy)].append((ref, pnum))

    # 2. Wires: undirected connectivity graph on snapped 0.01 mm vertices (also split at midpoint junctions/pins)
    wire_adj = defaultdict(set)
    wires = []
    for w in _children(root, 'wire'):
        pts = _child(w, 'pts')
        if not pts:
            continue
        xys = [(_atom_float(q, 1), _atom_float(q, 2)) for q in _children(pts, 'xy')]
        for a, b in zip(xys, xys[1:]):
            ka, kb = _pt_key(*a), _pt_key(*b)
            wires.append((ka, kb))
            wire_adj[ka].add(kb)
            wire_adj[kb].add(ka)

    # 3. Labels: local `(label ...)`, `(global_label ...)`, `(hierarchical_label ...)`
    labels_at = defaultdict(list)     # pt_key -> [(kind, Atom)]
    for lkind in ('label', 'global_label', 'hierarchical_label'):
        for lb in _children(root, lkind):
            if len(lb) < 2 or not isinstance(lb[1], Atom):
                continue
            at = _child(lb, 'at')
            if not at:
                continue
            kpt = _pt_key(_atom_float(at, 1), _atom_float(at, 2))
            labels_at[kpt].append((lkind, lb[1]))

    # Connect any pin/label/junction lying strictly on the interior of an axis-aligned wire segment
    special_pts = set(all_pin_pts) | set(labels_at)
    for (ka, kb) in wires:
        if ka[0] == kb[0]:
            ylo, yhi = (ka[1], kb[1]) if ka[1] <= kb[1] else (kb[1], ka[1])
            for sp in special_pts:
                if sp[0] == ka[0] and ylo < sp[1] < yhi:
                    wire_adj[ka].add(sp)
                    wire_adj[sp].add(ka)
                    wire_adj[kb].add(sp)
                    wire_adj[sp].add(kb)
        elif ka[1] == kb[1]:
            xlo, xhi = (ka[0], kb[0]) if ka[0] <= kb[0] else (kb[0], ka[0])
            for sp in special_pts:
                if sp[1] == ka[1] and xlo < sp[0] < xhi:
                    wire_adj[ka].add(sp)
                    wire_adj[sp].add(ka)
                    wire_adj[kb].add(sp)
                    wire_adj[sp].add(kb)

    return pin_locs, all_pin_pts, wire_adj, labels_at


def _find_pin_stub_label(start_xy, ref, pin, all_pin_pts, wire_adj, labels_at):
    """Trace wire stub from `(ref, pin)` to find a dedicated attached label.

    Returns `(kind, Atom, status)`:
      - `status == 'ok'`: unique label attached strictly to this pin's stub (no other component pin wired).
      - `status == 'direct_wired'`: wire connects directly to another component pin (manual ECO needed).
      - `status == 'unlabeled'`: no label found on this pin's connected wire stub.
      - `status == 'ambiguous'`: multiple distinct labels found on the same wire stub.
    """
    start_k = _pt_key(*start_xy)
    seen = {start_k}
    q = [start_k]
    found_labels = []
    other_pins = []
    while q:
        u = q.pop()
        for (lkind, atom) in labels_at.get(u, ()):
            found_labels.append((lkind, atom))
        for (r2, p2) in all_pin_pts.get(u, ()):
            if (r2, p2) != (ref, pin):
                other_pins.append((r2, p2))
        for w in wire_adj.get(u, ()):
            if w not in seen:
                seen.add(w)
                q.append(w)
    if other_pins:
        return None, None, 'direct_wired'
    if not found_labels:
        return None, None, 'unlabeled'
    distinct_vals = {_norm_net(a.val) for _, a in found_labels}
    if len(distinct_vals) > 1:
        return None, None, 'ambiguous'
    return found_labels[0][0], found_labels[0][1], 'ok'


def backannotate_text(text, swaps):
    """Apply `swaps` list to one `.kicad_sch` string.

    Returns `(new_text, applied, skipped)` where:
      - `applied`: list of `{ref, pin, old_net, new_net, label_kind, old_label, new_label}`
      - `skipped`: list of `{ref, pin, old_net, new_net, reason}` (only for pins located on this sheet or mismatch)
      - `found_keys`: set of `(ref, pin)` found on this sheet
    """
    pin_locs, all_pin_pts, wire_adj, labels_at = _parse_sheet(text)
    edits = []          # (start, end, replacement_str)
    applied = []
    skipped = []
    found_keys = set()
    used_spans = set()

    for sw in swaps:
        ref, pin = str(sw['ref']), str(sw['pin'])
        old_net, new_net = sw['old_net'], sw['new_net']
        locs = pin_locs.get((ref, pin))
        if not locs:
            continue
        found_keys.add((ref, pin))
        if len(locs) > 1:
            skipped.append(dict(ref=ref, pin=pin, old_net=old_net, new_net=new_net,
                                reason='multiple symbol instances on sheet'))
            continue
        lkind, atom, status = _find_pin_stub_label(locs[0], ref, pin, all_pin_pts, wire_adj, labels_at)
        if status != 'ok':
            skipped.append(dict(ref=ref, pin=pin, old_net=old_net, new_net=new_net, reason=status))
            continue
        if _norm_net(atom.val) != _norm_net(old_net):
            skipped.append(dict(ref=ref, pin=pin, old_net=old_net, new_net=new_net,
                                reason=f"label mismatch: sheet has {atom.val!r}, expected {old_net!r}"))
            continue
        span = (atom.start, atom.end)
        if span in used_spans:
            skipped.append(dict(ref=ref, pin=pin, old_net=old_net, new_net=new_net,
                                reason='label shared by multiple swapped pins'))
            continue
        used_spans.add(span)
        new_lbl = _label_with_style(atom.val, new_net)
        rep = _quote_kicad(new_lbl) if atom.quoted else new_lbl
        edits.append((atom.start, atom.end, rep))
        applied.append(dict(ref=ref, pin=pin, old_net=old_net, new_net=new_net,
                            label_kind=lkind, old_label=atom.val, new_label=new_lbl))

    # Atomic parallel span replacement (sorted descending by start offset so earlier offsets never shift)
    new_text = text
    for start, end, rep in sorted(edits, key=lambda e: -e[0]):
        new_text = new_text[:start] + rep + new_text[end:]
    return new_text, applied, skipped, found_keys


def load_swaps(path):
    """Load swaps list from either a `gpuroute-pin-swaps` manifest JSON or a `gpuroute-solution` JSON."""
    with open(path) as f:
        d = json.load(f)
    if d.get('format') == 'gpuroute-pin-swaps':
        return list(d.get('swaps', ()))
    if 'pin_swaps' in d:
        ps = d['pin_swaps']
        return list(ps.get('swaps', ())) if isinstance(ps, dict) else list(ps or ())
    if isinstance(d, list):
        return d
    return []


def backannotate_files(swaps, sch_paths, in_place=False, backup=True, dry_run=False):
    """Back-annotate `swaps` across one or more `.kicad_sch` files. Returns a structured report dict."""
    all_applied = []
    all_skipped = []
    all_found = set()
    files_changed = []

    for sp in sch_paths:
        with open(sp, encoding='utf-8') as f:
            txt = f.read()
        new_txt, applied, skipped, found = backannotate_text(txt, swaps)
        all_found |= found
        for a in applied:
            all_applied.append(dict(file=sp, **a))
        for sk in skipped:
            all_skipped.append(dict(file=sp, **sk))
        if new_txt != txt:
            files_changed.append(sp)
            if not dry_run and in_place:
                if backup:
                    shutil.copy2(sp, sp + '.bak')
                tmp = sp + '.gpuroute_tmp'
                with open(tmp, 'w', encoding='utf-8') as f:
                    f.write(new_txt)
                os.replace(tmp, sp)

    # Flag any swaps whose (ref, pin) did not appear in any supplied schematic file
    for sw in swaps:
        key = (str(sw['ref']), str(sw['pin']))
        if key not in all_found:
            all_skipped.append(dict(file=None, ref=key[0], pin=key[1],
                                    old_net=sw['old_net'], new_net=sw['new_net'],
                                    reason='pin not found in supplied schematic file(s)'))

    return dict(
        total_swaps=len(swaps),
        applied_count=len(all_applied),
        manual_eco_count=len(all_skipped),
        files_changed=files_changed,
        applied=all_applied,
        manual_eco=all_skipped,
    )


def format_eco_md(report):
    lines = [
        '# gpuroute Pin-Swap Schematic Back-Annotation Report',
        '',
        f"- Total swaps requested: **{report['total_swaps']}**",
        f"- Automatically back-annotated: **{report['applied_count']}**",
        f"- Manual ECO required: **{report['manual_eco_count']}**",
        '',
    ]
    if report['applied']:
        lines += ['## Applied Label Swaps', '',
                  '| Sheet | Ref | Pin | Label Type | Old Label | New Label |',
                  '|---|---|---|---|---|---|']
        for a in report['applied']:
            lines.append(f"| `{os.path.basename(a['file'])}` | `{a['ref']}` | `{a['pin']}` | "
                         f"`{a['label_kind']}` | `{a['old_label']}` | `{a['new_label']}` |")
        lines.append('')
    if report['manual_eco']:
        lines += ['## Manual ECO Required (Not Auto-Edited)', '',
                  '| Sheet | Ref | Pin | Old Net | New Net | Reason |',
                  '|---|---|---|---|---|---|']
        for sk in report['manual_eco']:
            fn = f"`{os.path.basename(sk['file'])}`" if sk['file'] else '—'
            lines.append(f"| {fn} | `{sk['ref']}` | `{sk['pin']}` | `{sk['old_net']}` | "
                         f"`{sk['new_net']}` | {sk['reason']} |")
        lines.append('')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('swaps', help='swaps.json manifest or gpuroute solution.json containing pin_swaps')
    ap.add_argument('schematics', nargs='+', help='one or more .kicad_sch files to update')
    ap.add_argument('--in-place', action='store_true', help='write updated .kicad_sch files atomically in place')
    ap.add_argument('--no-backup', action='store_true', help='with --in-place, do not write .kicad_sch.bak backups')
    ap.add_argument('--dry-run', action='store_true', help='analyze and report swaps without modifying files')
    ap.add_argument('--eco-report', default=None, help='write Markdown ECO report to this path')
    ap.add_argument('--json', default=None, help='write JSON report to this path')
    a = ap.parse_args()

    swaps = load_swaps(a.swaps)
    if not swaps:
        print('No pin swaps found in input file.')
        return 0
    rep = backannotate_files(swaps, a.schematics, in_place=a.in_place,
                             backup=not a.no_backup, dry_run=a.dry_run or not a.in_place)
    if a.eco_report:
        with open(a.eco_report, 'w', encoding='utf-8') as f:
            f.write(format_eco_md(rep))
    if a.json:
        with open(a.json, 'w', encoding='utf-8') as f:
            json.dump(rep, f, indent=2)
    mode = 'DRY-RUN' if (a.dry_run or not a.in_place) else 'APPLIED'
    print(f"[{mode}] pin-swap back-annotation: {rep['applied_count']}/{rep['total_swaps']} applied, "
          f"{rep['manual_eco_count']} manual ECO, {len(rep['files_changed'])} file(s) affected")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
