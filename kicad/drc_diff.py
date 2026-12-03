#!/usr/bin/env python3
"""Compare two KiCad DRC reports: which violations are new in `routed` relative to `baseline` (same board, before
routing). Violations are keyed by type + the items' descriptions and positions, so pre-existing problems (pre-routes,
footprints, silkscreen) are not charged to the router.

    python3 kicad/drc_diff.py baseline/drc.rpt routed/drc.rpt [--json out.json] [--show N]
"""
import argparse
import json
import re
from collections import Counter


def parse(path):
    with open(path) as f:
        txt = f.read()
    sections = re.split(r'\n\*\* ', txt)
    out = []
    for sec in sections:
        head = sec.split('\n', 1)[0]
        kind = 'unconnected' if 'unconnected' in head else ('footprint' if 'Footprint' in head else 'drc')
        for m in re.finditer(r'^\[(\w+)\]: ([^\n]*)\n((?:    [^\n]*\n?)*)', sec, re.M):
            body = m.group(3).rstrip('\n').split('\n')
            sev = re.search(r'Severity: (\w+)', m.group(3))
            items = tuple(sorted(l.strip() for l in body if l.strip().startswith('@')))
            out.append(dict(type=m.group(1), msg=m.group(2), severity=sev.group(1) if sev else '?', items=items,
                            section=kind))
    return out


def key(v):
    return (v['type'], v['items'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('baseline', help='baseline KiCad drc.rpt (before routing)')
    ap.add_argument('routed', help='routed KiCad drc.rpt (after routing)')
    ap.add_argument('--json', help='write structured diff summary JSON to this path')
    ap.add_argument('--show', type=int, default=10, help='max new violations to print (default: 10)')
    a = ap.parse_args()
    base, rout = parse(a.baseline), parse(a.routed)
    bk = Counter(key(v) for v in base)
    left = []
    for v in rout:
        k = key(v)
        if bk[k] > 0:
            bk[k] -= 1
        else:
            left.append(v)
    # second pass: same type and message (KiCad names a different representative track for pair/skew checks)
    bm = Counter()
    PAIR = ('diff_pair_uncoupled_length_too_long', 'diff_pair_gap_out_of_range', 'skew_out_of_range',
            'length_out_of_range')
    for v in base:
        k = key(v)
        if bk[k] > 0 and v['type'] in PAIR:
            bk[k] -= 1
            bm[(v['type'], v['msg'])] += 1
    new = []
    for v in left:
        k = (v['type'], v['msg'])
        if bm[k] > 0:
            bm[k] -= 1
        else:
            new.append(v)
    fixed = len(base) - (len(rout) - len(new))          # baseline items that no longer appear
    unc = [v for v in rout if v['type'] == 'unconnected_items']
    new_err = [v for v in new if v['severity'] == 'error' and v['type'] != 'unconnected_items']
    new_warn = [v for v in new if v['severity'] != 'error' and v['type'] != 'unconnected_items']
    res = dict(
        baseline_total=len(base), routed_total=len(rout), unconnected=len(unc),
        new_errors=len(new_err), new_warnings=len(new_warn), baseline_items_gone=fixed,
        new_errors_by_type=dict(Counter(v['type'] for v in new_err)),
        new_warnings_by_type=dict(Counter(v['type'] for v in new_warn)),
        routed_errors_by_type=dict(Counter(v['type'] for v in rout if v['severity'] == 'error')))
    print(json.dumps(res, indent=1))
    for v in new_err[:a.show]:
        print(f"  NEW {v['type']}: {v['msg']}")
        for it in v['items']:
            print('       ', it)
    for v in unc[:a.show]:
        print(f"  UNCONNECTED: {' | '.join(v['items'])}")
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(dict(summary=res, new_errors=new_err, unconnected=unc), f, indent=1, default=list)


if __name__ == '__main__':
    main()
