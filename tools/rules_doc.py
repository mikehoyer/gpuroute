#!/usr/bin/env python3
"""Render the rule tables of docs/placement-and-fanout.md from gpuroute/rules/*.json, so the document and the data the
code reads cannot drift apart.

    python3 tools/rules_doc.py [docs/placement-and-fanout.md]      (rewrites the marked blocks in place)
    python3 tools/rules_doc.py --check                               (exit 1 when the document is stale)

Blocks: <!-- rules:placement:<group> --> ... <!-- /rules --> and <!-- rules:fanout:<group> --> ...; also
<!-- sources --> (the source list) and <!-- conflicts --> (every rule that records a conflict).
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from gpuroute import rules  # noqa: E402


def fmt_val(v, unit):
    if v is None:
        return ''
    if isinstance(v, dict):
        s = ', '.join(f'{k} {fmt_val(x, "")}' for k, x in v.items())
    elif isinstance(v, list):
        s = ', '.join(str(x) for x in v)
    elif isinstance(v, bool):
        s = 'yes' if v else 'no'
    else:
        s = f'{v:g}' if isinstance(v, float) else str(v)
    return (s + (f' {unit}' if unit else '')).strip()


def esc(s):
    return str(s).replace('|', '/').replace('\n', ' ')


def table(R, group):
    rows = ['| id | rule | value | applies when | source | tag |', '|---|---|---|---|---|---|']
    for r in R.d['rules']:
        if r['group'] != group:
            continue
        rows.append(f"| {r['id']} | {esc(r['rule'])} | {esc(fmt_val(r.get('value'), r.get('unit', '')))} | "
                    f"{esc(r['applies'])} | {esc(r['source'])} | {r['tag']} |")
    return '\n'.join(rows)


def sources(Rs):
    seen = {}
    for R in Rs:
        seen.update(R.sources)
    rows = ['| key | document | reference | URL |', '|---|---|---|---|']
    for k, s in sorted(seen.items()):
        rows.append(f"| {k} | {esc(s['title'])} | {esc(s.get('file', ''))} | {esc(s.get('url', ''))} |")
    return '\n'.join(rows)


def conflicts(Rs):
    rows = ['| rule | conflict and resolution |', '|---|---|']
    for R in Rs:
        for r in R.d['rules']:
            if r.get('conflict'):
                rows.append(f"| {r['id']} | {esc(r['conflict'])} |")
    return '\n'.join(rows)


def render(text):
    Rp, Rf = rules.load('placement'), rules.load('fanout')

    def sub(m):
        tag = m.group(1)
        if tag == 'sources':
            body = sources([Rp, Rf])
        elif tag == 'conflicts':
            body = conflicts([Rp, Rf])
        else:
            area, group = tag.split(':')[1:]
            body = table(Rp if area == 'placement' else Rf, group)
        return f'<!-- {tag} -->\n{body}\n<!-- /rules -->'
    return re.sub(r'<!-- ((?:rules:[a-z]+:[a-z]+)|sources|conflicts) -->.*?<!-- /rules -->', sub, text, flags=re.S)


def counts():
    out = {}
    for area in ('placement', 'fanout'):
        R = rules.load(area)
        g = {}
        for r in R.d['rules']:
            g[r['group']] = g.get(r['group'], 0) + 1
        out[area] = g
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path', nargs='?', default=os.path.join(HERE, 'docs', 'placement-and-fanout.md'),
                    help='Markdown file to update or check')
    ap.add_argument('--check', action='store_true', help='exit 1 if the document is out of date')
    a = ap.parse_args()
    with open(a.path) as f:
        text = f.read()
    new = render(text)
    if a.check:
        print('up to date' if new == text else 'STALE')
        return 0 if new == text else 1
    with open(a.path, 'w') as f:
        f.write(new)
    print(json.dumps(counts()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
