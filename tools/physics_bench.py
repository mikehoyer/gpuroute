#!/usr/bin/env python3
"""Physics sign-off over one or more KiCad boards, metrics appended to tests/metrics/signoff_history.jsonl.

    python3 tools/physics_bench.py [--out DIR] [--boards name=path[:sidecar] ...] [--no-append]

Default board: tests/carrier26/carrier.kicad_pcb with tests/carrier26/carrier.physics.json (read only; nothing is
saved to the board). Each board: kicad/export.py --physics [sidecar] --fill -> DIR/<name>.json, then gpuroute.signoff
-> DIR/<name>.md / .json. One history line per board: date, board sha256, gpuroute revision, status counts per group,
the FAIL / WARN checks, and headline numbers (worst IR drop %, board hot spot, return-via coverage).
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT = [
    f"carrier26={os.path.join(REPO, 'tests', 'carrier26', 'carrier.kicad_pcb')}:"
    f"{os.path.join(REPO, 'tests', 'carrier26', 'carrier.physics.json')}"
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(REPO, 'out', 'physics_bench'))
    ap.add_argument('--boards', nargs='*', default=DEFAULT)
    ap.add_argument('--no-append', action='store_true')
    ap.add_argument('--backend', default='auto')
    ap.add_argument('--refill', action='store_true',
                    help="refill the zones in memory (default: the board's saved fill; a fresh pcbnew fill of the "
                         "carrier differed from the saved one by up to 2 % copper per layer)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rev = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=REPO, capture_output=True, text=True).stdout.strip()
    hist = os.path.join(REPO, 'tests', 'metrics', 'signoff_history.jsonl')
    os.makedirs(os.path.dirname(hist), exist_ok=True)
    for spec in a.boards:
        name, _, rest = spec.partition('=')
        pcb, _, side = rest.partition(':')
        pj = os.path.join(a.out, f'{name}.json')
        cmd = [sys.executable, os.path.join(REPO, 'kicad', 'export.py'), pcb, pj,
               '--refill' if a.refill else '--fill', '--physics']
        if side:
            cmd.append(side)
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            print(f'{name}: export failed\n{r.stderr[-2000:]}')
            continue
        md, js = os.path.join(a.out, f'{name}.md'), os.path.join(a.out, f'{name}.signoff.json')
        r = subprocess.run([sys.executable, '-m', 'gpuroute.signoff', pj, '--md', md, '--json', js, '--backend',
                            a.backend, '--title', f'physics sign-off: {name}'], cwd=REPO, capture_output=True, text=True)
        if not os.path.exists(js):
            print(f'{name}: signoff failed\n{r.stderr[-3000:]}')
            continue
        res = json.load(open(js))
        groups = {}
        for row in res['rows']:
            g = groups.setdefault(row['group'], {})
            g[row['status']] = g.get(row['status'], 0) + 1
        bad = sorted({f"{row['status']} {row['group']}: {row['check']}" for row in res['rows']
                      if row['status'] in ('FAIL', 'WARN')})
        head = {}
        drops = [row for row in res['rows'] if row['check'].startswith('IR drop') and '%' in str(row['value'])]
        if drops:
            head['ir_drop_pct_max'] = max(float(str(r_['value']).split('= ')[1].split(' %')[0]) for r_ in drops)
        hs = [row for row in res['rows'] if row['check'].startswith('board hot spot')]
        if hs:
            head['hot_spot_c'] = float(str(hs[0]['value']).split(' C')[0])
        rv = [row for row in res['rows'] if row['check'].startswith('GND return via')]
        if rv:
            okn = sum(int(str(r_['value']).split(' of ')[0]) for r_ in rv)
            tot = sum(int(str(r_['value']).split(' of ')[1].split()[0]) for r_ in rv)
            head['return_via_ok'] = f'{okn}/{tot}'
        line = dict(date=datetime.datetime.now().isoformat(timespec='seconds'), board=name,
                    sha256=hashlib.sha256(open(pcb, 'rb').read()).hexdigest()[:16], gpuroute=rev,
                    summary=res['summary'], groups=groups, headline=head, times=res.get('times'), findings=bad)
        print(f"{name}: {res['summary']} {head}")
        if not a.no_append:
            with open(hist, 'a') as f:
                f.write(json.dumps(line) + '\n')


if __name__ == '__main__':
    main()
