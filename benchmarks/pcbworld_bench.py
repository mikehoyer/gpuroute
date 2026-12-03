#!/usr/bin/env python3
"""PCBWorld-Bench (D3-A / D3-B) end-to-end KiCad benchmark harness for gpuroute.

Runs a board-agnostic, reproducible export -> route -> KiCad import -> KiCad DRC
pipeline over prepared PCBWorld D3-A (99 boards) and D3-B (10 boards) splits,
recording PCBWorld's engine-grounded metrics (Clean Pass, Routability, DRV,
Wirelength, Via count, Wall-clock Time, plus Delta-DRC and route-quality stats)
with incremental JSON checkpointing and resume support.

Usage:
    python3 benchmarks/pcbworld_bench.py \\
        --prepared-dir /tmp/gpuroute-pcbworld-bench/prepared \\
        --split all --backend cpu --threads 4 --workers 2 \\
        --out /tmp/gpuroute-pcbworld-bench/pass1
"""
import argparse
import concurrent.futures
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gpuroute.devices import detect_backend


PROMOTED_WARN_TYPES = {'track_dangling', 'via_dangling', 'net_conflict'}


def parse_drc_report(rpt_path):
    """Parse KiCad drc.rpt for exact error-level counts, promoted warnings, and unconnected items."""
    if not os.path.exists(rpt_path):
        return dict(errors=None, warnings=None, promoted_warnings=None, unconnected=None,
                    errors_by_type={}, warnings_by_type={})
    txt = open(rpt_path, encoding='utf-8', errors='replace').read()
    m_u = re.search(r'\*\* Found (\d+) unconnected (?:pads|items) \*\*', txt, re.IGNORECASE)
    unconn = int(m_u.group(1)) if m_u else 0

    err_types = Counter()
    warn_types = Counter()
    # Parse each DRC violation block: `[type]: message\n    Rule: ...\n    Severity: error|warning`
    cur_type = None
    in_unconn = False
    for line in txt.splitlines():
        if line.startswith('** Found ') and 'unconnected' in line.lower():
            in_unconn = True
            cur_type = None
            continue
        if in_unconn:
            continue
        m = re.match(r'^\[(\w+)\]:', line)
        if m:
            cur_type = m.group(1)
            continue
        if cur_type is not None:
            ms = re.search(r'Severity:\s*(\w+)', line, re.IGNORECASE)
            if ms:
                sev = ms.group(1).lower()
                if sev == 'error':
                    err_types[cur_type] += 1
                elif sev == 'warning':
                    warn_types[cur_type] += 1
                cur_type = None

    promoted = sum(warn_types[k] for k in PROMOTED_WARN_TYPES)
    return dict(
        errors=sum(err_types.values()),
        warnings=sum(warn_types.values()),
        promoted_warnings=promoted,
        unconnected=unconn,
        errors_by_type=dict(err_types),
        warnings_by_type=dict(warn_types),
    )


def choose_pitch(prob_dict):
    """Board-agnostic geometric pitch rule (no per-board hand-tuning)."""
    ol = prob_dict.get('outline') or []
    xs, ys = [], []
    for poly in ol:
        for x, y in poly.get('outer', []):
            xs.append(x)
            ys.append(y)
    if xs and ys:
        area = max(1.0, (max(xs) - min(xs)) * (max(ys) - min(ys)))
    else:
        area = 1000.0
    rules = prob_dict.get('rules', {})
    min_w = float(rules.get('min_track_width') or 0.15)
    min_cl = float(rules.get('min_clearance') or 0.15)
    # Default 0.05 mm; step up to 0.10 mm only on very large boards (> 4M cells at 0.05 mm)
    if area / (0.05 * 0.05) > 4_000_000:
        return 0.10
    # Fine-pitch boards (< 0.11 mm width/clearance) start directly at 0.025 mm if grid <= 2.5M cells
    if min(min_w, min_cl) < 0.11 and area / (0.025 * 0.025) <= 2_500_000:
        return 0.025
    return 0.05


def can_retry_finer_pitch(prob_dict, cur_pitch):
    if cur_pitch <= 0.026:
        return None
    ol = prob_dict.get('outline') or []
    xs = [x for poly in ol for x, _ in poly.get('outer', [])]
    ys = [y for poly in ol for _, y in poly.get('outer', [])]
    area = max(1.0, (max(xs) - min(xs)) * (max(ys) - min(ys))) if xs and ys else 1000.0
    nxt = round(cur_pitch / 2.0, 4)
    if area / (nxt * nxt) <= 2_500_000:
        return nxt
    return None


def auto_pref(prob_dict):
    nr = sum(1 for L in prob_dict.get('layers', []) if L.get('routable', True))
    if nr <= 1:
        return '-'
    if nr == 2:
        return 'h,v'
    return ','.join('h' if i % 2 == 0 else 'v' for i in range(nr))


def solution_metrics(sol_path):
    with open(sol_path) as f:
        sol = json.load(f)
    wl = 0.0
    for t in sol.get('tracks', []):
        a, b = t['a'], t['b']
        wl += math.hypot(b[0] - a[0], b[1] - a[1])
    return dict(
        tracks=len(sol.get('tracks', [])),
        vias=len(sol.get('vias', [])),
        wl_mm=round(wl, 3),
        unrouted_islands=len(sol.get('unrouted', [])),
        router_conflicts=len(sol.get('conflicts', {})),
        digest=sol.get('digest'),
    )


def classify_failure(row):
    if row.get('strict_cp'):
        return 'ok'
    if row.get('stage_error'):
        return row['stage_error']
    if row.get('unrouted_islands', 0) > 0:
        return 'unrouted_islands'
    if row.get('router_conflicts', 0) > 0:
        return 'router_conflicts'
    if row.get('routed_unconnected', 0) > 0:
        return 'kicad_unconnected'
    ebt = row.get('routed_errors_by_type') or {}
    if ebt:
        top = max(ebt.items(), key=lambda kv: kv[1])[0]
        return f'drc_{top}'
    return 'unknown_fail'


def run_one_board(entry, prepared_dir, out_dir, backend, threads, timeout_s, allow_pitch_retry=True):
    split = entry['split']
    name = entry['board']
    src_dir = os.path.join(prepared_dir, split, name)
    pcb_src = os.path.join(src_dir, 'board.kicad_pcb')
    work_dir = os.path.join(out_dir, 'boards', split, name)
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir)
    os.makedirs(work_dir, exist_ok=True)

    row = dict(
        split=split,
        board=name,
        layers=entry.get('layers'),
        nets=entry.get('nets'),
        pads=entry.get('pads'),
        ref_wl_mm=entry.get('ref_wl'),
        ref_vias=entry.get('ref_vias'),
        base_unconn=entry.get('base_unconn'),
        backend=backend,
        pitch=None,
        pitch_retry=False,
        strict_cp=False,
        delta_cp=False,
        routability=0.0,
        stage_error=None,
    )

    env = dict(os.environ, GPUROUTE_THREADS=str(threads), PYTHONPATH=REPO)
    t_all = time.perf_counter()

    # 1. Baseline unrouted DRC
    base_dir = os.path.join(work_dir, 'baseline')
    try:
        r = subprocess.run(
            [sys.executable, os.path.join(REPO, 'kicad', 'import_solution.py'),
             pcb_src, '/dev/null', base_dir, '--empty', '--no-fill'],
            capture_output=True, text=True, timeout=60, env=env,
        )
        if r.returncode != 0:
            row['stage_error'] = 'baseline_drc_error'
            row['error_detail'] = (r.stderr or r.stdout)[-400:]
            row['time_total_s'] = round(time.perf_counter() - t_all, 3)
            row['failure_category'] = classify_failure(row)
            return row
    except subprocess.TimeoutExpired:
        row['stage_error'] = 'baseline_timeout'
        row['time_total_s'] = round(time.perf_counter() - t_all, 3)
        row['failure_category'] = classify_failure(row)
        return row

    base_drc = parse_drc_report(os.path.join(base_dir, 'drc.rpt'))
    row['baseline_errors'] = base_drc['errors']
    row['baseline_unconnected'] = base_drc['unconnected']

    # 2. Export to problem.json
    prob_path = os.path.join(work_dir, 'problem.json')
    t0 = time.perf_counter()
    try:
        r = subprocess.run(
            [sys.executable, os.path.join(REPO, 'kicad', 'export.py'), pcb_src, prob_path],
            capture_output=True, text=True, timeout=60, env=env,
        )
        row['time_export_s'] = round(time.perf_counter() - t0, 3)
        if r.returncode != 0 or not os.path.exists(prob_path):
            row['stage_error'] = 'export_error'
            row['error_detail'] = (r.stderr or r.stdout)[-500:]
            row['time_total_s'] = round(time.perf_counter() - t_all, 3)
            row['failure_category'] = classify_failure(row)
            return row
    except subprocess.TimeoutExpired:
        row['stage_error'] = 'export_timeout'
        row['time_total_s'] = round(time.perf_counter() - t_all, 3)
        row['failure_category'] = classify_failure(row)
        return row

    with open(prob_path) as f:
        prob_dict = json.load(f)

    # 3. Route with board-agnostic adaptive policy
    pitch = choose_pitch(prob_dict)
    pref = auto_pref(prob_dict)
    sol_path = os.path.join(work_dir, 'solution.json')

    def run_route(p_val, rem_timeout):
        cmd = [
            sys.executable, '-m', 'gpuroute.route', prob_path, sol_path,
            '--backend', backend,
            '--threads', str(threads),
            '--pitch', str(p_val),
            '--param', 'max_iter=150',
            '--param', 'hist_inc=2.0',
            '--param', f'pref={pref}',
            '--param', 'wrong_way=1.25',
            '--param', 'diag_cost=1.5',
            '--param', 'via_cost=2.0',
            '--param', 'ripup=1',
            '--param', 'b45=0.8',
            '--param', 'b90=2.0',
            '--param', 'bexit=0.8',
            '--param', 'polish=1',
            '--param', 'polish_passes=2',
            '--param', 'clean=1',
            '--param', 'diff_pairs=1',
            '--param', 'length_tune=1',
        ]
        t_r = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=max(10, int(rem_timeout)), env=env)
        return res, time.perf_counter() - t_r

    t_route_total = 0.0
    try:
        r, dt = run_route(pitch, timeout_s)
        t_route_total += dt
        if r.returncode != 0 and not os.path.exists(sol_path):
            row['stage_error'] = 'route_crash'
            row['error_detail'] = (r.stderr or r.stdout)[-500:]
            row['pitch'] = pitch
            row['time_route_s'] = round(t_route_total, 3)
            row['time_total_s'] = round(time.perf_counter() - t_all, 3)
            row['failure_category'] = classify_failure(row)
            return row
        sm = solution_metrics(sol_path)
        if allow_pitch_retry and (sm['unrouted_islands'] > 0 or sm['router_conflicts'] > 0):
            nxt_p = can_retry_finer_pitch(prob_dict, pitch)
            rem = timeout_s - t_route_total
            if nxt_p is not None and rem > 20:
                row['pitch_retry'] = True
                r2, dt2 = run_route(nxt_p, rem)
                t_route_total += dt2
                if os.path.exists(sol_path):
                    sm2 = solution_metrics(sol_path)
                    if (sm2['unrouted_islands'], sm2['router_conflicts']) <= (sm['unrouted_islands'], sm['router_conflicts']):
                        pitch = nxt_p
                        sm = sm2
    except subprocess.TimeoutExpired:
        row['pitch'] = pitch
        row['stage_error'] = 'timeout'
        row['time_route_s'] = round(timeout_s, 3)
        row['time_total_s'] = round(time.perf_counter() - t_all, 3)
        row['failure_category'] = classify_failure(row)
        return row

    row['pitch'] = pitch
    row['time_route_s'] = round(t_route_total, 3)
    row.update(sm)

    # 4. KiCad import, zone fill (if zones exist), and DRC
    routed_dir = os.path.join(work_dir, 'routed')
    t0 = time.perf_counter()
    imp_cmd = [sys.executable, os.path.join(REPO, 'kicad', 'import_solution.py'),
               pcb_src, sol_path, routed_dir]
    if not prob_dict.get('zones'):
        imp_cmd.append('--no-fill')
    try:
        r = subprocess.run(imp_cmd, capture_output=True, text=True, timeout=60, env=env)
        row['time_import_s'] = round(time.perf_counter() - t0, 3)
        if r.returncode != 0:
            row['stage_error'] = 'import_error'
            row['error_detail'] = (r.stderr or r.stdout)[-500:]
            row['time_total_s'] = round(time.perf_counter() - t_all, 3)
            row['failure_category'] = classify_failure(row)
            return row
    except subprocess.TimeoutExpired:
        row['stage_error'] = 'import_timeout'
        row['time_total_s'] = round(time.perf_counter() - t_all, 3)
        row['failure_category'] = classify_failure(row)
        return row

    # 5. DRC diff + exact PCBWorld metrics
    diff_path = os.path.join(work_dir, 'drc_diff.json')
    subprocess.run(
        [sys.executable, os.path.join(REPO, 'kicad', 'drc_diff.py'),
         os.path.join(base_dir, 'drc.rpt'), os.path.join(routed_dir, 'drc.rpt'),
         '--json', diff_path],
        capture_output=True, text=True, timeout=30, env=env,
    )
    rdrc = parse_drc_report(os.path.join(routed_dir, 'drc.rpt'))
    row['routed_errors'] = rdrc['errors']
    row['routed_warnings'] = rdrc['warnings']
    row['promoted_warnings'] = rdrc['promoted_warnings']
    row['routed_unconnected'] = rdrc['unconnected']
    row['routed_errors_by_type'] = rdrc['errors_by_type']

    if os.path.exists(diff_path):
        dd = json.load(open(diff_path))
        summ = dd.get('summary', {})
        row['new_errors'] = summ.get('new_errors', rdrc['errors'])
        row['new_warnings'] = summ.get('new_warnings', 0)
        row['new_errors_by_type'] = summ.get('new_errors_by_type', {})
    else:
        row['new_errors'] = rdrc['errors']
        row['new_warnings'] = 0
        row['new_errors_by_type'] = rdrc['errors_by_type']

    bu = row['baseline_unconnected'] or 0
    ru = row['routed_unconnected'] or 0
    row['routability'] = round(1.0 if bu == 0 else max(0.0, 1.0 - ru / bu), 6)
    row['strict_cp'] = (ru == 0 and (row['routed_errors'] or 0) == 0)
    row['delta_cp'] = (ru == 0 and (row['new_errors'] or 0) == 0)
    # Routing CP: 0 unconnected and 0 routing/copper/via/drill DRC errors (excluding pre-existing upstream invalid_outline)
    non_outline_errs = sum(v for k, v in (row['routed_errors_by_type'] or {}).items() if k != 'invalid_outline')
    row['routing_errors'] = non_outline_errs
    row['routing_cp'] = (ru == 0 and non_outline_errs == 0)
    row['time_total_s'] = round(time.perf_counter() - t_all, 3)
    row['failure_category'] = classify_failure(row)
    return row


def summarize_results(rows):
    out = {}
    for sp in ('D3-A', 'D3-B', 'ALL'):
        sub = rows if sp == 'ALL' else [r for r in rows if r['split'] == sp]
        if not sub:
            continue
        n = len(sub)
        strict_cp = sum(1 for r in sub if r.get('strict_cp'))
        delta_cp = sum(1 for r in sub if r.get('delta_cp'))
        routing_cp = sum(1 for r in sub if r.get('routing_cp'))
        routs = [r.get('routability', 0.0) for r in sub]
        drvs = [r['routed_errors'] for r in sub if r.get('routed_errors') is not None]
        r_drvs = [r['routing_errors'] for r in sub if r.get('routing_errors') is not None]
        wls = [r['wl_mm'] for r in sub if r.get('wl_mm') is not None]
        vias = [r['vias'] for r in sub if r.get('vias') is not None]
        rtimes = sorted(r.get('time_route_s', r.get('time_total_s', 0.0)) for r in sub)
        ttimes = sorted(r.get('time_total_s', 0.0) for r in sub)
        cp_rows = [r for r in sub if r.get('routing_cp')]
        ref_wls = [r['ref_wl_mm'] for r in sub if r.get('ref_wl_mm') is not None]
        ref_vias = [r['ref_vias'] for r in sub if r.get('ref_vias') is not None]
        cats = Counter(r.get('failure_category', 'unknown') for r in sub)
        out[sp] = dict(
            n=n,
            strict_cp_count=strict_cp,
            strict_cp_rate=round(strict_cp / n, 4),
            routing_cp_count=routing_cp,
            routing_cp_rate=round(routing_cp / n, 4),
            delta_cp_count=delta_cp,
            delta_cp_rate=round(delta_cp / n, 4),
            mean_routability=round(sum(routs) / n, 4),
            mean_drv=round(sum(drvs) / len(drvs), 3) if drvs else None,
            mean_routing_drv=round(sum(r_drvs) / len(r_drvs), 3) if r_drvs else None,
            mean_wl_mm=round(sum(wls) / len(wls), 2) if wls else None,
            mean_wl_cp_mm=round(sum(r['wl_mm'] for r in cp_rows) / len(cp_rows), 2) if cp_rows else None,
            mean_ref_wl_mm=round(sum(ref_wls) / len(ref_wls), 2) if ref_wls else None,
            mean_vias=round(sum(vias) / len(vias), 2) if vias else None,
            mean_ref_vias=round(sum(ref_vias) / len(ref_vias), 2) if ref_vias else None,
            mean_route_s=round(sum(rtimes) / n, 2),
            median_route_s=round(rtimes[n // 2], 2),
            p90_route_s=round(rtimes[min(n - 1, int(0.9 * n))], 2),
            max_route_s=round(rtimes[-1], 2),
            mean_total_s=round(sum(ttimes) / n, 2),
            failure_categories=dict(cats),
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prepared-dir', default='/tmp/gpuroute-pcbworld-bench/prepared')
    ap.add_argument('--split', default='all', choices=('D3-A', 'D3-B', 'all'))
    ap.add_argument('--backend', default='cpu', choices=('auto', 'cpu', 'hip', 'cuda'))
    ap.add_argument('--threads', type=int, default=4, help='CPU threads per board')
    ap.add_argument('--workers', type=int, default=2, help='Concurrent board processes (CPU only)')
    ap.add_argument('--limit', type=int, default=0, help='Optional limit per split (0=all)')
    ap.add_argument('--timeout', type=int, default=180, help='Per-board route timeout in seconds')
    ap.add_argument('--resume', action='store_true', help='Skip boards already saved in results.json')
    ap.add_argument('--only-failed', default='', help='Re-run only non-strict-CP boards from a previous results.json')
    ap.add_argument('--no-pitch-retry', action='store_true')
    ap.add_argument('--out', default='/tmp/gpuroute-pcbworld-bench/pass1')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    manifest_path = os.path.join(args.prepared_dir, 'manifest.json')
    manifest = json.load(open(manifest_path))
    be = detect_backend() if args.backend == 'auto' else args.backend
    workers = 1 if be != 'cpu' else max(1, args.workers)

    entries = []
    for sp in (('D3-A', 'D3-B') if args.split == 'all' else (args.split,)):
        sub = [m for m in manifest if m['split'] == sp]
        if args.limit > 0:
            sub = sub[:args.limit]
        entries.extend(sub)

    res_path = os.path.join(args.out, 'results.json')
    done_map = {}
    if args.only_failed:
        prev = json.load(open(args.only_failed))
        prev_rows = prev.get('boards', prev) if isinstance(prev, dict) else prev
        for r in prev_rows:
            if r.get('strict_cp'):
                done_map[(r['split'], r['board'])] = r
    if args.resume and os.path.exists(res_path):
        prev = json.load(open(res_path))
        for r in prev.get('boards', []):
            done_map[(r['split'], r['board'])] = r

    todo = [e for e in entries if (e['split'], e['board']) not in done_map]
    print(f'PCBWorld-Bench: split={args.split}, backend={be}, workers={workers}, '
          f'threads={args.threads}, total={len(entries)}, cached={len(done_map)}, todo={len(todo)}',
          flush=True)

    def save_checkpoint():
        ordered = [done_map[(e['split'], e['board'])] for e in entries if (e['split'], e['board']) in done_map]
        payload = dict(
            config=dict(split=args.split, backend=be, threads=args.threads, workers=workers,
                        timeout=args.timeout, pitch_retry=not args.no_pitch_retry),
            summary=summarize_results(ordered),
            boards=ordered,
        )
        tmp_p = res_path + '.tmp'
        with open(tmp_p, 'w') as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_p, res_path)

    t_start = time.perf_counter()
    if workers == 1:
        for idx, e in enumerate(todo, 1):
            r = run_one_board(e, args.prepared_dir, args.out, be, args.threads, args.timeout,
                              allow_pitch_retry=not args.no_pitch_retry)
            done_map[(e['split'], e['board'])] = r
            save_checkpoint()
            tag = 'CP' if r['strict_cp'] else r['failure_category']
            print(f'[{idx:3d}/{len(todo)}] {r["split"]} {r["board"]:48s} '
                  f'{tag:18s} rout={r["routability"]:.3f} err={r.get("routed_errors")} '
                  f'unconn={r.get("routed_unconnected")} wl={r.get("wl_mm")} '
                  f'vias={r.get("vias")} t={r.get("time_route_s")}s', flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(run_one_board, e, args.prepared_dir, args.out, be, args.threads,
                          args.timeout, not args.no_pitch_retry): e
                for e in todo
            }
            done_cnt = 0
            for fut in concurrent.futures.as_completed(futs):
                e = futs[fut]
                r = fut.result()
                done_cnt += 1
                done_map[(e['split'], e['board'])] = r
                save_checkpoint()
                tag = 'CP' if r['strict_cp'] else r['failure_category']
                print(f'[{done_cnt:3d}/{len(todo)}] {r["split"]} {r["board"]:48s} '
                      f'{tag:18s} rout={r["routability"]:.3f} err={r.get("routed_errors")} '
                      f'unconn={r.get("routed_unconnected")} wl={r.get("wl_mm")} '
                      f'vias={r.get("vias")} t={r.get("time_route_s")}s', flush=True)

    save_checkpoint()
    final = json.load(open(res_path))
    print(f'\nFinished in {time.perf_counter() - t_start:.1f} s -> {res_path}')
    print(json.dumps(final['summary'], indent=2))


if __name__ == '__main__':
    main()
