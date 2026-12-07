"""Clean-room subprocess worker & KiCad board bridge for the gpuroute KiCad Action Plugin.

Designed with zero wxPython dependency so every workflow (export, command construction, NDJSON progress parsing,
Stop & Keep Best cancellation, and in-place pcbnew board update) can be tested headlessly.
"""
import importlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_CANDIDATE = os.path.dirname(os.path.dirname(PLUGIN_DIR))


def _load_kicad_bridge():
    """Import build_problem and apply_solution_to_board from bundled _kicad_bridge or repo kicad/."""
    for base in (os.path.join(PLUGIN_DIR, '_kicad_bridge'), os.path.join(REPO_CANDIDATE, 'kicad')):
        if os.path.isdir(base) and os.path.exists(os.path.join(base, 'export.py')):
            if base not in sys.path:
                sys.path.insert(0, base)
            if REPO_CANDIDATE not in sys.path and os.path.isdir(os.path.join(REPO_CANDIDATE, 'gpuroute')):
                sys.path.insert(0, REPO_CANDIDATE)
            exp = importlib.import_module('export')
            imp = importlib.import_module('import_solution')
            return exp, imp
    raise RuntimeError('gpuroute KiCad bridge modules (export.py / import_solution.py) not found')


def config_path():
    base = os.environ.get('XDG_CONFIG_HOME') or os.path.join(os.path.expanduser('~'), '.config')
    return os.path.join(base, 'gpuroute', 'kicad_plugin.json')


def load_config():
    p = config_path()
    if os.path.exists(p):
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_config(cfg):
    p = config_path()
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w') as f:
            json.dump(cfg, f, indent=2)
    except OSError:
        pass


def find_gpuroute_cmd(python_override=None):
    """Return command prefix list (e.g. [python, '-m', 'gpuroute.route'] or ['gpuroute']) to launch gpuroute."""
    if python_override:
        return [python_override, '-m', 'gpuroute.route']
    env_py = os.environ.get('GPUROUTE_PYTHON')
    if env_py:
        return [env_py, '-m', 'gpuroute.route']
    # If running from a repo checkout or an environment where gpuroute is importable
    if os.path.isdir(os.path.join(REPO_CANDIDATE, 'gpuroute')):
        return [sys.executable, '-m', 'gpuroute.route']
    exe = shutil.which('gpuroute')
    if exe:
        return [exe]
    return [sys.executable, '-m', 'gpuroute.route']


def build_cli_args(prob_path, sol_path, opts):
    """Build gpuroute CLI argument list from plugin dialog options dict."""
    args = [prob_path, sol_path, '--progress-json']
    if opts.get('preset'):
        args += ['--preset', str(opts['preset'])]
    if opts.get('backend'):
        args += ['--backend', str(opts['backend'])]
    if opts.get('pitch'):
        args += ['--pitch', str(opts['pitch'])]
    if opts.get('threads') and int(opts['threads']) > 1:
        args += ['--threads', str(int(opts['threads']))]
    mode = opts.get('unlocked_mode', 'keep')
    if mode == 'reroute':
        args.append('--reroute-unlocked')
    elif mode == 'optimize':
        args.append('--optimize-only')
    if opts.get('auto_pour', True):
        args.append('--auto-pour')
    if opts.get('best_effort', True):
        args.append('--best-effort')
    for layer in opts.get('disable_layers') or ():
        args += ['--disable-layer', str(layer)]
    for pat in opts.get('only_nets') or ():
        if pat.strip():
            args += ['--only-net', pat.strip()]
    for nc in opts.get('only_netclasses') or ():
        if nc.strip():
            args += ['--only-netclass', nc.strip()]
    if opts.get('no_vias'):
        args.append('--no-vias')
    if opts.get('fillets'):
        args += ['--param', f"fillet_mm={float(opts['fillets'])}"]
    return args


def parse_progress_line(line):
    """Extract gpuroute progress dict from an NDJSON stdout line, or None for plain log text."""
    s = line.strip()
    if not s.startswith('{'):
        return None
    try:
        obj = json.loads(s)
    except ValueError:
        return None
    if isinstance(obj, dict) and 'gpuroute_progress' in obj:
        return obj['gpuroute_progress']
    return None


def export_board_to_problem(board, out_json, reroute_unlocked=False):
    """Export an open pcbnew.BOARD to problem.json using the native KiCad bridge."""
    exp, _ = _load_kicad_bridge()
    pcb_path = board.GetFileName() or ''
    base = os.path.splitext(pcb_path)[0] if pcb_path else ''
    pro_path = base + '.kicad_pro' if base else ''
    dru_path = base + '.kicad_dru' if base else ''
    prob = exp.build_problem(
        board, pcb_path or 'unsaved.kicad_pcb', pro_path, dru_path,
        reroute_unlocked=reroute_unlocked,
    )
    exp.write_problem(prob, out_json)
    return prob


def apply_solution_in_place(board, sol, replace_unlocked=False, refill_zones=False):
    """Apply a gpuroute solution dict directly onto an open pcbnew.BOARD."""
    _, imp = _load_kicad_bridge()
    n_rem, nt, nv, missing = imp.apply_solution_to_board(board, sol, replace_unlocked=replace_unlocked)
    if refill_zones:
        import pcbnew
        pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    return dict(removed=n_rem, tracks=nt, vias=nv, missing=missing)


class RouteRunner:
    """Manages an asynchronous gpuroute subprocess with live progress and Stop & Keep Best."""

    def __init__(self, prob_path, sol_path, opts, on_log=None, on_progress=None, on_done=None):
        self.prob_path = prob_path
        self.sol_path = sol_path
        self.opts = dict(opts)
        self.on_log = on_log or (lambda s: None)
        self.on_progress = on_progress or (lambda ev: None)
        self.on_done = on_done or (lambda rc, sol: None)
        self.proc = None
        self.thread = None
        self._stop_requested = False

    def start(self):
        cmd = find_gpuroute_cmd(self.opts.get('python_path')) + build_cli_args(
            self.prob_path, self.sol_path, self.opts
        )
        env = dict(os.environ)
        if os.path.isdir(os.path.join(REPO_CANDIDATE, 'gpuroute')):
            prev = env.get('PYTHONPATH', '')
            env['PYTHONPATH'] = REPO_CANDIDATE + (os.pathsep + prev if prev else '')
        creationflags = 0
        if os.name == 'nt' and hasattr(subprocess, 'CREATE_NEW_PROCESS_GROUP'):
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
        self.proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, env=env, creationflags=creationflags,
        )
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def request_stop(self):
        """Send graceful stop signal so gpuroute runs best-effort finalization and writes solution.json."""
        self._stop_requested = True
        p = self.proc
        if p is not None and p.poll() is None:
            try:
                if os.name == 'nt' and hasattr(signal, 'CTRL_BREAK_EVENT'):
                    p.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    p.send_signal(signal.SIGTERM)
            except OSError:
                pass

    def wait(self, timeout=None):
        if self.thread is not None:
            self.thread.join(timeout=timeout)

    def _reader(self):
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            ev = parse_progress_line(line)
            if ev is not None:
                self.on_progress(ev)
            else:
                self.on_log(line.rstrip('\n'))
        rc = self.proc.wait()
        sol = None
        if os.path.exists(self.sol_path):
            try:
                with open(self.sol_path) as f:
                    sol = json.load(f)
            except Exception:
                sol = None
        self.on_done(rc, sol)


def run_board_session(board, opts, on_log=None, on_progress=None, on_done=None):
    """High-level helper: export board to a temp dir and launch RouteRunner."""
    tmpdir = tempfile.mkdtemp(prefix='gpuroute-kicad-')
    prob_path = os.path.join(tmpdir, 'problem.json')
    sol_path = os.path.join(tmpdir, 'solution.json')
    mode = opts.get('unlocked_mode', 'keep')
    export_board_to_problem(board, prob_path, reroute_unlocked=(mode in ('reroute', 'optimize')))
    runner = RouteRunner(prob_path, sol_path, opts, on_log=on_log, on_progress=on_progress, on_done=on_done)
    runner.tmpdir = tmpdir
    runner.start()
    return runner
