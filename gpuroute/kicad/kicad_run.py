"""Run a KiCad (pcbnew) child process, retrying when it dies on a signal (workaround for occasional KiCad 7 zone-filler
segfaults)."""
import subprocess
import sys


def run(cmd, tries=3, **kw):
    """subprocess.run(cmd, **kw) up to `tries` times while the child is killed by a signal (returncode < 0); with
    check=True a final failure raises CalledProcessError as usual."""
    if tries < 1:
        raise ValueError(f'tries must be >= 1 (got {tries})')
    check = kw.pop('check', False)
    r = None
    for k in range(tries):
        r = subprocess.run(cmd, **kw)
        if r.returncode >= 0:
            break
        if k + 1 < tries:
            print(f'kicad_run: {cmd[1] if len(cmd) > 1 else cmd[0]} died on signal {-r.returncode}, '
                  f'retry {k + 2} of {tries}', file=sys.stderr)
    if check and r.returncode != 0:
        raise subprocess.CalledProcessError(r.returncode, cmd, r.stdout, r.stderr)
    return r
