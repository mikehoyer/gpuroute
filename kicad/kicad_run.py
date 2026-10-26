"""Run a KiCad (pcbnew) child process, retrying when it dies on a signal: KiCad 7.0's zone filler segfaults now and
then on a board that fills fine on the next try (seen in test_fanout's import of an empty solution, 25 Oct 2026)."""
import subprocess
import sys


def run(cmd, tries=3, **kw):
    """subprocess.run(cmd, **kw) up to `tries` times while the child is killed by a signal (returncode < 0); with
    check=True a final failure raises CalledProcessError as usual."""
    check = kw.pop('check', False)
    r = None
    for k in range(tries):
        r = subprocess.run(cmd, **kw)
        if r.returncode >= 0:
            break
        print(f'kicad_run: {cmd[1] if len(cmd) > 1 else cmd[0]} died on signal {-r.returncode}, try {k + 2} of {tries}',
              file=sys.stderr)
    if check and r.returncode != 0:
        raise subprocess.CalledProcessError(r.returncode, cmd, r.stdout, r.stderr)
    return r
