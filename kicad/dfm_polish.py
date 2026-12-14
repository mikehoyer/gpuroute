#!/usr/bin/env python3
"""Compatibility shim: canonical module lives at gpuroute.kicad.dfm_polish."""
import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from gpuroute.kicad import dfm_polish as _mod  # noqa: E402

for _k, _v in vars(_mod).items():
    if not (_k.startswith("__") and _k.endswith("__")):
        globals()[_k] = _v

if __name__ == "__main__":
    _mod.main()
