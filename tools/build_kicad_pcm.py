#!/usr/bin/env python3
"""Build a self-contained KiCad Plugin & Content Manager (PCM) zip package for gpuroute.

    python3 tools/build_kicad_pcm.py [--out dist/gpuroute-kicad-pcm.zip]
"""
import argparse
import hashlib
import json
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from gpuroute import __version__


def build_pcm_zip(out_path=None):
    plugin_root = os.path.join(REPO, 'kicad_plugin')
    with open(os.path.join(plugin_root, 'metadata.json')) as f:
        meta = json.load(f)
    meta['versions'][0]['version'] = __version__
    if out_path is None:
        out_dir = os.path.join(REPO, 'dist')
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f'gpuroute-kicad-pcm-{__version__}.zip')
    else:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    with zipfile.ZipFile(out_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('metadata.json', json.dumps(meta, indent=2) + '\n')
        for rel in (
            'resources/icon.png',
            'plugins/__init__.py',
            'plugins/gpuroute_worker.py',
            'plugins/gpuroute_action.py',
        ):
            src = os.path.join(plugin_root, rel)
            if os.path.exists(src):
                zf.write(src, arcname=rel)
        # Bundle the KiCad export/import/dru bridge so the PCM zip works standalone
        for fname in ('export.py', 'import_solution.py', 'dru.py'):
            src = os.path.join(REPO, 'kicad', fname)
            zf.write(src, arcname=f'plugins/_kicad_bridge/{fname}')
        zf.writestr('plugins/_kicad_bridge/__init__.py', '')

    with open(out_path, 'rb') as f:
        data = f.read()
    sha = hashlib.sha256(data).hexdigest()
    return dict(path=out_path, size=len(data), sha256=sha, version=__version__)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default=None, help='output zip path')
    a = ap.parse_args()
    info = build_pcm_zip(a.out)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
