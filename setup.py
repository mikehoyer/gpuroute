"""Minimal setuptools hook to bundle csrc/ native sources into non-editable wheel builds."""
import glob
import os
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py


class build_py(_build_py):
    def run(self):
        super().run()
        src_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'csrc')
        if not os.path.isdir(src_dir) or getattr(self, 'editable_mode', False):
            return
        dst_dir = os.path.join(self.build_lib, 'gpuroute', '_csrc')
        os.makedirs(dst_dir, exist_ok=True)
        for pat in ('*.cpp', '*.cu', '*.h'):
            for path in sorted(glob.glob(os.path.join(src_dir, pat))):
                shutil.copy2(path, os.path.join(dst_dir, os.path.basename(path)))


setup(cmdclass={'build_py': build_py})
