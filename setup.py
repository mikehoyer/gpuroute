"""Setuptools build hooks: bundle csrc/ sources and optionally precompile libgpuroute_cpu into binary wheels.

Set GPUROUTE_BUILD_NATIVE=1 when building platform-specific binary wheels (e.g. via .github/workflows/wheels.yml)
so `pip install gpuroute` requires zero C++ compiler on Linux, macOS, and Windows.
"""
import glob
import os
import shutil
import subprocess
import sys

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py

try:
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:
    _bdist_wheel = None


def _build_native_flag():
    return os.environ.get('GPUROUTE_BUILD_NATIVE', '').strip().lower() in ('1', 'true', 'yes', 'on')


def _lib_ext():
    if sys.platform == 'win32':
        return '.dll'
    if sys.platform == 'darwin':
        return '.dylib'
    return '.so'


def _compile_cpu_lib(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cxx = os.environ.get('CXX')
    if not cxx:
        if sys.platform == 'win32':
            cxx = shutil.which('cl') or shutil.which('g++') or shutil.which('clang++') or 'cl'
        elif sys.platform == 'darwin':
            cxx = shutil.which('clang++') or shutil.which('g++') or 'clang++'
        else:
            cxx = shutil.which('g++') or shutil.which('clang++') or 'g++'

    if sys.platform == 'win32' and os.path.basename(cxx).lower().startswith('cl'):
        obj = dst + '.obj'
        cmd = [cxx, '/nologo', '/O2', '/MT', '/fp:precise', '/std:c++17', '/EHsc', '/LD',
               '/D_CRT_SECURE_NO_WARNINGS', f'/Fo:{obj}', src, f'/Fe:{dst}']
        subprocess.run(cmd, check=True)
        for junk in (obj, dst[:-4] + '.exp', dst[:-4] + '.lib'):
            if os.path.exists(junk):
                os.unlink(junk)
    elif sys.platform == 'darwin':
        cmd = [cxx, '-O3', '-ffp-contract=off', '-std=c++17', '-dynamiclib', '-fPIC', '-o', dst, src]
        subprocess.run(cmd, check=True)
    elif sys.platform == 'win32':
        cmd = [cxx, '-O3', '-ffp-contract=off', '-std=c++17', '-shared', '-static',
               '-static-libgcc', '-static-libstdc++', '-o', dst, src]
        subprocess.run(cmd, check=True)
    else:
        # Portable x86_64/aarch64 binary (no -march=native) so the wheel runs across CPUs
        cmd = [cxx, '-O3', '-ffp-contract=off', '-std=c++17', '-shared', '-fPIC', '-o', dst, src]
        subprocess.run(cmd, check=True)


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
        if _build_native_flag():
            dst_lib = os.path.join(self.build_lib, 'gpuroute', '_lib', f'libgpuroute_cpu{_lib_ext()}')
            _compile_cpu_lib(os.path.join(src_dir, 'cpu_core.cpp'), dst_lib)


cmdclass = {'build_py': build_py}
if _bdist_wheel is not None:
    class bdist_wheel(_bdist_wheel):
        def finalize_options(self):
            super().finalize_options()
            if _build_native_flag():
                self.root_is_pure = False

        def get_tag(self):
            python, abi, plat = super().get_tag()
            if _build_native_flag():
                # Pure C ABI ctypes shared library works across all Python 3.x interpreters on the platform
                return 'py3', 'none', plat
            return python, abi, plat

    cmdclass['bdist_wheel'] = bdist_wheel


class _PlatDistribution(Distribution):
    def has_ext_modules(self):
        return _build_native_flag() or super().has_ext_modules()


setup(cmdclass=cmdclass, distclass=_PlatDistribution)
