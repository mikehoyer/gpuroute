# Contributing to gpuroute

Contributions, bug reports, board test cases, and performance improvements are welcome!

## Development Setup

```bash
git clone https://github.com/mikehoyer/gpuroute.git
cd gpuroute
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,physics,plot]"
```

Native shared libraries (`libgpuroute_cpu.so`, `libgpuroute_cuda.so`, `libgpuroute_hip.so`) are compiled automatically on demand from `csrc/` and cached in `build/` (or `$GPUROUTE_BUILD`).

- **CPU toolchain**: Any C++17 compiler (`g++` or `$CXX`).
- **NVIDIA CUDA**: `nvcc` on `PATH` or `$NVCC`; set `GPUROUTE_CUDA_ARCH=sm_XX` if auto-detection does not match your card.
- **AMD ROCm / HIP**: `hipcc` on `PATH`, `$HIPCC`, or `$ROCM_PATH/bin/hipcc`; set `GPUROUTE_HIP_ARCH=gfxXXXX` if needed.

## Running Tests & Verification

Before opening a pull request, verify:

1. **CPU unit, integration, and PCB regression tests**:
   ```bash
   BACKEND=cpu bash tools/run_tests.sh
   ```
2. **GPU parity & determinism tests** (if you have an NVIDIA or AMD GPU available):
   ```bash
   BACKEND=cuda bash tools/run_tests.sh   # or BACKEND=hip
   ```
3. **Rule documentation consistency** (required whenever editing `gpuroute/rules/*.json`):
   ```bash
   python3 tools/rules_doc.py --check
   # To regenerate docs/placement-and-fanout.md after editing rules:
   python3 tools/rules_doc.py --write
   ```
4. **Runnable examples**:
   ```bash
   python3 examples/02_python_api_2layer.py --backend cpu
   python3 examples/03_bga_fanout_and_6layer.py --backend cpu
   python3 examples/04_placement_pipeline.py --backend cpu
   python3 examples/05_physics_signoff.py --backend cpu
   ```

## Engineering Invariants

Please keep these core guarantees intact in all changes:

- **Determinism**: Given identical `(problem.json, parameters, backend)`, `gpuroute.route` must produce a byte-identical `solution.json` (run-dependent wall times and GPU tile counters belong exclusively in `<solution>.timing.json`).
- **CPU / GPU parity**: Changes to search cost functions, bend/exit penalties, or obstacle semantics in `csrc/cpu_core.cpp` must be mirrored in `csrc/gpu_core.cu` so `tests/test_parity.py` and `tests/test_parity_dir.py` stay within `< 1e-6` relative error.
- **Exact-geometry legality**: Never relax hard clearance or board-edge constraints to fix a routing failure; prefer improving negotiation, scheduling, or post-route repathing.
- **Zero-dependency core**: Keep `gpuroute`'s core router depending only on Python stdlib + `numpy` (`scipy`, `matplotlib`, and KiCad `pcbnew` remain optional).
- **Minimal, clean diffs**: Avoid committing generated `build/` artifacts, temporary files, or host-specific paths.

## Reporting Bugs

When filing a bug report, include:
- `gpuroute --version` and backend (`cpu`, `cuda`, or `hip`) + compiler version
- Exact command / flags used
- Minimal `problem.json` (or synthetic Python reproducer) and error/DRC diff output
