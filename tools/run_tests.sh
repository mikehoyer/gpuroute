#!/bin/bash
# Every gpuroute test, in order; HIP on GPU 1 (HIP_VISIBLE_DEVICES=1, never ROCR_VISIBLE_DEVICES).
# usage: tools/run_tests.sh [outdir]      (exit status = number of failed tests)
cd "$(dirname "$0")/.."
OUT=${1:-/tmp/gpuroute-tests}
mkdir -p "$OUT"
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-1}
fail=0
run() {
  local name=$1; shift
  local t0=$SECONDS
  if "$@" > "$OUT/$name.log" 2>&1; then echo "PASS $name ($((SECONDS - t0)) s)"; else echo "FAIL $name ($((SECONDS - t0)) s, $OUT/$name.log)"; fail=$((fail + 1)); fi
}
run capsule python3 tests/test_capsule.py
run stamp python3 tests/test_stamp.py
run model_native python3 tests/test_model_native.py
run optimize python3 tests/test_optimize.py
run repath python3 tests/test_repath.py
run owner_case python3 tests/test_owner_case.py --backend hip
run devices python3 tests/test_devices.py
run export_fp_clearance python3 tests/test_export_fp_clearance.py
run m0_roundtrip python3 tests/m0_roundtrip.py tests/carrier24/carrier.kicad_pcb "$OUT/m0"
run fieldsolve python3 tests/test_fieldsolve.py
run sheet python3 tests/test_sheet.py --backend hip
run physics python3 tests/test_physics.py --backend hip
run parity_c24 python3 tests/test_parity.py tests/carrier24/problem.json --backend hip
run parity_phys python3 tests/test_parity.py tests/carrier_phys/problem.json --backend hip
run parity_dir_c24 python3 tests/test_parity_dir.py tests/carrier24/problem.json --backend hip
run parity_dir_phys python3 tests/test_parity_dir.py tests/carrier_phys/problem.json --backend hip
run parity_dir_vhead python3 tests/test_parity_dir.py tests/carrier24/problem.json --backend hip --via-head 1
run determinism python3 tests/test_determinism.py --backend hip
for t in tests/test_fanout.py tests/test_placecheck.py tests/test_placer.py; do
  [ -f "$t" ] && run "$(basename "$t" .py | sed 's/^test_//')" python3 "$t" --route
done
echo "$fail failed"
exit $fail
