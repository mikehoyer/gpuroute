#!/bin/bash
# Run the gpuroute test suite.
# usage: [BACKEND=auto|hip|cuda|cpu] tools/run_tests.sh [outdir]
# exit status = number of failed tests
cd "$(dirname "$0")/.."
OUT=${1:-/tmp/gpuroute-tests}
mkdir -p "$OUT"

BACKEND=${BACKEND:-auto}
if [ "$BACKEND" = "auto" ]; then
  BACKEND=$(python3 -c "from gpuroute.devices import detect_backend; print(detect_backend())")
fi
echo "gpuroute test suite: backend=$BACKEND, out=$OUT"

HAS_PCBNEW=0
if python3 -c "import pcbnew" >/dev/null 2>&1; then
  HAS_PCBNEW=1
fi

fail=0
run() {
  local name=$1; shift
  local t0=$SECONDS
  if "$@" > "$OUT/$name.log" 2>&1; then
    echo "PASS $name ($((SECONDS - t0)) s)"
  else
    echo "FAIL $name ($((SECONDS - t0)) s, $OUT/$name.log)"
    fail=$((fail + 1))
  fi
}

run rules_doc python3 tools/rules_doc.py --check
run cli_workflows python3 tests/test_cli_workflows.py
run kicad_plugin python3 tests/test_kicad_plugin.py
run dsn_ses python3 tests/test_dsn_ses.py
run via_reduction_and_arcs python3 tests/test_via_reduction_and_arcs.py
run curved_diffpairs python3 tests/test_curved_diffpairs.py
run antipad_and_gssg python3 tests/test_antipad_and_gssg.py
run weave_and_bank_tuning python3 tests/test_weave_and_bank_tuning.py
run dfm_and_pdn_polish python3 tests/test_dfm_and_pdn_polish.py
run placer_arrays_and_octi python3 tests/test_placer_arrays_and_octi.py
run kicad_parsers python3 tests/test_kicad_parsers.py
run kicad10_compat python3 tests/test_kicad10_compat.py
run feedback_v046 python3 tests/test_feedback_v046.py
run feedback_v047 python3 tests/test_feedback_v047.py
run feedback_v048 python3 tests/test_feedback_v048.py
run pcb_regressions python3 tests/test_pcb_regressions.py
run hdi_multilayer python3 tests/test_hdi_multilayer.py
run diffpair_tuning python3 tests/test_diffpair_tuning.py
run antenna_and_rf python3 tests/test_antenna_and_rf.py
run topology_and_hv python3 tests/test_topology_and_hv.py
run pinswap python3 tests/test_pinswap.py
run capsule python3 tests/test_capsule.py
run stamp python3 tests/test_stamp.py
run model_native python3 tests/test_model_native.py
run optimize python3 tests/test_optimize.py
run repath python3 tests/test_repath.py
run fieldsolve python3 tests/test_fieldsolve.py
run si_and_stripline python3 tests/test_si_and_stripline.py
run sheet python3 tests/test_sheet.py --backend "$BACKEND"
run physics python3 tests/test_physics.py --backend "$BACKEND"

if [ "$HAS_PCBNEW" = "1" ]; then
  run export_fp_clearance python3 tests/test_export_fp_clearance.py
  run m0_roundtrip python3 tests/m0_roundtrip.py tests/carrier24/carrier.kicad_pcb "$OUT/m0"
  if [ "$BACKEND" = "cpu" ]; then
    run determinism python3 tests/test_determinism.py --no-route
  else
    run determinism python3 tests/test_determinism.py --backend "$BACKEND"
  fi
else
  echo "SKIP export_fp_clearance, m0_roundtrip, determinism (pcbnew not installed)"
fi

if [ "$BACKEND" != "cpu" ]; then
  run devices python3 tests/test_devices.py
  run parity_c24 python3 tests/test_parity.py tests/carrier24/problem.json --backend "$BACKEND"
  run parity_phys python3 tests/test_parity.py tests/carrier_phys/problem.json --backend "$BACKEND"
  run parity_dir_c24 python3 tests/test_parity_dir.py tests/carrier24/problem.json --backend "$BACKEND"
  run parity_dir_phys python3 tests/test_parity_dir.py tests/carrier_phys/problem.json --backend "$BACKEND"
  run parity_dir_vhead python3 tests/test_parity_dir.py tests/carrier24/problem.json --backend "$BACKEND" --via-head 1
  run carrier_regression python3 tests/test_carrier_regression.py --backend "$BACKEND"
fi

ROUTE_FLAG=""
if [ "$BACKEND" != "cpu" ]; then
  ROUTE_FLAG="--route"
fi
for t in tests/test_fanout.py tests/test_placecheck.py tests/test_placer.py; do
  if [ -f "$t" ]; then
    name=$(basename "$t" .py | sed 's/^test_//')
    if [ "$name" = "placecheck" ]; then
      run "$name" python3 "$t"
    else
      run "$name" python3 "$t" $ROUTE_FLAG
    fi
  fi
done

echo "$fail failed"
exit $fail
