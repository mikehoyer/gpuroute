#!/bin/bash
# Build and run the gpuroute KiCad integration test matrix across real KiCad 7.0, 8.0, 9.0, and 10.0 containers.
#
# Usage:
#   tools/test_kicad_matrix.sh                # build (if needed) and test 7.0 8.0 9.0 10.0
#   tools/test_kicad_matrix.sh 9.0 10.0       # test a subset of versions
#   REBUILD=1 tools/test_kicad_matrix.sh      # force docker image rebuild
#   OUT=/tmp/kicad-matrix tools/test_kicad_matrix.sh
set -u

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${OUT:-/tmp/gpuroute-kicad-matrix}"
REBUILD="${REBUILD:-0}"
mkdir -p "$OUT"

if [ "$#" -gt 0 ]; then
  VERSIONS=("$@")
else
  VERSIONS=(7.0 8.0 9.0 10.0)
fi

TESTS=(
  "kicad10_compat:tests/test_kicad10_compat.py"
  "dfm_and_pdn_polish:tests/test_dfm_and_pdn_polish.py"
  "antipad_and_gssg:tests/test_antipad_and_gssg.py"
  "curved_diffpairs:tests/test_curved_diffpairs.py"
  "via_reduction_and_arcs:tests/test_via_reduction_and_arcs.py"
  "pinswap:tests/test_pinswap.py"
  "dsn_ses:tests/test_dsn_ses.py"
  "export_fp_clearance:tests/test_export_fp_clearance.py"
  "kicad_parsers:tests/test_kicad_parsers.py"
  "kicad_plugin:tests/test_kicad_plugin.py"
)

echo "=== Building gpuroute KiCad test environments: ${VERSIONS[*]} ==="
for v in "${VERSIONS[@]}"; do
  img="gpuroute-kicad-test:${v}"
  if [ "$REBUILD" = "1" ] || ! docker image inspect "$img" >/dev/null 2>&1; then
    echo "Building ${img} (from kicad/kicad:${v})..."
    docker build \
      --build-arg "KICAD_VERSION=${v}" \
      -f "${REPO_ROOT}/docker/Dockerfile.kicad-test" \
      -t "${img}" \
      "${REPO_ROOT}/docker" > "${OUT}/build_${v}.log" 2>&1 || {
        echo "FAIL: docker build ${img} (see ${OUT}/build_${v}.log)"
        exit 1
      }
  fi
done

echo ""
echo "=== Running gpuroute KiCad Matrix Tests ==="
declare -A RESULTS
total_fail=0

for v in "${VERSIONS[@]}"; do
  img="gpuroute-kicad-test:${v}"
  vdir="${OUT}/kicad_${v}"
  mkdir -p "$vdir"

  echo "--- KiCad ${v} (${img}) ---"
  docker run --rm -v "${REPO_ROOT}:/workspace:ro" "${img}" '
    mkdir -p /tmp/kicad_cfg /tmp/kicad_cache /tmp/gpuroute_cache
    python3 -c "
import pcbnew
from gpuroute.kicad import _compat
print(f\"  pcbnew={pcbnew.Version()} major={_compat.kicad_major_version(pcbnew)} kicad_cli_drc={_compat.has_kicad_cli_drc()}\")
"
  ' || true

  for spec in "${TESTS[@]}"; do
    name="${spec%%:*}"
    script="${spec#*:}"
    log="${vdir}/${name}.log"
    t0=$SECONDS
    if docker run --rm \
        -v "${REPO_ROOT}:/workspace:ro" \
        -e "GPUROUTE_CACHE=/tmp/gpuroute_cache" \
        "${img}" \
        "mkdir -p /tmp/kicad_cfg /tmp/kicad_cache /tmp/gpuroute_cache && python3 /workspace/${script}" \
        > "$log" 2>&1; then
      RESULTS["${v}:${name}"]="PASS ($((SECONDS - t0))s)"
      echo "  PASS  [KiCad ${v}] ${name} ($((SECONDS - t0))s)"
    else
      RESULTS["${v}:${name}"]="FAIL ($((SECONDS - t0))s)"
      echo "  FAIL  [KiCad ${v}] ${name} ($((SECONDS - t0))s) -> ${log}"
      total_fail=$((total_fail + 1))
    fi
  done

  # Also run a real-board export -> import -> native DRC round-trip on tests/carrier24/carrier.kicad_pcb
  # using BOTH pcbnew and sexpr backends inside each KiCad version
  name="real_board_roundtrip"
  log="${vdir}/${name}.log"
  t0=$SECONDS
  if docker run --rm \
      -v "${REPO_ROOT}:/workspace:ro" \
      -e "GPUROUTE_CACHE=/tmp/gpuroute_cache" \
      "${img}" \
      'mkdir -p /tmp/kicad_cfg /tmp/kicad_cache /tmp/gpuroute_cache /tmp/rt && python3 - <<'"'"'PY'"'"'
import json, os, subprocess, sys
sys.path.insert(0, "/workspace")
import pcbnew
from gpuroute.kicad import _compat, import_solution as kimp

pcb = "/workspace/tests/carrier/carrier.kicad_pcb"
# 1. Export via pcbnew and sexpr and verify structural parity
subprocess.run([sys.executable, "/workspace/kicad/export.py", pcb, "/tmp/rt/p_pcb.json", "--backend", "pcbnew"], check=True)
subprocess.run([sys.executable, "/workspace/kicad/export.py", pcb, "/tmp/rt/p_sex.json", "--backend", "sexpr"], check=True)
p1, p2 = json.load(open("/tmp/rt/p_pcb.json")), json.load(open("/tmp/rt/p_sex.json"))
for k in ("layers", "nets", "pads", "tracks", "vias", "zones", "keepouts"):
    assert len(p1[k]) == len(p2[k]), f"{k}: pcbnew={len(p1[k])} vs sexpr={len(p2[k])}"

# 2. Import empty baseline via pcbnew (exercises SaveBoard + ZONE_FILLER + _compat.run_drc on this KiCad version!)
subprocess.run([sys.executable, "/workspace/kicad/import_solution.py", pcb, "/dev/null", "/tmp/rt/out_pcb", "--empty"], check=True)
drc1 = json.load(open("/tmp/rt/out_pcb/drc.json"))
assert drc1["violations"] is not None, f"DRC parse failed: {drc1}"

# 3. Import via pure-Python sexpr backend and run native DRC
subprocess.run([sys.executable, "/workspace/kicad/import_solution.py", pcb, "/dev/null", "/tmp/rt/out_sex", "--empty", "--backend", "sexpr", "--no-fill"], check=True)
if _compat.has_kicad_cli_drc():
    drc2 = json.load(open("/tmp/rt/out_sex/drc.json"))
    assert drc2["violations"] is not None, f"sexpr DRC failed: {drc2}"
print(f"REAL BOARD ROUNDTRIP OK: pcbnew={pcbnew.Version()} drc={drc1}")
PY' \
      > "$log" 2>&1; then
    RESULTS["${v}:${name}"]="PASS ($((SECONDS - t0))s)"
    echo "  PASS  [KiCad ${v}] ${name} ($((SECONDS - t0))s)"
  else
    RESULTS["${v}:${name}"]="FAIL ($((SECONDS - t0))s)"
    echo "  FAIL  [KiCad ${v}] ${name} ($((SECONDS - t0))s) -> ${log}"
    total_fail=$((total_fail + 1))
  fi
done

echo ""
echo "=== Summary Matrix ==="
printf "%-24s" "Test Suite"
for v in "${VERSIONS[@]}"; do
  printf " | %-12s" "KiCad ${v}"
done
echo ""
printf -- "%-24s" "------------------------"
for v in "${VERSIONS[@]}"; do
  printf -- "-+-%-12s" "------------"
done
echo ""
for spec in "${TESTS[@]}" "real_board_roundtrip:real"; do
  name="${spec%%:*}"
  printf "%-24s" "$name"
  for v in "${VERSIONS[@]}"; do
    printf " | %-12s" "${RESULTS["${v}:${name}"]:-SKIP}"
  done
  echo ""
done
echo ""
echo "Total failures: ${total_fail} (logs in ${OUT})"
exit "${total_fail}"
