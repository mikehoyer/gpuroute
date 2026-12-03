#!/usr/bin/env bash
# End-to-end KiCad 7/8/9 workflow:
#   1. Export .kicad_pcb (+ .kicad_pro / .kicad_dru) to problem.json
#   2. Generate an unrouted baseline KiCad DRC report
#   3. Autoroute with gpuroute (GPU or CPU)
#   4. Render a PNG preview (no KiCad GUI required)
#   5. Import tracks & vias into a routed board copy, refill zones, and run DRC
#   6. Diff baseline vs. routed DRC reports (assert 0 new router-introduced errors)
#
# Usage:
#   bash examples/01_kicad_workflow.sh [board.kicad_pcb] [out_dir]
#   BACKEND=hip bash examples/01_kicad_workflow.sh tests/carrier24/carrier.kicad_pcb /tmp/gpuroute-kicad-demo
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
PCB="${1:-$REPO/tests/carrier24/carrier.kicad_pcb}"
OUT="${2:-/tmp/gpuroute-examples/01_kicad}"
BACKEND="${BACKEND:-auto}"
THREADS="${GPUROUTE_THREADS:-4}"

mkdir -p "$OUT"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

echo "==> 1. Exporting KiCad board: $PCB"
python3 "$REPO/kicad/export.py" "$PCB" "$OUT/problem.json" --footprints

echo "==> 2. Capturing baseline KiCad DRC (before routing)"
python3 "$REPO/kicad/import_solution.py" "$PCB" /dev/null "$OUT/baseline" --empty

echo "==> 3. Autorouting with gpuroute (backend=$BACKEND, threads=$THREADS)"
python3 -m gpuroute.route "$OUT/problem.json" "$OUT/solution.json" \
    --backend "$BACKEND" --threads "$THREADS" \
    --pour-net /+5V \
    --param max_iter=200 \
    --param hist_inc=2.0 \
    --param pref=-,v \
    --param wrong_way=1.3 \
    --param diag_cost=1.6 \
    --param pour_penalty=3.0 \
    --param via_cost=2.0 \
    --param b45=0.8 \
    --param b90=2.0 \
    --param bexit=0.8 \
    --param polish=1 \
    --param polish_passes=3 \
    --param polish_via_cost=10 \
    --param polish_wchange=1.0 \
    --param clean=1 \
    --param bus_space=1 \
    --param pour_guard=1

echo "==> 4. Rendering preview PNG"
python3 -m gpuroute.render "$OUT/problem.json" "$OUT/preview.png" \
    --solution "$OUT/solution.json" --px-per-mm 12

echo "==> 5. Importing routed copper into KiCad, filling zones, and running DRC"
python3 "$REPO/kicad/import_solution.py" "$PCB" "$OUT/solution.json" "$OUT/routed"

echo "==> 6. Comparing baseline vs. routed DRC"
python3 "$REPO/kicad/drc_diff.py" "$OUT/baseline/drc.rpt" "$OUT/routed/drc.rpt" \
    --json "$OUT/drc_diff.json"

echo ""
echo "Done! Outputs written to: $OUT"
echo "  - Routed KiCad board : $OUT/routed/$(basename "$PCB")"
echo "  - Rendered preview   : $OUT/preview.png"
echo "  - DRC diff summary   : $OUT/drc_diff.json"
