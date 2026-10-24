#!/bin/bash
# Route the carrier fixture with hw/carrier/tools/route_pcb.py's settings (24 Oct 2026).
#   tools/bench_carrier.sh BACKEND OUT.json [extra gpuroute args ...]
# trogdor: GPU 1 only (HIP_VISIBLE_DEVICES=1); memory-capped scope (the machine OOM'd on this project).
set -e
cd "$(dirname "$0")/.."
be=$1; out=$2; shift 2
PROB=${PROB:-tests/carrier24/problem.json}
exec systemd-run --user --scope -q -p MemoryMax=40G -E HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-1} \
  nice python3 -m gpuroute.route "$PROB" "$out" --backend "$be" \
  --param max_iter=500 --param hist_inc=2.0 --param pref=-,v --param wrong_way=1.3 --param diag_cost=1.6 \
  --param pour_penalty=3.0 --pour-net /+5V --param via_cost=2.0 --param b45=0.8 --param b90=2.0 --param bexit=0.8 \
  --param polish=1 --param polish_passes=3 "$@"
