#!/bin/bash
# Route the carrier24 fixture with standard carrier settings.
#   tools/bench_carrier.sh BACKEND OUT.json [extra gpuroute args ...]
set -e
cd "$(dirname "$0")/.."
be=${1:?usage: bench_carrier.sh BACKEND OUT.json [extra args ...]}
out=${2:?usage: bench_carrier.sh BACKEND OUT.json [extra args ...]}
shift 2
PROB=${PROB:-tests/carrier24/problem.json}
exec python3 -m gpuroute.route "$PROB" "$out" --backend "$be" \
  --param max_iter=500 --param hist_inc=2.0 --param pref=-,v --param wrong_way=1.3 --param diag_cost=1.6 \
  --param pour_penalty=3.0 --pour-net /+5V --param via_cost=2.0 --param b45=0.8 --param b90=2.0 --param bexit=0.8 \
  --param polish=1 --param polish_passes=3 "$@"
