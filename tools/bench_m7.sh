#!/bin/bash
# tools/bench_carrier.sh plus the M7 post-route optimizer settings (via minimisation, neck-down hysteresis, pad
# guards, jog removal / chamfers; add --param pad_axis=1 --param pad_approach=0.1 for centre-line pad access)
exec "$(dirname "$0")/bench_carrier.sh" "$1" "$2" --param polish_via_cost=10 --param polish_wchange=1.0 \
  --param clean=1 "${@:3}"
