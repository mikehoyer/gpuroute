#!/bin/bash
# tools/bench_carrier.sh without the polish (fast regression check of negotiation + clean-up + smoothing)
exec "$(dirname "$0")/bench_carrier.sh" "$1" "$2" --param polish=0 "${@:3}"
