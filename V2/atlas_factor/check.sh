#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=runs/v2-atlas-factor-20261209
cases=(f0-pan_left f1-pan_right p110-pan_right p244-pan_left)
arms=(both aligned adapted)
python3 -B -m V2.atlas_factor.metrics --cases "${cases[@]}" --baseline both --arms "${arms[@]}" --out validation-flow.json "$@"
python3 -B -m V2.atlas_factor.wide_eval --cases "${cases[@]}" --arms "${arms[@]}" --out validation-wide.json "$@"
python3 -B -m V2.atlas_factor.assessment "$@"
