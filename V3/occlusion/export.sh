#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
arm=$1
python3 -B -m V3.occlusion.audit "$arm"
python3 -B -m V3.occlusion.audit "$arm" --check
python3 -B -m V3.occlusion.evidence "$arm"
python3 -B -m V3.occlusion.evidence "$arm" --check
python3 -B -m V3.occlusion.viewer "$arm"
python3 -B -m V3.occlusion.viewer "$arm" --check
python3 -B -m V3.occlusion.browser_test "$arm"
