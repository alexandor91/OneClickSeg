#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python tools/eval_multi_scannet40.py --config configs/scannet/iseg-clickseg3d-ptv3.py --train "$@"
