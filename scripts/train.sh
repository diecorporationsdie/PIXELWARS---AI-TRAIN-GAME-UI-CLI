#!/usr/bin/env bash
# Train PixelWars. Extra arguments are forwarded to `run.py train`.
#   ./scripts/train.sh --generations 100 --resume
set -euo pipefail
cd "$(dirname "$0")/.."
exec python run.py train "$@"
