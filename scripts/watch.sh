#!/usr/bin/env bash
# Watch PixelWars battles. Extra arguments are forwarded to `run.py watch`.
#   ./scripts/watch.sh --follow
set -euo pipefail
cd "$(dirname "$0")/.."
exec python run.py watch "$@"
