"""Executable entry point for PixelWars.

Usage::

    python run.py train  --generations 100 --resume
    python run.py watch  --follow
    python run.py replay checkpoints/replays/watch_20251211_143012.json
"""

from __future__ import annotations

import sys

from pixelwars.cli import main

if __name__ == "__main__":
    sys.exit(main())
