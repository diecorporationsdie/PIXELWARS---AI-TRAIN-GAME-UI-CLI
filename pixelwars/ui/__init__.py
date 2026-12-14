"""Spectator UI for PixelWars.

The package is import-safe without pygame installed: only :mod:`pixelwars.ui.viewer`
needs it, and it imports pygame lazily.

Typical use::

    from pixelwars.ui import Arena, Battle, PygameViewer

    arena = Arena()
    arena.enqueue(p0, p1, seed=1, meta={"kind": "demo"})
    PygameViewer(arena, "checkpoints").run()
"""

from __future__ import annotations

from .arena import Arena
from .battle import Battle
from .replay import load_replay, save_replay

__all__ = ["Arena", "Battle", "load_replay", "save_replay"]
