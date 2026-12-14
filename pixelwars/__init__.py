"""PixelWars — a small self-play board game trainer.

The public API is intentionally flat so that callers (and the spectator UI) can
import everything they need from the package root:

    >>> from pixelwars import PixelWars, Policy, Arena
"""

from __future__ import annotations

from .agents import Policy
from .config import GameConfig, TrainConfig
from .env import CRYSTAL, EMPTY, FARM, NONE, P0, P1, SOLDIER, PixelWars
from .evaluator import fitness, match_score, play_match

__all__ = [
    "CRYSTAL",
    "EMPTY",
    "FARM",
    "NONE",
    "P0",
    "P1",
    "SOLDIER",
    "GameConfig",
    "Policy",
    "PixelWars",
    "TrainConfig",
    "fitness",
    "match_score",
    "play_match",
]

__version__ = "1.0.0"
