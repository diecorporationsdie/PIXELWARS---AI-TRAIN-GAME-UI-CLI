"""Fitness evaluation and Elo bookkeeping.

Matches are played head-to-head: the genome under evaluation plays both colours
against the same opponent with identical seeds, so colour advantage cancels out.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .agents import Policy
from .config import GameConfig, TrainConfig
from .env import PixelWars

#: Points awarded for a win and for a draw.
WIN_POINTS: float = 1.0
DRAW_POINTS: float = 0.3


@dataclass
class MatchResult:
    """Outcome of a single two-game head-to-head encounter.

    Attributes:
        score: Points earned by the evaluated genome in ``[0, 1]``.
        wins: Number of games won.
        draws: Number of drawn games.
        losses: Number of games lost.
    """

    score: float
    wins: int
    draws: int
    losses: int


def play_match(
    policy_a: Policy,
    policy_b: Policy,
    seed: int,
    game_config: GameConfig | None = None,
    max_steps: int | None = None,
) -> tuple[int, int, int]:
    """Play one game of ``policy_a`` (P0) against ``policy_b`` (P1).

    Args:
        policy_a: Policy controlling P0.
        policy_b: Policy controlling P1.
        seed: Seed of the environment.
        game_config: Optional rule overrides.
        max_steps: Hard cap on half-moves, defaults to the config value.

    Returns:
        ``(winner, turns, steps)`` where ``winner`` is ``0``, ``1`` or ``-1``.
    """
    cfg = game_config or GameConfig()
    env = PixelWars(seed=seed, config=cfg)
    policies = {0: policy_a, 1: policy_b}
    rng = np.random.default_rng(seed + 7919)
    limit = max_steps if max_steps is not None else cfg.max_steps_per_game

    steps = 0
    while not env.done and steps < limit:
        me = env.cur
        mask = env.valid_mask(me)
        obs = env.observe(me, mask)
        action = policies[me].act(obs, mask, rng)
        env.step(action)
        steps += 1

    if env.done and env.winner is not None:
        winner = int(env.winner)
    else:
        # Step cap reached: fall back to the same tie-breaks as the rules.
        tiles0, tiles1 = env.tiles_pair()
        if tiles0 != tiles1:
            winner = 0 if tiles0 > tiles1 else 1
        elif env.money[0] != env.money[1]:
            winner = 0 if env.money[0] > env.money[1] else 1
        else:
            winner = -1
    return winner, env.turn, steps


def match_score(
    policy_a: Policy,
    policy_b: Policy,
    seed: int,
    game_config: GameConfig | None = None,
) -> MatchResult:
    """Play both colour assignments of ``policy_a`` vs ``policy_b``.

    Args:
        policy_a: Genome under evaluation.
        policy_b: Opponent.
        seed: Base seed; the second game uses ``seed + 1`` with swapped colours.
        game_config: Optional rule overrides.

    Returns:
        A :class:`MatchResult` with the accumulated points of ``policy_a``.
    """
    cfg = game_config or GameConfig()
    wins = draws = losses = 0

    winner = play_match(policy_a, policy_b, seed, cfg)[0]
    if winner == 0:
        wins += 1
    elif winner == -1:
        draws += 1
    else:
        losses += 1

    winner = play_match(policy_b, policy_a, seed + 1, cfg)[0]
    if winner == 1:
        wins += 1
    elif winner == -1:
        draws += 1
    else:
        losses += 1

    total = wins + draws + losses
    score = (wins * WIN_POINTS + draws * DRAW_POINTS) / total if total else 0.0
    return MatchResult(score=score, wins=wins, draws=draws, losses=losses)


def fitness(
    genome: Policy,
    opponents: Sequence[Policy],
    rng_seed: int,
    game_config: GameConfig | None = None,
) -> float:
    """Return the average score of ``genome`` against ``opponents``.

    Every genome in a generation is evaluated with the same ``rng_seed`` and the
    same opponent list, which makes the ranking a fair comparison.

    Args:
        genome: Policy to evaluate.
        opponents: Opponent policies.
        rng_seed: Base seed for the matches.
        game_config: Optional rule overrides.

    Returns:
        Score in ``[0, 1]``; ``0.5`` when there are no opponents.
    """
    if not opponents:
        return 0.5
    total = 0.0
    for index, opponent in enumerate(opponents):
        total += match_score(genome, opponent, rng_seed + index * 2, game_config).score
    return total / len(opponents)


def elo_update(
    rating_a: float, rating_b: float, score_a: float, k: float = 32.0
) -> tuple[float, float]:
    """Return the new Elo ratings after a game.

    Args:
        rating_a: Rating of player A before the game.
        rating_b: Rating of player B before the game.
        score_a: Result from A's point of view (``1`` win, ``0.5`` draw, ``0`` loss).
        k: Elo K-factor.

    Returns:
        ``(new_rating_a, new_rating_b)``.
    """
    expected_a = 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))
    delta = k * (score_a - expected_a)
    return rating_a + delta, rating_b - delta


def build_opponent_pool(
    population: Sequence[Policy],
    pop_scores: Sequence[float],
    hof: Sequence[Policy],
    hof_elo: Sequence[float],
    config: TrainConfig,
    rng: np.random.Generator,
) -> list[Policy]:
    """Assemble the opponent pool for one generation.

    The pool mixes the strongest members of the current population with a
    stratified sample of the hall of fame, plus one weak "wild" random policy so
    the population cannot collapse into a single strategy.

    Args:
        population: Current population.
        pop_scores: Fitness of each population member.
        hof: Hall-of-fame policies.
        hof_elo: Elo rating of each hall-of-fame entry.
        config: Training hyper-parameters.
        rng: Generator used for the random selections.

    Returns:
        A list of opponents (possibly empty).
    """
    pool: list[Policy] = []
    order = np.argsort(np.asarray(pop_scores, dtype=np.float64))[::-1]

    half = max(1, config.pop_opponents_per_eval // 2)
    top = [int(i) for i in order[:half]]
    for index in top:
        pool.append(population[index])

    remaining = config.pop_opponents_per_eval - len(pool)
    if remaining > 0:
        upper = min(32, len(population))
        candidates = [int(i) for i in order[:upper] if int(i) not in top]
        if candidates:
            picks = rng.choice(len(candidates), size=min(remaining, len(candidates)), replace=False)
            for pick in np.atleast_1d(picks):
                pool.append(population[candidates[int(pick)]])

    if hof:
        hof_order = np.argsort(np.asarray(hof_elo, dtype=np.float64))[::-1]
        strata = np.array_split(hof_order, max(1, config.hof_opponents_per_eval))
        chosen: list[int] = []
        for group in strata:
            if group.size == 0:
                continue
            chosen.append(int(group[int(rng.integers(group.size))]))
            if len(chosen) >= config.hof_opponents_per_eval:
                break
        for index in chosen:
            pool.append(hof[index])

    pool.append(Policy.from_random(rng, population[0].obs_dim, population[0].n_actions))
    return pool


def evaluate_population(
    population: Sequence[Policy],
    config: TrainConfig,
    rng_seed: int,
    game_config: GameConfig | None = None,
    progress: Callable[[int, int], None] | None = None,
    opponents_for: Callable[[int], Sequence[Policy]] | None = None,
) -> list[float]:
    """Score every genome of ``population``.

    Args:
        population: Genomes to evaluate.
        config: Training hyper-parameters.
        rng_seed: Base seed of the generation.
        game_config: Optional rule overrides.
        progress: Optional callback ``(done, total)`` for progress reporting.
        opponents_for: Optional callable returning the opponent list for a given
            genome index; defaults to a shared empty list (mirror matches).

    Returns:
        Fitness score per genome, in input order.
    """
    scores: list[float] = []
    for index, genome in enumerate(population):
        opponents = list(opponents_for(index)) if opponents_for is not None else []
        scores.append(fitness(genome, opponents, rng_seed, game_config))
        if progress is not None:
            progress(index + 1, len(population))
    return scores

