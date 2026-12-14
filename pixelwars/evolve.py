"""Evolutionary training loop.

One generation consists of: evaluate the population against a shared opponent
pool, update the hall of fame and its Elo ratings, breed the next population,
persist a checkpoint, and emit a few "highlight" matches for the spectator UI.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, NamedTuple, Sequence

import numpy as np

from .agents import Policy
from .checkpoint import TrainState, append_history, save_state
from .config import GameConfig, TrainConfig
from .evaluator import build_opponent_pool, elo_update, match_score

#: How many hall-of-fame entries are used for the Elo rating matches.
ELO_RATED_HOF_OPPONENTS: int = 5
#: Number of rated games between the top genomes of a generation.
ELO_MATCHES_BETWEEN_TOP: int = 10
#: How many genomes are promoted into the hall of fame.
HOF_PROMOTIONS: int = 3
#: Probability that a "wild" random policy replaces one opponent slot.
WILD_OPPONENT_PROBABILITY: float = 0.005


class HighlightMatch(NamedTuple):
    """A match worth watching, produced at the end of every generation.

    Attributes:
        policy_a: Policy controlling P0.
        policy_b: Policy controlling P1.
        seed: Environment seed for the match.
        meta: Free-form metadata; always contains ``gen`` and ``kind``.
    """

    policy_a: Policy
    policy_b: Policy
    seed: int
    meta: dict

    @property
    def p0(self) -> Policy:
        """Policy controlling P0 (alias of :attr:`policy_a`)."""
        return self.policy_a

    @property
    def p1(self) -> Policy:
        """Policy controlling P1 (alias of :attr:`policy_b`)."""
        return self.policy_b


def policies_of(state: TrainState) -> list[Policy]:
    """Decode every population genome of ``state`` into a :class:`Policy`."""
    game = state.game_config
    hidden = tuple(state.train_config.hidden_sizes)
    return [
        Policy.from_vector(vector, game.obs_dim, game.n_actions, hidden)
        for vector in state.population
    ]


def hof_policies(state: TrainState) -> list[Policy]:
    """Decode every hall-of-fame entry of ``state`` into a :class:`Policy`."""
    game = state.game_config
    hidden = tuple(state.train_config.hidden_sizes)
    return [
        Policy.from_vector(vector, game.obs_dim, game.n_actions, hidden)
        for vector in state.hof_vectors
    ]


def _shared_opponents(
    population: Sequence[Policy],
    previous_scores: np.ndarray,
    hof: Sequence[Policy],
    state: TrainState,
    rng: np.random.Generator,
) -> list[Policy]:
    """Build the opponent list shared by every genome of one generation.

    Using the *previous* generation's fitness keeps the pool deterministic and
    avoids evaluating the population twice.

    Args:
        population: Current population.
        previous_scores: Fitness of the previous generation (empty on gen 1).
        hof: Hall-of-fame policies.
        state: Training state (supplies Elo ratings and the config).
        rng: Generation generator.

    Returns:
        The opponents used for every genome, capped at ``games_per_eval // 2``.
    """
    config = state.train_config
    scores = (
        np.asarray(previous_scores, dtype=np.float64)
        if previous_scores.size == len(population)
        else np.full(len(population), 0.5, dtype=np.float64)
    )
    pool = build_opponent_pool(population, scores, hof, state.hof_elo, config, rng)
    if not pool:
        return []

    wanted = max(1, config.games_per_eval // 2)
    if len(pool) > wanted:
        picks = rng.permutation(len(pool))[:wanted]
        pool = [pool[int(i)] for i in picks]

    if rng.random() < WILD_OPPONENT_PROBABILITY:
        wild = Policy.from_random(rng, population[0].obs_dim, population[0].n_actions)
        pool = [*pool[:-1], wild] if pool else [wild]
    return pool


def _evaluate(
    population: Sequence[Policy],
    opponents: Sequence[Policy],
    config: TrainConfig,
    game: GameConfig,
    rng: np.random.Generator,
    progress: Callable[[int, int], None] | None,
    partial: Callable[[list[float]], None] | None = None,
) -> list[float]:
    """Score every genome against the shared ``opponents`` with fixed seeds.

    Args:
        population: Genomes to score.
        opponents: Shared opponent list.
        config: Training hyper-parameters (supplies ``eval_seed_base``).
        game: Game rules.
        rng: Generation generator, used to pick per-generation match seeds.
        progress: Optional ``(done, total)`` callback.
        partial: Optional callback receiving the scores computed so far, so a UI
            can show fitness moving while the generation is still running.

    Returns:
        Fitness per genome in input order.
    """
    if not opponents:
        scores = [0.5] * len(population)
        if partial is not None:
            partial(list(scores))
        return scores
    base = int(rng.integers(1 << 30))
    seeds = [base + index * 2 for index in range(len(opponents))]

    scores: list[float] = []
    for index, genome in enumerate(population):
        total = 0.0
        for opponent, seed in zip(opponents, seeds):
            total += match_score(genome, opponent, seed, game).score
        scores.append(total / len(opponents))
        if progress is not None:
            progress(index + 1, len(population))
        if partial is not None:
            partial(list(scores))
    return scores


def _rate_and_promote(
    state: TrainState,
    ranked: Sequence[Policy],
    ranked_vectors: Sequence[np.ndarray],
    hof: list[Policy],
    rng: np.random.Generator,
) -> None:
    """Run Elo matches and promote the best genomes into the hall of fame.

    Args:
        state: Training state; mutated in place.
        ranked: Population policies sorted by fitness, best first.
        ranked_vectors: Matching flat parameter vectors.
        hof: Hall-of-fame policies; mutated in place.
        rng: Generation generator.
    """
    config = state.train_config
    game = state.game_config
    k = float(config.elo_k)
    top = list(ranked[:3])

    # 1. Rated matches between the top genomes.
    rounds = max(1, ELO_MATCHES_BETWEEN_TOP // max(1, len(top) - 1))
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            for _ in range(rounds):
                result = match_score(top[i], top[j], int(rng.integers(1 << 30)), game)
                delta = k * (result.score - 0.5)
                if i < state.pop_elo.size:
                    state.pop_elo[i] = int(state.pop_elo[i] + delta / 2)
                if j < state.pop_elo.size:
                    state.pop_elo[j] = int(state.pop_elo[j] - delta / 2)

    # 2. Rated matches of the best genome against hall-of-fame entries.
    if hof and state.hof_elo.size:
        count = min(ELO_RATED_HOF_OPPONENTS, len(hof))
        picks = rng.choice(len(hof), size=count, replace=False)
        for pick in np.atleast_1d(picks):
            index = int(pick)
            result = match_score(top[0], hof[index], int(rng.integers(1 << 30)), game)
            rating_genome = float(state.pop_elo[0]) if state.pop_elo.size else 1000.0
            new_genome, new_hof = elo_update(rating_genome, float(state.hof_elo[index]), result.score, k)
            if state.pop_elo.size:
                state.pop_elo[0] = int(new_genome)
            state.hof_elo[index] = int(new_hof)
            state.hof_games[index] += 1
            state.hof_wins[index] += result.wins

    # 3. Promote the strongest genomes, skipping near-duplicates.
    for position in range(min(HOF_PROMOTIONS, len(ranked))):
        candidate = ranked[position]
        if any(candidate.distance(entry) <= config.hof_dedup_distance for entry in hof):
            continue
        hof.append(candidate)
        state.hof_vectors.append(np.asarray(ranked_vectors[position], dtype=np.float32).copy())
        state.hof_elo = np.append(
            state.hof_elo,
            int(state.pop_elo[position]) if position < state.pop_elo.size else 1000,
        )
        state.hof_gen = np.append(state.hof_gen, int(state.gen + 1))
        state.hof_games = np.append(state.hof_games, 0)
        state.hof_wins = np.append(state.hof_wins, 0)

    # 4. Trim to the configured size, dropping the lowest-rated entries.
    while len(state.hof_vectors) > config.hof_size:
        worst = int(np.argmin(state.hof_elo))
        del state.hof_vectors[worst]
        del hof[worst]
        state.hof_elo = np.delete(state.hof_elo, worst)
        state.hof_gen = np.delete(state.hof_gen, worst)
        state.hof_games = np.delete(state.hof_games, worst)
        state.hof_wins = np.delete(state.hof_wins, worst)


def _breed(state: TrainState, ranked: Sequence[Policy], rng: np.random.Generator) -> None:
    """Build the next population: elites unchanged plus mutated offspring.

    Args:
        state: Training state; ``population``, ``pop_elo`` and ``mutation_sigma``
            are updated in place.
        ranked: Population policies sorted by fitness, best first.
        rng: Generation generator.
    """
    config = state.train_config
    size = config.population_size
    elite_count = min(config.elite_size, len(ranked), size)
    top_half = max(2, len(ranked) // 2)

    new_population: list[Policy] = [policy.copy() for policy in ranked[:elite_count]]
    while len(new_population) < size:
        parent_a = ranked[int(rng.integers(top_half))]
        if rng.random() < config.crossover_prob:
            parent_b = ranked[int(rng.integers(top_half))]
            child = parent_a.crossover(parent_b, rng)
        else:
            child = parent_a.copy()
        new_population.append(child.mutate(state.mutation_sigma, rng))

    state.population = [policy.to_vector() for policy in new_population]
    kept_elo = state.pop_elo[:elite_count] if state.pop_elo.size else np.zeros(0, dtype=np.int64)
    state.pop_elo = np.concatenate(
        [kept_elo, np.full(max(0, size - kept_elo.size), 1000, dtype=np.int64)]
    )[:size]
    state.mutation_sigma *= config.mutation_sigma_decay


def _build_highlights(
    ranked: Sequence[Policy],
    hof: Sequence[Policy],
    gen: int,
    rng: np.random.Generator,
) -> list[HighlightMatch]:
    """Create the three highlight matches of a generation.

    The matches are: best versus second best, best versus a random hall-of-fame
    entry, and a random pair drawn from the top half of the population.

    Args:
        ranked: Population policies sorted by fitness, best first.
        hof: Hall-of-fame policies.
        gen: Generation number that just finished.
        rng: Generation generator.

    Returns:
        One to three :class:`HighlightMatch` tuples.
    """
    if len(ranked) < 2:
        return []
    seed_base = int(rng.integers(1 << 30))
    matches = [
        HighlightMatch(ranked[0], ranked[1], seed_base, {"gen": gen, "kind": "best_vs_second"})
    ]
    if hof:
        index = int(rng.integers(len(hof)))
        matches.append(
            HighlightMatch(ranked[0], hof[index], seed_base + 1, {"gen": gen, "kind": "best_vs_hof"})
        )
    top_half = max(2, len(ranked) // 2)
    first = int(rng.integers(top_half))
    second = int(rng.integers(top_half))
    while second == first and top_half > 1:
        second = int(rng.integers(top_half))
    matches.append(
        HighlightMatch(ranked[first], ranked[second], seed_base + 2, {"gen": gen, "kind": "rand_vs_rand"})
    )
    return matches


def run_one_generation(
    state: TrainState,
    config: TrainConfig | None = None,
    on_gen_end: Callable[[TrainState, int, list[HighlightMatch]], None] | None = None,
    progress: Callable[[int, int], None] | None = None,
    ckpt_dir: str | None = None,
    on_partial: Callable[[list[float]], None] | None = None,
) -> TrainState:
    """Run exactly one generation of evolution, advancing ``state`` in place.

    Args:
        state: Training state to advance.
        config: Training configuration; defaults to ``state.train_config``.
        on_gen_end: Optional callback invoked *after* the checkpoint is written,
            receiving ``(state, gen, highlight_matches)``.
        progress: Optional ``(done, total)`` callback for a progress bar.
        ckpt_dir: Directory for the checkpoint; defaults to the parent directory
            of ``state.history_path``.
        on_partial: Optional callback receiving the fitness scores computed so
            far, letting a UI show numbers moving mid-generation.

    Returns:
        The same ``state`` object, advanced by one generation.
    """
    cfg = config or state.train_config
    game = state.game_config
    gen = state.gen + 1
    started = time.time()

    rng = np.random.default_rng(state.master_seed + gen)
    population = policies_of(state)
    hof = hof_policies(state)

    # 1. Evaluate the whole population against one shared opponent pool.
    opponents = _shared_opponents(population, state.pop_fitness, hof, state, rng)
    scores = _evaluate(population, opponents, cfg, game, rng, progress, on_partial)

    # 2. Rank the population by fitness.
    order = np.argsort(np.asarray(scores, dtype=np.float64))[::-1]
    ranked = [population[int(i)] for i in order]
    ranked_vectors = [state.population[int(i)] for i in order]
    if state.pop_elo.size == len(order):
        state.pop_elo = state.pop_elo[order]
    state.pop_fitness = np.asarray([scores[int(i)] for i in order], dtype=np.float64)

    # 3. Rate the top genomes and grow the hall of fame.
    _rate_and_promote(state, ranked, ranked_vectors, hof, rng)

    # 4. Breed the next population.
    _breed(state, ranked, rng)

    # 5. Persist the checkpoint, then append the history line.
    state.gen = gen
    directory = ckpt_dir or (str(Path(state.history_path).parent) if state.history_path else ".")
    save_state(directory, state, rng)

    elapsed = time.time() - started
    append_history(
        state.history_path,
        {
            "gen": gen,
            "best_fitness": float(state.pop_fitness[0]),
            "mean_fitness": float(np.mean(scores)),
            "std_fitness": float(np.std(scores)),
            "best_elo": int(state.hof_elo.max()) if state.hof_elo.size else 1000,
            "hof_size": len(state.hof_vectors),
            "population_size": len(state.population),
            "elapsed_sec": round(elapsed, 3),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "seed_used": int(state.master_seed + gen),
        },
    )

    # 6. Hand the highlight matches to the spectator UI.
    if on_gen_end is not None:
        on_gen_end(state, gen, _build_highlights(ranked, hof_policies(state), gen, rng))
    return state


#: Backwards-compatible alias for :func:`run_one_generation`.
run_generation = run_one_generation


def main_loop(
    state: TrainState,
    generations: int,
    on_gen_end: Callable[[TrainState, int, list[HighlightMatch]], None] | None = None,
    stop_flag: Callable[[], bool] | None = None,
    progress: Callable[[int, int], None] | None = None,
    ckpt_dir: str | None = None,
) -> TrainState:
    """Run ``generations`` consecutive generations.

    Args:
        state: Starting state, advanced in place.
        generations: Number of generations to add.
        on_gen_end: Optional per-generation callback, see :func:`run_one_generation`.
        stop_flag: Optional predicate polled before every generation; ``True``
            stops the loop early.
        progress: Optional ``(done, total)`` callback for a progress bar.
        ckpt_dir: Directory used for checkpoints.

    Returns:
        The advanced state.
    """
    for _ in range(int(generations)):
        if stop_flag is not None and stop_flag():
            break
        run_one_generation(state, state.train_config, on_gen_end, progress, ckpt_dir)
    return state
