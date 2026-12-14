"""Command line interface for PixelWars.

Three sub-commands share one executable:

* ``run.py train  --generations N [...]``  the original evolutionary trainer.
* ``run.py watch  [--follow] [...]``        the spectator UI over a checkpoint.
* ``run.py replay <path>``                  watch a saved replay file.
"""

from __future__ import annotations

import argparse
import signal
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from . import checkpoint
from .agents import Policy
from .checkpoint import TrainState, init_state, load_state
from .config import GameConfig, TrainConfig
from .evolve import HighlightMatch, run_one_generation
from .ui.arena import Arena
from .ui.battle import Battle
from .ui.replay import load_replay, replay_arena

#: Default checkpoint directory used by every sub-command.
DEFAULT_CKPT_DIR: str = "checkpoints"
#: How many battles ``watch`` starts before the window opens.
WATCH_PREFILL: int = 4


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------
def _load_or_init(
    ckpt_dir: str, seed: int, resume: bool, overrides: dict[str, Any] | None = None
) -> TrainState:
    """Load the checkpoint in ``ckpt_dir`` or initialise a fresh state.

    Args:
        ckpt_dir: Checkpoint directory.
        seed: Master seed used when starting from scratch.
        resume: Whether an existing checkpoint may be used.
        overrides: Optional ``TrainConfig`` field overrides.

    Returns:
        The state to train on.
    """
    state = load_state(ckpt_dir) if resume else None
    if state is None:
        train_config = TrainConfig().apply_overrides(overrides or {})
        state = init_state(
            seed,
            train_config,
            GameConfig(),
            history_path=str(Path(ckpt_dir) / "history.jsonl"),
        )
    elif overrides:
        state.train_config = state.train_config.apply_overrides(overrides)
    return state


def _train(
    generations: int,
    seed: int,
    ckpt_dir: str,
    resume: bool,
    overrides: dict[str, Any] | None = None,
    on_gen_end: Callable[[TrainState, int, list[HighlightMatch]], None] | None = None,
    stop_flag: Callable[[], bool] | None = None,
) -> TrainState:
    """Run ``generations`` generations and print a line per generation.

    Args:
        generations: Number of generations to add.
        seed: Master seed for a fresh run.
        ckpt_dir: Checkpoint directory.
        resume: Continue an existing checkpoint when present.
        overrides: Optional ``TrainConfig`` overrides.
        on_gen_end: Optional per-generation callback.
        stop_flag: Optional predicate checked before every generation.

    Returns:
        The advanced state.
    """
    state = _load_or_init(ckpt_dir, seed, resume, overrides)
    print(f"[start] gen={state.gen} pop={len(state.population)} hof={len(state.hof_vectors)}")

    for _ in range(generations):
        if stop_flag is not None and stop_flag():
            break
        started = time.time()
        before = state.gen
        run_one_generation(state, on_gen_end=on_gen_end, ckpt_dir=ckpt_dir)
        record = checkpoint.read_history(str(Path(ckpt_dir) / "history.jsonl"))
        last = record[-1] if record else {}
        print(
            f"[gen {state.gen}] best={last.get('best_fitness', 0.0):.3f} "
            f"mean={last.get('mean_fitness', 0.0):.3f} "
            f"hof={len(state.hof_vectors)} "
            f"elapsed={time.time() - started:.1f}s"
        )
        if state.gen == before:  # pragma: no cover - defensive
            break
    return state


def _print_summary(state: TrainState, ckpt_dir: str) -> None:
    """Print where the checkpoint lives and the strongest hall-of-fame entries.

    Args:
        state: Final training state.
        ckpt_dir: Checkpoint directory.
    """
    print(f"checkpoint: {Path(ckpt_dir) / 'state.npz'}")
    if not state.hof_vectors:
        print("hall of fame: empty")
        return
    order = np.argsort(state.hof_elo)[::-1][:3]
    for rank, index in enumerate(order, start=1):
        print(
            f"  #{rank} elo={int(state.hof_elo[index])} "
            f"gen={int(state.hof_gen[index])} wins={int(state.hof_wins[index])}"
        )


# ---------------------------------------------------------------------------
# Spectator helpers
# ---------------------------------------------------------------------------
def _top_indices(values: np.ndarray, count: int) -> list[int]:
    """Return the indices of the ``count`` largest entries of ``values``.

    Args:
        values: Ratings to rank.
        count: How many indices to return.

    Returns:
        Indices sorted by descending value.
    """
    if values.size == 0:
        return []
    return [int(i) for i in np.argsort(values)[::-1][:count]]


def make_factory(
    state: TrainState,
    seed: int | None = None,
    kind: str = "checkpoint",
) -> Callable[[], tuple[Policy, Policy, int, dict[str, Any]]]:
    """Build a factory spawning random battles from a training state.

    Two genomes are drawn from ``population_top16 + hof_top16`` and paired.

    Args:
        state: Training state supplying the genomes.
        seed: Optional seed for the factory's generator.
        kind: Value stored in the battle metadata as ``kind``.

    Returns:
        A zero-argument callable returning ``(p0, p1, seed, meta)``.
    """
    game = state.game_config
    hidden = tuple(state.train_config.hidden_sizes)
    rng = np.random.default_rng(seed if seed is not None else int(time.time() * 1000) % (1 << 31))

    pop_policies = [
        Policy.from_vector(state.population[i], game.obs_dim, game.n_actions, hidden)
        for i in _top_indices(
            state.pop_fitness if state.pop_fitness.size == len(state.population) else np.zeros(len(state.population)),
            16,
        )
    ]
    hof_policies_list = [
        Policy.from_vector(state.hof_vectors[i], game.obs_dim, game.n_actions, hidden)
        for i in _top_indices(state.hof_elo, 16)
    ]
    pool = pop_policies + hof_policies_list
    if not pool:
        pool = [Policy.from_random(rng, game.obs_dim, game.n_actions, hidden)]

    def factory() -> tuple[Policy, Policy, int, dict[str, Any]]:
        """Draw two genomes from the top of the population and hall of fame."""
        first = int(rng.integers(len(pool)))
        second = int(rng.integers(len(pool)))
        tries = 0
        while second == first and len(pool) > 1 and tries < 8:
            second = int(rng.integers(len(pool)))
            tries += 1
        battle_seed = int(rng.integers(1 << 30))
        meta = {"gen": int(state.gen), "kind": kind, "source": "factory"}
        return pool[first], pool[second], battle_seed, meta

    return factory


def _require_pygame() -> bool:
    """Return ``True`` when pygame can be imported, printing a hint otherwise."""
    import importlib.util

    if importlib.util.find_spec("pygame") is not None:
        return True
    print("pip install pygame")
    return False


def cmd_watch(
    ckpt_dir: str = DEFAULT_CKPT_DIR,
    follow: bool = False,
    max_battles: int = 8,
    auto_enqueue: bool = True,
    generations: int = 0,
    seed: int = 42,
    random_start: bool = False,
) -> int:
    """Run the spectator window over a checkpoint, optionally following training.

    Args:
        ckpt_dir: Checkpoint directory to read genomes from.
        follow: When true, continuous training starts automatically.
        max_battles: Maximum number of concurrently running battles.
        auto_enqueue: Whether the arena should keep spawning battles.
        generations: Generations per follow iteration (``0`` means forever).
        seed: Master seed used when training starts from scratch in follow mode.
        random_start: Use random starting positions in newly created battles.

    Returns:
        Process exit code.
    """
    state = load_state(ckpt_dir)
    if state is None and not follow:
        print("no checkpoint; start with `run.py train --generations 1`")
        return 1
    if not _require_pygame():
        return 1
    if state is None:
        # Follow mode may start from scratch: create an initial checkpoint.
        state = _load_or_init(ckpt_dir, seed, resume=False)
        checkpoint.save_state(ckpt_dir, state)
        print(f"[follow] no checkpoint found, initialised gen=0 in {ckpt_dir}")

    state.game_config.random_start = bool(random_start)
    arena = Arena(
        max_concurrent=max_battles,
        auto_enqueue=auto_enqueue,
        game_config=state.game_config,
    )
    arena.set_factory(make_factory(state))
    arena.prefill(min(WATCH_PREFILL, max_battles))

    from .ui.trainer import Trainer
    from .ui.viewer import PygameViewer

    trainer = Trainer(ckpt_dir, state)
    viewer = PygameViewer(arena, ckpt_dir, trainer=trainer)
    viewer.follow = follow

    if follow:
        trainer.start(generations)
        print(f"[follow] training thread started (ckpt={ckpt_dir})")

    try:
        viewer.run()
    except SystemExit:
        raise
    finally:
        trainer.stop()
        trainer.join(timeout=2.0)
    return 0


def cmd_replay(path: str, ckpt_dir: str = DEFAULT_CKPT_DIR) -> int:
    """Open a saved replay in the spectator window.

    Args:
        path: Replay file to show.
        ckpt_dir: Checkpoint directory, used only when saving a copy with ``S``.

    Returns:
        Process exit code.
    """
    try:
        replay = load_replay(path)
    except (FileNotFoundError, ValueError) as error:
        print(f"cannot open replay: {error}")
        return 1

    if not _require_pygame():
        return 1

    arena = replay_arena(replay)
    from .ui.viewer import PygameViewer

    viewer = PygameViewer(arena, ckpt_dir, read_only=True)
    viewer.run()
    return 0


def cmd_train(
    generations: int,
    seed: int,
    ckpt_dir: str,
    resume: bool,
    overrides: dict[str, Any] | None = None,
    render_every: int = 0,
    render_live: bool = False,
    record_gif: bool = False,
) -> int:
    """Run the evolutionary trainer and handle Ctrl+C gracefully.

    Args:
        generations: Number of generations to add.
        seed: Master seed for a fresh run.
        ckpt_dir: Checkpoint directory.
        resume: Continue an existing checkpoint when present.
        overrides: Optional ``TrainConfig`` overrides.
        render_every: Render a replay every N generations (``0`` disables).
        render_live: Open a pygame window for rendered replays.
        record_gif: Save rendered replays as GIFs instead of showing them.

    Returns:
        Process exit code.
    """
    interrupted = {"flag": False}

    def handle_sigint(signum, frame) -> None:
        """Ask the training loop to stop after the current generation."""
        interrupted["flag"] = True
        print("\n[interrupt] saving after the current generation...")

    previous = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, handle_sigint)

    render_callback = None
    if render_every > 0:
        render_callback = _make_render_callback(ckpt_dir, render_every, render_live, record_gif)

    try:
        state = _train(
            generations,
            seed,
            ckpt_dir,
            resume,
            overrides,
            on_gen_end=render_callback,
            stop_flag=lambda: interrupted["flag"],
        )
        if interrupted["flag"]:
            print(f"[interrupt] saved to {Path(ckpt_dir) / 'state.npz'}")
        _print_summary(state, ckpt_dir)
        return 0
    finally:
        signal.signal(signal.SIGINT, previous)


def _make_render_callback(
    ckpt_dir: str, every: int, live: bool, gif: bool
) -> Callable[[TrainState, int, list[HighlightMatch]], None]:
    """Build the ``--render-every`` callback.

    Args:
        ckpt_dir: Checkpoint directory; replays go to ``replays/``.
        every: Render one replay every ``every`` generations.
        live: Show the replay in a pygame window.
        gif: Save the replay as a GIF instead of showing it.

    Returns:
        A callback suitable for :func:`run_one_generation`.
    """
    from .render import record_gif, render_pygame
    from .ui.replay import save_replay as _save

    def callback(state: TrainState, gen: int, highlights: list[HighlightMatch]) -> None:
        """Render the first highlight match of the generation."""
        if not highlights or gen % every != 0:
            return
        match = highlights[0]
        battle_id = gen
        battle = _battle_from_highlight(match, battle_id, state.game_config)
        battle.step_to_end()
        target = Path(ckpt_dir) / "replays" / f"gen_{gen:04d}.json"
        _save(battle, str(target))
        print(f"[render] gen {gen} replay -> {target}")
        if live:
            render_pygame(battle.history, title=f"PixelWars gen {gen}")
        elif gif:
            record_gif(battle.history, str(target.with_suffix(".gif")))

    return callback


def _battle_from_highlight(
    match: HighlightMatch, battle_id: int, game: GameConfig
) -> Battle:
    """Turn a highlight match into a :class:`Battle`.

    Args:
        match: Highlight match produced by the trainer.
        battle_id: Id to give the battle.
        game: Rules for the environment.

    Returns:
        A fresh, unplayed battle.
    """
    from .env import PixelWars

    env = PixelWars(seed=int(match.seed), config=game)
    return Battle(battle_id, env, {0: match.p0, 1: match.p1}, dict(match.meta), seed=int(match.seed))


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    """Build the full argument parser with all sub-commands.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="PixelWars  self-play board game trainer and spectator UI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="run evolutionary training")
    train.add_argument("--generations", type=int, required=True, help="generations to add")
    train.add_argument("--seed", type=int, default=42, help="master seed for a fresh run")
    train.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR, help="checkpoint directory")
    train.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="continue from an existing checkpoint (default: on)",
    )
    train.add_argument("--render-every", type=int, default=0, help="save a replay every N generations")
    train.add_argument("--render-live", action="store_true", help="show rendered replays in a window")
    train.add_argument("--record-gif", action="store_true", help="save rendered replays as GIFs")
    train.add_argument("--workers", type=int, default=1, help="reserved, currently ignored")
    train.add_argument("--config-override", default=None, help="JSON object overriding TrainConfig fields")

    watch = subparsers.add_parser("watch", help="watch battles in the spectator UI")
    watch.add_argument("--follow", action="store_true", help="train in the background while watching")
    watch.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR, help="checkpoint directory")
    watch.add_argument("--max-battles", type=int, default=8, help="concurrent battles")
    watch.add_argument(
        "--auto-enqueue",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep spawning battles automatically (default: on)",
    )
    watch.add_argument("--generations", type=int, default=0, help="generations per follow iteration")
    watch.add_argument("--seed", type=int, default=42, help="master seed when starting from scratch")
    watch.add_argument(
        "--random-start",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="place each side's starting farms at a random spot in its own half",
    )

    replay = subparsers.add_parser("replay", help="watch a saved replay file")
    replay.add_argument("path", help="path to a replay JSON file")
    replay.add_argument("--fps", type=int, default=30, help="accepted for compatibility")
    replay.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR, help="checkpoint directory")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of ``run.py``.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        overrides: dict[str, Any] | None = None
        if args.config_override:
            import json

            try:
                overrides = json.loads(args.config_override)
            except json.JSONDecodeError as error:
                print(f"invalid --config-override JSON: {error}")
                return 2
        return cmd_train(
            generations=args.generations,
            seed=args.seed,
            ckpt_dir=args.ckpt_dir,
            resume=args.resume,
            overrides=overrides,
            render_every=args.render_every,
            render_live=args.render_live,
            record_gif=args.record_gif,
        )

    if args.command == "watch":
        return cmd_watch(
            ckpt_dir=args.ckpt_dir,
            follow=args.follow,
            max_battles=args.max_battles,
            auto_enqueue=args.auto_enqueue,
            generations=args.generations,
            seed=args.seed,
            random_start=args.random_start,
        )

    if args.command == "replay":
        return cmd_replay(args.path, args.ckpt_dir)

    parser.print_help()  # pragma: no cover - unreachable with required subparsers
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())




