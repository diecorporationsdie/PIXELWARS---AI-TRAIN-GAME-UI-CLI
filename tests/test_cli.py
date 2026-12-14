"""Tests for the command line interface."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pixelwars.cli import build_parser, cmd_replay, cmd_train, cmd_watch, main, make_factory
from pixelwars.checkpoint import init_state, load_state, read_history
from pixelwars.config import GameConfig, TrainConfig


def _game() -> GameConfig:
    """Return a short game configuration so tests stay fast."""
    return GameConfig(max_turns=40, max_steps_per_game=40)


def _config() -> TrainConfig:
    """Return a tiny training configuration for fast tests."""
    return TrainConfig(
        population_size=8,
        elite_size=2,
        games_per_eval=2,
        hof_size=16,
        hof_opponents_per_eval=2,
        pop_opponents_per_eval=2,
    )


def test_parser_requires_a_subcommand() -> None:
    """Running without a sub-command exits with a usage error."""
    parser = build_parser()
    with pytest.raises(SystemExit) as info:
        parser.parse_args([])
    assert info.value.code == 2


def test_parser_train_defaults() -> None:
    """``train`` keeps the historical flags and defaults to resuming."""
    args = build_parser().parse_args(["train", "--generations", "5"])
    assert args.command == "train"
    assert args.generations == 5
    assert args.seed == 42
    assert args.ckpt_dir == "checkpoints"
    assert args.resume is True


def test_parser_train_no_resume() -> None:
    """``--no-resume`` turns resuming off."""
    args = build_parser().parse_args(["train", "--generations", "1", "--no-resume"])
    assert args.resume is False


def test_parser_watch_defaults() -> None:
    """``watch`` defaults to 8 battles with auto-enqueue enabled."""
    args = build_parser().parse_args(["watch"])
    assert args.command == "watch"
    assert args.follow is False
    assert args.max_battles == 8
    assert args.auto_enqueue is True


def test_parser_watch_follow() -> None:
    """``watch --follow`` sets the follow flag."""
    args = build_parser().parse_args(["watch", "--follow"])
    assert args.follow is True


def test_parser_replay() -> None:
    """``replay`` takes a path and an fps."""
    args = build_parser().parse_args(["replay", "x.json", "--fps", "24"])
    assert args.command == "replay"
    assert args.path == "x.json"
    assert args.fps == 24


def test_help_exits_zero(capsys) -> None:
    """``--help`` exits with status 0."""
    with pytest.raises(SystemExit) as info:
        build_parser().parse_args(["watch", "--help"])
    assert info.value.code == 0
    assert "watch" in capsys.readouterr().out


def test_replay_missing_file_returns_nonzero(tmp_path: Path, capsys) -> None:
    """A missing replay prints an error and returns a non-zero code."""
    code = cmd_replay(str(tmp_path / "nope.json"))
    assert code != 0
    assert "cannot open replay" in capsys.readouterr().out


def test_replay_invalid_json_returns_nonzero(tmp_path: Path, capsys) -> None:
    """A malformed replay prints an error and returns a non-zero code."""
    path = tmp_path / "bad.json"
    path.write_text("{broken", encoding="utf-8")
    code = cmd_replay(str(path))
    assert code != 0
    assert "cannot open replay" in capsys.readouterr().out


def test_watch_without_checkpoint_returns_one(tmp_path: Path, capsys) -> None:
    """``watch`` without a checkpoint prints the hint and returns 1."""
    code = cmd_watch(ckpt_dir=str(tmp_path / "empty"), follow=False)
    assert code == 1
    assert "no checkpoint" in capsys.readouterr().out


def test_train_writes_checkpoint_and_history(tmp_path: Path, capsys) -> None:
    """``train`` creates a checkpoint and one history line per generation."""
    code = cmd_train(
        generations=2,
        seed=1,
        ckpt_dir=str(tmp_path),
        resume=False,
        overrides={"population_size": 8, "elite_size": 2, "games_per_eval": 2},
    )
    assert code == 0
    assert (tmp_path / "state.npz").exists()
    records = read_history(str(tmp_path / "history.jsonl"))
    assert len(records) == 2
    assert [r["gen"] for r in records] == [1, 2]

    output = capsys.readouterr().out
    assert "[gen 1]" in output
    assert "[gen 2]" in output
    assert "checkpoint:" in output


def test_train_resumes_from_existing_checkpoint(tmp_path: Path) -> None:
    """A second ``train`` run continues from the stored generation."""
    overrides = {"population_size": 8, "elite_size": 2, "games_per_eval": 2}
    cmd_train(1, 1, str(tmp_path), False, overrides)
    assert load_state(str(tmp_path)).gen == 1

    cmd_train(2, 1, str(tmp_path), True, overrides)
    state = load_state(str(tmp_path))
    assert state.gen == 3
    assert [r["gen"] for r in read_history(str(tmp_path / "history.jsonl"))] == [1, 2, 3]


def test_train_no_resume_starts_over(tmp_path: Path) -> None:
    """``--no-resume`` ignores the existing checkpoint and starts at gen 1."""
    overrides = {"population_size": 8, "elite_size": 2, "games_per_eval": 2}
    cmd_train(1, 1, str(tmp_path), False, overrides)
    cmd_train(1, 1, str(tmp_path), False, overrides)
    assert load_state(str(tmp_path)).gen == 1


def test_make_factory_returns_two_policies(tmp_path: Path) -> None:
    """The watch factory produces a playable pair with metadata."""
    state = init_state(0, _config(), _game(), history_path=str(tmp_path / "history.jsonl"))
    factory = make_factory(state, seed=1)
    p0, p1, seed, meta = factory()
    assert p0 is not p1
    assert isinstance(seed, int)
    assert "gen" in meta
    assert "kind" in meta


def test_make_factory_prefers_top_genomes(tmp_path: Path) -> None:
    """The factory draws from the top of the population and the hall of fame."""
    state = init_state(0, _config(), _game(), history_path=str(tmp_path / "history.jsonl"))
    state.pop_fitness = np.arange(len(state.population), dtype=np.float64)
    factory = make_factory(state, seed=2)
    for _ in range(20):
        p0, p1, _, _ = factory()
        assert p0.obs_dim == state.game_config.obs_dim


def test_main_dispatches_train(tmp_path: Path) -> None:
    """``main`` routes the train sub-command."""
    code = main(
        [
            "train",
            "--generations",
            "1",
            "--no-resume",
            "--ckpt-dir",
            str(tmp_path),
            "--config-override",
            json.dumps({"population_size": 8, "elite_size": 2, "games_per_eval": 2}),
        ]
    )
    assert code == 0
    assert (tmp_path / "state.npz").exists()


def test_main_rejects_bad_override_json(tmp_path: Path, capsys) -> None:
    """Invalid ``--config-override`` JSON returns code 2."""
    code = main(["train", "--generations", "1", "--ckpt-dir", str(tmp_path), "--config-override", "{"])
    assert code == 2
    assert "invalid --config-override" in capsys.readouterr().out


def test_main_dispatches_replay_missing(tmp_path: Path) -> None:
    """``main`` routes the replay sub-command and reports the failure."""
    assert main(["replay", str(tmp_path / "missing.json")]) != 0



def test_parser_watch_random_start_flag() -> None:
    """``--random-start`` is parsed and defaults to off."""
    assert build_parser().parse_args(["watch"]).random_start is False
    assert build_parser().parse_args(["watch", "--random-start"]).random_start is True
    assert build_parser().parse_args(["watch", "--no-random-start"]).random_start is False


def test_watch_help_mentions_random_start(capsys) -> None:
    """The help text documents the random start flag."""
    with pytest.raises(SystemExit) as info:
        build_parser().parse_args(["watch", "--help"])
    assert info.value.code == 0
    assert "random-start" in capsys.readouterr().out
