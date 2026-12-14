"""Tests for the game rules in :mod:`pixelwars.env`."""

from __future__ import annotations

import numpy as np
import pytest

from pixelwars.config import GameConfig
from pixelwars.env import (
    BASE,
    CRYSTAL,
    EMPTY,
    FARM,
    NONE,
    P0,
    P1,
    RAIDER,
    SOLDIER,
    TURRET,
    PixelWars,
)


def test_initial_state_is_valid() -> None:
    """The starting position has two farms per side, 5 money and no winner."""
    env = PixelWars(seed=0)
    # Bases sit in opposite corners, one farm next to each.
    assert env.owner[0, 0] == P0
    assert env.type[0, 0] == BASE
    assert env.owner[0, 1] == P0
    assert env.type[0, 1] == FARM
    assert env.owner[11, 11] == P1
    assert env.type[11, 11] == BASE
    assert env.owner[11, 10] == P1
    assert env.type[11, 10] == FARM
    assert env.money == [5, 5]
    assert env.turn == 0
    assert env.cur == 0
    assert env.done is False
    assert env.winner is None
    assert env.tiles_pair() == (2, 2)
    assert env.base_hp(0) == env.config.hp_base
    assert env.base_hp(1) == env.config.hp_base


def test_wait_is_always_valid_and_advances_turn() -> None:
    """WAIT is legal for both players and hands over the turn."""
    env = PixelWars(seed=0)
    assert env.valid_mask(0)[env.config.wait_action]
    assert env.valid_mask(1)[env.config.wait_action]
    env.step(env.config.wait_action)
    assert env.turn == 1
    assert env.cur == 1


def test_farm_income_per_turn() -> None:
    """Each farm adds one money to its owner on every half-move."""
    env = PixelWars(seed=0)
    env.step(env.config.wait_action)
    # Both sides own a single ready farm, so both gained 1.
    assert env.money == [6, 6]


def test_crystal_blocks_adjacent_farm_placement() -> None:
    """Farms and soldiers may not be placed within radius 1 of any crystal."""
    env = PixelWars(seed=0)
    env.money = [30, 30]
    crystal_action = env.action_of(0, 2, CRYSTAL)
    assert env.valid_mask(0)[crystal_action]
    env.step(crystal_action)
    assert env.type[0, 2] == CRYSTAL
    # A crystal under construction projects no aura yet.
    assert env.build[0, 2] > 0
    assert env.can_place(0, 0, 3, FARM)
    # Let it finish (build_crystal turns) before checking the exclusion zone.
    while env.build[0, 2] > 0:
        env.step(env.config.wait_action)
    assert env.build[0, 2] == 0

    # Every cell in the 3x3 block around the crystal rejects FARM/SOLDIER.
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            r, c = 0 + dr, 2 + dc
            if not (0 <= r < 12 and 0 <= c < 12):
                continue
            assert not env.can_place(0, r, c, FARM)
            assert not env.can_place(0, r, c, SOLDIER)

    # The crystal itself is now occupied, so it cannot be built on either.
    assert not env.can_place(0, 0, 2, CRYSTAL)


def test_placement_requires_own_neighbour() -> None:
    """A build needs 4-neighbour adjacency to an owned cell."""
    env = PixelWars(seed=0)
    env.money = [30, 30]
    assert env.can_place(0, 0, 2, FARM)
    assert not env.can_place(0, 5, 5, FARM)
    assert not env.can_place(0, 11, 11, FARM)  # occupied by P1


def test_placement_requires_money() -> None:
    """Placements are rejected when the balance is too low."""
    env = PixelWars(seed=0)
    env.money = [0, 5]
    assert not env.can_place(0, 0, 2, FARM)
    mask = env.valid_mask(0)
    assert mask[: env.config.wait_action].sum() == 0
    assert mask[env.config.wait_action]


def test_farm_timer_spawns_new_farms() -> None:
    """Every third half-move grants each side up to three free farms."""
    env = PixelWars(seed=3)
    before = env.tiles_pair()
    for _ in range(3):
        env.step(env.config.wait_action)
    assert env.farm_timer == 0
    after = env.tiles_pair()
    assert after[0] >= before[0]
    assert after[1] >= before[1]
    assert after[0] + after[1] > before[0] + before[1]


def test_soldier_damages_adjacent_enemy() -> None:
    """A soldier next to an enemy removes one hp from it."""
    env = PixelWars(seed=0)
    env.money = [30, 30]
    # Build a crystal on P1's doorstep so a soldier can be placed nearby later.
    env._put(0, 5, P0, SOLDIER)
    env._put(0, 6, P1, CRYSTAL)
    hp_before = int(env.hp[0, 6])
    env.step(env.config.wait_action)
    # P0's soldier attacked the crystal during the soldier phase.
    assert int(env.hp[0, 6]) == hp_before - 1


def test_soldier_move_along_dominant_axis() -> None:
    """A soldier with no adjacent enemy steps towards the closest enemy."""
    env = PixelWars(seed=0)
    env._put(5, 5, P0, SOLDIER)
    env._put(5, 9, P1, FARM)
    env.step(env.config.wait_action)
    assert env.owner[5, 6] == P0
    assert env.type[5, 6] == SOLDIER
    assert env.owner[5, 5] == EMPTY


def test_crystal_absorbs_two_hits() -> None:
    """Crystals have two hp and disappear only after the second hit."""
    env = PixelWars(seed=0)
    env._put(0, 5, P0, SOLDIER)
    env._put(0, 6, P1, CRYSTAL)
    assert env.hp[0, 6] == 2
    env.step(env.config.wait_action)
    assert env.hp[0, 6] == 1
    env.step(env.config.wait_action)
    assert env.owner[0, 6] == EMPTY
    assert env.type[0, 6] == NONE


def test_game_ends_when_a_side_is_wiped() -> None:
    """Losing every cell ends the game immediately."""
    env = PixelWars(seed=0)
    env.owner[env.owner == P1] = EMPTY
    env.type[env.owner == EMPTY] = NONE
    env.hp[env.owner == EMPTY] = 0
    env.step(env.config.wait_action)
    assert env.done is True
    assert env.winner == 0


def test_turn_limit_is_a_draw_not_a_tile_win() -> None:
    """Running out of turns draws even for the side with more tiles.

    Destroying the enemy base is the only victory condition, so the turn limit
    can never hand out a win on territory.
    """
    config = GameConfig(max_turns=2)
    env = PixelWars(seed=0, config=config)
    for c in range(2, 10):
        env._put(0, c, P0, FARM)  # give P0 a huge tile lead
    env.step(env.config.wait_action)
    assert not env.done
    _, _, done, info = env.step(env.config.wait_action)
    assert done is True
    assert info["winner"] == -1
    assert info["turns"] == 2


def test_draw_when_everything_is_equal() -> None:
    """Equal tiles and equal money at the turn limit is a draw."""
    config = GameConfig(max_turns=1)
    env = PixelWars(seed=0, config=config)
    env.money = [0, 0]
    _, _, done, info = env.step(env.config.wait_action)
    assert done is True
    assert info["winner"] == -1


def test_observation_shape_and_dtype() -> None:
    """The observation is a flat float32 vector of the documented length."""
    env = PixelWars(seed=0)
    obs = env.observe(0)
    assert obs.shape == (12 * 12 * 14 + 9,)
    assert obs.dtype == np.float32
    assert env.observe(1).shape == obs.shape


def test_observation_is_self_centric() -> None:
    """Observing as P1 mirrors the owner channels and the money scalars."""
    env = PixelWars(seed=0)
    obs0 = env.observe(0).reshape(-1)[: 12 * 12 * 14].reshape(12, 12, 14)
    obs1 = env.observe(1).reshape(-1)[: 12 * 12 * 14].reshape(12, 12, 14)

    # The "me" channel of P0 equals the "opponent" channel of P1 and vice versa.
    assert np.array_equal(obs0[:, :, 1], obs1[:, :, 2])
    assert np.array_equal(obs0[:, :, 2], obs1[:, :, 1])
    # The empty channel is view independent.
    assert np.array_equal(obs0[:, :, 0], obs1[:, :, 0])
    # The scalar block swaps the two money features.
    scalars0 = env.observe(0)[12 * 12 * 14 :]
    scalars1 = env.observe(1)[12 * 12 * 14 :]
    assert scalars0[0] == scalars1[1]
    assert scalars0[1] == scalars1[0]


def test_observation_symmetry_under_colour_swap() -> None:
    """Swapping sides produces the mirrored observation."""
    env = PixelWars(seed=0)
    env.money = [9, 7]

    swapped = PixelWars(seed=0)
    swapped.owner = np.where(env.owner == P0, P1, np.where(env.owner == P1, P0, EMPTY)).astype(np.int8)
    swapped.type = env.type.copy()
    swapped.hp = env.hp.copy()
    swapped.build = env.build.copy()
    swapped.money = [7, 9]
    # The base coordinates are part of the observation, so they must swap too.
    swapped.bases = {0: env.bases[1], 1: env.bases[0]}

    obs_a = env.observe(0)
    obs_b = swapped.observe(1)
    assert np.allclose(obs_a, obs_b)


def test_valid_mask_shape_and_wait() -> None:
    """The legality mask has the full action space and always allows WAIT."""
    env = PixelWars(seed=0)
    mask = env.valid_mask(0)
    assert mask.shape == (721,)
    assert mask.dtype == np.bool_
    assert mask[720]


def test_step_does_not_mutate_inputs() -> None:
    """``step`` never mutates arrays handed to it by the caller."""
    env = PixelWars(seed=0)
    mask = env.valid_mask(0)
    mask_copy = mask.copy()
    obs = env.observe(0)
    obs_copy = obs.copy()
    env.step(env.config.wait_action)
    assert np.array_equal(mask, mask_copy)
    assert np.array_equal(obs, obs_copy)


def test_snapshot_is_detached_and_json_safe() -> None:
    """Snapshots are plain lists that do not alias the live board."""
    env = PixelWars(seed=0)
    snap = env.snapshot()
    assert set(snap) == {"owner", "type", "hp", "build", "money", "turn", "cur", "bases"}
    assert snap["money"] == [5, 5]
    assert snap["turn"] == 0
    assert snap["cur"] == 0
    assert len(snap["owner"]) == 12
    assert isinstance(snap["owner"][0][0], int)

    env.step(env.config.wait_action)
    # The old snapshot is unaffected by the move.
    assert snap["turn"] == 0
    assert snap["money"] == [5, 5]


def test_snapshot_does_not_mutate_state() -> None:
    """Taking a snapshot leaves the environment untouched."""
    env = PixelWars(seed=0)
    owner_before = env.owner.copy()
    money_before = list(env.money)
    turn_before = env.turn
    env.snapshot()
    assert np.array_equal(env.owner, owner_before)
    assert env.money == money_before
    assert env.turn == turn_before


def test_step_after_done_raises() -> None:
    """Stepping a finished game is an error."""
    env = PixelWars(seed=0)
    env.done = True
    with pytest.raises(RuntimeError):
        env.step(env.config.wait_action)


def test_invalid_action_raises() -> None:
    """Out-of-range actions are rejected."""
    env = PixelWars(seed=0)
    with pytest.raises(ValueError):
        env.step(9999)


def test_illegal_placement_degrades_to_wait() -> None:
    """An illegal action is ignored instead of corrupting the state."""
    env = PixelWars(seed=0)
    env.money = [0, 5]
    action = env.action_of(0, 0, FARM)  # no money, so illegal
    env.step(action)
    assert env.owner[0, 0] == P0
    assert env.turn == 1


def test_determinism_with_same_seed() -> None:
    """Two environments with the same seed follow the same trajectory."""
    first = PixelWars(seed=11)
    second = PixelWars(seed=11)
    for _ in range(40):
        if first.done:
            break
        action = int(first.valid_mask(first.cur).nonzero()[0][0])
        first.step(action)
        second.step(action)
    assert first.snapshot() == second.snapshot()


# ---------------------------------------------------------------------------
# Random starting positions
# ---------------------------------------------------------------------------
def test_random_start_keeps_each_side_in_its_own_half() -> None:
    """With random_start each player starts inside its own half of the board."""
    for seed in range(12):
        env = PixelWars(seed=seed, config=GameConfig(random_start=True))
        p0 = np.argwhere((env.owner == P0) & (env.type == FARM))
        p1 = np.argwhere((env.owner == P1) & (env.type == FARM))
        assert len(p0) == 2, f"seed {seed}: P0 farms {p0}"
        assert len(p1) == 2, f"seed {seed}: P1 farms {p1}"
        assert p0[:, 0].max() < 6, f"seed {seed}: P0 escaped its half {p0}"
        assert p1[:, 0].min() >= 6, f"seed {seed}: P1 escaped its half {p1}"
        # Bases stay anchored in the home corners.
        assert env.type[0, 0] == BASE and env.owner[0, 0] == P0
        assert env.type[11, 11] == BASE and env.owner[11, 11] == P1


def test_random_start_is_deterministic_per_seed() -> None:
    """The same seed produces the same random layout."""
    first = PixelWars(seed=21, config=GameConfig(random_start=True))
    second = PixelWars(seed=21, config=GameConfig(random_start=True))
    assert np.array_equal(first.owner, second.owner)
    assert np.array_equal(first.type, second.type)


def test_random_start_differs_across_seeds() -> None:
    """Different seeds generally produce different layouts."""
    layouts = set()
    for seed in range(10):
        env = PixelWars(seed=seed, config=GameConfig(random_start=True))
        layouts.add(tuple(map(tuple, np.argwhere(env.owner == P0).tolist())))
    assert len(layouts) > 1


def test_default_layout_is_unchanged() -> None:
    """Without random_start the canonical corner layout is used."""
    env = PixelWars(seed=99)
    assert env.type[0, 0] == BASE and env.owner[0, 0] == P0
    assert env.type[0, 1] == FARM and env.owner[0, 1] == P0
    assert env.type[11, 11] == BASE and env.owner[11, 11] == P1
    assert env.type[11, 10] == FARM and env.owner[11, 10] == P1
    assert env.tiles_pair() == (2, 2)


def test_random_start_game_is_playable() -> None:
    """A game with random starts runs to completion under a policy."""
    from pixelwars.agents import Policy
    from pixelwars.evaluator import play_match

    game = GameConfig(random_start=True, max_turns=40, max_steps_per_game=40)
    p0 = Policy.from_random(np.random.default_rng(0), game.obs_dim, game.n_actions)
    p1 = Policy.from_random(np.random.default_rng(1), game.obs_dim, game.n_actions)
    winner, turns, steps = play_match(p0, p1, 4, game)
    assert winner in (-1, 0, 1)
    assert turns > 0
    assert steps > 0


# ---------------------------------------------------------------------------
# Construction timers
# ---------------------------------------------------------------------------
def test_new_building_starts_under_construction() -> None:
    """A placed building carries its configured build timer."""
    env = PixelWars(seed=0)
    env.money = [30, 30]
    env.step(env.action_of(0, 2, CRYSTAL))
    assert env.build[0, 2] == env.config.build_crystal
    assert not env.is_ready(0, 2)


def test_build_timer_counts_down() -> None:
    """Every half-move decrements the timer until the building is ready."""
    env = PixelWars(seed=0)
    env.money = [30, 30]
    env.step(env.action_of(0, 2, CRYSTAL))
    steps = 0
    while env.build[0, 2] > 0:
        env.step(env.config.wait_action)
        steps += 1
        assert steps < 10
    assert env.is_ready(0, 2)


def test_unfinished_farm_pays_no_income() -> None:
    """A farm still under construction generates no money."""
    config = GameConfig(build_farm=3)
    env = PixelWars(seed=0, config=config)
    env.money = [30, 30]
    env.step(env.action_of(0, 2, FARM))
    assert env.build[0, 2] > 0
    before = env.money[0]
    env.step(env.config.wait_action)
    # Only the original ready farm paid out (+1), not the new one.
    assert env.money[0] == before + 1


def test_unfinished_crystal_projects_no_aura() -> None:
    """The exclusion zone only appears once the crystal is finished."""
    env = PixelWars(seed=0)
    env.money = [30, 30]
    env.step(env.action_of(0, 2, CRYSTAL))
    assert env.can_place(0, 0, 3, FARM)
    while env.build[0, 2] > 0:
        env.step(env.config.wait_action)
    assert not env.can_place(0, 0, 3, FARM)


def test_unfinished_soldier_cannot_act() -> None:
    """A soldier under construction neither attacks nor moves."""
    config = GameConfig(build_soldier=3)
    env = PixelWars(seed=0, config=config)
    env.money = [30, 30]
    env.step(env.action_of(0, 2, SOLDIER))
    assert env.build[0, 2] > 0
    env.step(env.config.wait_action)
    # The soldier is still in place: it never moved.
    assert env.type[0, 2] == SOLDIER
    assert env.owner[0, 2] == P0


def test_observation_reports_construction() -> None:
    """Channel 11 flags work in progress and channel 10 tracks progress."""
    env = PixelWars(seed=0)
    env.money = [30, 30]
    env.step(env.action_of(0, 2, CRYSTAL))
    grid = env.observe(0)[: 12 * 12 * 14].reshape(12, 12, 14)
    assert grid[0, 2, 13] == 1.0
    assert 0.0 <= grid[0, 2, 12] < 1.0

    while env.build[0, 2] > 0:
        env.step(env.config.wait_action)
    grid = env.observe(0)[: 12 * 12 * 14].reshape(12, 12, 14)
    assert grid[0, 2, 13] == 0.0
    assert grid[0, 2, 12] == 1.0


# ---------------------------------------------------------------------------
# Home base
# ---------------------------------------------------------------------------
def test_each_player_starts_with_a_base() -> None:
    """Both bases exist with full hp in opposite corners."""
    env = PixelWars(seed=0)
    assert env.type[0, 0] == BASE
    assert env.type[11, 11] == BASE
    assert env.base_hp(0) == env.config.hp_base
    assert env.base_hp(1) == env.config.hp_base
    assert env.base_alive(0) and env.base_alive(1)


def test_base_cannot_be_built_by_a_player() -> None:
    """``can_place`` rejects the base type."""
    env = PixelWars(seed=0)
    env.money = [30, 30]
    assert not env.can_place(0, 5, 5, BASE)


def test_destroying_enemy_base_wins_immediately() -> None:
    """Zero base hp ends the game regardless of the tile count."""
    env = PixelWars(seed=0)
    env.hp[0, 0] = 1
    env._put(0, 1, P1, SOLDIER)
    env.step(env.config.wait_action)
    assert env.base_hp(0) == 0
    assert env.done is True
    assert env.winner == 1


def test_base_destruction_beats_tile_lead() -> None:
    """A player ahead on tiles still loses when their base falls."""
    env = PixelWars(seed=0)
    # Give P0 a huge tile lead, then knock the base down.
    for c in range(2, 11):
        env._put(0, c, P0, FARM)
    env.hp[0, 0] = 1
    env._put(1, 0, P1, SOLDIER)
    env.step(env.config.wait_action)
    assert env.done is True
    assert env.winner == 1


def test_base_hp_in_info() -> None:
    """``info`` reports both base hp values."""
    env = PixelWars(seed=0)
    _, _, _, info = env.step(env.config.wait_action)
    assert info["base0"] == env.config.hp_base
    assert info["base1"] == env.config.hp_base


def test_base_markers_in_observation() -> None:
    """Channels 8 and 9 mark own and enemy base cells."""
    env = PixelWars(seed=0)
    grid = env.observe(0)[: 12 * 12 * 14].reshape(12, 12, 14)
    assert grid[0, 0, 10] == 1.0
    assert grid[11, 11, 11] == 1.0
    # From P1's point of view the markers swap.
    grid1 = env.observe(1)[: 12 * 12 * 14].reshape(12, 12, 14)
    assert grid1[11, 11, 10] == 1.0
    assert grid1[0, 0, 11] == 1.0


def test_base_hp_scalars_in_observation() -> None:
    """The scalar block carries both base hp values and own-base aliveness."""
    env = PixelWars(seed=0)
    env.hp[11, 11] = 2
    scalars = env.observe(0)[12 * 12 * 14 :]
    assert scalars[6] == pytest.approx(1.0)
    assert scalars[7] == pytest.approx(2.0 / env.config.hp_base)
    assert scalars[8] == pytest.approx(1.0)


def test_snapshot_contains_build_and_bases() -> None:
    """Snapshots expose the construction grid and both base coordinates."""
    env = PixelWars(seed=0)
    snap = env.snapshot()
    assert len(snap["build"]) == 12
    assert snap["bases"] == [[0, 0], [11, 11]]
    assert snap["build"][0][0] == 0


# ---------------------------------------------------------------------------
# Combat roles: raiders siege, turrets defend
# ---------------------------------------------------------------------------
def test_raider_only_attacks_buildings() -> None:
    """A raider ignores adjacent enemy units and strikes a structure instead."""
    env = PixelWars(seed=0)
    env._put(5, 5, P0, RAIDER)
    env._put(5, 6, P1, FARM)
    env._put(5, 4, P1, SOLDIER)
    farm_hp = int(env.hp[5, 6])
    soldier_hp = int(env.hp[5, 4])

    env.step(env.config.wait_action)

    # A farm has 1 hp and a raider hits for 2, so it is destroyed outright.
    assert farm_hp == 1
    assert int(env.type[5, 6]) == NONE or int(env.hp[5, 6]) <= 0
    assert int(env.hp[5, 4]) == soldier_hp  # the soldier was never targeted


def test_raider_deals_more_damage_than_a_soldier() -> None:
    """Raiders hit structures harder than line infantry."""
    assert GameConfig().raider_damage > GameConfig().soldier_damage


def test_raider_can_destroy_a_base() -> None:
    """Raiders are the siege unit, so they must be able to kill a base."""
    env = PixelWars(seed=0)
    env.hp[0, 0] = env.config.raider_damage
    env._put(0, 1, P1, RAIDER)
    env.step(env.config.wait_action)
    assert env.base_hp(0) == 0
    assert env.winner == 1


def test_soldier_attacks_units_and_buildings() -> None:
    """Soldiers are generalists: they hit whatever enemy is closest."""
    env = PixelWars(seed=0)
    env._put(5, 5, P0, SOLDIER)
    env._put(5, 6, P1, SOLDIER)
    hp = int(env.hp[5, 6])
    env.step(env.config.wait_action)
    assert int(env.hp[5, 6]) == hp - env.config.soldier_damage


def test_turret_targets_units_not_buildings() -> None:
    """A turret's target selection only ever returns mobile units."""
    env = PixelWars(seed=0)
    env._put(5, 5, P0, TURRET)
    env._put(5, 6, P1, FARM)      # closer building
    env._put(5, 7, P1, RAIDER)    # further unit

    target = env._closest_enemy(5, 5, P0, env.config.turret_range, units_only=True)
    assert target == (5, 7)


def test_turret_fires_at_a_unit_in_range() -> None:
    """The turret phase damages an enemy unit standing in range."""
    env = PixelWars(seed=0)
    env._put(5, 5, P0, TURRET)
    env._put(5, 7, P1, RAIDER)
    hp = int(env.hp[5, 7])

    env._turret_phase()

    assert int(env.hp[5, 7]) == hp - env.config.turret_damage


def test_turret_outranges_melee() -> None:
    """Turrets shoot further than units can strike, which counters raiders."""
    config = GameConfig()
    assert config.turret_range > config.raider_range
    assert config.turret_range > config.soldier_range


def test_turret_never_moves() -> None:
    """A turret stays on its cell even with enemies nearby."""
    env = PixelWars(seed=0)
    env._put(5, 5, P0, TURRET)
    env._put(9, 9, P1, SOLDIER)
    env.step(env.config.wait_action)
    assert env.type[5, 5] == TURRET
    assert env.owner[5, 5] == P0


def test_turret_ignores_out_of_range_enemies() -> None:
    """Nothing is damaged when the closest enemy is beyond turret range."""
    env = PixelWars(seed=0)
    env._put(0, 0, P0, TURRET)
    env._put(11, 0, P1, RAIDER)
    hp = int(env.hp[11, 0])
    # 11 cells away, well past turret_range.
    assert env._closest_enemy(0, 0, P0, env.config.turret_range, units_only=True) is None
    env._turret_phase()
    assert int(env.hp[11, 0]) == hp


def test_new_units_are_buildable() -> None:
    """Raiders and turrets appear in the action space and the legality mask."""
    env = PixelWars(seed=0)
    env.money = [40, 40]
    for type_ in (RAIDER, TURRET):
        action = env.action_of(0, 2, type_)
        assert env.valid_mask(0)[action]
        assert env.can_place(0, 0, 2, type_)


def test_new_units_have_build_times() -> None:
    """Placing a raider or turret starts its construction timer."""
    env = PixelWars(seed=0)
    env.money = [40, 40]
    env.step(env.action_of(0, 2, RAIDER))
    assert env.build[0, 2] == env.config.build_raider
    env.money = [40, 40]
    env.step(env.action_of(11, 9, TURRET))
    assert env.build[11, 9] == env.config.build_turret


def test_turret_under_construction_does_not_fire() -> None:
    """A turret still being built is inert."""
    config = GameConfig(build_turret=3)
    env = PixelWars(seed=0, config=config)
    env.money = [40, 40]
    env.step(env.action_of(0, 2, TURRET))
    env._put(0, 4, P1, RAIDER)
    hp = int(env.hp[0, 4])
    env._turret_phase()
    assert int(env.hp[0, 4]) == hp


def test_only_base_destruction_wins() -> None:
    """Wiping every non-base building does not end the game."""
    env = PixelWars(seed=0)
    keep = env.bases[0]
    for r in range(12):
        for c in range(12):
            if (r, c) == keep:
                continue
            if int(env.owner[r, c]) == P0:
                env.owner[r, c] = EMPTY
                env.type[r, c] = NONE
                env.hp[r, c] = 0
    env.step(env.config.wait_action)
    assert env.base_alive(0)
    assert env.done is False


def test_unit_steps_around_own_buildings() -> None:
    """A unit blocked on its dominant axis sidesteps instead of freezing."""
    env = PixelWars(seed=0)
    env._put(5, 5, P0, SOLDIER)
    env._put(5, 6, P0, FARM)      # blocks the direct step to the target
    env._put(5, 9, P1, FARM)      # target to the right
    env.step(env.config.wait_action)

    units = np.argwhere((env.type == SOLDIER) & (env.owner == P0))
    assert len(units) == 1
    r, c = int(units[0][0]), int(units[0][1])
    assert (r, c) != (5, 5), "the soldier should have sidestepped"
    # It must have stayed adjacent (one orthogonal step, not a jump).
    assert abs(r - 5) + abs(c - 5) == 1


def test_unit_can_reach_enemy_base_across_the_board() -> None:
    """A soldier alone on an empty board eventually reaches the enemy base."""
    env = PixelWars(seed=0)
    env._put(6, 6, P0, SOLDIER)
    # Give the enemy a building to chase so the soldier keeps moving.
    env._put(11, 11, P1, FARM)
    start = abs(6 - 11) + abs(6 - 11)
    env.step(env.config.wait_action)
    units = np.argwhere((env.type == SOLDIER) & (env.owner == P0))
    assert len(units) == 1
    r, c = int(units[0][0]), int(units[0][1])
    assert abs(r - 11) + abs(c - 11) < start


def test_unit_candidates_include_perpendicular_fallbacks() -> None:
    """The step search offers perpendicular options, not just the direct axis."""
    env = PixelWars(seed=0)
    env._put(5, 5, P0, SOLDIER)
    env._put(5, 9, P1, FARM)
    candidates = env._candidate_steps(5, 5, P0, SOLDIER)
    assert (5, 6) in candidates
    # Perpendicular escapes must be available as a fallback.
    assert any(r != 5 for r, _ in candidates)
