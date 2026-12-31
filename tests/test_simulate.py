from dataclasses import replace

import numpy as np
import pytest

import strategies
from config import ARCHETYPES, C_TYPE, LW_TYPE, get_config
from report import mixed_chart, save_report, survival_chart
from simulate import (
    Entrant, Tournament, evolve, make_entrants, play_match, run_all, run_tournament,
)

FAST = get_config(n_rounds=30, repeats=3, generations=20)


def test_match_length_within_jitter_and_varies():
    pair = Entrant("AlwaysDefect", C_TYPE), Entrant("AlwaysDefect", LW_TYPE)
    lengths = {len(play_match(*pair, r, get_config()).moves1) for r in range(200)}
    assert lengths == set(range(195, 206))


def test_same_seed_same_results_and_files(tmp_path):
    first, second = run_all(FAST), run_all(FAST)
    for env in first.tournaments:
        assert (first.tournaments[env].matrix == second.tournaments[env].matrix).all()
    a, _ = save_report(first, tmp_path / "a")
    b, _ = save_report(second, tmp_path / "b")
    names = sorted(p.name for p in a.iterdir())
    assert names == sorted(p.name for p in b.iterdir()) and "config.json" in names
    for name in names:
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_different_seed_differs():
    pair = Entrant("AlwaysCooperate", C_TYPE), Entrant("AlwaysCooperate", LW_TYPE)
    other = replace(FAST, master_seed=FAST.master_seed + 1)
    assert play_match(*pair, 0, FAST).scores1 != play_match(*pair, 0, other).scores1


def test_global_random_state_is_irrelevant():
    pair = Entrant("AlwaysCooperate", C_TYPE), Entrant("AlwaysCooperate", LW_TYPE)
    np.random.seed(0)
    first = play_match(*pair, 0, FAST)
    np.random.seed(1)
    assert play_match(*pair, 0, FAST) == first


def test_adding_or_reordering_entrants_keeps_other_matches(monkeypatch):
    before = run_tournament(make_entrants(ARCHETYPES), FAST)

    class Newcomer(strategies.AlwaysDefect):
        id = 99

    # Listed first, so any dependence on position would show up
    monkeypatch.setitem(strategies.STRATEGIES, "Newcomer", Newcomer)
    grown = make_entrants(ARCHETYPES[::-1], list(reversed(strategies.STRATEGIES)))
    assert grown[0].strategy == "Newcomer"
    after = run_tournament(grown, FAST)
    index = [after.entrants.index(e) for e in before.entrants]
    assert (after.matrix[np.ix_(index, index)] == before.matrix).all()


@pytest.mark.parametrize("archetype", ARCHETYPES)
def test_pure_environment_equals_slice_of_full_run(archetype):
    full = run_tournament(make_entrants(ARCHETYPES), FAST).subset((archetype,))
    alone = run_tournament(make_entrants((archetype,)), FAST)
    assert full.entrants == alone.entrants
    assert (full.matrix == alone.matrix).all()


def test_known_matchup_scores():
    t = run_tournament(make_entrants(ARCHETYPES), FAST)

    def score(a, b):
        return t.matrix[t.entrants.index(a), t.entrants.index(b)]

    solo_c, solo_lw = (Entrant("AlwaysUnbothered", a) for a in ARCHETYPES)
    coop_c, coop_lw = (Entrant("AlwaysCooperate", a) for a in ARCHETYPES)
    assert (score(solo_c, solo_lw), score(solo_lw, solo_c)) == (2.5, 4)
    assert (score(coop_c, solo_lw), score(solo_lw, coop_c)) == (2, 4)
    assert (score(coop_lw, solo_c), score(solo_c, coop_lw)) == (3, 2.5)


def test_pair_efficiency_is_sum_of_both_averages():
    t = Tournament(make_entrants((C_TYPE,), ["TitForTat", "WalkAway"]), np.array([[1.0, 2], [5, 4]]))
    assert t.scores.tolist() == [1.5, 4.5]
    assert t.efficiency_matrix.tolist() == [[2, 7], [7, 8]]
    assert t.efficiency.tolist() == [4.5, 7.5]


def test_evolution_step_by_hand():
    t = Tournament(make_entrants((C_TYPE,), ["TitForTat", "WalkAway"]), np.array([[3.0, 1], [2, 2]]))
    # Generation 1: both have fitness 2. Then nothing moves.
    assert evolve(t, 1, "free")[1] == pytest.approx([0.5, 0.5])
    t.matrix = np.array([[4.0, 2], [1, 1]])
    # Fitness 3 and 1 -> shares 0.75, 0.25; then fitness 3.5 and 1 -> 2.625 : 0.25
    history = evolve(t, 2, "free")
    assert history[1] == pytest.approx([0.75, 0.25])
    assert history[2] == pytest.approx([2.625 / 2.875, 0.25 / 2.875])


def test_share_modes():
    results = run_all(FAST)
    lone = np.array([e.archetype == LW_TYPE for e in results.tournaments["50/50 Mixed"].entrants])
    held = results.evolution["held"]["50/50 Mixed"]
    free = results.evolution["free"]["50/50 Mixed"]
    assert held[:, lone].sum(axis=1) == pytest.approx(0.5)
    assert free[0, lone].sum() == pytest.approx(0.5)
    assert abs(free[-1, lone].sum() - 0.5) > 0.01
    for history in (held, free):
        assert history.shape == (FAST.generations + 1, 18)
        assert history.sum(axis=1) == pytest.approx(1)
    for env in ("100% Collaborators", "100% Lone Wolves"):
        assert results.evolution["held"][env] == pytest.approx(results.evolution["free"][env])


def test_config_validation():
    for bad in ({"draw_mode": "x"}, {"share_modes": ()}, {"jitter": 200}, {"repeats": 0}):
        with pytest.raises(ValueError):
            get_config(**bad)
    with pytest.raises(ValueError):
        get_config("nope")


def test_line_charts_plot_every_strategy():
    results = run_all(FAST)
    for fig, n_lines in ((survival_chart(results, "free"), 3), (mixed_chart(results, "held"), 2)):
        panels = {ax.get_title(loc="left"): ax for ax in fig.axes if ax.get_visible()}
        assert set(panels) == set(strategies.STRATEGIES)
        for ax in panels.values():
            assert len(ax.lines) == n_lines
            assert all(len(line.get_ydata()) == FAST.generations + 1 for line in ax.lines)
