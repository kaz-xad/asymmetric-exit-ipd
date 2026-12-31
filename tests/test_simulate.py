from dataclasses import replace

import numpy as np
import pytest

import strategies
from config import ARCHETYPES, C_TYPE, LW_TYPE, get_config
from report import format_summary, mixed_chart, save_report, summary_rows, survival_chart
from simulate import (
    MIXED, Entrant, Tournament, analyse, env_label, evolve, main, make_entrants, play_match,
    run_all, run_matches, run_tournament,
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
    results = run_all(replace(FAST, p_collab=0.5))
    lone = np.array([e.archetype == LW_TYPE for e in results.tournaments["Mixed"].entrants])
    held = results.evolution["held"]["Mixed"]
    free = results.evolution["free"]["Mixed"]
    assert held[:, lone].sum(axis=1) == pytest.approx(0.5)
    assert free[0, lone].sum() == pytest.approx(0.5)
    assert abs(free[-1, lone].sum() - 0.5) > 0.01
    for history in (held, free):
        assert history.shape == (FAST.generations + 1, 18)
        assert history.sum(axis=1) == pytest.approx(1)
    for env in ("100% Collaborators", "100% Lone Wolves"):
        assert results.evolution["held"][env] == pytest.approx(results.evolution["free"][env])


def test_config_validation():
    for bad in ({"draw_mode": "x"}, {"share_modes": ()}, {"jitter": 200}, {"repeats": 0},
                {"p_collab": -0.1}, {"p_collab": 1.1}):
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


# ------------------------------------------------------------ archetype mix


def lone_share(results, mode, generation):
    lone = [e.archetype == LW_TYPE for e in results.tournaments[MIXED].entrants]
    return results.evolution[mode][MIXED][generation, lone].sum()


@pytest.fixture(scope="module")
def matches():
    return run_matches(FAST)


def test_default_mix_is_70_30():
    cfg = get_config()
    assert cfg.p_collab == 0.7 and cfg.mix_label == "70/30"
    assert env_label(MIXED, cfg) == "70/30 Mixed"
    assert env_label("100% Lone Wolves", cfg) == "100% Lone Wolves"


def test_mixed_scores_by_hand():
    entrants = [Entrant("TitForTat", C_TYPE), Entrant("TitForTat", LW_TYPE)]
    t = Tournament(entrants, np.array([[3.0, 1], [2, 4]])).mixed(0.75)
    assert t.weights == pytest.approx([0.75, 0.25])
    assert t.scores == pytest.approx([2.5, 2.5])  # 3*.75 + 1*.25, 2*.75 + 4*.25
    assert t.efficiency == pytest.approx([5.25, 4.25])  # 6*.75 + 3*.25, 3*.75 + 8*.25
    assert t.mean_efficiency == pytest.approx(5.0)


@pytest.mark.parametrize("p", [0, 0.05, 0.3, 0.7, 1])
def test_mix_sets_weights_and_starting_shares(matches, p):
    results = analyse(replace(FAST, p_collab=p), matches)
    t = results.tournaments[MIXED]
    collab = np.array([e.archetype == C_TYPE for e in t.entrants])
    assert t.weights[collab] == pytest.approx(p / 9)
    assert t.weights[~collab] == pytest.approx((1 - p) / 9)
    # The mixed score is the blend of the averages against each archetype
    blend = p * t.matrix[:, collab].mean(axis=1) + (1 - p) * t.matrix[:, ~collab].mean(axis=1)
    assert t.scores == pytest.approx(blend)
    for mode in ("free", "held"):
        assert results.evolution[mode][MIXED][0] == pytest.approx(t.weights)
        assert results.evolution[mode][MIXED].sum(axis=1) == pytest.approx(1)
    assert lone_share(results, "held", -1) == pytest.approx(1 - p)


def test_free_split_moves_away_from_the_starting_mix(matches):
    results = analyse(replace(FAST, p_collab=0.7), matches)
    assert lone_share(results, "free", 0) == pytest.approx(0.3)
    assert lone_share(results, "free", -1) > 0.5


@pytest.mark.parametrize("p, archetype, pure", [
    (1, C_TYPE, "100% Collaborators"), (0, LW_TYPE, "100% Lone Wolves"),
])
def test_extreme_mix_equals_the_pure_environment(matches, p, archetype, pure):
    results = analyse(replace(FAST, p_collab=p), matches)
    here = [e.archetype == archetype for e in results.tournaments[MIXED].entrants]
    for mode in ("free", "held"):
        assert results.evolution[mode][MIXED][:, here] == pytest.approx(
            results.evolution[mode][pure])
    mixed, alone = summary_rows(results, MIXED), summary_rows(results, pure)
    assert len(mixed) == 9  # the absent archetype is not listed
    assert sorted(r["avg_score"] for r in mixed) == pytest.approx(
        sorted(r["avg_score"] for r in alone))


def test_mix_changes_no_match_and_no_pure_environment(matches):
    a, b = (analyse(replace(FAST, p_collab=p), matches) for p in (0.2, 0.9))
    assert (run_matches(replace(FAST, p_collab=0.2)).matrix == matches.matrix).all()
    for env in ("100% Collaborators", "100% Lone Wolves"):
        assert (a.evolution["free"][env] == b.evolution["free"][env]).all()
    assert a.cfg.fingerprint() != b.cfg.fingerprint()


def test_reports_name_the_mix(matches):
    results = analyse(replace(FAST, p_collab=0.35), matches)
    text = format_summary(results)
    assert "=== 35/65 Mixed ===" in text and "mix 35/65" in text


def test_command_line_rejects_bad_mix(capsys):
    with pytest.raises(SystemExit):
        main(["--p-collab", "70"])
    assert "p_collab must be between 0 and 1" in capsys.readouterr().err
