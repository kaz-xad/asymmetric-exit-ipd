from dataclasses import replace

import pytest

from config import C_TYPE, LW_TYPE, get_config
from strategies import STRATEGIES, View

CFG = get_config()


def moves(name, opponent, scores=None, own=C_TYPE, opp=C_TYPE, cfg=CFG):
    """Moves of `name` against a scripted opponent; one move more than the script."""
    strategy, view, out = STRATEGIES[name](cfg), View(own, opp), []
    scores = scores or [3.0] * len(opponent)
    for opp_move, score in zip(opponent, scores, strict=True):
        out.append(strategy.act(view))
        view.own_moves.append(out[-1])
        view.opp_moves.append(opp_move)
        view.own_scores.append(score)
    return "".join(out) + strategy.act(view)


@pytest.mark.parametrize(
    "name, opponent, expected",
    [
        ("AlwaysCooperate", "CDU", "CCCC"),
        ("AlwaysDefect", "CDU", "DDDD"),
        ("AlwaysUnbothered", "CDU", "UUUU"),
        ("TitForTat", "CDUC", "CCDUC"),
        ("WalkAway", "CCDCC", "CCCUUU"),
        ("WalkAway", "CUCC", "CCUUU"),
        ("RetaliateThenWithdraw", "CDCCD", "CCDUUU"),
        ("RetaliateThenWithdraw", "DDDD", "CDUUU"),
        ("RetaliateThenWithdraw", "UUCC", "CCUUU"),
        ("RetaliateThenWithdraw", "UCUCC", "CCCCCC"),  # single U's are tolerated
        ("RetaliateThenWithdraw", "UDCC", "CCDUU"),
        # CoolingOff: k = 3 rounds of U, moves during the break ignored
        ("CoolingOff", "CUUC", "CCCCC"),
        ("CoolingOff", "DCCCCC", "CUUUCCC"),
        ("CoolingOff", "DDDDCC", "CUUUCCC"),
        ("CoolingOff", "DDDDDDDDD", "CUUUCUUUCU"),
    ],
)
def test_moves(name, opponent, expected):
    assert moves(name, opponent) == expected


def test_cooling_off_uses_k():
    assert moves("CoolingOff", "DDDD", cfg=get_config(cooling_off_k=1)) == "CUCUC"


def test_opportunist_depends_on_opponent_archetype():
    for own in (C_TYPE, LW_TYPE):
        assert moves("ArchetypeOpportunist", "CDUC", own=own, opp=C_TYPE) == "CCDUC"
        assert moves("ArchetypeOpportunist", "CDUC", own=own, opp=LW_TYPE) == "UUUUU"


def trial(scores, own=C_TYPE, **overrides):
    return moves("TeamTrial", "C" * len(scores), scores, own=own, cfg=get_config(**overrides))


def test_team_trial_cooperates_for_m_rounds_whatever_happens():
    assert trial([0, 0, 0, 0]) == "CCCCC"
    assert trial([0, 0, 0, 0, 0]) == "CCCCCU"


def test_team_trial_threshold_is_strict_and_per_archetype():
    assert trial([2.5] * 5)[-1] == "U"  # equal to x is not enough
    assert trial([3, 3, 3, 2, 2])[-1] == "C"  # 2.6 > 2.5
    assert trial([4] * 5, own=LW_TYPE)[-1] == "U"
    assert trial([4, 4, 4, 4, 5], own=LW_TYPE)[-1] == "C"
    assert trial([3] * 5, own=LW_TYPE)[-1] == "U"


def test_team_trial_rechecks_last_m_only():
    # Mean of all 10 scores is 3, but the last five average 2
    assert trial([4] * 5 + [2] * 5) == "CCCCCCCCCU"  + "U"


def test_team_trial_exit_is_permanent():
    assert trial([0] * 5 + [6] * 8) == "C" * 5 + "U" * 9


def test_team_trial_uses_m_and_configured_solo_score():
    assert trial([0, 0], team_trial_m=2) == "CCU"
    payoffs = replace(CFG.payoffs, x=1.0)
    assert trial([2] * 5, payoffs=payoffs)[-1] == "C"
