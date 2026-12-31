import base64
import re
import xml.etree.ElementTree as ET
from dataclasses import replace

import numpy as np
import pytest

from config import ACTIONS, C_TYPE, LW_TYPE, get_config
from live import (
    APART, CONFLICT, TOGETHER, LiveMatch, Ring, Round, collaborators, explain, feeling, pair_mood, starting_agents,
)
from payoffs import round_payoffs
from simulate import Entrant
from strategies import STRATEGIES
from visuals import FACE_TINTS, HATS, census, code, duel, face, moves_strip, ring_key, ring_picture

CFG = get_config()
QUICK = get_config(n_rounds=12, jitter=2)


def play(strategy, moves, mine=C_TYPE, theirs=C_TYPE, number=0):
    match = LiveMatch(mine, Entrant(strategy, theirs), CFG, number)
    for move in moves:
        match.play(move)
    return match


# ------------------------------------------------------------ playable match


@pytest.mark.parametrize(
    "strategy, moves, replies",
    [
        ("TitForTat", "DUCC", "CDUC"),
        ("WalkAway", "CUCC", "CCUU"),
        ("RetaliateThenWithdraw", "DCCC", "CDUU"),
        ("CoolingOff", "DDDDCC", "CUUUCC"),
    ],
)
def test_opponent_follows_its_strategy(strategy, moves, replies):
    assert "".join(r.their_move for r in play(strategy, moves).rounds) == replies


def test_opponent_sees_the_right_archetypes():
    for theirs in (C_TYPE, LW_TYPE):
        assert play("ArchetypeOpportunist", "C", LW_TYPE, theirs).rounds[0].their_move == "U"
        assert play("ArchetypeOpportunist", "C", C_TYPE, theirs).rounds[0].their_move == "C"
    # An exiting partner leaves a cooperating Collaborator on 2: below solo, so it quits
    assert play("TeamTrial", "UUUUUU").rounds[-1].their_move == "U"


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("mine", (C_TYPE, LW_TYPE))
@pytest.mark.parametrize("theirs", (C_TYPE, LW_TYPE))
def test_scores_follow_the_payoff_tables(strategy, mine, theirs):
    match = play(strategy, "CDUCCDDUUC", mine, theirs)
    for r in match.rounds:
        assert (r.my_score, r.their_score) == round_payoffs(
            r.my_move, r.their_move, mine, theirs, r.my_draw, r.their_draw, CFG.payoffs
        )
        assert r.my_draw in CFG.payoffs.draw_dist(mine, theirs).values
        assert r.their_draw in CFG.payoffs.draw_dist(theirs, mine).values
    assert match.averages[0] == pytest.approx(np.mean([r.my_score for r in match.rounds]))


def test_match_luck_is_reproducible_and_ignores_moves():
    def luck(match):
        return [(r.my_draw, r.their_draw) for r in match.rounds]

    assert luck(play("TitForTat", "C" * 20)) == luck(play("AlwaysDefect", "CDU" * 6 + "CC"))
    assert luck(play("TitForTat", "C" * 20)) != luck(play("TitForTat", "C" * 20, number=1))


def test_bad_move_rejected_and_empty_match():
    match = play("TitForTat", "")
    assert match.averages == (0, 0)
    with pytest.raises(ValueError):
        match.play("X")
    assert match.rounds == []


@pytest.mark.parametrize(
    "moves, scores, headline, detail",
    [
        ("CC", (3, 5), "You worked together", "You rolled 3, they rolled 5"),
        ("DC", (7, 0), "You took everything", "You got 3 + 5 - 1 = 7. They got 0."),
        ("CD", (0, 7), "They took everything", "They got 3 + 5 - 1 = 7. You got 0."),
        ("DD", (1, 1), "You both defected", "1 each"),
        ("UC", (2.5, 3), "You exited", "You: full focus, 2.5. Them: mild distraction, 3."),
        ("DU", (1.5, 4), "They exited", "You: heavy distraction, 1.5. Them: full focus, 4."),
        ("UU", (2.5, 4), "You both exited", "No output was rolled"),
    ],
)
def test_explanations(moves, scores, headline, detail):
    title, body = explain(Round(*moves, 3, 5, *scores), CFG)
    assert headline in title and detail in body


@pytest.mark.parametrize("moves, mine, theirs", [
    ("CC", "happy", "happy"),
    ("DC", "smug", "shocked"),
    ("CD", "shocked", "smug"),
    ("DD", "angry", "angry"),
    ("UC", "cool", "disappointed"),
    ("CU", "disappointed", "cool"),
    ("UD", "cool", "annoyed"),
    ("DU", "annoyed", "cool"),
    ("UU", "cool", "cool"),
])
def test_faces_react_to_the_round(moves, mine, theirs):
    a, b = moves
    assert (feeling(a, b), feeling(b, a)) == (mine, theirs)
    html = duel(C_TYPE, LW_TYPE, "TitForTat", Round(a, b, 3, 5, 1, 1))
    assert f"You look {mine}; TitForTat looks {theirs}" in html
    drawn = base64.b64decode(re.search(r"base64,([^\"]+)", html)[1]).decode()
    assert face(mine, FACE_TINTS[C_TYPE]) in drawn and face(theirs, FACE_TINTS[LW_TYPE]) in drawn


def test_every_face_is_different():
    faces = {face(f, "#fff") for f in (
        "neutral", "happy", "smug", "shocked", "angry", "cool", "disappointed", "annoyed")}
    assert len(faces) == 8


# ------------------------------------------------------------ ring


def test_pair_mood():
    assert pair_mood("CCCU", "CCCC") == TOGETHER
    assert pair_mood("CDDU", "DDCC") == CONFLICT
    assert pair_mood("CUUD", "CCDU") == APART


def test_starting_population_is_even():
    agents = starting_agents(17, list(STRATEGIES), 24, np.random.default_rng(0))
    assert [a.archetype for a in agents].count(C_TYPE) == 17
    per_strategy = [[a.strategy for a in agents].count(s) for s in STRATEGIES]
    assert sum(per_strategy) == 24 and set(per_strategy) == {2, 3}


@pytest.mark.parametrize("p, expected", [
    (0, 0), (0.05, 1), (0.3, 7), (0.5, 12), (0.7, 17), (0.95, 23), (1, 24),
])
def test_ring_follows_p_collab(p, expected):
    ring = Ring(get_config(p_collab=p))
    assert ring.start_collab == collaborators(p, 24) == expected
    assert [a.archetype for a in ring.agents].count(C_TYPE) == expected
    assert len(ring.agents) == 24


def test_step_replaces_lowest_with_highest():
    ring = Ring(QUICK)
    before = list(ring.agents)
    step = ring.step()
    assert ring.generation == 1 and len(step.moods) == 24 * 23 / 2
    assert len(step.replaced) == 4
    staying = [s for i, s in enumerate(step.scores) if i not in step.replaced]
    assert max(step.scores[i] for i in step.replaced) <= min(staying)
    top = sorted(range(24), key=lambda i: step.scores[i])[-4:]
    assert sorted(new for _, new in step.replaced.values()) == sorted(before[i] for i in top)
    for i, agent in enumerate(ring.agents):
        assert agent == (step.replaced[i][1] if i in step.replaced else before[i])


def test_ring_is_reproducible_but_luck_changes_each_generation():
    a, b = Ring(QUICK), Ring(QUICK)
    for _ in range(3):
        assert a.step().scores == b.step().scores
    assert a.agents == b.agents
    other = Ring(get_config(n_rounds=12, jitter=2, master_seed=5))
    assert other.agents != Ring(QUICK).agents
    pair = Ring(QUICK, size=2, replaced_per_step=1, strategies=["AlwaysCooperate"])
    assert pair.step().scores != pair.step().scores


def test_defectors_die_out_among_collaborators():
    ring = Ring(replace(QUICK, p_collab=1))
    for _ in range(8):
        ring.step()
    assert sum(ring.counts()["AlwaysDefect"].values()) == 0
    assert sum(sum(by.values()) for by in ring.counts().values()) == 24


def test_ring_validation():
    for bad in ({"size": 1}, {"replaced_per_step": 0}, {"replaced_per_step": 13}):
        with pytest.raises(ValueError):
            Ring(QUICK, **bad)


# ------------------------------------------------------------ drawings


def test_every_strategy_has_a_hat_and_unique_code():
    assert set(HATS) == set(STRATEGIES)
    assert len({code(s) for s in STRATEGIES}) == len(STRATEGIES)


def parse(html):
    """Parse the HTML and every embedded SVG image; returns the images."""
    # Streamlit silently drops inline SVG, so none may appear outside an image
    assert "<svg" not in html
    ET.fromstring(html)
    images = re.findall(r"data:image/svg\+xml;base64,([^\"]+)", html)
    return [ET.fromstring(base64.b64decode(image)) for image in images]


def test_drawings_are_well_formed():
    ring = Ring(QUICK)
    drawings = [ring_picture(ring), census(ring), ring_key(), moves_strip([])]
    ring.step()
    match = play("TitForTat", ACTIONS)
    drawings += [ring_picture(ring), census(ring), moves_strip(match.rounds)]
    drawings += [duel(C_TYPE, LW_TYPE, "TitForTat", r) for r in (None, *match.rounds)]
    for drawing in drawings:
        parse(drawing)
    assert len(parse(ring_picture(ring))) == 1
    assert ring_picture(ring).count("title=") == 24
    assert ring_picture(ring).count("New: replaced") == 4


def test_unknown_strategy_still_draws():
    assert parse(duel(C_TYPE, C_TYPE, "SomethingNew", None))
