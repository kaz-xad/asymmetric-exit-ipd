"""Drives the entry point and the story page headlessly."""

import pytest
from streamlit.testing.v1 import AppTest

from config import C_TYPE, LW_TYPE
from views import lab, story


@pytest.fixture
def ui(monkeypatch):
    monkeypatch.setattr(story, "FRAME_SECONDS", 0)
    return check(AppTest.from_file("../app.py", default_timeout=60).run())


def check(at):
    assert not at.exception, at.exception
    assert not at.warning and not at.error
    return at


def click(at, label):
    return check(next(b for b in at.button if b.label == label).click().run())


def test_story_is_the_first_page(ui):
    assert ui.title[0].value == "What if you could just walk away?"


def test_play_rounds_then_restart(ui):
    for label in ("Cooperate (C)", "Defect (D)", "Exit (U)", "Cooperate (C)"):
        click(ui, label)
    rounds = ui.session_state["match"].rounds
    assert "".join(r.my_move for r in rounds) == "CDUC"
    assert "".join(r.their_move for r in rounds) == "CCDU"  # TitForTat
    assert ui.metric[0].value == f"{sum(r.my_score for r in rounds) / 4:.2f}"
    click(ui, "Start a new match")
    assert ui.session_state["match"].rounds == [] and ui.session_state["match"].number == 1


def test_changing_setup_starts_a_matching_new_match(ui):
    click(ui, "Cooperate (C)")
    check(ui.selectbox(key="arena_me").select(LW_TYPE).run())
    check(ui.selectbox(key="arena_strategy").select("AlwaysDefect").run())
    check(ui.selectbox(key="arena_preset").select("no_focus_penalty").run())
    match = ui.session_state["match"]
    assert match.rounds == [] and match.my_archetype == LW_TYPE
    assert match.opponent.strategy == "AlwaysDefect" and match.cfg.preset == "no_focus_penalty"


def test_ring_buttons(ui):
    start = list(ui.session_state["ring"].agents)
    click(ui, "Step 1 Generation")
    assert ui.session_state["ring"].generation == 1
    click(ui, "Run 10 Steps")
    assert ui.session_state["ring"].generation == 11
    assert ui.session_state["ring"].agents != start
    click(ui, "Reset")
    assert ui.session_state["ring"].generation == 0
    assert ui.session_state["ring"].agents == start


def test_ring_settings_reset_the_ring(ui):
    click(ui, "Step 1 Generation")
    click(ui, "100% Lone Wolves")
    check(ui.slider(key="ring_replaced").set_value(2).run())
    ring = ui.session_state["ring"]
    assert ring.generation == 0 and ring.replaced_per_step == 2
    assert {a.archetype for a in ring.agents} == {LW_TYPE}


def test_kept_keys_do_not_clash():
    assert not set(story.KEEP_KEYS) & set(lab.KEEP_KEYS)


def test_ring_mix_slider_and_quick_buttons(ui):
    def collaborators():
        return [a.archetype for a in ui.session_state["ring"].agents].count(C_TYPE)

    assert ui.slider(key="ring_mix").value == 70 and collaborators() == 17
    assert any("17 Collaborators and 7 Lone Wolves" in c.value for c in ui.caption)
    check(ui.slider(key="ring_mix").set_value(25).run())
    assert collaborators() == 6
    for label, expected in {
        "100% Collaborators": 24, "70/30 Realistic Mix": 17, "50/50 Equal Mix": 12,
        "100% Lone Wolves": 0,
    }.items():
        click(ui, label)
        assert collaborators() == expected
