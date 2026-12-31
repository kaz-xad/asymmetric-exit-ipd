"""Drives the lab page headlessly. Small runs are used to keep it quick."""

from dataclasses import fields

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from config import PRESETS, SHARE_MODES, PayoffConfig, get_config
from views import lab as app

SMALL = {"n_rounds": 20, "repeats": 1, "generations": 10}


@pytest.fixture
def ui():
    at = AppTest.from_file("../views/lab.py", default_timeout=60)
    for name, value in SMALL.items():
        at.session_state[name] = value
    return check(at.run())


def check(at):
    assert not at.exception, at.exception
    return at


def click(at, label):
    return check(next(b for b in at.button if b.label == label).click().run())


def shown(at):
    return at.session_state["results"].cfg


def test_every_payoff_field_has_a_control():
    controls = {n for group in app.PAYOFF_GROUPS.values() for n in group} | set(app.DRAW_LABELS)
    assert controls == {f.name for f in fields(PayoffConfig)}


def test_first_load_matches_command_line_config(ui):
    assert shown(ui) == get_config(**SMALL)
    assert shown(ui).fingerprint() == get_config(**SMALL).fingerprint()
    assert not ui.warning and not ui.error


@pytest.mark.parametrize("preset", PRESETS)
def test_presets(ui, preset):
    check(ui.selectbox(key="preset").select(preset).run())
    click(ui, "Run simulation")
    assert shown(ui).fingerprint() == get_config(preset, **SMALL).fingerprint()


@pytest.mark.parametrize("name", [n for g in app.PAYOFF_GROUPS.values() for n in g])
def test_each_payoff_reaches_the_simulation(ui, name):
    check(ui.number_input(key=f"default-0-{name}").set_value(1.25).run())
    assert len(ui.warning) == 1  # old results are flagged until rerun
    click(ui, "Run simulation")
    assert getattr(shown(ui).payoffs, name) == 1.25
    assert shown(ui).preset == "default_edited"
    assert not ui.warning


def test_reset_restores_preset(ui):
    check(ui.number_input(key="default-0-x").set_value(9.0).run())
    click(ui, "Reset payoffs to preset")
    assert ui.number_input(key="default-1-x").value == 2.5


def test_draw_mode(ui):
    check(ui.radio(key="draw_mode").set_value("shared").run())
    click(ui, "Run simulation")
    assert shown(ui).draw_mode == "shared"


def test_split_switch_changes_final_shares(ui):
    tables = {}
    for mode in SHARE_MODES:
        check(ui.radio(key="split").set_value(mode).run())
        tables[mode] = ui.main.dataframe[-1].value
    lone_wolves = {m: t["Mixed: Lone Wolf"].sum() for m, t in tables.items()}
    assert lone_wolves["held"] == pytest.approx(50)
    assert lone_wolves["free"] > 55


def test_mode_a_environment_and_metric(ui):
    for env, rows in {"100% Collaborators": 9, "100% Lone Wolves": 9, "50/50 Mixed": 18}.items():
        check(ui.radio(key="env_a").set_value(env).run())
        assert len(ui.main.dataframe[0].value) == rows
    check(ui.radio(key="metric").set_value("Total pair efficiency").run())


def test_strategy_filter_can_be_emptied(ui):
    check(ui.multiselect(key="strategies").set_value([]).run())


def test_unrunnable_settings_show_an_error(ui):
    check(ui.number_input(key="jitter").set_value(20).run())
    assert len(ui.error) == 1
    check(ui.number_input(key="jitter").set_value(5).run())
    check(ui.number_input(key="default-0-mutual_defect").set_value(-5.0).run())
    click(ui, "Run simulation")
    assert "non-negative" in ui.error[0].value


def table(values, weights):
    return pd.DataFrame({"Value": values, "Weight %": weights}, dtype=float)


def test_draw_tables():
    dist = app.draws_from_table(table([2, 3.5, None], [40, 60, None]))
    assert (dist.values, dist.weights) == ((2, 3.5), (40, 60))
    for bad in (table([2, 3], [40, 50]), table([2, None], [40, 60]), table([], [])):
        with pytest.raises(ValueError):
            app.draws_from_table(bad)
