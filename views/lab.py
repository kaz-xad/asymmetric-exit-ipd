"""Page 2: the full tournament and evolutionary lab."""

from __future__ import annotations

from dataclasses import replace

import altair as alt
import pandas as pd
import streamlit as st

from config import (
    C_TYPE, DRAW_MODES, LW_TYPE, PRESETS, SHARE_MODES, DrawDist, PayoffConfig, SimConfig,
)
from report import save_report, stamp, strategy_shares, summary_rows
from simulate import (
    ENVIRONMENTS, MIXED, Results, Tournament, analyse, env_label, run_matches,
)
from strategies import STRATEGIES
from views.mix import mix_control
from visuals import ARCHETYPE_NAMES as SHORT, SERIES

PAYOFF_GROUPS = {
    "Collaborator solo values": {
        "x": "x: pure solo (played U)",
        "c_coop_solo": "Cooperated, partner exited",
        "y": "y: defected, partner exited",
    },
    "Lone Wolf solo values": {
        "lw_pure_solo": "Pure solo (played U)",
        "lw_coop_solo": "Cooperated, partner exited",
        "lw_defect_solo": "Defected, partner exited",
    },
    "Defection": {
        "mutual_defect": "mutual_defect: each, when both defect",
        "sucker": "Cooperated against a defector",
        "theft_cost": "Subtracted from the defector's haul",
    },
}
DRAW_LABELS = {
    "lw_draw_vs_c": "Lone Wolf z, partner Collaborator",
    "lw_draw_vs_lw": "Lone Wolf z, partner Lone Wolf",
    "c_draw_vs_c": "Collaborator t, partner Collaborator",
    "c_draw_vs_lw": "Collaborator t, partner Lone Wolf",
}
SIM_FIELDS = {  # label, minimum
    "master_seed": ("Master seed", 0),
    "n_rounds": ("Rounds per match (N)", 1),
    "jitter": ("Match length jitter", 0),
    "repeats": ("Repeats per matchup (R)", 1),
    "generations": ("Generations (G)", 0),
    "team_trial_m": ("TeamTrial m", 1),
    "cooling_off_k": ("CoolingOff k", 1),
}
SPLIT_LABELS = {"free": "Evolves freely from {}", "held": "Held at {}"}
# Widget values app.py keeps alive while another page is open
KEEP_KEYS = ("preset", "mix", "draw_mode", "env_a", "metric", "split", "strategies", *SIM_FIELDS)


# ---------------------------------------------------------------- settings


def draws_from_table(table: pd.DataFrame) -> DrawDist:
    """Turn an edited value/weight table into a distribution; ValueError if invalid."""
    table = table.dropna(how="all")
    if table.empty or table.isna().any(axis=None):
        raise ValueError("every row needs both a value and a weight")

    def numbers(column: str) -> tuple:
        # Whole numbers become ints, as in config.py, so an unedited preset gets the
        # same config fingerprint here as on the command line.
        return tuple(int(v) if float(v).is_integer() else float(v) for v in table[column])

    return DrawDist(numbers("Value"), numbers("Weight %"))


def payoff_inputs(preset: str) -> PayoffConfig | None:
    """Payoff widgets, prefilled from the preset. None if a draw table is invalid."""
    # The key holds the preset and a reset counter, so changing either refills the widgets
    prefix = f"{preset}-{st.session_state.setdefault('resets', 0)}"
    if f"{prefix}-x" not in st.session_state:
        # The widgets are new. If the user is only back from another page, start from
        # the values they left here; otherwise start from the preset.
        saved_prefix, saved = st.session_state.get("saved_payoffs", (None, None))
        st.session_state.base_payoffs = saved if saved_prefix == prefix else PRESETS[preset]
    base = st.session_state.base_payoffs
    values: dict = {}
    for group, items in PAYOFF_GROUPS.items():
        with st.expander(group, expanded=True):
            for name, label in items.items():
                values[name] = st.number_input(
                    label, value=float(getattr(base, name)), step=0.1, format="%.2f",
                    key=f"{prefix}-{name}",
                )
    valid = True
    with st.expander("Collaboration draws"):
        st.caption("Weights in each table must sum to 100. Rows can be added or removed.")
        for name, label in DRAW_LABELS.items():
            st.markdown(f"**{label}**")
            dist = getattr(base, name)
            table = pd.DataFrame({"Value": dist.values, "Weight %": dist.weights}, dtype=float)
            edited = st.data_editor(
                table, key=f"{prefix}-{name}", num_rows="dynamic", hide_index=True,
                width="stretch",
            )
            try:
                values[name] = draws_from_table(edited)
                st.caption(f"Average {values[name].mean:.2f}")
            except ValueError as error:
                valid = False
                st.error(str(error))
    if not valid:
        return None
    payoffs = PayoffConfig(**values)
    st.session_state.saved_payoffs = (prefix, payoffs)
    return payoffs


def settings() -> SimConfig | None:
    """Sidebar controls -> config, or None while something is invalid."""
    preset = st.selectbox("Preset", list(PRESETS), key="preset")
    if st.button("Reset payoffs to preset", width="stretch"):
        st.session_state.resets = st.session_state.get("resets", 0) + 1
    st.markdown("**Mixed population**")
    p_collab = mix_control("mix", 1)
    draw_mode = st.radio(
        "Draw mode", DRAW_MODES, key="draw_mode", horizontal=True,
        help="separate: independent luck. shared: one random quantile per round for both players.",
    )
    payoffs = payoff_inputs(preset)
    defaults = SimConfig()
    sim = {}
    with st.expander("Simulation settings"):
        for name, (label, minimum) in SIM_FIELDS.items():
            st.session_state.setdefault(name, getattr(defaults, name))
            sim[name] = int(st.number_input(label, min_value=minimum, step=1, key=name))
    if payoffs is None:
        st.error("Fix the collaboration draws above before running.")
        return None
    name = preset if payoffs == PRESETS[preset] else f"{preset}_edited"
    try:
        return SimConfig(
            preset=name, payoffs=payoffs, draw_mode=draw_mode, p_collab=p_collab, **sim
        )
    except ValueError as error:
        st.error(str(error))
        return None


def matches_only(cfg: SimConfig) -> SimConfig:
    """The config with everything that does not affect the matches set to its default."""
    default = SimConfig()
    return replace(cfg, p_collab=default.p_collab, generations=default.generations)


@st.cache_data(max_entries=20, show_spinner="Playing the tournament...")
def cached_matches(fingerprint: str, _cfg: SimConfig) -> Tournament:
    return run_matches(_cfg)


def run(cfg: SimConfig) -> Results:
    matches = matches_only(cfg)
    return analyse(cfg, cached_matches(matches.fingerprint(), matches))


# ---------------------------------------------------------------- Mode A


def score_table(results: Results, env: str) -> pd.DataFrame:
    rows = summary_rows(results, env)
    return pd.DataFrame({
        "Strategy": [r["strategy"] for r in rows],
        "Archetype": [SHORT[r["archetype"]] for r in rows],
        "Avg score per round": [r["avg_score"] for r in rows],
        "Total pair efficiency": [r["pair_efficiency"] for r in rows],
    })


def matchup_chart(results: Results, env: str, metric: str) -> alt.Chart:
    t = results.tournaments[env]
    names = [f"{e.strategy} ({SHORT[e.archetype]})" for e in t.entrants]
    grid = t.matrix if metric == "Avg score per round" else t.efficiency_matrix
    data = pd.DataFrame(
        [(a, b, grid[i, j]) for i, a in enumerate(names) for j, b in enumerate(names)],
        columns=["Player", "Opponent", metric],
    )
    return (
        alt.Chart(data)
        .mark_rect()
        .encode(
            x=alt.X(
                "Opponent:N", sort=names,
                axis=alt.Axis(labelAngle=-45, labelLimit=260, labelOverlap=False),
            ),
            y=alt.Y("Player:N", sort=names, axis=alt.Axis(labelLimit=260)),
            color=alt.Color(f"{metric}:Q", scale=alt.Scale(range=["#DBEAFE", "#1E3A8A"])),
            tooltip=["Player", "Opponent", alt.Tooltip(f"{metric}:Q", format=".3f")],
        )
        .properties(height=26 * len(names) + 190)
    )


def show_mode_a(results: Results) -> None:
    env = st.radio(
        "Environment", list(ENVIRONMENTS), horizontal=True, key="env_a",
        format_func=lambda name: env_label(name, results.cfg),
    )
    st.dataframe(
        score_table(results, env).style.format(precision=3), hide_index=True, width="stretch",
        height="content",
    )
    st.caption(
        "Opponents count by their share of the population; strategies within an archetype are "
        "equally common. Pair efficiency is the sum of both players' averages. "
        f"Population mean: {results.tournaments[env].mean_efficiency:.3f}."
    )
    st.subheader("Matchups")
    metric = st.radio(
        "Show", ["Avg score per round", "Total pair efficiency"], horizontal=True, key="metric"
    )
    st.altair_chart(matchup_chart(results, env, metric), width="stretch")


# ---------------------------------------------------------------- Mode B


def share_lines(series: dict[str, dict], strategies: list[str]) -> alt.FacetChart:
    """One panel per strategy, one line per series."""
    data = pd.DataFrame(
        [
            (strategy, label, generation, share)
            for label, by_strategy in series.items()
            for strategy in strategies
            for generation, share in enumerate(by_strategy[strategy].tolist())
        ],
        columns=["Strategy", "Group", "Generation", "Share"],
    )
    base = alt.Chart().encode(
        x=alt.X("Generation:Q", axis=alt.Axis(tickCount=5)),
        y=alt.Y("Share:Q", title="Population share", axis=alt.Axis(format="%", tickCount=5)),
        color=alt.Color(
            "Group:N", title=None, legend=alt.Legend(orient="top", labelLimit=300),
            scale=alt.Scale(domain=list(series), range=list(SERIES[: len(series)])),
        ),
        tooltip=["Strategy", "Group", "Generation", alt.Tooltip("Share:Q", format=".1%")],
    )
    # Invisible points give the thin lines an easy hover target
    layers = alt.layer(
        base.mark_line(strokeWidth=2), base.mark_circle(size=90, opacity=0), data=data
    )
    return layers.properties(width=250, height=150).facet(
        facet=alt.Facet("Strategy:N", sort=strategies, title=None), columns=3
    )


def final_share_table(results: Results, mode: str) -> pd.DataFrame:
    columns = {
        "100% Collaborators": ("100% Collaborators", C_TYPE),
        "100% Lone Wolves": ("100% Lone Wolves", LW_TYPE),
        "Mixed: Collaborator": (MIXED, C_TYPE),
        "Mixed: Lone Wolf": (MIXED, LW_TYPE),
    }
    table = {
        label: {s: 100 * h[-1] for s, h in strategy_shares(results, mode, env, (a,)).items()}
        for label, (env, a) in columns.items()
    }
    return pd.DataFrame(table).rename_axis("Strategy")


def show_mode_b(results: Results) -> None:
    mode = st.radio(
        "Collaborator / Lone Wolf split in the mixed environment", SHARE_MODES,
        format_func=lambda m: SPLIT_LABELS[m].format(results.cfg.mix_label), horizontal=True,
        key="split",
        help="Held: strategies compete only within their own archetype, whose total share stays "
        "the same.",
    )
    st.session_state.setdefault("strategies", list(STRATEGIES))
    chosen = st.multiselect("Strategies", list(STRATEGIES), key="strategies")
    if chosen:
        st.subheader("Survival in the three environments")
        by_env = {
            env_label(env, results.cfg): strategy_shares(results, mode, env, archs)
            for env, archs in ENVIRONMENTS.items()
        }
        st.altair_chart(share_lines(by_env, chosen), width="content")
        st.subheader(f"{env_label(MIXED, results.cfg)}, by archetype")
        by_archetype = {
            SHORT[a]: strategy_shares(results, mode, MIXED, (a,)) for a in (C_TYPE, LW_TYPE)
        }
        st.altair_chart(share_lines(by_archetype, chosen), width="content")
    st.subheader(f"Population share after {results.cfg.generations} generations (%)")
    st.dataframe(final_share_table(results, mode).style.format(precision=1), width="stretch")


# ---------------------------------------------------------------- page


def main() -> None:
    st.title("Tournament and evolutionary lab")
    with st.sidebar:
        run_clicked = st.button("Run simulation", type="primary", width="stretch")
        cfg = settings()

    shown = st.session_state.results.cfg if "results" in st.session_state else None
    # A new mix or number of generations needs no new matches, so it applies at once
    instant = cfg and shown and matches_only(cfg) == matches_only(shown)
    if cfg and (run_clicked or shown is None or instant):
        try:
            st.session_state.results = run(cfg)
        except ValueError as error:
            st.error(f"This configuration cannot be run: {error}")
    results = st.session_state.get("results")
    if results is None:
        return
    if cfg != results.cfg:
        st.warning("Settings have changed. Press **Run simulation** to update the results.")
    st.caption(f"Showing: {stamp(results)}")
    tab_a, tab_b = st.tabs(["Mode A: Tournament", "Mode B: Evolution"])
    with tab_a:
        show_mode_a(results)
    with tab_b:
        show_mode_b(results)
    if st.button("Save tables, charts and config to results/"):
        folder, _ = save_report(results)
        st.success(f"Saved to {folder}/")


if __name__ == "__main__":
    main()
