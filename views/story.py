"""Page 1: the story, a playable match and the population ring."""

from __future__ import annotations

import inspect
import time

import pandas as pd
import streamlit as st

from config import ARCHETYPES, C_TYPE, LW_TYPE, PRESETS, C, D, U, get_config
from live import LiveMatch, Ring, explain
from simulate import Entrant
from strategies import STRATEGIES
from views.mix import DEFAULT_PERCENT, mix_control
from visuals import (
    ACTION_NAMES, ARCHETYPE_NAMES, census, duel, moves_strip, ring_key, ring_picture,
)

DEFAULTS = {
    "arena_me": C_TYPE,
    "arena_them": C_TYPE,
    "arena_strategy": "TitForTat",
    "arena_preset": "default",
    "ring_mix": DEFAULT_PERCENT,
    "ring_preset": "default",
    "ring_replaced": 4,
    "ring_rounds": 50,
    "ring_seed": get_config().master_seed,
}
KEEP_KEYS = tuple(DEFAULTS)
RING_SIZE = 24
FRAME_SECONDS = 0.45


def intro() -> None:
    pay = get_config().payoffs
    c, lw = pay.solo(C_TYPE), pay.solo(LW_TYPE)
    st.title("What if you could just walk away?")
    st.markdown(
        "In the classic Prisoner's Dilemma, two players must deal with each other: cooperate or "
        "defect. Here there is a third choice, **exit**. And the players differ: "
        "**Collaborators** usually do better in a team, while **Lone Wolves** are strong alone."
    )
    left, right = st.columns(2)
    left.markdown(
        "**If you both stay**, you share a job, and each side's output is a roll of the dice.\n"
        "- Both cooperate: each keeps their own roll.\n"
        f"- One defects: they take both rolls, minus {pay.theft_cost:g}. "
        f"The other gets {pay.sucker:g}.\n"
        f"- Both defect: {pay.mutual_defect:g} each."
    )
    right.markdown(
        "**If anyone exits**, you both work alone, and what you *meant* to do costs you focus.\n\n"
        "| You meant to | Collaborator | Lone Wolf |\n|---|---|---|\n"
        f"| Exit | {c[U]:g} | {lw[U]:g} |\n"
        f"| Cooperate | {c[C]:g} | {lw[C]:g} |\n"
        f"| Defect | {c[D]:g} | {lw[D]:g} |"
    )


# ---------------------------------------------------------------- playable match


def new_match(number: int) -> None:
    s = st.session_state
    s.match = LiveMatch(
        s.arena_me, Entrant(s.arena_strategy, s.arena_them), get_config(s.arena_preset), number
    )


def next_match() -> None:
    new_match(st.session_state.match.number + 1)


def play(move: str) -> None:
    st.session_state.match.play(move)


def match_setup() -> None:
    """Any change here starts a new match."""
    restart = {"on_change": new_match, "args": (0,)}
    me, them, strategy, preset = st.columns([1, 1, 1.3, 1])
    me.selectbox("You are a", ARCHETYPES, format_func=ARCHETYPE_NAMES.get, key="arena_me", **restart)
    strategy.selectbox("Opponent's strategy", list(STRATEGIES), key="arena_strategy", **restart)
    them.selectbox(
        "Opponent is a", ARCHETYPES, format_func=ARCHETYPE_NAMES.get, key="arena_them", **restart
    )
    preset.selectbox("Payoffs", list(PRESETS), key="arena_preset", **restart)
    st.caption(inspect.getdoc(STRATEGIES[st.session_state.arena_strategy]) or "")


@st.fragment
def arena() -> None:
    st.header("1. Play a match")
    with st.container(border=True, key="card_play"):
        match_setup()
        if "match" not in st.session_state:
            new_match(0)
        match: LiveMatch = st.session_state.match
        last = match.rounds[-1] if match.rounds else None
        st.html(duel(match.my_archetype, match.opponent.archetype, match.opponent.strategy, last))
        if last:
            headline, detail = explain(last, match.cfg)
            st.markdown(f"**Round {len(match.rounds)}: {headline}.** {detail}")
        else:
            st.markdown("You choose at the same time. Neither side knows when the match will end.")
        for column, move in zip(st.columns(3), (C, D, U)):
            column.button(
                f"{ACTION_NAMES[move]} ({move})", key=f"move_{move}", on_click=play, args=(move,),
                width="stretch",
            )
        if match.rounds:
            mine, theirs = match.averages
            solo = match.cfg.payoffs.solo(match.my_archetype)[U]
            a, b, c = st.columns(3)
            a.metric("Your average per round", f"{mine:.2f}", f"{mine - solo:+.2f} vs always exiting")
            b.metric("Their average per round", f"{theirs:.2f}")
            c.metric("Total points, you : them",
                     f"{sum(r.my_score for r in match.rounds):g} : "
                     f"{sum(r.their_score for r in match.rounds):g}")
            st.html(moves_strip(match.rounds))
            with st.expander("Every round and its rolls"):
                st.dataframe(round_table(match), hide_index=True, width="stretch")
                st.caption("Rolls count only when both stay and at least one cooperates.")
        st.button("Start a new match", on_click=next_match)
        st.caption(
            f"Match {match.number + 1}, seed {match.cfg.master_seed}. "
            "The same match number always brings the same rolls."
        )


def round_table(match: LiveMatch) -> pd.DataFrame:
    return pd.DataFrame({
        "Round": range(1, len(match.rounds) + 1),
        "You": [ACTION_NAMES[r.my_move] for r in match.rounds],
        "Them": [ACTION_NAMES[r.their_move] for r in match.rounds],
        "Your roll": [r.my_draw for r in match.rounds],
        "Their roll": [r.their_draw for r in match.rounds],
        "Your score": [r.my_score for r in match.rounds],
        "Their score": [r.their_score for r in match.rounds],
    }).iloc[::-1]


# ---------------------------------------------------------------- population ring


def new_ring() -> None:
    s = st.session_state
    cfg = get_config(
        s.ring_preset, master_seed=int(s.ring_seed), n_rounds=int(s.ring_rounds),
        p_collab=s.ring_mix / 100,
    )
    s.ring = Ring(cfg, RING_SIZE, int(s.ring_replaced))


def ring_setup() -> None:
    """Any change here resets the ring."""
    restart = {"on_change": new_ring}
    mix_control("ring_mix", 4, new_ring)
    with st.expander("More settings"):
        a, b, c, d = st.columns(4)
        a.selectbox("Payoffs", list(PRESETS), key="ring_preset", **restart)
        b.slider("Replaced per generation", 1, 8, key="ring_replaced", **restart)
        c.slider("Rounds per match", 10, 200, step=10, key="ring_rounds", **restart)
        d.number_input("Seed", min_value=0, step=1, key="ring_seed", **restart)


def changes(ring: Ring) -> str:
    """One sentence on who was replaced in the latest generation."""
    if ring.last is None:
        return "Nobody has played yet. Press **Step 1 Generation**."

    def tally(agents) -> str:
        names = [f"{a.strategy} ({ARCHETYPE_NAMES[a.archetype]})" for a in agents]
        return ", ".join(f"{names.count(n)} {n}" for n in dict.fromkeys(names))

    pairs = ring.last.replaced.values()
    return f"**Out:** {tally(old for old, _ in pairs)}  \n**In:** {tally(new for _, new in pairs)}"


def draw_ring(slot, ring: Ring) -> None:
    with slot.container():
        picture, people = st.columns([3, 2], vertical_alignment="center")
        picture.html(ring_picture(ring))
        picture.html(ring_key())
        people.html(census(ring))
        people.markdown(changes(ring))


@st.fragment
def population() -> None:
    st.header("2. Now put everyone in a ring")
    st.markdown(
        f"{RING_SIZE} agents each play everyone else. Then the lowest scorers are replaced by "
        "copies of the highest scorers, and it starts again. Who is left in the end?"
    )
    with st.container(border=True, key="card_ring"):
        ring_setup()
        if "ring" not in st.session_state:
            new_ring()
        one, ten, reset = st.columns(3)
        step_one = one.button("Step 1 Generation", type="primary", width="stretch")
        step_ten = ten.button("Run 10 Steps", width="stretch")
        reset.button("Reset", on_click=new_ring, width="stretch")
        ring: Ring = st.session_state.ring
        st.caption(
            f"Starts with {ring.start_collab} Collaborators and "
            f"{RING_SIZE - ring.start_collab} Lone Wolves."
        )
        slot = st.empty()
        steps = 10 if step_ten else int(step_one)
        for i in range(steps):
            ring.step()
            draw_ring(slot, ring)
            if i < steps - 1:
                time.sleep(FRAME_SECONDS)
        if not steps:
            draw_ring(slot, ring)
        st.caption(
            "Lines show the matches that decided the latest generation; outlined agents are new. "
            "Hover over an agent for details."
        )
    st.markdown(
        "This ring is small, so luck matters, and only the top and bottom scorers change. The "
        "**lab** page runs the full tournament and a smooth version of evolution in which every "
        "strategy grows or shrinks in proportion to its score."
    )


def main() -> None:
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)
    intro()
    arena()
    population()


if __name__ == "__main__":
    main()
