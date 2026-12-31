"""The archetype mix control used on both pages."""

from __future__ import annotations

from typing import Callable

import streamlit as st

from config import SimConfig

QUICK_MIXES = {
    "100% Collaborators": 100,
    "70/30 Realistic Mix": 70,
    "50/50 Equal Mix": 50,
    "100% Lone Wolves": 0,
}
DEFAULT_PERCENT = round(100 * SimConfig().p_collab)


def mix_control(key: str, columns: int, on_change: Callable[[], None] | None = None) -> float:
    """Slider plus quick buttons; returns p_collab. State lives under `key`, in percent."""
    st.session_state.setdefault(key, DEFAULT_PERCENT)

    def choose(percent: int) -> None:
        st.session_state[key] = percent
        if on_change:
            on_change()

    percent = st.slider(
        "Collaborator share", 0, 100, step=5, format="%d%%", key=key, on_change=on_change,
        help="Collaborators' share of the mixed population. The rest are Lone Wolves.",
    )
    slots = st.columns(columns) * -(-len(QUICK_MIXES) // columns)
    for slot, (label, value) in zip(slots, QUICK_MIXES.items()):
        slot.button(
            label, key=f"{key}_{value}", on_click=choose, args=(value,), width="stretch",
            type="primary" if percent == value else "secondary",
        )
    return percent / 100
