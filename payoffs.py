"""Round payoffs and collaboration draws. All numbers come from PayoffConfig."""

from __future__ import annotations

from bisect import bisect_right
from itertools import accumulate

import numpy as np

from config import ACTIONS, D, U, DrawDist, PayoffConfig


def round_payoffs(
    a1: str, a2: str, arch1: str, arch2: str, draw1: float, draw2: float, cfg: PayoffConfig
) -> tuple[float, float]:
    """Scores of players 1 and 2 for one round.

    This one rule reproduces all four archetype tables: once anyone plays U, each
    player's score depends only on their own archetype and own action.
    """
    if a1 not in ACTIONS or a2 not in ACTIONS:
        raise ValueError(f"unknown action in ({a1!r}, {a2!r})")
    if a1 == U or a2 == U:
        return cfg.solo(arch1)[a1], cfg.solo(arch2)[a2]
    if a1 == D and a2 == D:
        return cfg.mutual_defect, cfg.mutual_defect
    if a1 == D:
        return draw1 + draw2 - cfg.theft_cost, cfg.sucker
    if a2 == D:
        return cfg.sucker, draw1 + draw2 - cfg.theft_cost
    return draw1, draw2


def quantile(dist: DrawDist, q: float) -> float:
    """Inverse CDF: map q in [0, 1) to a value of dist."""
    cumulative = list(accumulate(dist.weights))
    index = bisect_right(cumulative, q * cumulative[-1])
    return dist.values[min(index, len(dist.values) - 1)]


def sample_draws(
    rng: np.random.Generator,
    n_rounds: int,
    arch1: str,
    arch2: str,
    cfg: PayoffConfig,
    draw_mode: str,
) -> list[tuple[float, float]]:
    """One (player 1, player 2) draw per round, generated whether or not it gets used.

    Pre-generating keeps each round's luck independent of what the players do.
    """
    q = rng.random((n_rounds, 2))
    if draw_mode == "shared":
        q[:, 1] = q[:, 0]
    d1, d2 = cfg.draw_dist(arch1, arch2), cfg.draw_dist(arch2, arch1)
    return [(quantile(d1, q1), quantile(d2, q2)) for q1, q2 in q.tolist()]
