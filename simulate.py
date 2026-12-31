"""Mode A (round-robin tournament), Mode B (replicator dynamics) and the CLI.

    python simulate.py --preset default --seed 20270101
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import NamedTuple, Sequence

import numpy as np

from config import (
    ARCHETYPES, C_TYPE, DRAW_MODES, LW_TYPE, PRESETS, SHARE_MODES, SimConfig, get_config,
)
from payoffs import round_payoffs, sample_draws
from strategies import STRATEGIES, View

MIXED = "Mixed"
ENVIRONMENTS: dict[str, tuple[str, ...]] = {
    "100% Collaborators": (C_TYPE,),
    "100% Lone Wolves": (LW_TYPE,),
    MIXED: (C_TYPE, LW_TYPE),  # in the proportions set by SimConfig.p_collab
}


def env_label(env: str, cfg: SimConfig) -> str:
    """Display name; the mixed one includes its ratio, e.g. "70/30 Mixed"."""
    return f"{cfg.mix_label} {MIXED}" if env == MIXED else env


class Entrant(NamedTuple):
    """A strategy + archetype pair: the unit that competes and reproduces."""

    strategy: str
    archetype: str

    @property
    def id(self) -> int:
        """Stable id used to derive random streams."""
        return STRATEGIES[self.strategy].id * len(ARCHETYPES) + ARCHETYPES.index(self.archetype)


def make_entrants(
    archetypes: Sequence[str], strategies: Sequence[str] | None = None
) -> list[Entrant]:
    names = list(STRATEGIES) if strategies is None else strategies
    return [Entrant(s, a) for a in archetypes for s in names]


# ---------------------------------------------------------------- single match


@dataclass
class MatchResult:
    moves1: list[str]
    moves2: list[str]
    scores1: list[float]
    scores2: list[float]

    @property
    def averages(self) -> tuple[float, float]:
        n = len(self.moves1)
        return sum(self.scores1) / n, sum(self.scores2) / n


def play_match(p1: Entrant, p2: Entrant, repeat: int, cfg: SimConfig) -> MatchResult:
    """Play one match on its own streams, keyed by (master_seed, p1, p2, repeat)."""

    def stream(purpose: int) -> np.random.Generator:
        # Separate streams for length and draws, so changing one leaves the other alone
        key = (p1.id, p2.id, repeat, purpose)
        return np.random.default_rng(np.random.SeedSequence(cfg.master_seed, spawn_key=key))

    low, high = cfg.n_rounds - cfg.jitter, cfg.n_rounds + cfg.jitter
    n_rounds = int(stream(0).integers(low, high, endpoint=True))
    draws = sample_draws(
        stream(1), n_rounds, p1.archetype, p2.archetype, cfg.payoffs, cfg.draw_mode
    )

    s1, s2 = STRATEGIES[p1.strategy](cfg), STRATEGIES[p2.strategy](cfg)
    v1, v2 = View(p1.archetype, p2.archetype), View(p2.archetype, p1.archetype)
    for draw1, draw2 in draws:
        a1, a2 = s1.act(v1), s2.act(v2)
        r1, r2 = round_payoffs(a1, a2, p1.archetype, p2.archetype, draw1, draw2, cfg.payoffs)
        for view, own, opp, score in ((v1, a1, a2, r1), (v2, a2, a1, r2)):
            view.own_moves.append(own)
            view.opp_moves.append(opp)
            view.own_scores.append(score)
    return MatchResult(v1.own_moves, v2.own_moves, v1.own_scores, v2.own_scores)


# ---------------------------------------------------------------- Mode A


@dataclass
class Tournament:
    entrants: list[Entrant]
    matrix: np.ndarray  # matrix[i, j]: i's average score per round against j
    weights: np.ndarray | None = None  # each entrant's population share; default: equal

    def __post_init__(self):
        if self.weights is None:
            self.weights = np.full(len(self.entrants), 1 / len(self.entrants))

    @property
    def scores(self) -> np.ndarray:
        """Average score per round against the population (self-play included)."""
        return self.matrix @ self.weights

    @property
    def efficiency_matrix(self) -> np.ndarray:
        """Total pair efficiency: the sum of both players' averages."""
        return self.matrix + self.matrix.T

    @property
    def efficiency(self) -> np.ndarray:
        """Each entrant's average pair efficiency against the population."""
        return self.efficiency_matrix @ self.weights

    @property
    def mean_efficiency(self) -> float:
        """Average pair efficiency across the whole population."""
        return float(self.weights @ self.efficiency)

    def subset(self, archetypes: Sequence[str]) -> Tournament:
        """Only these archetypes, equally weighted."""
        keep = [i for i, e in enumerate(self.entrants) if e.archetype in archetypes]
        return Tournament([self.entrants[i] for i in keep], self.matrix[np.ix_(keep, keep)])

    def mixed(self, p_collab: float) -> Tournament:
        """The same matches in a population that is p_collab Collaborators.

        Within each archetype, every strategy is equally common.
        """
        totals = {C_TYPE: p_collab, LW_TYPE: 1 - p_collab}
        archetypes = [e.archetype for e in self.entrants]
        weights = np.array([totals[a] / archetypes.count(a) for a in archetypes])
        return Tournament(self.entrants, self.matrix, weights)


def run_tournament(entrants: Sequence[Entrant], cfg: SimConfig) -> Tournament:
    """Each unordered pair (self-play included) meets cfg.repeats times."""
    entrants = list(entrants)
    matrix = np.zeros((len(entrants), len(entrants)))
    for i, first in enumerate(entrants):
        for j in range(i, len(entrants)):
            # Lower id is always player 1, so list order cannot affect results
            a, b = (i, j) if first.id <= entrants[j].id else (j, i)
            averages = np.array(
                [play_match(entrants[a], entrants[b], r, cfg).averages for r in range(cfg.repeats)]
            )
            if a == b:
                matrix[a, a] = averages.mean()
            else:
                matrix[a, b], matrix[b, a] = averages.mean(axis=0)
    return Tournament(entrants, matrix)


# ---------------------------------------------------------------- Mode B


def evolve(tournament: Tournament, generations: int, share_mode: str) -> np.ndarray:
    """Discrete replicator dynamics; returns shares, shape (generations + 1, entrants).

    Starts from the tournament's population weights.
    Fitness is the Mode A matchup score weighted by current shares. With "held",
    entrants compete only within their archetype, whose total share stays fixed.
    """
    if share_mode not in SHARE_MODES:
        raise ValueError(f"share_mode must be one of {SHARE_MODES}")
    if (tournament.matrix < 0).any():
        raise ValueError("replicator dynamics need non-negative scores")
    archetypes = np.array([e.archetype for e in tournament.entrants])
    groups = (
        [np.ones(len(archetypes), dtype=bool)]
        if share_mode == "free"
        else [archetypes == a for a in dict.fromkeys(archetypes.tolist())]
    )
    shares = tournament.weights
    totals = [shares[g].sum() for g in groups]
    history = [shares]
    for _ in range(generations):
        offspring = shares * (tournament.matrix @ shares)
        shares = shares.copy()
        for group, total in zip(groups, totals):
            if offspring[group].sum() > 0:
                shares[group] = total * offspring[group] / offspring[group].sum()
        history.append(shares)
    return np.array(history)


# ---------------------------------------------------------------- full run


@dataclass
class Results:
    cfg: SimConfig
    tournaments: dict[str, Tournament]  # by environment
    evolution: dict[str, dict[str, np.ndarray]]  # by share mode, then environment


def run_matches(cfg: SimConfig) -> Tournament:
    """Play every matchup once. This is the slow part; p_collab does not affect it."""
    return run_tournament(make_entrants(ARCHETYPES), cfg)


def analyse(cfg: SimConfig, full: Tournament) -> Results:
    """Scores and evolution in each environment, from already played matches."""
    # A match depends only on its own ids, so the pure environments are exact
    # sub-tables of the full one and need no matches of their own.
    tournaments = {
        env: full.mixed(cfg.p_collab) if env == MIXED else full.subset(archetypes)
        for env, archetypes in ENVIRONMENTS.items()
    }
    evolution = {
        mode: {env: evolve(t, cfg.generations, mode) for env, t in tournaments.items()}
        for mode in cfg.share_modes
    }
    return Results(cfg, tournaments, evolution)


def run_all(cfg: SimConfig) -> Results:
    return analyse(cfg, run_matches(cfg))


def main(argv: Sequence[str] | None = None) -> None:
    from report import save_report

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", choices=sorted(PRESETS), default="default")
    parser.add_argument("--seed", type=int, help="override master_seed")
    parser.add_argument("--draw-mode", choices=DRAW_MODES)
    parser.add_argument(
        "--p-collab", type=float, metavar="SHARE",
        help="Collaborators' share of the mixed population, 0 to 1 (default 0.7)",
    )
    parser.add_argument("--out", default="results", help="parent folder for run folders")
    args = parser.parse_args(argv)
    overrides = {
        "master_seed": args.seed, "draw_mode": args.draw_mode, "p_collab": args.p_collab,
    }
    try:
        cfg = get_config(args.preset, **{k: v for k, v in overrides.items() if v is not None})
    except ValueError as error:
        parser.error(str(error))
    folder, summary = save_report(run_all(cfg), args.out)
    print(summary)
    print(f"Saved to {folder}/")


if __name__ == "__main__":
    main()
