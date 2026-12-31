"""Logic behind the interactive page: a playable match and the population ring.

No Streamlit here, so it can be tested and reused on its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from config import ACTIONS, C_TYPE, LW_TYPE, C, D, SimConfig, U
from payoffs import round_payoffs, sample_draws
from simulate import Entrant, play_match
from strategies import STRATEGIES, View

# First element of the random stream keys, so these never overlap tournament streams
# (which start with a small player id)
MATCH_STREAM, RING_SETUP_STREAM, RING_TIES_STREAM = 1_000_001, 1_000_002, 1_000_003


def _stream(cfg: SimConfig, *key: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(cfg.master_seed, spawn_key=key))


# ---------------------------------------------------------------- playable match


@dataclass(frozen=True)
class Round:
    """One finished round from the human's side."""

    my_move: str
    their_move: str
    my_draw: float
    their_draw: float
    my_score: float
    their_score: float


class LiveMatch:
    """A human plays one strategy, one move at a time, with no fixed end."""

    def __init__(self, my_archetype: str, opponent: Entrant, cfg: SimConfig, number: int = 0):
        self.my_archetype = my_archetype
        self.opponent = opponent
        self.cfg = cfg
        self.number = number
        self.rounds: list[Round] = []
        self._strategy = STRATEGIES[opponent.strategy](cfg)
        self._view = View(opponent.archetype, my_archetype)
        self._rng = _stream(cfg, MATCH_STREAM, number)

    def play(self, my_move: str) -> Round:
        if my_move not in ACTIONS:
            raise ValueError(f"unknown action {my_move!r}")
        cfg, theirs = self.cfg, self.opponent.archetype
        their_move = self._strategy.act(self._view)  # decided without seeing my_move
        ((my_draw, their_draw),) = sample_draws(
            self._rng, 1, self.my_archetype, theirs, cfg.payoffs, cfg.draw_mode
        )
        my_score, their_score = round_payoffs(
            my_move, their_move, self.my_archetype, theirs, my_draw, their_draw, cfg.payoffs
        )
        self._view.own_moves.append(their_move)
        self._view.opp_moves.append(my_move)
        self._view.own_scores.append(their_score)
        done = Round(my_move, their_move, my_draw, their_draw, my_score, their_score)
        self.rounds.append(done)
        return done

    @property
    def averages(self) -> tuple[float, float]:
        n = len(self.rounds)
        if n == 0:
            return 0.0, 0.0
        return sum(r.my_score for r in self.rounds) / n, sum(r.their_score for r in self.rounds) / n


# How a character feels about the latest round
NEUTRAL, HAPPY, SMUG, SHOCKED, ANGRY, COOL, DISAPPOINTED, ANNOYED = (
    "neutral", "happy", "smug", "shocked", "angry", "cool", "disappointed", "annoyed",
)


def feeling(own_move: str, partner_move: str) -> str:
    """A player's reaction to a round, given both moves."""
    if own_move == U:
        return COOL
    if partner_move == U:  # their effort was wasted, and it cost them focus
        return DISAPPOINTED if own_move == C else ANNOYED
    return {(C, C): HAPPY, (D, C): SMUG, (C, D): SHOCKED, (D, D): ANGRY}[own_move, partner_move]


def explain(r: Round, cfg: SimConfig) -> tuple[str, str]:
    """(headline, detail) saying where a round's scores came from."""
    rolls = f"You rolled {r.my_draw:g}, they rolled {r.their_draw:g}"
    if U in (r.my_move, r.their_move):
        focus = {U: "full focus", C: "mild distraction", D: "heavy distraction"}
        who = {
            (True, True): "You both exited",
            (True, False): "You exited",
            (False, True): "They exited",
        }[r.my_move == U, r.their_move == U]
        return (
            f"{who}, so you both worked alone",
            f"You: {focus[r.my_move]}, {r.my_score:g}. "
            f"Them: {focus[r.their_move]}, {r.their_score:g}. No output was rolled.",
        )
    if r.my_move == r.their_move == D:
        return (
            "You both defected",
            f"Nothing got done: {r.my_score:g} each. No output was rolled.",
        )
    if r.my_move == r.their_move:
        return "You worked together", f"{rolls}. Each keeps their own roll."
    thief, haul = ("You", r.my_score) if r.my_move == D else ("They", r.their_score)
    victim = "They" if r.my_move == D else "You"
    return (
        f"{thief} took everything",
        f"{rolls}. {thief} got {r.my_draw:g} + {r.their_draw:g} - "
        f"{cfg.payoffs.theft_cost:g} = {haul:g}. "
        f"{victim} got {cfg.payoffs.sucker:g}.",
    )


# ---------------------------------------------------------------- population ring

TOGETHER, CONFLICT, APART = "together", "conflict", "apart"


def pair_mood(moves1: Sequence[str], moves2: Sequence[str]) -> str:
    """What two agents mostly did: cooperate, clash, or work alone."""
    counts = {TOGETHER: 0, CONFLICT: 0, APART: 0}
    for a, b in zip(moves1, moves2):
        if U in (a, b):
            counts[APART] += 1
        elif a == b == C:
            counts[TOGETHER] += 1
        else:
            counts[CONFLICT] += 1
    return max(counts, key=counts.get)


def collaborators(p_collab: float, size: int) -> int:
    """Whole number of Collaborators closest to the wanted share (halves round up)."""
    return int(round(p_collab * size, 9) + 0.5)


def starting_agents(
    n_collab: int, strategies: Sequence[str], size: int, rng: np.random.Generator
) -> list[Entrant]:
    """n_collab Collaborators and the rest Lone Wolves, in random seats, with
    strategies as evenly spread as size allows."""
    names: list[str] = []
    while len(names) < size:
        # Whole rounds of every strategy; the last, partial round is a random pick
        names += [strategies[i] for i in rng.permutation(len(strategies))]
    agents = [Entrant(s, C_TYPE if i < n_collab else LW_TYPE) for i, s in enumerate(names[:size])]
    return [agents[i] for i in rng.permutation(size)]


@dataclass
class Step:
    """What happened in the latest generation."""

    scores: list[float]
    moods: dict[tuple[int, int], str]
    replaced: dict[int, tuple[Entrant, Entrant]] = field(default_factory=dict)  # seat: old, new


class Ring:
    """A small finite population, starting at the config's p_collab. Each generation everyone plays everyone, then the
    lowest scorers are replaced by copies of the highest scorers."""

    def __init__(
        self,
        cfg: SimConfig,
        size: int = 24,
        replaced_per_step: int = 4,
        strategies: Sequence[str] | None = None,
    ):
        if size < 2 or not 1 <= replaced_per_step <= size // 2:
            raise ValueError("need size >= 2 and 1 <= replaced_per_step <= size / 2")
        self.cfg = cfg
        self.replaced_per_step = replaced_per_step
        names = list(STRATEGIES) if strategies is None else list(strategies)
        self.start_collab = collaborators(cfg.p_collab, size)
        self.agents = starting_agents(
            self.start_collab, names, size, _stream(cfg, RING_SETUP_STREAM)
        )
        self.generation = 0
        self.last: Step | None = None

    def step(self) -> Step:
        n = len(self.agents)
        totals = [0.0] * n
        moods = {}
        for i in range(n):
            for j in range(i + 1, n):
                # A repeat number unique to this pair and generation gives fresh luck
                repeat = (self.generation * n + i) * n + j
                result = play_match(self.agents[i], self.agents[j], repeat, self.cfg)
                for seat, average in zip((i, j), result.averages):
                    totals[seat] += average
                moods[i, j] = pair_mood(result.moves1, result.moves2)
        # Rounding keeps floating-point dust from deciding exact ties; chance does
        scores = [round(total / (n - 1), 9) for total in totals]
        ties = _stream(self.cfg, RING_TIES_STREAM, self.generation).permutation(n)
        order = sorted(range(n), key=lambda i: (scores[i], ties[i]))
        k = self.replaced_per_step
        replaced = {
            loser: (self.agents[loser], self.agents[winner])
            for loser, winner in zip(order[:k], order[-k:])
        }
        for seat, (_, new) in replaced.items():
            self.agents[seat] = new
        self.generation += 1
        self.last = Step(scores, moods, replaced)
        return self.last

    def counts(self) -> dict[str, dict[str, int]]:
        """Agents by strategy, then archetype; extinct strategies stay listed at 0."""
        counts = {s: {C_TYPE: 0, LW_TYPE: 0} for s in STRATEGIES}
        for agent in self.agents:
            counts[agent.strategy][agent.archetype] += 1
        return counts
