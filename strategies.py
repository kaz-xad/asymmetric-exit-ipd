"""Strategies. A fresh instance is created per player per match.

To add one: subclass Strategy, give it a new unique `id`, and decorate it with
@register. Never change or reuse an id, because random streams are derived from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from config import C_TYPE, C, D, SimConfig, U


@dataclass
class View:
    """All a strategy may see. Match length is deliberately absent."""

    own_archetype: str
    opp_archetype: str
    own_moves: list[str] = field(default_factory=list)
    opp_moves: list[str] = field(default_factory=list)
    own_scores: list[float] = field(default_factory=list)


class Strategy:
    id: int

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg

    def act(self, view: View) -> str:
        """Return the next move. Called exactly once per round."""
        raise NotImplementedError


STRATEGIES: dict[str, type[Strategy]] = {}


def register(cls: type[Strategy]) -> type[Strategy]:
    if cls.__name__ in STRATEGIES or any(s.id == cls.id for s in STRATEGIES.values()):
        raise ValueError(f"duplicate strategy name or id: {cls.__name__}, {cls.id}")
    STRATEGIES[cls.__name__] = cls
    return cls


@register
class AlwaysCooperate(Strategy):
    """Always plays C."""

    id = 1

    def act(self, view):
        return C


@register
class AlwaysDefect(Strategy):
    """Always plays D."""

    id = 2

    def act(self, view):
        return D


@register
class AlwaysUnbothered(Strategy):
    """Always plays U."""

    id = 3

    def act(self, view):
        return U


@register
class TitForTat(Strategy):
    """Starts C, then copies the opponent's last move, U included."""

    id = 4

    def act(self, view):
        return view.opp_moves[-1] if view.opp_moves else C


@register
class WalkAway(Strategy):
    """C until the opponent plays anything else, then U forever."""

    id = 5

    def __init__(self, cfg):
        super().__init__(cfg)
        self.left = False

    def act(self, view):
        if view.opp_moves and view.opp_moves[-1] != C:
            self.left = True
        return U if self.left else C


@register
class RetaliateThenWithdraw(Strategy):
    """Answers the first D with one D, then U forever. Two U's in a row: U forever."""

    id = 6

    def __init__(self, cfg):
        super().__init__(cfg)
        self.withdrawn = False

    def act(self, view):
        if self.withdrawn:
            return U
        if view.opp_moves and view.opp_moves[-1] == D:
            self.withdrawn = True  # from the turn after this retaliation
            return D
        if view.opp_moves[-2:] == [U, U]:
            self.withdrawn = True
            return U
        return C


@register
class ArchetypeOpportunist(Strategy):
    """TitForTat against Collaborators, U against Lone Wolves."""

    id = 7

    def act(self, view):
        if view.opp_archetype != C_TYPE:
            return U
        return view.opp_moves[-1] if view.opp_moves else C


@register
class TeamTrial(Strategy):
    """C for m rounds, then C only while the mean of its last m scores beats solo."""

    id = 8

    def __init__(self, cfg):
        super().__init__(cfg)
        self.left = False

    def act(self, view):
        m = self.cfg.team_trial_m
        if not self.left and len(view.own_scores) >= m:
            solo = self.cfg.payoffs.solo(view.own_archetype)[U]
            self.left = not sum(view.own_scores[-m:]) / m > solo
        return U if self.left else C


@register
class CoolingOff(Strategy):
    """C; after an opponent D, U for k rounds (ignoring their moves), then C again."""

    id = 9

    def __init__(self, cfg):
        super().__init__(cfg)
        self.break_left = 0

    def act(self, view):
        if self.break_left > 0:
            self.break_left -= 1
            return U
        returning = bool(view.own_moves) and view.own_moves[-1] == U
        if not returning and view.opp_moves and view.opp_moves[-1] == D:
            self.break_left = self.cfg.cooling_off_k - 1
            return U
        return C
