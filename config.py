"""Every tunable number in the model lives here."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace

# Actions
C, D, U = "C", "D", "U"
ACTIONS = (C, D, U)

# Archetypes
C_TYPE, LW_TYPE = "C_type", "LW_type"
ARCHETYPES = (C_TYPE, LW_TYPE)

DRAW_MODES = ("separate", "shared")
SHARE_MODES = ("free", "held")


@dataclass(frozen=True)
class DrawDist:
    """Discrete distribution of one player's collaboration output (weights in %)."""

    values: tuple[float, ...]
    weights: tuple[float, ...]

    def __post_init__(self):
        if len(self.values) != len(self.weights):
            raise ValueError("values and weights must have the same length")
        if any(w < 0 for w in self.weights) or abs(sum(self.weights) - 100) > 1e-9:
            raise ValueError(f"weights must be >= 0 and sum to 100, got {self.weights}")

    @property
    def mean(self) -> float:
        return sum(v * w for v, w in zip(self.values, self.weights)) / 100


@dataclass(frozen=True)
class PayoffConfig:
    # Collaborator solo scores (used whenever either player plays U)
    x: float = 2.5  # played U: pure solo
    c_coop_solo: float = 2.0  # played C, partner exited
    y: float = 1.5  # played D, partner exited

    # Lone Wolf solo scores
    lw_pure_solo: float = 4.0  # played U
    lw_coop_solo: float = 3.0  # played C, partner exited
    lw_defect_solo: float = 2.0  # played D, partner exited

    # Collaboration regime (neither player plays U)
    mutual_defect: float = 1.0
    sucker: float = 0.0  # cooperated against a defector
    theft_cost: float = 1.0  # defector gets own draw + partner's draw - theft_cost

    # Collaboration output draws, chosen by own archetype and partner archetype
    lw_draw_vs_c: DrawDist = DrawDist((2, 3, 4, 5, 6), (10, 15, 25, 30, 20))
    lw_draw_vs_lw: DrawDist = DrawDist((2, 3, 4, 5, 6), (30, 30, 20, 15, 5))
    c_draw_vs_c: DrawDist = DrawDist((2, 3, 4), (20, 60, 20))
    c_draw_vs_lw: DrawDist = DrawDist((2, 3, 4), (50, 40, 10))

    def solo(self, archetype: str) -> dict[str, float]:
        """Solo score by own action, for rounds where someone played U."""
        if archetype == C_TYPE:
            return {U: self.x, C: self.c_coop_solo, D: self.y}
        if archetype == LW_TYPE:
            return {U: self.lw_pure_solo, C: self.lw_coop_solo, D: self.lw_defect_solo}
        raise ValueError(f"unknown archetype {archetype!r}")

    def draw_dist(self, own: str, partner: str) -> DrawDist:
        return {
            (LW_TYPE, C_TYPE): self.lw_draw_vs_c,
            (LW_TYPE, LW_TYPE): self.lw_draw_vs_lw,
            (C_TYPE, C_TYPE): self.c_draw_vs_c,
            (C_TYPE, LW_TYPE): self.c_draw_vs_lw,
        }[own, partner]


@dataclass(frozen=True)
class SimConfig:
    preset: str = "default"
    master_seed: int = 20270101
    payoffs: PayoffConfig = field(default_factory=PayoffConfig)
    draw_mode: str = "separate"  # "separate": independent draws; "shared": one quantile per round

    # Mode A: round-robin tournament
    n_rounds: int = 200  # N
    jitter: int = 5  # match length is uniform on [N - jitter, N + jitter]
    repeats: int = 30  # R

    # Collaborators' share of the mixed population; Lone Wolves are the rest. Sets the
    # opponent weights in Mode A and the starting shares in Mode B.
    p_collab: float = 0.7

    # Mode B: replicator dynamics
    generations: int = 100  # G
    # What happens to the Collaborator/Lone Wolf split in the mixed environment.
    # "free": it evolves; "held": it stays at p_collab. Each listed mode
    # is run and charted; the first is the primary one.
    share_modes: tuple[str, ...] = ("free", "held")

    # Strategy parameters
    team_trial_m: int = 5
    cooling_off_k: int = 3

    def __post_init__(self):
        if self.draw_mode not in DRAW_MODES:
            raise ValueError(f"draw_mode must be one of {DRAW_MODES}")
        if not self.share_modes or any(m not in SHARE_MODES for m in self.share_modes):
            raise ValueError(f"share_modes must be a non-empty subset of {SHARE_MODES}")
        if not 0 <= self.p_collab <= 1:
            raise ValueError("p_collab must be between 0 and 1")
        if self.jitter < 0 or self.n_rounds - self.jitter < 1:
            raise ValueError("need jitter >= 0 and n_rounds - jitter >= 1")
        if min(self.repeats, self.team_trial_m, self.cooling_off_k) < 1:
            raise ValueError("repeats, team_trial_m and cooling_off_k must be >= 1")
        if self.generations < 0 or self.master_seed < 0:
            raise ValueError("generations and master_seed must be >= 0")

    @property
    def mix_label(self) -> str:
        """Collaborator / Lone Wolf percentages, e.g. "70/30"."""
        collab = 100 * self.p_collab
        return f"{collab:.4g}/{100 - collab:.4g}"

    def to_dict(self) -> dict:
        return asdict(self)

    def fingerprint(self) -> str:
        """Short hash of the full config, seed included; identifies a run."""
        text = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:8]


def _always(value: float) -> DrawDist:
    return DrawDist((value,), (100,))


PRESETS: dict[str, PayoffConfig] = {
    "default": PayoffConfig(),
    # The old model: fixed z = 2 and t = 3
    "fixed_v1": PayoffConfig(
        lw_draw_vs_c=_always(2),
        lw_draw_vs_lw=_always(2),
        c_draw_vs_c=_always(3),
        c_draw_vs_lw=_always(3),
    ),
    # Defecting on an exiting partner costs no more focus than cooperating did
    "no_focus_penalty": PayoffConfig(y=2.0, lw_defect_solo=3.0),
}


def get_config(preset: str = "default", **overrides) -> SimConfig:
    """Build a preset config; keyword overrides replace SimConfig fields."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}, choose from {sorted(PRESETS)}")
    return replace(SimConfig(preset=preset, payoffs=PRESETS[preset]), **overrides)
