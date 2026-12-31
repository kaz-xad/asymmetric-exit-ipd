"""Summary tables, CSVs and charts for a finished run."""

from __future__ import annotations

import csv
import json
import platform
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from config import C_TYPE, LW_TYPE
from simulate import ENVIRONMENTS, MIXED, Results, env_label
from strategies import STRATEGIES
from visuals import ARCHETYPE_NAMES as SHORT, INK, MUTED, RULE as GRID, SERIES

MODE_TEXT = {"free": "archetype split evolves from {}", "held": "archetype split held at {}"}

BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#93b4f5", "#1E40AF"])


def stamp(results: Results) -> str:
    """Identifies the run on every table and chart."""
    cfg = results.cfg
    return (
        f"preset {cfg.preset} | draws {cfg.draw_mode} | mix {cfg.mix_label} "
        f"| seed {cfg.master_seed} | config {cfg.fingerprint()}"
    )


def run_name(results: Results) -> str:
    cfg = results.cfg
    return f"{cfg.preset}_{cfg.draw_mode}_seed{cfg.master_seed}_{cfg.fingerprint()}"


# ---------------------------------------------------------------- tables


def summary_rows(results: Results, env: str) -> list[dict]:
    """One row per entrant present in the environment, best average score first."""
    t = results.tournaments[env]
    rows = []
    for i, e in enumerate(t.entrants):
        if t.weights[i] == 0:
            continue
        row = {
            "strategy": e.strategy,
            "archetype": e.archetype,
            "avg_score": t.scores[i],
            "pair_efficiency": t.efficiency[i],
        }
        for mode, by_env in results.evolution.items():
            row[f"final_share_{mode}"] = by_env[env][-1, i]
        rows.append(row)
    return sorted(rows, key=lambda r: -r["avg_score"])


def format_summary(results: Results) -> str:
    lines = [
        f"Run: {stamp(results)}",
        "Score = average per round. Pair eff. = sum of both players' averages. "
        "Opponents count by population share.",
    ]
    for env in results.tournaments:
        # Pure environments have no split, so both share modes agree there
        modes = list(results.evolution) if env == MIXED else list(results.evolution)[:1]
        heads = [f"Final % ({m})" if env == MIXED else "Final %" for m in modes]
        lines += ["", f"=== {env_label(env, results.cfg)} ==="]
        header = f"{'Strategy':<23}{'Archetype':<14}{'Score':>7}{'Pair eff.':>11}"
        lines.append(header + "".join(f"{h:>16}" for h in heads))
        for r in summary_rows(results, env):
            line = (
                f"{r['strategy']:<23}{SHORT[r['archetype']]:<14}"
                f"{r['avg_score']:>7.3f}{r['pair_efficiency']:>11.3f}"
            )
            lines.append(line + "".join(f"{100 * r[f'final_share_{m}']:>16.1f}" for m in modes))
        lines.append(f"Mean pair efficiency: {results.tournaments[env].mean_efficiency:.3f}")
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- charts


def strategy_shares(results: Results, mode: str, env: str, archetypes) -> dict[str, np.ndarray]:
    """Share of each strategy over time, summed over the given archetypes."""
    history = results.evolution[mode][env]
    entrants = results.tournaments[env].entrants
    return {
        s: sum(
            history[:, i]
            for i, e in enumerate(entrants)
            if e.strategy == s and e.archetype in archetypes
        )
        for s in STRATEGIES
    }


def _panels(results: Results, series: dict[str, dict], title: str, subtitle: str) -> Figure:
    """One small panel per strategy, one line per series."""
    names = list(STRATEGIES)
    n_rows = -(-len(names) // 3)
    fig = Figure(figsize=(11, 2.5 * n_rows + 1.9), facecolor="white", layout="constrained")
    FigureCanvasAgg(fig)
    fig.get_layout_engine().set(rect=(0, 0.035, 1, 1 - 0.035 - 1.15 / fig.get_figheight()))
    axes = fig.subplots(n_rows, 3, sharex=True, sharey=True, squeeze=False).ravel()
    for ax in axes[len(names):]:
        ax.set_visible(False)
    peak = max(shares.max() for by_strategy in series.values() for shares in by_strategy.values())
    for ax, name in zip(axes, names):
        for color, by_strategy in zip(SERIES, series.values()):
            ax.plot(100 * by_strategy[name], color=color, lw=2, solid_capstyle="round")
        ax.set_title(name, fontsize=10, color=INK, loc="left")
        ax.set_ylim(0, 105 * peak)
        ax.margins(x=0.01)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
    fig.supxlabel("Generation", fontsize=9, color=MUTED)
    fig.supylabel("Population share (%)", fontsize=9, color=MUTED)
    _titles(fig, results, title, subtitle)
    handles = [matplotlib.lines.Line2D([], [], color=c, lw=2) for c in SERIES]
    fig.legend(
        handles[: len(series)], list(series), loc="upper left", ncols=3, frameon=False,
        fontsize=9, labelcolor=INK, bbox_to_anchor=(0.006, 1 - 0.68 / fig.get_figheight()),
    )
    return fig


def _titles(fig: Figure, results: Results, title: str, subtitle: str) -> None:
    height = fig.get_figheight()
    fig.text(0.012, 1 - 0.32 / height, title, fontsize=14, color=INK, weight="bold")
    fig.text(0.012, 1 - 0.58 / height, subtitle, fontsize=9.5, color=MUTED)
    fig.text(0.012, 0.012, stamp(results), fontsize=7.5, color=MUTED)


def survival_chart(results: Results, mode: str) -> Figure:
    series = {
        env_label(env, results.cfg): strategy_shares(results, mode, env, archs)
        for env, archs in ENVIRONMENTS.items()
    }
    subtitle = (
        f"Replicator dynamics. Mixed: {MODE_TEXT[mode].format(results.cfg.mix_label)}, "
        "archetypes summed."
    )
    return _panels(results, series, "Strategy survival in the three environments", subtitle)


def mixed_chart(results: Results, mode: str) -> Figure:
    series = {
        SHORT[a]: strategy_shares(results, mode, MIXED, (a,)) for a in (C_TYPE, LW_TYPE)
    }
    subtitle = f"Share of the whole population; {MODE_TEXT[mode].format(results.cfg.mix_label)}."
    return _panels(results, series, "Mixed environment, by archetype", subtitle)


def final_share_chart(results: Results) -> Figure:
    """Heatmap of final shares: every strategy in every environment."""
    first = next(iter(results.evolution))
    columns = [
        ("100%\nCollaborators", first, "100% Collaborators", C_TYPE),
        ("100%\nLone Wolves", first, "100% Lone Wolves", LW_TYPE),
    ]
    for mode in results.evolution:
        for a in (C_TYPE, LW_TYPE):
            columns.append((f"Mixed ({mode})\n{SHORT[a]}", mode, MIXED, a))
    names = list(STRATEGIES)
    grid = 100 * np.array(
        [[strategy_shares(results, m, env, (a,))[s][-1] for _, m, env, a in columns]
         for s in names]
    )
    fig = Figure(figsize=(10, 0.45 * len(names) + 2.3), facecolor="white", layout="constrained")
    FigureCanvasAgg(fig)
    fig.get_layout_engine().set(rect=(0, 0.05, 1, 0.95 - 0.75 / fig.get_figheight()))
    ax = fig.subplots()
    top = max(grid.max(), 1e-9)
    ax.imshow(grid, cmap=BLUES, vmin=0, vmax=top, aspect="auto")
    for (r, c), value in np.ndenumerate(grid):
        color = "white" if value > 0.55 * top else INK
        ax.text(c, r, f"{value:.1f}", ha="center", va="center", fontsize=9, color=color)
    ax.set_xticks(range(len(columns)), [c[0] for c in columns])
    ax.set_yticks(range(len(names)), names)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(len(columns) - 1) + 0.5, minor=True)
    ax.set_yticks(np.arange(len(names) - 1) + 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0, labelsize=9, labelcolor=INK)
    ax.spines[:].set_visible(False)
    _titles(
        fig, results, f"Population share after {results.cfg.generations} generations (%)",
        f"Collaborators / Lone Wolves in the mix: {results.cfg.mix_label}. "
        "Free: the split evolves from there. Held: it stays there.",
    )
    return fig


# ---------------------------------------------------------------- saving


def save_report(results: Results, parent: str | Path = "results") -> tuple[Path, str]:
    """Write everything for one run into its own folder; returns (folder, summary)."""
    folder = Path(parent) / run_name(results)
    folder.mkdir(parents=True, exist_ok=True)
    record = {
        "master_seed": results.cfg.master_seed,
        "fingerprint": results.cfg.fingerprint(),
        "config": results.cfg.to_dict(),
        "strategy_ids": {name: s.id for name, s in STRATEGIES.items()},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    (folder / "config.json").write_text(json.dumps(record, indent=2) + "\n")
    summary = format_summary(results)
    (folder / "summary.txt").write_text(summary)

    scores, matchups, evolution = [], [], []
    for env, t in results.tournaments.items():
        scores += [{"environment": env_label(env, results.cfg), **row} for row in summary_rows(results, env)]
    full = results.tournaments[MIXED]
    for i, a in enumerate(full.entrants):
        for j, b in enumerate(full.entrants):
            matchups.append({
                "strategy": a.strategy, "archetype": a.archetype,
                "opponent": b.strategy, "opponent_archetype": b.archetype,
                "avg_score": full.matrix[i, j], "opponent_avg_score": full.matrix[j, i],
                "pair_efficiency": full.efficiency_matrix[i, j],
            })
    for mode, by_env in results.evolution.items():
        for env, history in by_env.items():
            for i, e in enumerate(results.tournaments[env].entrants):
                evolution += [
                    {"share_mode": mode, "environment": env_label(env, results.cfg), "strategy": e.strategy,
                     "archetype": e.archetype, "generation": g, "share": share}
                    for g, share in enumerate(history[:, i])
                ]
    _write_csv(folder / "scores.csv", scores)
    _write_csv(folder / "matchups.csv", matchups)
    _write_csv(folder / "evolution.csv", evolution)

    charts = {"final_shares": final_share_chart(results)}
    for mode in results.evolution:
        charts[f"survival_{mode}"] = survival_chart(results, mode)
        charts[f"mixed_by_archetype_{mode}"] = mixed_chart(results, mode)
    for name, fig in charts.items():
        fig.savefig(folder / f"{name}.png", dpi=150)
    return folder, summary
