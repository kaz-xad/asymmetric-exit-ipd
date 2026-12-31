# Asymmetric Exit IPD

A simulation of the Iterated Prisoner's Dilemma with a third action, **exit**, and two kinds of player who value teamwork differently. It runs round-robin tournaments and evolutionary dynamics, from the command line or an interactive Streamlit app.

**[Try the live app](https://asymmetric-exit-ipd.streamlit.app)**: play against the strategies, watch a population evolve, or run the full tournament in your browser.

- [Overview and motivation](#overview-and-motivation)
- [Payoffs and parameters](#payoffs-and-parameters)
- [Strategies](#strategies)
- [Simulation modes](#simulation-modes)
- [Key initial findings](#key-initial-findings)
- [Quickstart](#quickstart)
- [Reproducibility](#reproducibility)
- [Project structure](#project-structure)
- [License](#license)

## Overview and motivation

The classic Prisoner's Dilemma forces two players to deal with each other, and assumes they are identical. Real people can walk away, and some work better alone. This model adds both.

**Three actions**

| Action | Meaning |
|---|---|
| `C` Cooperate | Try to work together |
| `D` Defect | Try to exploit the partner |
| `U` Unbothered / Exit | Work alone this round |

**Two archetypes**

- **Collaborator** (`C_type`): weaker alone, and usually does better in a team.
- **Lone Wolf** (`LW_type`): strong alone. Teamwork can beat working solo, but only with the right partner and some luck.

**Random collaboration output.** Teamwork does not always go equally well, so each player's output from a joint round is drawn at random. The odds depend on both archetypes.

**The focus tax of intent.** If either player exits, both work alone that round. How well each does depends on what they *meant* to do:

| Intended action | Collaborator | Lone Wolf | Why |
|---|---|---|---|
| `U` | 2.5 (`x`) | 4 | Full focus from the start |
| `C` | 2 | 3 | Mild distraction: prepared for a team that never formed |
| `D` | 1.5 (`y`) | 2 | Heavy distraction: effort wasted on a plan to exploit |

## Payoffs and parameters

Each cell shows **(row player, column player)**. Subscripts 1 and 2 mean the row and column player. All numbers are defaults and can be changed in `config.py` or in the app.

### Collaborator vs Collaborator

| | C | D | U |
|---|---|---|---|
| **C** | (t1, t2) | (0, t1 + t2 - 1) | (2, x) |
| **D** | (t1 + t2 - 1, 0) | (1, 1) | (y, x) |
| **U** | (x, 2) | (x, y) | (x, x) |

### Lone Wolf vs Lone Wolf

| | C | D | U |
|---|---|---|---|
| **C** | (z1, z2) | (0, z1 + z2 - 1) | (3, 4) |
| **D** | (z1 + z2 - 1, 0) | (1, 1) | (2, 4) |
| **U** | (4, 3) | (4, 2) | (4, 4) |

### Lone Wolf vs Collaborator

| | C | D | U |
|---|---|---|---|
| **C** | (z, t) | (0, z + t - 1) | (3, x) |
| **D** | (z + t - 1, 0) | (1, 1) | (2, x) |
| **U** | (4, 2) | (4, y) | (4, x) |

### Collaborator vs Lone Wolf

| | C | D | U |
|---|---|---|---|
| **C** | (t, z) | (0, t + z - 1) | (2, 4) |
| **D** | (t + z - 1, 0) | (1, 1) | (y, 4) |
| **U** | (x, 3) | (x, 2) | (x, 4) |

### Parameters

| Symbol | Default | Meaning |
|---|---|---|
| `x` | 2.5 | Collaborator's score for working alone by choice |
| `y` | 1.5 | Collaborator's score after trying to defect on a partner who exited |
| `z` | random | Lone Wolf's collaboration output |
| `t` | random | Collaborator's collaboration output |

`z` and `t` are drawn each round from these distributions:

| Draw | Partner | Values | Weights (%) | Average |
|---|---|---|---|---|
| `z` | Collaborator | 2, 3, 4, 5, 6 | 10, 15, 25, 30, 20 | 4.35 |
| `z` | Lone Wolf | 2, 3, 4, 5, 6 | 30, 30, 20, 15, 5 | 3.35 |
| `t` | Collaborator | 2, 3, 4 | 20, 60, 20 | 3.00 |
| `t` | Lone Wolf | 2, 3, 4 | 50, 40, 10 | 2.60 |

On average, then, a Lone Wolf gains from teaming with a Collaborator (4.35 vs 4 alone) but not with another Lone Wolf (3.35 vs 4). These odds are starting assumptions, not measurements.

`draw_mode` sets how luck is shared: `separate` (default) draws for each player independently, while `shared` applies one random quantile to both.

### Presets

| Preset | Change from default |
|---|---|
| `default` | None |
| `fixed_v1` | No randomness: `z` = 2 and `t` = 3 always |
| `no_focus_penalty` | Defecting on an exiting partner costs no more focus than cooperating: `y` = 2, Lone Wolf value = 3 |

## Strategies

| Strategy | Behavior |
|---|---|
| `AlwaysCooperate` | Always plays C. |
| `AlwaysDefect` | Always plays D. |
| `AlwaysUnbothered` | Always plays U. |
| `TitForTat` | Starts with C, then copies the opponent's last move, including U. |
| `WalkAway` | Plays C until the opponent plays D or U, then plays U for good. |
| `RetaliateThenWithdraw` | Starts with C. Answers the first D with a single D, then plays U for good. Also leaves for good after two U's in a row. |
| `ArchetypeOpportunist` | Plays `TitForTat` against Collaborators and U against Lone Wolves. |
| `TeamTrial` | Plays C for `m` = 5 rounds. Then keeps cooperating only while the average of its last 5 scores beats its own pure solo score. Otherwise plays U for good. |
| `CoolingOff` | Starts with C. After a D, plays U for `k` = 3 rounds, ignoring the opponent's moves, then tries C again. |

Strategies see both action histories, their own scores and both archetypes. They never see the match length.

## Simulation modes

**Mode A: round-robin tournament.** Every strategy meets every other, and itself, in 30 matches of 195 to 205 rounds. There are three environments: 100% Collaborators, 100% Lone Wolves, and a mix. The mix is 70% Collaborators and 30% Lone Wolves by default, set by `p_collab`. Opponents count by their share of the population, with every strategy equally common within its archetype.

**Mode B: evolution.** Replicator dynamics over 100 generations, starting from the Mode A population. A strategy's fitness is its Mode A score against each opponent, weighted by how common that opponent currently is. In the mixed environment, the archetype split can be:

- **free:** all strategy and archetype pairs compete, so the split can move away from `p_collab`.
- **held:** strategies compete only within their own archetype, and the split stays at `p_collab`.

## Key initial findings

These are from the `default` preset with the 70/30 mix and seed 20270101.

1. **`TeamTrial` abandons good partnerships because of bad luck.** Two cooperating Collaborators average 3.0 per round, better than 2.5 alone, but one unlucky five-round stretch triggers a permanent exit. In 200 test matches against a Collaborator playing `AlwaysCooperate`, a Collaborator `TeamTrial` typically left around round 44, and a Lone Wolf one around round 9. `TeamTrial` dies out among Collaborators, but keeps 16% when the randomness is removed (`fixed_v1`).

2. **`ArchetypeOpportunist` dominates the Lone Wolves when the split is held fixed.** Its Lone Wolves team up with Collaborators and avoid each other. They end with 21% of the whole population in the 70/30 mix, out of the 30% available to Lone Wolves, and 39% out of 50% in an equal mix. If the split is free, Collaborators die out even from a 70% start, and `ArchetypeOpportunist` ends about level with `AlwaysUnbothered`, at 37% and 36%.

3. **`AlwaysDefect` dies out in all three environments**, whether the split is free or held. Most opponents stop cooperating or leave, so it is left with mutual defection or distracted solo work. Removing the focus tax (`no_focus_penalty`) raises its scores but does not save it.

Small gaps between similar strategies are not meaningful. For example, `WalkAway` and `RetaliateThenWithdraw` swap places among Collaborators from one seed to another.

## Quickstart

Developed and tested with Python 3.12.

```bash
git clone https://github.com/kaz-xad/asymmetric-exit-ipd.git
cd asymmetric-exit-ipd
pip install -r requirements.txt
```

**Command line**

```bash
python simulate.py                              # default preset
python simulate.py --preset fixed_v1            # or no_focus_penalty
python simulate.py --seed 7 --draw-mode shared
python simulate.py --p-collab 0.5               # equal mix instead of 70/30
```

**Interactive app**

```bash
streamlit run app.py
```

The app has two pages:

- **Story and live arena:** play a match against any strategy as a Collaborator or a Lone Wolf, and see each round's rolls and how both players feel about them. Then choose the share of Collaborators and watch a ring of 24 agents evolve: each generation everyone plays everyone, and copies of the highest scorers replace the lowest scorers.
- **Tournament and evolutionary lab:** Mode A tables and heatmaps, and Mode B survival charts. Change any payoff, draw weight or simulation setting in the sidebar, then press **Run simulation**. The Collaborator share applies at once.

The ring is a small, noisy illustration with its own replacement rule. The findings above come from the lab's replicator dynamics.

To deploy on Streamlit Community Cloud, use `app.py` as the entry point.

**Tests**

```bash
pytest
```

## Reproducibility

All randomness comes from one master seed. The same config and seed, with the pinned library versions, give the same results:

```bash
python simulate.py --seed 20270101 --out run1
python simulate.py --seed 20270101 --out run2
diff -r run1 run2    # no output: every file is identical
```

- Each run gets its own folder, named after the preset, draw mode, seed and a hash of the full config. It holds the summary, CSVs, charts, and a `config.json` with every setting, the seed and library versions.
- Each match has its own random stream, derived from the master seed, both players' fixed ids and the repeat number. Adding a strategy does not change existing matches.
- To check that a result is not down to luck, run it with several seeds.

## Project structure

| File | Contents |
|---|---|
| `config.py` | Every tunable number, and the presets |
| `payoffs.py` | Round payoffs and random draws |
| `strategies.py` | The nine strategies |
| `simulate.py` | Tournament, evolution and command line |
| `report.py` | Tables, CSVs and charts |
| `live.py` | Playable match and population ring (no Streamlit code) |
| `visuals.py` | Shared colors and drawings |
| `app.py` | Streamlit entry point and navigation |
| `views/` | The app's two pages |
| `tests/` | Tests, including every cell of the four payoff tables |

To add a strategy, subclass `Strategy` in `strategies.py`, give it a new `id` and decorate it with `@register`. The tournament, charts and app pick it up automatically. For a hat in the app, add one to `HATS` in `visuals.py`.

## License

[MIT](LICENSE)
