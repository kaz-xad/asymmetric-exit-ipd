"""Every cell of all four tables, with expected values written out from the spec."""

import numpy as np
import pytest

from config import C_TYPE, LW_TYPE, PRESETS, DrawDist, PayoffConfig
from payoffs import quantile, round_payoffs, sample_draws

# Draws of 5 and 3 are distinct, so swapped players would be caught: 5 + 3 - 1 = 7
D1, D2 = 5, 3
# Solo values unlike the defaults or each other, so a hardcoded number would be caught
ODD = PayoffConfig(
    x=10, c_coop_solo=11, y=12, lw_pure_solo=13, lw_coop_solo=14, lw_defect_solo=15,
    mutual_defect=16, sucker=17, theft_cost=0.5,
)

TABLES = {
    (C_TYPE, C_TYPE): {
        "CC": (5, 3), "CD": (0, 7), "DC": (7, 0), "DD": (1, 1), "CU": (2, 2.5),
        "UC": (2.5, 2), "DU": (1.5, 2.5), "UD": (2.5, 1.5), "UU": (2.5, 2.5),
    },
    (LW_TYPE, LW_TYPE): {
        "CC": (5, 3), "CD": (0, 7), "DC": (7, 0), "DD": (1, 1), "CU": (3, 4),
        "UC": (4, 3), "DU": (2, 4), "UD": (4, 2), "UU": (4, 4),
    },
    (LW_TYPE, C_TYPE): {
        "CC": (5, 3), "CD": (0, 7), "DC": (7, 0), "DD": (1, 1), "CU": (3, 2.5),
        "UC": (4, 2), "DU": (2, 2.5), "UD": (4, 1.5), "UU": (4, 2.5),
    },
    (C_TYPE, LW_TYPE): {
        "CC": (5, 3), "CD": (0, 7), "DC": (7, 0), "DD": (1, 1), "CU": (2, 4),
        "UC": (2.5, 3), "DU": (1.5, 4), "UD": (2.5, 2), "UU": (2.5, 4),
    },
}
CELLS = [(pair, m, want) for pair, table in TABLES.items() for m, want in table.items()]
TO_ODD = {
    C_TYPE: {2.5: 10, 2: 11, 1.5: 12},
    LW_TYPE: {4: 13, 3: 14, 2: 15},
}


def test_all_36_cells_are_listed():
    assert len(CELLS) == 36


@pytest.mark.parametrize("pair, moves, expected", CELLS)
def test_cell(pair, moves, expected):
    assert round_payoffs(*moves, *pair, D1, D2, PayoffConfig()) == expected


@pytest.mark.parametrize("pair, moves, expected", CELLS)
def test_cell_follows_config(pair, moves, expected):
    if "U" in moves:
        want = tuple(TO_ODD[arch][v] for arch, v in zip(pair, expected))
    else:
        want = {"CC": (5, 3), "CD": (17, 7.5), "DC": (7.5, 17), "DD": (16, 16)}[moves]
    assert round_payoffs(*moves, *pair, D1, D2, ODD) == want


def test_unknown_action_rejected():
    with pytest.raises(ValueError):
        round_payoffs("C", "X", C_TYPE, C_TYPE, 1, 1, PayoffConfig())


def test_presets():
    base, old, flat = PRESETS["default"], PRESETS["fixed_v1"], PRESETS["no_focus_penalty"]
    for partner in (C_TYPE, LW_TYPE):
        assert [quantile(old.draw_dist(LW_TYPE, partner), q) for q in (0, 0.5, 0.999)] == [2] * 3
        assert [quantile(old.draw_dist(C_TYPE, partner), q) for q in (0, 0.5, 0.999)] == [3] * 3
    assert (base.y, base.lw_defect_solo) == (1.5, 2)
    assert (flat.y, flat.lw_defect_solo) == (2, 3)


@pytest.mark.parametrize(
    "own, partner, values, weights",
    [
        (LW_TYPE, C_TYPE, (2, 3, 4, 5, 6), (10, 15, 25, 30, 20)),
        (LW_TYPE, LW_TYPE, (2, 3, 4, 5, 6), (30, 30, 20, 15, 5)),
        (C_TYPE, C_TYPE, (2, 3, 4), (20, 60, 20)),
        (C_TYPE, LW_TYPE, (2, 3, 4), (50, 40, 10)),
    ],
)
def test_draw_distributions(own, partner, values, weights):
    dist = PayoffConfig().draw_dist(own, partner)
    assert (dist.values, dist.weights) == (values, weights)
    # An even grid of quantiles must hit each value exactly in proportion to its weight
    hits = [quantile(dist, (i + 0.5) / 1000) for i in range(1000)]
    assert [hits.count(v) for v in values] == [10 * w for w in weights]


def test_quantile_edges():
    dist = DrawDist((2, 3, 4), (20, 60, 20))
    assert quantile(dist, 0.0) == 2
    assert quantile(dist, 0.2) == 3
    assert quantile(dist, np.nextafter(1.0, 0.0)) == 4


def test_bad_weights_rejected():
    with pytest.raises(ValueError):
        DrawDist((1, 2), (50, 40))


def draws(mode, arch1=C_TYPE, arch2=C_TYPE, n=5000):
    return np.array(
        sample_draws(np.random.default_rng(1), n, arch1, arch2, PayoffConfig(), mode)
    )


def test_shared_draws_use_one_quantile():
    same = draws("shared")
    assert (same[:, 0] == same[:, 1]).all()
    # Different distributions, same quantile: the two draws must rise together
    mixed = draws("shared", LW_TYPE, C_TYPE)
    ordered = mixed[np.lexsort((mixed[:, 1], mixed[:, 0]))]
    assert (np.diff(ordered[:, 1]) >= 0).all()


def test_separate_draws_are_independent():
    d = draws("separate", LW_TYPE, C_TYPE)
    assert abs(np.corrcoef(d.T)[0, 1]) < 0.05
    assert d.mean(axis=0) == pytest.approx([4.35, 2.60], abs=0.08)
