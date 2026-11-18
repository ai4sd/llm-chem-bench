"""Checks for the reward changes: one-sided binding, MW Gaussian smoothness."""

import numpy as np

from lcb.modelling.reward_tasks import BINDING_SIGMA, binding_shortfall_reward
from lcb.modelling.reward_utils import calculate_mw_reward


def test_binding_one_sided():
    des = np.array([5.0, 5.0, 5.0])
    pred = np.array([6.0, 5.0, 3.0])  # over, exact, short by 2
    r = binding_shortfall_reward(des, pred)
    assert r[0] == 1.0 and r[1] == 1.0  # meeting/beating target = full credit
    assert abs(r[2] - np.exp(-2.0 / BINDING_SIGMA)) < 1e-9  # shortfall decays
    assert r[2] < r[1]


def test_mw_reward_smooth_and_monotonic():
    # aspirin MW ~180.2; vary the target to sweep the error
    base = {"smiles": "CC(=O)Oc1ccccc1C(=O)O"}
    diffs = [0, 5, 10, 30, 60, 120]
    rs = [
        calculate_mw_reward({**base, "desired_properties": {"mw": 180.16 + d}})
        for d in diffs
    ]
    assert abs(rs[0] - 0.2) < 1e-3  # peak at zero error
    assert all(a >= b - 1e-9 for a, b in zip(rs, rs[1:]))  # non-increasing
    assert rs[2] > 0.18 and rs[-1] < 0.01  # ~full within 10 Da, ~0 past 100 Da
    assert calculate_mw_reward({**base, "desired_properties": {"mw": None}}) == 0.2


if __name__ == "__main__":
    test_binding_one_sided()
    test_mw_reward_smooth_and_monotonic()
    print("ok")
