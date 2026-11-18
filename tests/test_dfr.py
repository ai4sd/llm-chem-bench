"""DFRscore synthesizability oracle.

Needs the released checkpoint, so it is gated on `LCB_DFR_CKPT`:

    LCB_DFR_CKPT=/path/to/dfr_score.pt pytest -m needs_ckpt
"""

from typing import List

import pytest
from conftest import ckpt_or_skip

from lcb.modelling.oracle_synthesizability import create_reward_function

# Two molecules with the scores the released checkpoint is expected to produce.
SMILES = ["CCOc1ccc(NC(=O)C)cc1", "NCCc1c[nH]c2ccc(O)cc12"]
EXPECTED = [1.48, 3.68]


@pytest.mark.needs_ckpt
def test_synthesizability_oracle_reproduces_reference_scores():
    reward_fn = create_reward_function(model_path=ckpt_or_skip("LCB_DFR_CKPT"))

    result = reward_fn(smiles=SMILES)

    assert isinstance(result, List)
    assert all(isinstance(x, float) for x in result)
    assert all(x > 0 for x in result)
    for got, want in zip(result, EXPECTED):
        assert abs(got - want) < 1e-2, f"expected ~{want}, got {got}"


@pytest.mark.needs_ckpt
def test_synthesizability_oracle_is_order_preserving_and_batched():
    """A batch must score each molecule the same as scoring it alone."""
    reward_fn = create_reward_function(model_path=ckpt_or_skip("LCB_DFR_CKPT"))

    singly = [reward_fn(smiles=[s])[0] for s in SMILES]
    batched = reward_fn(smiles=SMILES)

    assert len(batched) == len(SMILES)
    for one, many in zip(singly, batched):
        assert abs(one - many) < 1e-4
