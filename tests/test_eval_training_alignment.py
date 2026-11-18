"""Evaluation and training must agree on what a constraint means.

The molecular-design reward and the design evaluator both decide whether a
molecule has a requested functional group, matches a molecular weight and
contains a fragment. If they ever disagree, the number being optimised stops
being the number being reported — so these invariants are worth asserting
explicitly rather than trusting the shared import.
"""

import pytest
from rdkit import Chem

from lcb.evaluation.properties import (
    MW_TOL_DA,
    FunctionalGroupMatcher,
    molecular_weight,
    mw_matches,
)
from lcb.modelling.reward_utils import (
    calculate_mw_reward,
    check_functional_groups,
    default_func_groups,
    smiles_mw,
)


def test_the_evaluator_uses_the_training_smarts_catalog():
    """Same group names, same patterns — not a re-typed copy."""
    matcher = FunctionalGroupMatcher()
    assert set(matcher.known_names) == set(default_func_groups)


def test_every_catalog_pattern_compiles():
    """A typo'd SMARTS would silently never match, quietly zeroing a reward
    component for that group."""
    for name, patt in default_func_groups.items():
        assert patt is not None, name


@pytest.mark.parametrize(
    ("smiles", "group"),
    [
        ("CS(=O)(=O)O", "Sulfonic acid"),
        ("CC(=O)O", "Carboxylic acid"),
        ("CCN", "Amine"),
        ("CC=S", "Thial"),
    ],
)
def test_both_sides_agree_on_a_present_group(smiles, group):
    matcher = FunctionalGroupMatcher()
    assert matcher.has_all(smiles, [group])
    # The training side takes a Mol and scores an average match rate.
    mol = Chem.MolFromSmiles(smiles)
    assert check_functional_groups(mol, [group]) == pytest.approx(1.0)


def test_both_sides_agree_on_an_absent_group():
    matcher = FunctionalGroupMatcher()
    assert not matcher.has_all("CCO", ["Sulfonic acid"])
    mol = Chem.MolFromSmiles("CCO")
    assert check_functional_groups(mol, ["Sulfonic acid"]) == pytest.approx(0.0)


def test_molecular_weight_definitions_agree():
    """`properties.molecular_weight` and `reward_utils.smiles_mw` are used by
    the evaluator and the reward respectively on the same molecules."""
    for smiles in ("CCO", "c1ccccc1", "CC(=O)Nc1ccccc1"):
        mol = Chem.MolFromSmiles(smiles)
        assert molecular_weight(smiles) == pytest.approx(smiles_mw(mol), rel=1e-6)


def test_mw_tolerance_and_reward_sigma_are_the_same_constant():
    """The evaluator gates at +-MW_TOL_DA; the reward uses a Gaussian of the same
    width. If one is retuned without the other, "success" and "reward" diverge."""
    import inspect

    sig = inspect.signature(calculate_mw_reward)
    sigma = sig.parameters["sigma"].default
    assert sigma == MW_TOL_DA


def test_mw_gate_and_reward_agree_at_the_boundary():
    mw = molecular_weight("CCO")

    def reward_for(target):
        # The reward takes a dataframe row with the design constraints.
        return calculate_mw_reward({
            "smiles": "CCO",
            "desired_properties": {"mw": target},
        })

    # Just inside the tolerance: gate passes and the reward is non-trivial.
    assert mw_matches("CCO", mw + MW_TOL_DA * 0.5)
    inside = reward_for(mw + MW_TOL_DA * 0.5)

    # Far outside: gate fails and the reward is near zero.
    assert not mw_matches("CCO", mw + MW_TOL_DA * 4)
    outside = reward_for(mw + MW_TOL_DA * 4)

    assert inside > outside
    assert outside == pytest.approx(0.0, abs=1e-3)


def test_unknown_group_name_is_not_matched_on_both_sides():
    """Evaluation and training must treat an off-catalog name identically.

    Training used to raise `KeyError` here, which killed the whole batch for a
    single unknown name, while evaluation scored it as an unsatisfied
    constraint. Both now count it as not matched (training also warns).
    """
    matcher = FunctionalGroupMatcher()
    assert matcher.has_all("CCO", ["NoSuchGroup"]) is False

    mol = Chem.MolFromSmiles("CCO")
    assert check_functional_groups(mol, ["NoSuchGroup"]) == pytest.approx(0.0)
    # A mix of known-and-present and unknown averages to the partial rate.
    assert check_functional_groups(
        Chem.MolFromSmiles("CC(=O)O"), ["Carboxylic acid", "NoSuchGroup"]
    ) == pytest.approx(0.5)
