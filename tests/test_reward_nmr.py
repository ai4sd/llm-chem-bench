"""NMR structure-elucidation reward (`lcb.modelling.reward_nmr`).

Replaces the pre-refactor file of the same name, which contained no assertions
and loaded a HOSE database from an absolute path on another machine.

Everything here drives the real reward with a canned predictor (see
`FakeHosePredictor` in conftest), so the arithmetic is exercised without the
`hose_code_db.pkl` oracle. The reward is deliberately composite, so the tests
pin the gates and the orderings that carry the training signal rather than
re-deriving the final float.
"""

import numpy as np
import pytest
from rdkit import Chem

from lcb.modelling.reward_nmr import (
    RewardConfig,
    _carbon_count,
    _drop_stereo,
    _histogram,
    _parse_c13,
    compute_reward,
    precompute_reference,
    spectral_report,
)

# Ground truth: ethyl acetate, 4 carbons with well separated shifts.
GT = "CCOC(C)=O"
GT_SHIFTS = [171.0, 60.4, 21.0, 14.2]


def spectra_for(predictor_spectra):
    """Build the canned-spectrum mapping keyed by canonical SMILES."""
    return {
        Chem.MolToSmiles(Chem.MolFromSmiles(smi)): [(s, 1) for s in shifts]
        for smi, shifts in predictor_spectra.items()
    }


@pytest.fixture
def predictor(fake_hose_predictor):
    """A predictor that reproduces the GT spectrum exactly, and a shifted one
    for a same-formula isomer."""
    return fake_hose_predictor(
        spectra_for({
            GT: GT_SHIFTS,
            "CCC(=O)OC": [173.0, 52.0, 27.0, 9.0],  # methyl propanoate, also C4H8O2
            "CCCCO": [62.0, 35.0, 19.0, 14.0],  # butanol: C4, different formula
        })
    )


def _reference(predictor, cfg=None):
    cfg = cfg or RewardConfig()
    return precompute_reference(
        gt_smiles=GT,
        observed=GT_SHIFTS,
        predictor=predictor,
        formula_c=4,
        cfg=cfg,
    )


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def test_parse_c13_never_captures_proton_shifts():
    prompt = (
        "with 1H-NMR at 7.77 2H | 1.47 8H and 13C-NMR at 154.2 | 150.9 | 28.0. "
        "Identify the structure as SMILES."
    )
    assert _parse_c13(prompt) == [154.2, 150.9, 28.0]
    assert _parse_c13("no spectrum here") == []


def test_drop_stereo_collapses_stereoisomers():
    assert _drop_stereo("C[C@H](N)C(=O)O") == _drop_stereo("C[C@@H](N)C(=O)O")
    # An unparseable string is returned unchanged rather than raising.
    assert _drop_stereo("not a smiles") == "not a smiles"


def test_carbon_count_counts_only_carbons():
    assert _carbon_count(Chem.MolFromSmiles(GT)) == 4
    assert _carbon_count(Chem.MolFromSmiles("O")) == 0


def test_histogram_is_a_normalised_distribution():
    cfg = RewardConfig()
    hist = _histogram([10.0, 20.0, 170.0], cfg.hist_edges)
    assert hist.sum() == pytest.approx(1.0)
    # Empty input gives zeros, not NaN.
    assert _histogram([], cfg.hist_edges).sum() == 0.0


def test_spectral_report_of_an_empty_prediction_is_neutral():
    cfg = RewardConfig()
    rep = spectral_report([], GT_SHIFTS, cfg)
    assert rep.matched_quality == 0.0
    # rank_score defaults to the neutral 0.5 rather than 0 (nothing to rank).
    assert rep.rank_score == 0.5


# --------------------------------------------------------------------------- #
#  Gates
# --------------------------------------------------------------------------- #
def test_unparseable_candidate_gets_the_invalid_penalty(predictor):
    cfg = RewardConfig()
    ref = _reference(predictor, cfg)

    out = compute_reward("not-a-molecule", GT_SHIFTS, ref, predictor, cfg)

    assert out.valid is False
    assert out.reward == cfg.invalid_reward


def test_wrong_carbon_count_is_graded_and_short_circuits(predictor):
    """The formula is given, so a wrong carbon count is a hard constraint: the
    penalty scales with |dC| (to give a gradient) and the spectral terms are
    never computed."""
    cfg = RewardConfig()
    ref = _reference(predictor, cfg)

    one_off = compute_reward("CCCO", GT_SHIFTS, ref, predictor, cfg)  # 3 carbons
    two_off = compute_reward("CCO", GT_SHIFTS, ref, predictor, cfg)  # 2 carbons

    assert one_off.formula_ok is False
    assert one_off.reward == pytest.approx(cfg.formula_penalty * 1)
    assert two_off.reward == pytest.approx(cfg.formula_penalty * 2)
    assert two_off.reward < one_off.reward  # further off is worse
    # Short-circuited: the spectral components were never filled in.
    assert one_off.spectral == 0.0


def test_formula_penalty_is_floored(predictor):
    cfg = RewardConfig()
    ref = _reference(predictor, cfg)

    # 20 carbons off would be -2.0 unfloored.
    out = compute_reward("C" * 24, GT_SHIFTS, ref, predictor, cfg)
    assert out.reward == pytest.approx(cfg.formula_penalty_floor)


# --------------------------------------------------------------------------- #
#  Scoring
# --------------------------------------------------------------------------- #
def test_exact_match_scores_above_a_same_formula_isomer(predictor):
    """The ordering the reward exists to produce."""
    cfg = RewardConfig()
    ref = _reference(predictor, cfg)

    exact = compute_reward(GT, GT_SHIFTS, ref, predictor, cfg)
    isomer = compute_reward("CCC(=O)OC", GT_SHIFTS, ref, predictor, cfg)

    assert exact.exact is True
    assert exact.exact_bonus == pytest.approx(cfg.exact_match_bonus)
    assert isomer.exact is False
    assert exact.reward > isomer.reward


def test_exact_match_is_stereo_insensitive_by_default(predictor):
    """1D 13C rarely determines stereochemistry, so a stereoisomer of the
    ground truth still counts as exact."""
    cfg = RewardConfig()
    gt_stereo = "C[C@H](O)CC"
    pred = type(predictor)(spectra_for({gt_stereo: [70.0, 32.0, 23.0, 10.0]}))
    ref = precompute_reference(
        gt_smiles=gt_stereo,
        observed=[70.0, 32.0, 23.0, 10.0],
        predictor=pred,
        formula_c=4,
        cfg=cfg,
    )

    out = compute_reward("C[C@@H](O)CC", [70.0, 32.0, 23.0, 10.0], ref, pred, cfg)
    assert out.exact is True


def test_reward_components_are_reported_for_logging(predictor):
    cfg = RewardConfig()
    ref = _reference(predictor, cfg)

    out = compute_reward(GT, GT_SHIFTS, ref, predictor, cfg)

    # The breakdown the GRPO logs surface; all finite, spectral in [0, ~1].
    for field in ("reward", "spectral", "completeness", "structural", "reliability"):
        assert np.isfinite(getattr(out, field)), field
    assert 0.0 <= out.completeness <= 1.0
    assert out.valid and out.formula_ok


def test_precompute_reference_rejects_an_unparseable_ground_truth(predictor):
    with pytest.raises(ValueError):
        precompute_reference(
            gt_smiles="???",
            observed=GT_SHIFTS,
            predictor=predictor,
            formula_c=4,
            cfg=RewardConfig(),
        )


def test_reward_config_is_frozen():
    """`compute_reward` takes `cfg=RewardConfig()` as a default argument, so the
    same instance is shared by every default call. Freezing it means a caller
    cannot mutate the tunables out from under every other caller; tuning is done
    by constructing a new config with `dataclasses.replace`.
    """
    import dataclasses

    cfg = RewardConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.w_hack = 0.0

    tuned = dataclasses.replace(cfg, w_hack=0.0)
    assert tuned.w_hack == 0.0
    assert cfg.w_hack != 0.0
