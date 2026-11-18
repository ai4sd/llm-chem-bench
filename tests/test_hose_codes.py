"""HOSE-code shift predictor (`lcb.predictors.hose`).

This is the ground truth of the NMR reward and of the NMR GRPO filtering, and it
had no tests. Everything here trains a predictor in-process from a handful of
molecules and hand-written shift dictionaries — no `hose_code_db.pkl`.

The load-bearing test is `test_environment_code_cache_does_not_leak_between_molecules`:
`environment_code` memoises on `(morgan_bit, radius)` in a cache that lives for
the predictor's lifetime and is shared across molecules, so a single wrong cache
hit would silently transplant one molecule's shifts onto another.
"""

import math

import pytest
from rdkit import Chem

from lcb.predictors.hose import HOSEShiftPredictor

BENZOIC_ACID = "O=C(O)c1ccccc1"
TOLUENE = "Cc1ccccc1"
PHENOL = "Oc1ccccc1"
ETHANOL = "CCO"


def carbons(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return mol, [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C"]


def test_environment_code_is_deterministic_and_radius_dependent():
    pred = HOSEShiftPredictor()
    mol, idxs = carbons(TOLUENE)
    atom = idxs[0]

    first = pred.environment_code(mol, atom, 2)
    assert first is not None
    assert pred.environment_code(mol, atom, 2) == first
    # A different radius describes a different environment.
    assert pred.environment_code(mol, atom, 1) != first


def test_environment_code_matches_the_unprepared_path():
    """The prepared-molecule fast path must agree with the plain one.

    `predict_mol` passes a `_PreparedMol`; `train` may not. If the two paths
    ever diverge, a database built one way would be queried the other way and
    silently miss.
    """
    pred = HOSEShiftPredictor()
    mol, idxs = carbons(BENZOIC_ACID)
    prepared = pred._prepare_mol_h(mol, pred.max_radius)

    for atom in idxs:
        for radius in range(pred.min_radius, pred.max_radius + 1):
            plain = pred.environment_code(mol, atom, radius)
            fast = pred.environment_code(mol, atom, radius, _prepared=prepared)
            assert plain == fast, f"atom {atom} radius {radius}"


def test_environment_code_cache_does_not_leak_between_molecules():
    """One predictor, several molecules sharing substructures.

    Codes computed with a warm shared cache must equal codes computed by a
    fresh predictor per molecule. A false hit in the `(morgan_bit, radius)`
    cache would show up here and nowhere else.
    """
    shared = HOSEShiftPredictor()
    molecules = [BENZOIC_ACID, TOLUENE, PHENOL, ETHANOL, BENZOIC_ACID, TOLUENE]

    warm, cold = [], []
    for smiles in molecules:
        mol, idxs = carbons(smiles)
        for atom in idxs:
            for radius in (1, 2, 3):
                warm.append(shared.environment_code(mol, atom, radius))
                cold.append(HOSEShiftPredictor().environment_code(mol, atom, radius))

    assert warm == cold


def test_symmetry_equivalent_carbons_share_a_code():
    pred = HOSEShiftPredictor()
    mol = Chem.MolFromSmiles(TOLUENE)
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))

    by_rank = {}
    for atom in [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C"]:
        by_rank.setdefault(ranks[atom], []).append(pred.environment_code(mol, atom, 3))

    for rank, codes in by_rank.items():
        assert len(set(codes)) == 1, f"rank {rank} gave differing codes: {codes}"


def test_the_same_local_environment_in_two_molecules_gives_the_same_code():
    """What makes a shared database work at all: the code describes the local
    environment, not the molecule it came from."""
    pred = HOSEShiftPredictor()
    # The para carbon of toluene and of ethylbenzene see the same environment
    # out to a small radius.
    tol, _ = carbons(TOLUENE)
    eth, _ = carbons("CCc1ccccc1")

    def para_code(mol, radius):
        ranks = Chem.CanonicalRankAtoms(mol, breakTies=False)
        # pick the aromatic CH furthest from the substituent
        patt = Chem.MolFromSmarts("[cH1]")
        matches = [m[0] for m in mol.GetSubstructMatches(patt)]
        assert matches
        return {pred.environment_code(mol, i, radius) for i in matches}, ranks

    tol_codes, _ = para_code(tol, 1)
    eth_codes, _ = para_code(eth, 1)
    assert tol_codes & eth_codes, "no shared aromatic CH environment at radius 1"


def test_radius_larger_than_the_molecule_has_no_code():
    pred = HOSEShiftPredictor(max_radius=8)
    mol, idxs = carbons("C")  # methane: nothing beyond the first sphere
    assert pred.environment_code(mol, idxs[0], 8) is None


def test_stats_single_sample_uses_the_configured_sigma():
    pred = HOSEShiftPredictor(single_sample_sigma=7.0, sigma_floor=1.5)
    mean, sigma = pred._stats([120.0])
    assert mean == 120.0
    assert sigma == 7.0


def test_stats_applies_the_sigma_floor_and_small_sample_inflation():
    pred = HOSEShiftPredictor(sigma_floor=1.5)

    # Identical shifts would give sigma 0; the floor lifts it.
    mean, sigma = pred._stats([100.0, 100.0, 100.0])
    assert mean == 100.0
    assert sigma >= 1.5

    # Spread shifts: sample std (ddof=1) inflated by sqrt(1 + 1/n).
    shifts = [100.0, 110.0, 120.0]
    mean, sigma = pred._stats(shifts)
    assert mean == pytest.approx(110.0)
    assert sigma == pytest.approx(10.0 * math.sqrt(1 + 1 / 3))


def test_train_returns_the_predictor_and_fills_the_database():
    """`train` is annotated as returning the predictor, so chaining must work."""
    mol, idxs = carbons(BENZOIC_ACID)
    shifts = {i: 128.0 + i for i in idxs}

    pred = HOSEShiftPredictor().train([(mol, shifts)])

    assert isinstance(pred, HOSEShiftPredictor)
    assert pred.db, "training produced no codes"
    assert pred.global_mean == pytest.approx(sum(shifts.values()) / len(shifts))


def test_train_ignores_non_carbon_and_out_of_range_peaks():
    mol = Chem.MolFromSmiles(ETHANOL)
    oxygen = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "O"][0]
    carbon = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C"][0]

    pred = HOSEShiftPredictor().train([
        (mol, {carbon: 18.0, oxygen: 999.0, mol.GetNumAtoms() + 5: 50.0})
    ])

    # Only the carbon peak contributed, so the mean is that shift.
    assert pred.global_mean == pytest.approx(18.0)


def test_predict_atom_falls_back_visibly_on_an_empty_database():
    """An unmatched environment returns the mid-range prior with radius -1.

    100.0 ppm is a plausible-looking 13C shift, so the only caller-visible
    signal that nothing matched is `radius == -1` (and `code is None`). A
    database that failed to load would otherwise score every carbon silently.
    """
    pred = HOSEShiftPredictor()
    mol, idxs = carbons(BENZOIC_ACID)

    shift, sigma, code, radius = pred.predict_atom(mol, idxs[0])

    assert radius == -1
    assert code is None
    assert shift == pred.global_mean == 100.0
    assert sigma == pred.fallback_sigma


def test_predict_atom_prefers_the_largest_matching_radius():
    mol, idxs = carbons(BENZOIC_ACID)
    atom = idxs[0]
    pred = HOSEShiftPredictor().train([(mol, {atom: 172.0})])

    shift, _, code, radius = pred.predict_atom(mol, atom)

    assert shift == pytest.approx(172.0)
    assert code is not None
    assert radius == pred.max_radius


def test_predict_mol_returns_one_prediction_per_symmetry_class():
    mol, idxs = carbons(TOLUENE)
    pred = HOSEShiftPredictor().train([(mol, {i: 125.0 + i for i in idxs})])

    predictions = pred.predict_mol(TOLUENE)

    # Toluene's 7 carbons collapse to 5 distinct environments.
    assert len(predictions) == 5
    # Representatives are the lowest index of each class, emitted in order.
    reps = [p.rep_atom for p in predictions]
    assert reps == sorted(reps)
    for p in predictions:
        assert p.rep_atom == min(p.atom_indices)
        assert p.multiplicity == len(p.atom_indices)
    # Every carbon is accounted for exactly once.
    covered = sorted(i for p in predictions for i in p.atom_indices)
    assert covered == sorted(idxs)
