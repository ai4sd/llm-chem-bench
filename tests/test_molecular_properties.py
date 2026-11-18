"""RDKit descriptor helpers (`lcb.molecular_properties`).

These feed the RIPK3 case-study filters, so the counts are asserted against
molecules whose answers can be checked by hand rather than against whatever the
code currently returns.
"""

import pytest

from lcb import molecular_properties as mp
from lcb.evaluation.properties import molecular_weight

ETHANOL = "CCO"
BENZENE = "c1ccccc1"
NAPHTHALENE = "c1ccc2ccccc2c1"
ANTHRACENE = "c1ccc2cc3ccccc3cc2c1"
ACETANILIDE = "CC(=O)Nc1ccccc1"
PEROXIDE = "CCOOCC"


def test_weight_is_the_average_mass_not_the_exact_one():
    """Deliberately different from `evaluation.properties.molecular_weight`,
    which is monoisotopic; both are used, so neither should be "unified" away."""
    average = mp.weight(ETHANOL)
    exact = molecular_weight(ETHANOL)

    assert average == pytest.approx(46.07, abs=0.01)
    assert exact == pytest.approx(46.0419, abs=1e-3)
    assert average != exact


def test_logp_is_rounded():
    assert mp.logp(ETHANOL) == pytest.approx(round(mp.logp(ETHANOL), 4))


def test_hydrogen_bond_counts():
    assert mp.count_hbond_donor(ETHANOL) == 1  # the hydroxyl
    assert mp.count_hbond_donor(BENZENE) == 0
    assert mp.count_hbond_acceptor(ETHANOL) == 1
    assert mp.count_hbond_acceptor(BENZENE) == 0


def test_amide_bond_count():
    assert mp.count_amide_bonds(ACETANILIDE) == 1
    assert mp.count_amide_bonds(ETHANOL) == 0


def test_ring_counts():
    assert mp.count_rings(BENZENE) == 1
    assert mp.count_aromatic_rings(BENZENE) == 1
    assert mp.count_rings(NAPHTHALENE) == 2
    assert mp.count_aromatic_rings(NAPHTHALENE) == 2
    assert mp.count_rings(ETHANOL) == 0


def test_fused_aromatic_ring_count_counts_fusions_not_rings():
    """Naphthalene is one fusion, anthracene two; benzene none."""
    assert mp.count_fused_aromatic_rings(BENZENE) == 0
    assert mp.count_fused_aromatic_rings(NAPHTHALENE) == 1
    assert mp.count_fused_aromatic_rings(ANTHRACENE) == 2


def test_hetero_hetero_bond_count():
    assert mp.count_hetero_hetero_bonds(PEROXIDE) == 1  # the O-O bond
    assert mp.count_hetero_hetero_bonds(ETHANOL) == 0


def test_heavy_atom_count_excludes_hydrogens():
    assert mp.num_heavy_atoms(ETHANOL) == 3
    assert mp.num_heavy_atoms(BENZENE) == 6


def test_ligand_efficiency_scales_potency_by_size():
    """LE = 1.37 * pIC50 / heavy atoms, so the same potency on a smaller
    molecule scores higher."""
    small = mp.ligand_efficiency(ETHANOL, 7.0)
    large = mp.ligand_efficiency(ACETANILIDE, 7.0)

    assert small == pytest.approx(1.37 * 7.0 / 3, rel=1e-3)
    assert small > large
    # `le` is an alias of the same calculation.
    assert mp.le(ETHANOL, 7.0) == pytest.approx(small)


def test_ligand_lipophilicity_efficiency_subtracts_logp():
    assert mp.ligand_lipophilicity_efficiency(ETHANOL, 7.0) == pytest.approx(
        7.0 - mp.logp(ETHANOL), rel=1e-6
    )


def test_descriptors_raise_on_an_unparseable_smiles():
    """Documented behaviour: these helpers assume a valid SMILES and will throw
    rather than return a sentinel, so callers must validate first (the RIPK3
    pipeline canonicalises before it filters)."""
    with pytest.raises(Exception):
        mp.weight("not-a-molecule")
