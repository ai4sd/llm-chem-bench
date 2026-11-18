from lcb.evaluation.properties import (
    FunctionalGroupMatcher,
    fragment_matches,
    molecular_weight,
    mw_matches,
)


def test_molecular_weight():
    mw = molecular_weight("CCO")  # ethanol ~46.07
    assert mw is not None and 45.0 < mw < 47.0
    assert molecular_weight("bad") is None


def test_mw_matches_tolerance():
    # The tolerance is absolute (Da), not relative: ethanol MW ~46.07.
    assert mw_matches("CCO", 46.0, tol_da=10.0)
    assert not mw_matches("CCO", 100.0, tol_da=10.0)
    # A missing target is not a free pass.
    assert not mw_matches("CCO", None)
    assert not mw_matches(None, 46.0)


def test_mw_matches_default_tolerance_is_absolute():
    # Default MW_TOL_DA is 30 Da, so a 50 Da miss fails but a 20 Da one passes.
    assert mw_matches("CCO", 66.0)
    assert not mw_matches("CCO", 100.0)


def test_mw_matches_boundary_is_inclusive():
    mw = molecular_weight("CCO")
    assert mw_matches("CCO", mw + 30.0, tol_da=30.0)
    assert not mw_matches("CCO", mw + 30.001, tol_da=30.0)


def test_functional_group_sulfonic_acid():
    matcher = FunctionalGroupMatcher()
    # Methanesulfonic acid contains a sulfonic acid group.
    assert matcher.has_all("CS(=O)(=O)O", ["Sulfonic acid"])
    # Ethanol does not.
    assert not matcher.has_all("CCO", ["Sulfonic acid"])


def test_functional_group_multiple_required():
    matcher = FunctionalGroupMatcher()
    # Molecule with both a carboxylic acid and an aromatic amine.
    mol = "Nc1ccccc1C(=O)O"  # anthranilic acid
    # "Amine" is the catalog's name for this group; there is no "Aromatic amine".
    assert matcher.has_all(mol, ["Carboxylic acid", "Amine"])
    assert not matcher.has_all(mol, ["Carboxylic acid", "Sulfonic acid"])


def test_functional_group_empty_and_unknown():
    matcher = FunctionalGroupMatcher()
    assert matcher.has_all("CCO", [])  # nothing required -> True
    assert not matcher.has_all("CCO", ["NoSuchGroup"])  # unknown name -> False
    assert not matcher.has_all(None, ["Sulfonic acid"])


def test_functional_group_custom_catalog():
    matcher = FunctionalGroupMatcher(catalog={"Any nitrogen": "[#7]"})
    assert matcher.has_all("CCN", ["Any nitrogen"])
    assert not matcher.has_all("CCO", ["Any nitrogen"])


def test_fragment_matches_with_wildcards():
    # Fragment with attachment points from the benchmark example.
    frag = "*N1CC(*)(*)NC1=O"
    # A molecule containing that piperazinone-like core should match.
    mol_with = "CN1CC(C)(C)NC1=O"
    assert fragment_matches(mol_with, frag)
    # An unrelated molecule should not.
    assert not fragment_matches("CCO", frag)


def test_fragment_matches_edge_cases():
    assert fragment_matches("CCO", None)  # no fragment required -> True
    assert not fragment_matches(None, "CCO")
