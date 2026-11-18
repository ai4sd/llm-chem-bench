"""Runnable self-checks for the fixed smiles_similarity, the forward reaction-centre
reward, and the rxnmapper route-diversity signatures.

    python -m lcb.modelling.test_forward_reward
"""

from lcb.modelling.reward_fwd_react_center import reaction_center_reward_func
from lcb.modelling.reward_retro_route_diversity import route_signatures
from lcb.modelling.reward_utils import canonical, smiles_similarity


def test_smiles_similarity():
    ethanol, ethanol_alt = "CCO", "OCC"  # same molecule, different string
    assert smiles_similarity([ethanol], [ethanol_alt]) == [1.0]  # canonical exact match
    assert smiles_similarity([ethanol], ["not_a_smiles"]) == [0.0]  # invalid pred
    assert smiles_similarity([ethanol], ["C" * 300]) == [0.0]  # over-length pred
    r = smiles_similarity([ethanol], ["CCCCCO"])[0]  # valid but wrong
    assert 0.0 < r < 1.0, r


def test_canonical_len():
    assert canonical("OCC") == "CCO"
    assert canonical("C" * 257) is None
    assert canonical("garbage(((") is None


def test_forward_reaction_center():
    # forward framing: shared side = reactants, pred/gt = product
    reactants = ["CC(=O)OC(C)=O.OC(=O)c1ccccc1O"]
    product = ["CC(=O)Oc1ccccc1C(=O)O"]  # aspirin
    stub = lambda x: [None] * len(x)  # noqa: E731 -- no rxnmapper needed for these

    assert reaction_center_reward_func(product, reactants, product, mapper=stub) == [
        1.0
    ]
    assert reaction_center_reward_func(["xxx"], reactants, product, mapper=stub) == [
        0.0
    ]
    r = reaction_center_reward_func(["CCO"], reactants, product, mapper=stub)[0]
    assert 0.0 <= r <= 0.8, r


def test_route_signatures_group_by_disconnection():
    # route_signatures maps reactants>>product and keys the changed bond by the PRODUCT
    # (shared) side. A stub returns a fixed mapped reaction with one product bond formed,
    # independent of the reactants, so two reagent-different routes collapse to one route.
    p = "CC(=O)Oc1ccccc1C(=O)O"

    def stub(
        rxns,
    ):  # bond {2,3} exists in product but not in reactants -> one changed bond
        return ["[CH3:1][OH:2].[CH3:3]Br>>[CH3:1][O:2][CH3:3]" for _ in rxns]

    reactants = ["CC(=O)OC(C)=O.OC(=O)c1ccccc1O", "CC(=O)Cl.OC(=O)c1ccccc1O"]
    sigs = route_signatures(reactants, [p, p], mapper=stub)
    assert sigs[0] == sigs[1] and not isinstance(sigs[0], tuple), (
        sigs
    )  # same disconnection

    # mapping unavailable -> fall back to reactant-set identity (distinct sets differ)
    sigs_fb = route_signatures(reactants, [p, p], mapper=lambda x: [None] * len(x))
    assert sigs_fb[0] != sigs_fb[1], sigs_fb


if __name__ == "__main__":
    test_smiles_similarity()
    test_canonical_len()
    test_forward_reaction_center()
    test_route_signatures_group_by_disconnection()
    print("all reward self-checks passed")
