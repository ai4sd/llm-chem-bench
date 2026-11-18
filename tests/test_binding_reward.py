import math
from typing import Callable

import numpy as np
import pytest

from lcb.modelling.reward_tasks import BINDING_SIGMA, binding_reward_func


class TestBindingRewardFunc:
    """Test suite for binding_reward_func"""

    @pytest.fixture
    def mock_affinity_predictor(self) -> Callable[..., list[float]]:
        """Create a mock affinity predictor"""

        def predictor(smiles, proteins):  # noqa: ARG001
            # Return mock affinities based on number of inputs
            return [7.5] * len(smiles)

        return predictor

    @pytest.fixture
    def mock_synthesizability_predictor(self):
        """Create a mock synthesizability predictor"""

        def predictor(smiles):
            # Return mock synthesizability scores
            return [0.3] * len(smiles)

        return predictor

    @pytest.fixture
    def basic_inputs(self):
        """Create basic test inputs"""
        ground_truth = ["CC(C)Cc1ccc(cc1)C(C)C(=O)O"]
        completions = ["<smiles>CC(C)Cc1ccc(cc1)C(C)C(=O)O</smiles>"]
        binding_proteins = [
            "MGSLLALLALLLLWGAVAEGPAKKVLTLEGDLVLGGLFPVHQKGGPAEDCGPVNEHRGIQRLEAMLFALDRINRDPHLLPGVRLGAHILDSCSKDTHALEQALDFVRASLSRGADGSRHICPDGSYATHGDAPTAITGVIGGSYSDVSIQVANLLRLFQIPQISYASTSAKLSDKSRYDYFARTVPPDFFQAKAMAEILRFFNWTYVSTVASEGDYGETGIEAFELEARARNICVATSEKVGRAMSRAAFEGVVRALLQKPSARVAVLFTRSEDARELLAASQRLNASFTWVASDGWGALESVVAGSEGAAEGAITIELASYPISDFASYFQSLDPWNNSRNPWFREFWEQRFRCSFRQRDCAAHSLRAVPFEQESKIMFVVNAVYAMAHALHNMHRALCPNTTRLCDAMRPVNGRRLYKDFVLNVKFDAPFRPADTHNEVRFDRFGDGIGRYNIFTYLRAGSGRYRYQKVGYWAEGLTLDTSLIPWASPSAGPLPASRCSEPCLQNEVKSVQPGEVCCWLCIPCQPYEYRLDEFTCADCGLGYWPNASLTGCFELPQEYIRWGDAWAVGPVTIACLGALATLFVLGVFVRHNATPVVKASGRELCYILLGGVFLCYCMTFIFIAKPSTAVCTLRRLGLGTAFSVCYSALLTKTNRIARIFGGAREGAQRPRFISPASQVAICLALISGQLLIVVAWLVVEAPGTGKETAPERREVVTLRCNHRDASMLGSLAYNVLLIALCTLYAFKTRKCPENFNEAKFIGFTMYTTCIIWLAFLPIFYVTSSDYRVQTTTMCVSVSLSGSVVLGCLFAPKLHIILFQPQKNVVSHRAPTSRFGSAAARASSSLGQGSGSQFVPTVCNGREVVDSTTSSL"
        ]
        desired_properties = [
            {"mw": 206.28, "fg": ["Carboxylic acid"], "affinity": 7.5, "fragment": None}
        ]
        ligand_dataset = set()

        return {
            "ground_truth": ground_truth,
            "completions": completions,
            "binding_proteins": binding_proteins,
            "desired_properties": desired_properties,
            "ligand_dataset": ligand_dataset,
        }

    def test_binding_reward_basic(
        self, basic_inputs, mock_affinity_predictor, mock_synthesizability_predictor
    ):
        """Test basic binding reward calculation"""
        rewards = binding_reward_func(
            ground_truth=basic_inputs["ground_truth"],
            completions=basic_inputs["completions"],
            binding_proteins=basic_inputs["binding_proteins"],
            desired_properties=basic_inputs["desired_properties"],
            protein_binding_affinity_pred=mock_affinity_predictor,
            ligand_dataset=basic_inputs["ligand_dataset"],
            synthesizability_pred=mock_synthesizability_predictor,
            synthesizability_threshold=0.5,
        )

        assert isinstance(rewards, list)
        assert len(rewards) == len(basic_inputs["ground_truth"])
        assert all(isinstance(r, (float, np.floating)) for r in rewards)
        assert all(0 <= r <= 2 for r in rewards)
        assert math.isclose(rewards[0], 2, abs_tol=0.01)

    def test_binding_reward_invalid_smiles(
        self, basic_inputs, mock_affinity_predictor, mock_synthesizability_predictor
    ):
        """Test handling of invalid SMILES"""
        basic_inputs["completions"] = ["<smiles>INVALID_SMILES</smiles>"]

        rewards = binding_reward_func(
            ground_truth=basic_inputs["ground_truth"],
            completions=basic_inputs["completions"],
            binding_proteins=basic_inputs["binding_proteins"],
            desired_properties=basic_inputs["desired_properties"],
            protein_binding_affinity_pred=mock_affinity_predictor,
            ligand_dataset=basic_inputs["ligand_dataset"],
            synthesizability_pred=mock_synthesizability_predictor,
            synthesizability_threshold=0.5,
        )

        # Should return zero reward for invalid SMILES
        assert rewards[0] == 0.0

    def test_binding_reward_long_smiles(
        self, basic_inputs, mock_affinity_predictor, mock_synthesizability_predictor
    ):
        """Test filtering of overly long SMILES"""
        # Create a very long SMILES string (>256 characters)
        long_smiles = "C" * 300
        basic_inputs["completions"] = [f"<smiles>{long_smiles}</smiles>"]

        rewards = binding_reward_func(
            ground_truth=basic_inputs["ground_truth"],
            completions=basic_inputs["completions"],
            binding_proteins=basic_inputs["binding_proteins"],
            desired_properties=basic_inputs["desired_properties"],
            protein_binding_affinity_pred=mock_affinity_predictor,
            ligand_dataset=basic_inputs["ligand_dataset"],
            synthesizability_pred=mock_synthesizability_predictor,
            synthesizability_threshold=0.5,
        )

        # Should return zero reward for too long SMILES
        assert rewards[0] == 0.0

    def test_binding_reward_duplicate_ligand(
        self, basic_inputs, mock_affinity_predictor, mock_synthesizability_predictor
    ):
        """Test filtering of ligands already in dataset"""
        smiles = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
        basic_inputs["ligand_dataset"] = {smiles}

        rewards = binding_reward_func(
            ground_truth=basic_inputs["ground_truth"],
            completions=basic_inputs["completions"],
            binding_proteins=basic_inputs["binding_proteins"],
            desired_properties=basic_inputs["desired_properties"],
            protein_binding_affinity_pred=mock_affinity_predictor,
            ligand_dataset=basic_inputs["ligand_dataset"],
            synthesizability_pred=mock_synthesizability_predictor,
            synthesizability_threshold=0.5,
        )

        # Should return zero reward for duplicate ligand
        assert rewards[0] == 0.0

    def test_binding_reward_mw_constraint(
        self, basic_inputs, mock_affinity_predictor, mock_synthesizability_predictor
    ):
        """Test molecular weight constraint filtering"""
        # Set MW constraint that's far from actual MW
        basic_inputs["desired_properties"][0]["mw"] = 100.0  # Actual is ~206

        rewards = binding_reward_func(
            ground_truth=basic_inputs["ground_truth"],
            completions=basic_inputs["completions"],
            binding_proteins=basic_inputs["binding_proteins"],
            desired_properties=basic_inputs["desired_properties"],
            protein_binding_affinity_pred=mock_affinity_predictor,
            ligand_dataset=basic_inputs["ligand_dataset"],
            synthesizability_pred=mock_synthesizability_predictor,
            synthesizability_threshold=0.5,
        )

        # A far-off MW costs the (capped) MW component and, because the binding
        # term is gated on the structural reward, scales the affinity credit
        # down with it -- so the reward drops but stays well above zero.
        matched = binding_reward_func(
            ground_truth=basic_inputs["ground_truth"],
            completions=basic_inputs["completions"],
            binding_proteins=basic_inputs["binding_proteins"],
            desired_properties=[
                {**basic_inputs["desired_properties"][0], "mw": 206.28}
            ],
            protein_binding_affinity_pred=mock_affinity_predictor,
            ligand_dataset=basic_inputs["ligand_dataset"],
            synthesizability_pred=mock_synthesizability_predictor,
            synthesizability_threshold=0.5,
        )[0]
        assert 0.0 < rewards[0] < matched

    def test_binding_reward_with_fragment_constraint(
        self, basic_inputs, mock_affinity_predictor, mock_synthesizability_predictor
    ):
        """Test fragment constraint filtering"""
        # Add a fragment that should be present in the molecule
        basic_inputs["desired_properties"][0]["fragment"] = (
            "*c1ccc(*)cc1"  # Benzene ring with two attachments
        )

        rewards = binding_reward_func(
            ground_truth=basic_inputs["ground_truth"],
            completions=basic_inputs["completions"],
            binding_proteins=basic_inputs["binding_proteins"],
            desired_properties=basic_inputs["desired_properties"],
            protein_binding_affinity_pred=mock_affinity_predictor,
            ligand_dataset=basic_inputs["ligand_dataset"],
            synthesizability_pred=mock_synthesizability_predictor,
            synthesizability_threshold=0.5,
        )

        # Should pass fragment check and return 2.0
        assert math.isclose(rewards[0], 2.0, abs_tol=0.01)

    def test_binding_reward_missing_fragment(
        self, basic_inputs, mock_affinity_predictor, mock_synthesizability_predictor
    ):
        """Test filtering when required fragment is missing"""
        # Add a fragment that's NOT in the molecule
        basic_inputs["desired_properties"][0]["fragment"] = "C1CCCCC1"  # Cyclohexane

        rewards = binding_reward_func(
            ground_truth=basic_inputs["ground_truth"],
            completions=basic_inputs["completions"],
            binding_proteins=basic_inputs["binding_proteins"],
            desired_properties=basic_inputs["desired_properties"],
            protein_binding_affinity_pred=mock_affinity_predictor,
            ligand_dataset=basic_inputs["ligand_dataset"],
            synthesizability_pred=mock_synthesizability_predictor,
            synthesizability_threshold=0.5,
        )

        # The requested cyclohexane fragment is absent, so the fragment term is
        # (almost) unpaid and the gate scales the binding credit down with it:
        # the reward drops below the all-constraints-met 2.0 but stays positive.
        assert 0.0 < rewards[0] < 2.0

    def test_binding_reward_multiple_completions(
        self, mock_affinity_predictor, mock_synthesizability_predictor
    ):
        """Test with multiple completions"""
        ground_truth = ["SMILES1", "SMILES2", "SMILES3"]
        completions = [
            "<smiles>CC(C)Cc1ccc(cc1)C(C)C(=O)O</smiles>",
            "<smiles>INVALID</smiles>",
            "<smiles>CCO</smiles>",
        ]
        binding_proteins = ["PROTEIN"] * 3
        desired_properties = [
            {
                "mw": 206.28,
                "fg": ["Carboxylic acid"],
                "affinity": 7.5,
                "fragment": None,
            },
            {"mw": 100.0, "fg": [], "affinity": 7.0, "fragment": None},
            {"mw": 46.07, "fg": ["Alcohol"], "affinity": 6.5, "fragment": None},
        ]
        ligand_dataset = set()

        rewards = binding_reward_func(
            ground_truth=ground_truth,
            completions=completions,
            binding_proteins=binding_proteins,
            desired_properties=desired_properties,
            protein_binding_affinity_pred=mock_affinity_predictor,
            ligand_dataset=ligand_dataset,
            synthesizability_pred=mock_synthesizability_predictor,
            synthesizability_threshold=0.5,
        )

        assert len(rewards) == 3
        # The invalid completion is filtered out before scoring and keeps a
        # flat zero; the two parseable ones are scored.
        assert rewards[1] == 0
        assert rewards[0] > 0.0
        assert rewards[2] > 0.0

    def test_binding_reward_affinity_calculation(
        self, basic_inputs, mock_synthesizability_predictor
    ):
        """Test that reward is calculated correctly based on affinity difference"""

        def affinity_predictor(smiles, proteins):  # noqa: ARG001
            # Return affinity close to desired (7.5)
            return [7.6] * len(smiles)

        rewards = binding_reward_func(
            ground_truth=basic_inputs["ground_truth"],
            completions=basic_inputs["completions"],
            binding_proteins=basic_inputs["binding_proteins"],
            desired_properties=basic_inputs["desired_properties"],
            protein_binding_affinity_pred=affinity_predictor,
            ligand_dataset=basic_inputs["ligand_dataset"],
            synthesizability_pred=mock_synthesizability_predictor,
            synthesizability_threshold=0.5,
        )

        # The affinity reward is one-sided: meeting or beating the requested
        # affinity earns full credit, so 7.6 against a target of 7.5 scores the
        # same as hitting it exactly (design 1.0 + binding 1.0).
        assert math.isclose(rewards[0], 2.0, abs_tol=0.01)

    def test_binding_reward_affinity_shortfall_decays(
        self, basic_inputs, mock_synthesizability_predictor
    ):
        """Falling short of the target decays as exp(-shortfall / BINDING_SIGMA)."""

        def affinity_predictor(smiles, proteins):  # noqa: ARG001
            return [6.5] * len(smiles)  # 1.0 below the requested 7.5

        rewards = binding_reward_func(
            ground_truth=basic_inputs["ground_truth"],
            completions=basic_inputs["completions"],
            binding_proteins=basic_inputs["binding_proteins"],
            desired_properties=basic_inputs["desired_properties"],
            protein_binding_affinity_pred=affinity_predictor,
            ligand_dataset=basic_inputs["ligand_dataset"],
            synthesizability_pred=mock_synthesizability_predictor,
            synthesizability_threshold=0.5,
        )

        expected = 1.0 + np.exp(-1.0 / BINDING_SIGMA)
        assert math.isclose(rewards[0], expected, abs_tol=0.01)

    def test_binding_reward_empty_inputs(
        self, mock_affinity_predictor, mock_synthesizability_predictor
    ):
        """Test with empty inputs"""
        rewards = binding_reward_func(
            ground_truth=[],
            completions=[],
            binding_proteins=[],
            desired_properties=[],
            protein_binding_affinity_pred=mock_affinity_predictor,
            ligand_dataset=set(),
            synthesizability_pred=mock_synthesizability_predictor,
            synthesizability_threshold=0.5,
        )

        assert rewards == []


# Made with Bob


def test_known_ligand_is_rejected_in_any_spelling():
    """The novelty filter compares canonical forms.

    It used to test the raw completion against a reference set that holds
    canonical SMILES, so a non-canonical spelling of a known ligand slipped
    through and collected the full design reward.
    """
    from rdkit import Chem

    canonical = Chem.MolToSmiles(Chem.MolFromSmiles("CC(C)Cc1ccc(cc1)C(C)C(=O)O"))
    non_canonical = "OC(=O)C(C)c1ccc(CC(C)C)cc1"  # same molecule, written backwards
    assert non_canonical != canonical  # same molecule, different spelling

    rewards = binding_reward_func(
        ground_truth=[canonical, canonical],
        completions=[
            f"<smiles>{canonical}</smiles>",
            f"<smiles>{non_canonical}</smiles>",
        ],
        binding_proteins=["MSEQ", "MSEQ"],
        desired_properties=[
            {"mw": 206.28, "fg": ["Carboxylic acid"], "affinity": 7.5, "fragment": None}
        ]
        * 2,
        protein_binding_affinity_pred=lambda smiles, proteins: [7.5] * len(smiles),  # noqa: ARG005
        ligand_dataset={canonical},
        synthesizability_pred=lambda smiles: [0.3] * len(smiles),
        synthesizability_threshold=0.5,
    )

    assert rewards == [0, 0], "a known ligand must score zero however it is spelled"
