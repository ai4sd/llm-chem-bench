from itertools import combinations

from rdkit import Chem
from rdkit.Chem import Crippen, Lipinski
from rdkit.Chem.Descriptors import MolWt
from rdkit.Chem.rdMolDescriptors import (
    CalcNumAmideBonds,
    CalcNumAromaticRings,
    CalcNumHeavyAtoms,
    CalcNumRings,
)


def logp(smi: str) -> float:
    """
    Compute the logp.

    Args:
        smi: The molecule as SMILES.
    """
    mol = Chem.MolFromSmiles(smi)
    return round(Crippen.MolLogP(mol), 4)


def weight(smi: str) -> float:
    """
    Compute the molecular weight (Dalton).

    Args:
        smi: The molecule as SMILES.
    """
    mol = Chem.MolFromSmiles(smi)
    return MolWt(mol)


def count_hbond_donor(smi: str) -> int:
    """
    Count the number of hydrogen bond donors.

    Args:
        smi: The molecule as SMILES.

    Returns:
        int: The number of hydrogen bond donors in the molecule.
    """
    mol = Chem.MolFromSmiles(smi)
    num_hdonors = Lipinski.NumHDonors(mol)
    return num_hdonors


def count_hbond_acceptor(smi: str) -> int:
    """
    Count the number of hydrogen bond acceptors.

    Args:
        smi: The molecule as SMILES.

    Returns:
        int: The number of hydrogen bond acceptors in the molecule.
    """
    mol = Chem.MolFromSmiles(smi)
    num_hacceptors = Lipinski.NumHAcceptors(mol)
    return num_hacceptors


def count_amide_bonds(smi: str) -> int:
    """
    Count the number of amide bonds in a molecule.

    Args:
        smi: The molecule as SMILES.

    Returns:
        int: The number of amide bonds in the molecule.
    """
    mol = Chem.MolFromSmiles(smi)
    return CalcNumAmideBonds(mol)


def count_fused_aromatic_rings(smi: str) -> int:
    """
    Count the number of fused aromatic rings in a molecule.

    Arguments:
        smi: The molecule as SMILES.
    Returns:
        int: The number of fused aromatic rings in the molecule
            (share at least two atoms).
    """
    mol = Chem.MolFromSmiles(smi)
    fused_rings = 0
    ring_indices = [ring for ring in mol.GetRingInfo().AtomRings()]
    for ring1, ring2 in combinations(ring_indices, 2):
        if len(set(ring1).intersection(set(ring2))) > 1:
            fused_rings += 1
    return fused_rings


def count_aromatic_rings(smi: str) -> int:
    """
    Count the number of aromatic rings in a molecule.

    Arguments:
        smi: The molecule as SMILES.
    Returns:
        int: The number of aromatic rings in the molecule
    """
    mol = Chem.MolFromSmiles(smi)
    aromatic_rings = CalcNumAromaticRings(mol)

    return aromatic_rings


def count_rings(smi: str) -> int:
    """
    Count the number of rings in a molecule.

    Arguments:
        smi: The molecule as SMILES.
    Returns:
        int: The number of rings in the molecule
    """
    mol = Chem.MolFromSmiles(smi)

    return CalcNumRings(mol)


def count_hetero_hetero_bonds(smi: str) -> int:
    """
    Count the number of hetero-hetero bonds in a molecule, i.e., all
    bonds that neither involve carbon nor hydrogen.

    Args:
        smi: The molecule as SMILES.

    Returns:
        int: The number of hetero-hetero bonds in the molecule.
    """
    mol = Chem.MolFromSmiles(smi)
    hetero_hetero_bond_count = 0
    for bond in mol.GetBonds():
        begin_atom = bond.GetBeginAtom()
        end_atom = bond.GetEndAtom()
        if (
            begin_atom.GetAtomicNum() != 1
            and end_atom.GetAtomicNum() != 1
            and begin_atom.GetAtomicNum() != 6
            and end_atom.GetAtomicNum() != 6
        ):
            hetero_hetero_bond_count += 1
    return hetero_hetero_bond_count


def num_heavy_atoms(smi: str) -> int:
    """Calculate number of heavy atoms."""
    return CalcNumHeavyAtoms(Chem.MolFromSmiles(smi))


def ligand_efficiency(smi: str, pic50: float) -> float:
    """Calculate ligand efficiency from SMILES and pIC50."""
    return (1.37 / num_heavy_atoms(smi)) * pic50


def ligand_lipophilicity_efficiency(smi: str, pic50: float) -> float:
    """Calculate LLE from SMILES and pIC50."""
    return pic50 - logp(smi)


def le(smi: str, pic50: float) -> float:
    """Alias to ligand efficiency."""
    return ligand_efficiency(smi, pic50)
