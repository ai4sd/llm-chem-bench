"""Molecular property checks for the molecular-design benchmark.

Covers molecular weight, functional-group presence and fragment (substructure)
matching. Affinity and synthesizability come from learned models and live in
:mod:`lcb.evaluation.binding`.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

from rdkit import Chem, RDLogger

# Source of truth for both MW and FG: the training reward uses these, so eval must
# too, or the benchmark scores a different objective than was optimised.
from lcb.evaluation.config import MW_TOL_DA as _MW_TOL_DA
from lcb.modelling.reward_utils import default_func_groups, smiles_mw

RDLogger.DisableLog("rdApp.*")


def molecular_weight(smiles: Optional[str]) -> Optional[float]:
    """Exact (monoisotopic) MW, matching the training reward's ``smiles_mw``.

    ``None`` if the SMILES is invalid.
    """
    if not smiles or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    return float(smiles_mw(mol)) if mol is not None else None


# Absolute Da tolerance = the training reward's MW Gaussian sigma (reward_utils
# calculate_mw_reward). A hard gate at 1 sigma marks the band where that reward is
# still meaningfully above zero, so "mw_ok" tracks what training pushed toward.
MW_TOL_DA = _MW_TOL_DA  # re-exported for callers of this module


def mw_matches(
    smiles: Optional[str], desired_mw: Optional[float], tol_da: float = MW_TOL_DA
) -> bool:
    """True if the molecule's MW is within ``tol_da`` Daltons of ``desired_mw``."""
    if desired_mw is None:
        return False
    mw = molecular_weight(smiles)
    if mw is None:
        return False
    return abs(mw - desired_mw) <= tol_da


class FunctionalGroupMatcher:
    """Detects named functional groups via SMARTS substructure matching."""

    def __init__(self, catalog: Optional[Dict[str, str]] = None):
        """Build the matcher, defaulting to the training reward's SMARTS catalog."""
        # Default to the training reward's catalog (pre-compiled Mol patterns) so
        # names/definitions match what was optimised. A str->SMARTS override is
        # still accepted and compiled.
        if catalog is None:
            self._patterns: Dict[str, Chem.Mol] = dict(default_func_groups)
            return
        self._patterns = {}
        for name, smarts in catalog.items():
            query = Chem.MolFromSmarts(smarts)
            if query is None:
                raise ValueError(
                    f"Invalid SMARTS for functional group {name!r}: {smarts!r}"
                )
            self._patterns[name] = query

    def has_group(self, mol: Chem.Mol, name: str) -> bool:
        """True if ``mol`` contains the named group. Unknown names -> ``False``."""
        query = self._patterns.get(name)
        if query is None:
            return False
        return mol.HasSubstructMatch(query)

    def has_all(self, smiles: Optional[str], names: Iterable[str]) -> bool:
        """True if the molecule contains every named group in ``names``."""
        names = [n for n in names if n]
        if not names:
            return True
        if not smiles or not isinstance(smiles, str):
            return False
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False
        return all(self.has_group(mol, name) for name in names)

    @property
    def known_names(self) -> List[str]:
        """Names of all functional groups this matcher knows."""
        return list(self._patterns)


def _fragment_query(fragment: str) -> Optional[Chem.Mol]:
    """Build a substructure query from a fragment SMILES/SMARTS.

    Attachment points are written as ``*`` in the benchmark (e.g.
    ``*N1CC(*)(*)NC1=O``). Parsed as SMARTS, ``*`` means "any atom", which is
    exactly the desired attachment-point semantics.
    """
    if not fragment:
        return None
    query = Chem.MolFromSmarts(fragment)
    if query is not None:
        return query
    # Fall back: parse as SMILES (dummy atoms become atomic number 0).
    return Chem.MolFromSmiles(fragment)


def fragment_matches(smiles: Optional[str], fragment: Optional[str]) -> bool:
    """True if the fragment is present as a substructure of the molecule."""
    if not fragment or not isinstance(fragment, str):
        return True
    if not smiles or not isinstance(smiles, str):
        return False
    mol = Chem.MolFromSmiles(smiles)
    query = _fragment_query(fragment)
    if mol is None or query is None:
        return False
    return mol.HasSubstructMatch(query)
