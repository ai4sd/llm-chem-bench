"""NMR evaluator: structure elucidation scored by canonical SMILES exact match.

Identical scoring to forward reaction prediction (target is the target SMILES),
so this is a thin, explicitly-named wrapper.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from .reaction import evaluate_reaction_forward


def evaluate_nmr(
    df: pd.DataFrame, save_path: Optional[Path] = None, pass_at_ks=(1, 2, 5, 10)
) -> Dict[str, float]:
    """Canonical SMILES exact-match pass@k of predicted vs target structure.

    Stereochemistry is stripped from both sides: NMR structure elucidation does
    not fix stereo, so stereoisomers must count as a match. Also reports Morgan
    Tanimoto similarity (``tanimoto_top1`` / best-of-samples ``tanimoto``) so
    near-misses are credited and results compare to top-1-Tanimoto NMR papers,
    and ``formula_match`` (the prompt states the molecular formula, so a valid
    answer must at least reproduce it).
    """
    return evaluate_reaction_forward(
        df,
        save_path=save_path,
        pass_at_ks=pass_at_ks,
        strip_stereo=True,
        compute_tanimoto=True,
        compute_formula=True,
    )
