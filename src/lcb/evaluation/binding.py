"""Learned scorers for the molecular-design benchmark.

Wraps the ``lcb`` reward functions used in the reference harness:

* affinity          -- ``lcb.modelling.oracle_binding`` (BIMCA)
* synthesizability  -- ``lcb.modelling.oracle_synthesizability`` (DFR)

Both are imported lazily so the package imports without ``lcb`` installed.
"""

from __future__ import annotations

import gc
from typing import List, Optional

import numpy as np
import tqdm
from loguru import logger


def _scalar(result):
    """Coerce a reward-function result to a float scalar."""
    if isinstance(result, (list, tuple, np.ndarray)):
        return float(result[0])
    return float(result)


def _as_list(result, n: int) -> List[float]:
    """Coerce a reward-function result over ``n`` inputs to a list of ``n`` floats."""
    if isinstance(result, (list, tuple, np.ndarray)):
        vals = [float(x) for x in result]
    else:  # a lone scalar for a size-1 batch
        vals = [float(result)]
    if len(vals) != n:
        raise ValueError(f"reward function returned {len(vals)} scores for {n} inputs")
    return vals


# Underlying learned models comfortably take batches this size in one forward pass.
_BATCH_SIZE = 512


def _batched(reward_fn, n: int, desc: str = "score", **columns) -> List[float]:
    """Run ``reward_fn`` over parallel ``columns`` in chunks, preserving order.

    ``columns`` maps a reward-fn kwarg (e.g. ``smiles``) to its full list. Rows
    where any column is falsy (empty SMILES/protein) score NaN and are never sent
    to the model. Returns one float per input row, in order.
    """
    keys = list(columns)
    scores = [float("nan")] * n
    valid_idx = [i for i in range(n) if all(columns[k][i] for k in keys)]
    for start in tqdm.tqdm(range(0, len(valid_idx), _BATCH_SIZE), desc=desc):
        idx = valid_idx[start : start + _BATCH_SIZE]
        batch = {k: [columns[k][i] for i in idx] for k in keys}
        out = _as_list(reward_fn(**batch), len(idx))
        for i, v in zip(idx, out):
            scores[i] = v
    return scores


class BindingScorer:
    """BIMCA protein-ligand binding affinity oracle."""

    def __init__(self, model_path: str):
        """Load the BiMCA affinity oracle from `model_path`."""
        from lcb.modelling.oracle_binding import (
            create_reward_function as create_reward_function_bind,
        )

        logger.info(f"[binding] loading BIMCA affinity model from {model_path}")
        self._reward_fn = create_reward_function_bind(model_path=model_path)

    def score(self, smiles: str, protein: str) -> float:
        """Predicted binding affinity for one (ligand, protein) pair."""
        if not smiles or not protein:
            return float("nan")
        return _scalar(self._reward_fn(smiles=[smiles], proteins=[protein]))

    def score_batch(self, smiles: List[str], proteins: List[str]) -> List[float]:
        """Batched affinity over parallel (ligand, protein) lists, order preserved."""
        return _batched(
            self._reward_fn,
            len(smiles),
            desc="binding",
            smiles=smiles,
            proteins=proteins,
        )


class SynthesizabilityScorer:
    """DFR synthesizability scorer (lower is more synthesizable)."""

    def __init__(self, model_path: str):
        """Load the DFRscore synthesizability model from `model_path`."""
        from lcb.modelling.oracle_synthesizability import (
            create_reward_function as create_reward_function_syn,
        )

        logger.info(f"[binding] loading DFR synthesizability model from {model_path}")
        self._reward_fn = create_reward_function_syn(model_path=model_path)

    def score(self, smiles: str) -> float:
        """DFRscore for one molecule; NaN for an empty SMILES."""
        if not smiles:
            return float("nan")
        return _scalar(self._reward_fn(smiles=[smiles]))

    def score_batch(self, smiles: List[str]) -> List[float]:
        """Batched synthesizability over a SMILES list, order preserved."""
        return _batched(self._reward_fn, len(smiles), desc="synth", smiles=smiles)


class MolecularDesignScorers:
    """Bundle of the learned scorers, with tidy loading/unloading."""

    def __init__(self, bimca_model_path: str, dfr_model_path: str):
        """Load both molecular-design scorers."""
        self.binding = BindingScorer(bimca_model_path)
        self.synth = SynthesizabilityScorer(dfr_model_path)

    def unload(self):
        """Drop both scorers and free their GPU memory."""
        self.binding = None
        self.synth = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def build_scorers(config) -> Optional[MolecularDesignScorers]:
    """Build the learned scorers, or ``None`` if paths are not configured."""
    if not (config.bimca_model_path and config.dfr_model_path):
        logger.warning("[binding] BIMCA/DFR paths not set - skipping learned scorers")
        return None
    return MolecularDesignScorers(config.bimca_model_path, config.dfr_model_path)
