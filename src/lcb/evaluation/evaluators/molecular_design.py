"""Molecular-design evaluator.

For each generated molecule we check, against the prompt's ``desired_properties``:

* affinity        -- BIMCA predicted binding vs desired affinity
* molecular weight -- within tolerance of desired ``mw``
* functional groups -- all desired ``fg`` present
* fragment        -- desired ``fragment`` present as a substructure
* synthesizability -- DFR score below the threshold (default < 3)

and combine them into a per-molecule success rate.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from ..binding import MolecularDesignScorers
from ..config import MW_TOL_DA
from ..properties import (
    FunctionalGroupMatcher,
    fragment_matches,
    molecular_weight,
    mw_matches,
)
from ..smiles import extract_smiles_from_tags


def _as_list(value: Any) -> List[str]:
    """Normalize an ``fg`` cell (numpy array / list / scalar / None) to a list."""
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return [str(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return [str(value)]


def _get(props: Any, key: str, default=None):
    if isinstance(props, dict):
        return props.get(key, default)
    return default


def _mean(values: List[float]) -> float:
    vals = [
        v
        for v in values
        if v is not None and not (isinstance(v, float) and math.isnan(v))
    ]
    return float(np.mean(vals)) if vals else float("nan")


def _rate(flags: pd.Series) -> float:
    return float(flags.sum()) / len(flags) if len(flags) else 0.0


def evaluate_molecular_design(
    df: pd.DataFrame,
    scorers: Optional[MolecularDesignScorers] = None,
    save_path: Optional[Path] = None,
    mw_tol_da: float = MW_TOL_DA,
    synth_threshold: float = 3.0,
    fg_matcher: Optional[FunctionalGroupMatcher] = None,
) -> Dict[str, float]:
    """Score generated molecules against their desired properties.

    ``scorers`` (BIMCA + DFR) may be ``None``, in which case affinity/synth
    metrics are reported as NaN and the overall success gate ignores them.
    """
    df = df.copy()
    fg_matcher = fg_matcher or FunctionalGroupMatcher()

    # --- structure ---------------------------------------------------------
    df["predicted_smiles"] = df["inference"].map(extract_smiles_from_tags)
    df["valid"] = df["predicted_smiles"].notna()

    # --- desired properties ------------------------------------------------
    df["desired_affinity"] = df["desired_properties"].map(lambda p: _get(p, "affinity"))
    df["desired_mw"] = df["desired_properties"].map(lambda p: _get(p, "mw"))
    df["desired_fg"] = df["desired_properties"].map(lambda p: _as_list(_get(p, "fg")))
    df["desired_fragment"] = df["desired_properties"].map(lambda p: _get(p, "fragment"))

    # --- property checks (structure-only, no learned models) ---------------
    df["mw_value"] = df["predicted_smiles"].map(molecular_weight)
    df["mw_ok"] = df.apply(
        lambda r: mw_matches(r["predicted_smiles"], r["desired_mw"], tol_da=mw_tol_da),
        axis=1,
    )
    df["fg_ok"] = df.apply(
        lambda r: fg_matcher.has_all(r["predicted_smiles"], r["desired_fg"]), axis=1
    )
    df["fragment_ok"] = df.apply(
        lambda r: fragment_matches(r["predicted_smiles"], r["desired_fragment"]), axis=1
    )

    # --- learned scorers (affinity + synthesizability) ---------------------
    if scorers is not None:
        proteins = df["protein"].fillna("").tolist()
        smiles = df["predicted_smiles"].fillna("").tolist()
        df["binding_affinity"] = scorers.binding.score_batch(smiles, proteins)
        df["synth_score"] = scorers.synth.score_batch(smiles)
    else:
        df["binding_affinity"] = float("nan")
        df["synth_score"] = float("nan")

    df["synth_ok"] = df["synth_score"] < synth_threshold
    # Affinity "meets desired": predicted >= requested (higher affinity is better).
    df["affinity_ok"] = df.apply(
        lambda r: bool(
            r["desired_affinity"] is not None
            and not (
                isinstance(r["binding_affinity"], float)
                and math.isnan(r["binding_affinity"])
            )
            and r["binding_affinity"] >= r["desired_affinity"]
        ),
        axis=1,
    )
    df["affinity_error"] = df.apply(
        lambda r: (
            abs(r["binding_affinity"] - r["desired_affinity"])
            if (
                r["desired_affinity"] is not None
                and not (
                    isinstance(r["binding_affinity"], float)
                    and math.isnan(r["binding_affinity"])
                )
            )
            else float("nan")
        ),
        axis=1,
    )
    # Reward-aligned: one-sided shortfall, 0 when predicted meets/beats desired.
    df["affinity_shortfall"] = df.apply(
        lambda r: (
            max(0.0, r["desired_affinity"] - r["binding_affinity"])
            if (
                r["desired_affinity"] is not None
                and not (
                    isinstance(r["binding_affinity"], float)
                    and math.isnan(r["binding_affinity"])
                )
            )
            else float("nan")
        ),
        axis=1,
    )

    # --- overall per-molecule success --------------------------------------
    gates = df["valid"] & df["mw_ok"] & df["fg_ok"] & df["fragment_ok"]
    if scorers is not None:
        gates = gates & df["synth_ok"] & df["affinity_ok"]
    df["success"] = gates

    n = len(df)
    has_scorers = scorers is not None
    nan = float("nan")
    metrics = {
        "validity": _rate(df["valid"]),
        "mw_match_rate": _rate(df["mw_ok"]),
        "mw_mae": _mean((df["mw_value"] - df["desired_mw"]).abs().tolist()),
        "fg_match_rate": _rate(df["fg_ok"]),
        "fragment_match_rate": _rate(df["fragment_ok"]),
        # Affinity/synth metrics are only meaningful when the learned scorers ran.
        "affinity_meets_desired_rate": _rate(df["affinity_ok"]) if has_scorers else nan,
        "affinity_mae": _mean(df["affinity_error"].tolist()) if has_scorers else nan,
        "affinity_shortfall_mae": _mean(df["affinity_shortfall"].tolist())
        if has_scorers
        else nan,
        "avg_binding_affinity": _mean(df["binding_affinity"].tolist())
        if has_scorers
        else nan,
        "synth_below_threshold_rate": _rate(df["synth_ok"]) if has_scorers else nan,
        "avg_synth_score": _mean(df["synth_score"].tolist()) if has_scorers else nan,
        "success_rate": _rate(df["success"]),
        "n_samples": n,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_json(save_path, orient="records", lines=True)
    logger.info(f"[mol_design] {metrics}")
    return metrics
