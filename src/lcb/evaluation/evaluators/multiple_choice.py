"""Multiple-choice evaluator (MMLU / MMLU-Pro): A-J letter exact match.

The parquet prompt already renders the question and its ``A: … B: …`` choices;
``target`` holds the correct letter (a 1-element array). We strip the model's
reasoning trace and take the last standalone A-J letter as its answer.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
from loguru import logger

from ..smiles import bootstrap_ci, clean_trace

# Explicit "Answer: X" wins if present; else fall back to the last bare A-J letter.
_ANSWER_MARKER_RE = re.compile(r"answer\s*[:\-]?\s*\(?([A-J])\b", re.IGNORECASE)
_BARE_LETTER_RE = re.compile(r"(?<![A-Za-z])([A-J])(?![A-Za-z])")


def _first(target) -> Optional[str]:
    """Unwrap a target (scalar or 1-element array) to its upper-cased letter."""
    if target is None:
        return None
    if hasattr(target, "tolist"):
        target = target.tolist()
    if isinstance(target, (list, tuple)):
        target = target[0] if target else None
    return str(target).strip().upper() if target is not None else None


def _predicted_letter(inference: str) -> Optional[str]:
    """Best-effort A-J answer from a raw model response."""
    text = clean_trace(inference)
    marker = _ANSWER_MARKER_RE.findall(text)
    if marker:
        return marker[-1].upper()
    bare = _BARE_LETTER_RE.findall(text)
    return bare[-1].upper() if bare else None


def evaluate_multiple_choice(
    df: pd.DataFrame, save_path: Optional[Path] = None
) -> Dict[str, float]:
    """Exact-match accuracy of the predicted vs target answer letter."""
    df = df.copy()
    df["prediction"] = df["inference"].map(_predicted_letter)
    df["target_letter"] = df["target"].map(_first)
    df["correct"] = (df["prediction"] == df["target_letter"]) & df[
        "target_letter"
    ].notna()

    n = len(df)
    metrics = {
        "accuracy": float(df["correct"].sum()) / n if n else 0.0,
        "accuracy_ci95": bootstrap_ci(df["correct"].astype(float).tolist()),
        # Fraction with no parseable A-J answer (format/abstention failures).
        "no_answer_rate": float(df["prediction"].isna().sum()) / n if n else 0.0,
        "n_samples": n,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_json(save_path, orient="records", lines=True)
    logger.info(f"[mcq] {metrics}")
    return metrics
