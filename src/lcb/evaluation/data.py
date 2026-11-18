"""Benchmark data loading and message handling.

Text benchmarks are loaded by their frameworks; everything here is for the
parquet-backed tasks (nmr, rxn_fwd, rxn_retro, molecular design).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .config import BenchmarkSpec, detect_parquet_benchmark
from .smiles import extract_product_from_message


def sanitize_messages(messages: Any) -> List[Dict[str, str]]:
    """Reduce a benchmark ``messages`` value to plain ``{role, content}`` dicts.

    The parquet stores extra keys (e.g. ``eval_func``) and may store the list as
    a numpy array; chat templates only want ``role``/``content``.
    """
    if messages is None:
        return []
    if hasattr(messages, "tolist"):  # numpy array
        messages = messages.tolist()
    clean = []
    for msg in messages:
        if hasattr(msg, "item"):
            msg = msg.item()
        clean.append({"role": msg["role"], "content": msg["content"]})
    return clean


def first_user_content(messages: Any) -> str:
    """Content of the first message (the question prompt)."""
    msgs = sanitize_messages(messages)
    return msgs[0]["content"] if msgs else ""


def retro_desired_product(messages: Any) -> Optional[str]:
    """Extract the canonical target product from a retro prompt's messages."""
    return extract_product_from_message(first_user_content(messages))


def load_benchmark(path: Path, spec: Optional[BenchmarkSpec] = None) -> pd.DataFrame:
    """Load a benchmark parquet and attach its :class:`BenchmarkSpec`.

    The returned frame carries a ``.attrs['spec']`` entry so downstream code
    knows which evaluator to use.
    """
    path = Path(path)
    df = pd.read_parquet(path)
    if spec is None:
        spec = detect_parquet_benchmark(path.stem, list(df.columns))
    if spec is None:
        raise ValueError(
            f"Could not route parquet {path.name!r} to a benchmark; "
            f"columns={list(df.columns)}. Pass an explicit BenchmarkSpec."
        )
    df.attrs["spec"] = spec
    df.attrs["source_path"] = str(path)
    return df


def discover_parquets(data_dir: Path) -> Dict[str, Path]:
    """Map benchmark name -> parquet path for every routable file in a folder."""
    data_dir = Path(data_dir)
    found: Dict[str, Path] = {}
    for path in sorted(data_dir.glob("*.parquet")):
        try:
            columns = list(pd.read_parquet(path, columns=None).head(0).columns)
        except Exception:
            columns = None
        spec = detect_parquet_benchmark(path.stem, columns)
        if spec is not None:
            found[spec.name] = path
    return found


def subsample(
    df: pd.DataFrame, max_samples: Optional[int], seed: int = 42
) -> pd.DataFrame:
    """Deterministically subsample a frame for smoke tests (keeps ``.attrs``).

    ``random_state=seed`` fixes both which rows are picked and their order, so a
    given ``(df, max_samples, seed)`` always yields the same subset - inference
    and evaluation therefore agree, and a resumed run re-derives the same rows.
    """
    if max_samples is None or len(df) <= max_samples:
        return df
    attrs = dict(df.attrs)
    out = df.sample(n=max_samples, random_state=seed).reset_index(drop=True)
    out.attrs.update(attrs)
    return out
