"""SMILES parsing / cleaning utilities.

Everything here is pure Python + RDKit and is unit-tested; the heavier
model-driven pieces live in :mod:`lcb.evaluation.forward_model` and
:mod:`lcb.evaluation.binding`.
"""

from __future__ import annotations

import os
import re
from functools import partial
from math import comb
from typing import List, Optional

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# Tokens the models emit around reasoning traces and answers.
# ---------------------------------------------------------------------------
END_REASONING_TOKENS = ["<|think_end|>", "</think>", "assistantfinal"]
ANSWER_START_TOKENS = ["<|answer_start|>", "<smiles>"]
ANSWER_END_TOKENS = ["<|answer_end|>", "</smiles>"]

_SMILES_TAG_RE = re.compile(r"<smiles>(.*?)</smiles>", re.DOTALL)

# Standard Molecular-Transformer / Schwaller SMILES atom-level tokenizer regex.
_SMI_TOKEN_RE = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])"
)

# Longest SMILES we will parse: predictions longer than this are treated as
# degenerate (runaway generations) and can blow up RDKit (e.g. "Too many rings
# open at once" on MolToSmiles). The bound is inclusive -- a string of exactly
# this length is accepted -- and it is shared with the reward side
# (lcb.modelling.reward_utils, lcb.modelling.reward_tasks) so training and
# evaluation agree on what counts as a molecule. This value used to be
# duplicated under a second name and compared with a mix of `>` and `>=`,
# so a 256-character SMILES was valid in some paths and invalid in others.
MAX_SMILES_LEN = 256


def canonicalize(smiles: Optional[str], strip_stereo: bool = False) -> Optional[str]:
    """Return the RDKit canonical SMILES, or ``None`` if it does not parse.

    ``strip_stereo=True`` drops all stereochemistry (``@``/``@@`` and E/Z) by
    emitting a non-isomeric SMILES, so stereoisomers compare as equal.
    """
    if not smiles or not isinstance(smiles, str):
        return None
    smiles = smiles.strip()
    if len(smiles) > MAX_SMILES_LEN:
        return None
    # A real SMILES has no internal whitespace. RDKit otherwise parses "SMILES
    # name" form, so prose like "I would say ..." silently becomes iodine and
    # scores as a valid prediction. Reject it as unparseable instead.
    if any(ch.isspace() for ch in smiles):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, isomericSmiles=not strip_stereo)
    except Exception:
        # MolToSmiles can raise (not just return None), e.g. ValueError on
        # "Too many rings open at once" for pathological generations.
        return None


def canonicalize_multicomponent(smiles: Optional[str]) -> str:
    """Canonicalize a possibly multi-component (``A.B.C``) SMILES.

    Each component is canonicalized independently; invalid components are
    dropped. Returns ``""`` when nothing parses or the string is degenerate.
    """
    if not smiles or not isinstance(smiles, str) or len(smiles) > MAX_SMILES_LEN:
        return ""
    parts = []
    for component in smiles.split("."):
        canon = canonicalize(component)
        if canon is not None:
            parts.append(canon)
    return ".".join(parts)


# ---------------------------------------------------------------------------
# Parallel batch canonicalization.
#
# RDKit's MolFromSmiles/MolToSmiles are CPU-bound and hold the GIL, so threads
# don't help -- we fan out over processes. Only SMILES strings cross the process
# boundary (cheap IPC), so this scales ~linearly with cores on millions of rows.
# ---------------------------------------------------------------------------
# Below this many items, Pool startup (spawn on macOS) costs more than it saves.
_PARALLEL_MIN = 5000


def _default_workers() -> int:
    """CPU count that respects cgroup/affinity limits (clusters cap CPUs)."""
    try:
        return len(os.sched_getaffinity(0))  # Linux: honours affinity/cgroups
    except AttributeError:  # macOS/Windows have no sched_getaffinity
        return os.cpu_count() or 1


def _pmap(func, items: List, workers: Optional[int]):
    """Parallel map over ``items``, falling back to serial for small inputs.

    ``workers=1`` forces serial (useful for tests/debugging).
    """
    items = items if isinstance(items, list) else list(items)
    workers = workers or _default_workers()
    if workers == 1 or len(items) < _PARALLEL_MIN:
        return [func(x) for x in items]
    import multiprocessing as mp

    # Chunk coarsely so IPC overhead stays negligible vs per-item RDKit cost.
    chunksize = max(256, len(items) // (workers * 8) + 1)
    with mp.Pool(workers) as pool:
        return pool.map(func, items, chunksize)


def canonicalize_many(
    smiles: List[Optional[str]],
    strip_stereo: bool = False,
    workers: Optional[int] = None,
) -> List[Optional[str]]:
    """Parallel :func:`canonicalize` over a list; result is aligned to input."""
    return _pmap(partial(canonicalize, strip_stereo=strip_stereo), smiles, workers)


def canonicalize_multicomponent_many(
    smiles: List[Optional[str]], workers: Optional[int] = None
) -> List[str]:
    """Parallel :func:`canonicalize_multicomponent` over a list."""
    return _pmap(canonicalize_multicomponent, smiles, workers)


def extract_smiles_str(text: Optional[str]) -> Optional[str]:
    """Raw SMILES from the last ``<smiles>...</smiles>`` tag (no canonicalization).

    Use this when the caller canonicalizes later in a batched/parallel pass, so
    RDKit isn't invoked serially per row during extraction.
    """
    if not text:
        return None
    matches = _SMILES_TAG_RE.findall(text)
    return matches[-1].strip() if matches else None


def extract_smiles_from_tags(text: Optional[str]) -> Optional[str]:
    """Return the canonical SMILES inside the last ``<smiles>...</smiles>`` tag."""
    if not text:
        return None
    matches = _SMILES_TAG_RE.findall(text)
    if not matches:
        return None
    return canonicalize(matches[-1].strip())


def extract_product_from_message(content: str) -> Optional[str]:
    """Extract the (canonical) product SMILES from a retro question prompt.

    The prompt looks like::

        What reactants would you use to synthesize <smiles>PRODUCT</smiles>?
    """
    match = _SMILES_TAG_RE.search(content)
    raw = match.group(1).strip() if match else content.split()[-1].strip("?.")
    return canonicalize(raw)


def clean_trace(trace: Optional[str]) -> str:
    """Strip the reasoning trace and answer/SMILES wrapper tokens from a response.

    Mirrors the reference harness: drop everything up to the end-of-reasoning
    marker, then, if an answer/SMILES opener is present, keep only what follows
    it and remove the closing tags.
    """
    if not trace:
        return ""

    for token in END_REASONING_TOKENS:
        if token in trace:
            trace = trace.split(token)[-1]

    for token in ANSWER_START_TOKENS:
        if token in trace:
            trace = trace.split(token)[-1]
            for end_token in ANSWER_END_TOKENS:
                trace = trace.replace(end_token, "")
            break

    return trace.strip()


# ---------------------------------------------------------------------------
# Molecular-Transformer style tokenization (space-separated atoms).
# ---------------------------------------------------------------------------
def smi_tokenize(smiles: str) -> str:
    """Space-separate a SMILES string into atom-level tokens (MT convention)."""
    tokens = _SMI_TOKEN_RE.findall(smiles)
    return " ".join(tokens)


def smi_detokenize(tokenized: str) -> str:
    """Undo :func:`smi_tokenize`."""
    return tokenized.replace(" ", "")


def exact_match_accuracy(predictions: List[str], targets: List[str]) -> float:
    """Canonical exact-match accuracy between two equal-length SMILES lists."""
    if not targets:
        return 0.0
    correct = 0
    for pred, target in zip(predictions, targets):
        p, t = canonicalize(pred), canonicalize(target)
        if p is not None and t is not None and p == t:
            correct += 1
    return correct / len(targets)


_MORGAN = None


def tanimoto(smiles_a: Optional[str], smiles_b: Optional[str]) -> Optional[float]:
    """Morgan (radius=2, 2048-bit) Tanimoto between two SMILES.

    Returns ``None`` if either SMILES is missing/unparseable. Fingerprint matches
    the NMR reward (``lcb.modelling.reward_nmr``) so eval and training agree.
    """
    global _MORGAN
    # isinstance guard: a NaN target (float) is truthy, so `not smiles` misses it
    # and MolFromSmiles raises on the non-str type instead of returning None.
    if (
        not isinstance(smiles_a, str)
        or not isinstance(smiles_b, str)
        or not smiles_a
        or not smiles_b
    ):
        return None
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    if _MORGAN is None:
        _MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ma, mb = Chem.MolFromSmiles(smiles_a), Chem.MolFromSmiles(smiles_b)
    if ma is None or mb is None:
        return None
    return float(
        DataStructs.TanimotoSimilarity(
            _MORGAN.GetFingerprint(ma), _MORGAN.GetFingerprint(mb)
        )
    )


# "formula" case-insensitive; the token must start uppercase and contain a digit
# (every formula in these benchmarks does) so we don't grab the next English word.
_FORMULA_RE = re.compile(r"[Ff]ormula\s+([A-Z][A-Za-z]*[0-9][A-Za-z0-9]*)")


def molecular_formula(smiles: Optional[str]) -> Optional[str]:
    """Hill-notation molecular formula of a SMILES (with implicit Hs), or None."""
    if not smiles or not isinstance(smiles, str) or len(smiles) > MAX_SMILES_LEN:
        return None
    from rdkit.Chem import rdMolDescriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    # Strip charges/isotopes are kept as RDKit reports them; that matches the
    # prompt formula (neutral closed-shell molecules in these benchmarks).
    return rdMolDescriptors.CalcMolFormula(mol)


def formula_from_prompt(text: Optional[str]) -> Optional[str]:
    """The molecular formula stated in an NMR prompt ("...with formula C19H20O7...")."""
    if not text:
        return None
    m = _FORMULA_RE.search(text)
    return m.group(1) if m else None


def bootstrap_ci(
    values: List[float], n_boot: int = 1000, seed: int = 42, alpha: float = 0.05
):
    """95% bootstrap CI of the mean of ``values`` as ``[lo, hi]`` (None if empty).

    Deterministic: fixed-seed numpy RNG so a rerun gives the same interval.
    """
    if not values:
        return None
    import numpy as np

    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return [float(lo), float(hi)]


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al. 2021, HumanEval).

    ``n`` samples drawn, ``c`` of them correct; returns the probability that at
    least one of a random size-``k`` subset is correct. Exact via ``math.comb``.
    """
    if k > n:
        raise ValueError(f"pass@{k} needs at least {k} samples, got n={n}")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)
