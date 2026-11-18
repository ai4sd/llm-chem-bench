"""
Atom-mapping (RXNMapper) based reaction-center reward for GRPO.

`reaction_center_reward_func` scores only the *change* between the two sides of a
reaction (the reaction center), so it does not saturate on the shared scaffold.

Design invariants:
  * Correctness dominates: an exact (canonical) match always scores 1.0, and any
    non-exact answer is capped strictly below 1.0.
  * Invalid / over-length (>256) SMILES -> 0.0 (no random noise).
  * Unparseable ground truth -> 0.0 (data bug; filter upstream).

All SMILES are canonicalised (max length 256) via lcb.modelling.reward_utils.canonical.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable, Optional, Sequence

from rdkit import Chem, RDLogger
from rdkit.Chem import rdChemReactions
from rdkit.DataStructs import TanimotoSimilarity
from rxnmapper import RXNMapper

from lcb.modelling.reward_utils import canonical, extract_smiles

RDLogger.DisableLog("rdApp.*")  # silence RDKit parse spam during training


# Pluggable atom mapper: maps "lhs>>rhs" reaction SMILES to atom-mapped reactions.
# Default is RXNMapper, imported lazily so the module loads without torch installed.
Mapper = Callable[[Sequence[str]], list[Optional[str]]]


@lru_cache(maxsize=1)
def get_rxnmapper() -> Mapper:
    """Return a cached batched atom-mapping function backed by RXNMapper."""
    _rxn = RXNMapper()

    def _map(rxns: Sequence[str]) -> list[Optional[str]]:
        out: list[Optional[str]] = []
        BATCH = 4096  # batch for throughput; modest to bound memory
        for i in range(0, len(rxns), BATCH):
            chunk = list(rxns[i : i + BATCH])
            try:
                res = _rxn.get_attention_guided_atom_maps(chunk)
                out.extend(r.get("mapped_rxn") for r in res)
            except Exception:
                out.extend([None] * len(chunk))
        return out

    return _map


def _lhs_atom_keys(r) -> dict:
    """Map each mapped LHS atom's map-number to a key that is STABLE across independent
    RXNMapper runs on the same shared reactants.

    RXNMapper emits a different atom ordering (and different map numbers) for each RHS,
    so neither GetIdx nor the map number is comparable across the true and predicted
    reactions. The canonical rank of the atom within the shared molecule (computed with
    map numbers stripped) is a property of the graph, hence invariant to that ordering.
    """
    rc = Chem.Mol(r)  # copy preserves GetIdx alignment
    for a in rc.GetAtoms():
        a.SetAtomMapNum(0)  # map numbers must not perturb the canonical rank
    ranks = list(Chem.CanonicalRankAtoms(rc, breakTies=True))
    return {
        a.GetAtomMapNum(): ranks[a.GetIdx()] for a in r.GetAtoms() if a.GetAtomMapNum()
    }


def _changed_bonds(mapped_lhs: str, mapped_rhs: str) -> Optional[dict]:
    """Changed bonds keyed by a canonical-rank pair on the shared LHS molecule (stable
    across mapper runs on identical LHS), valued by the (before, after) bond order tuple."""
    r = Chem.MolFromSmiles(mapped_lhs)
    p = Chem.MolFromSmiles(mapped_rhs)
    if r is None or p is None:
        return None

    mapnum_to_key = _lhs_atom_keys(r)

    def bonds(mol):
        d = {}
        for b in mol.GetBonds():
            m1 = b.GetBeginAtom().GetAtomMapNum()
            m2 = b.GetEndAtom().GetAtomMapNum()
            if m1 and m2:
                d[frozenset((m1, m2))] = b.GetBondTypeAsDouble()
        return d

    rb, pb = bonds(r), bonds(p)
    changed = {}
    for key in set(rb) | set(pb):
        ro, po = rb.get(key, 0.0), pb.get(key, 0.0)
        if ro != po:
            keys = [mapnum_to_key.get(m) for m in key]
            if None not in keys:  # both atoms trace to the shared (LHS) side
                changed[frozenset(keys)] = (ro, po)
    return changed


def _bond_set_f1(true_c: dict, pred_c: dict) -> Optional[float]:
    """Strict F1 over (atom-index-pair, bond-order-change) tuples.

    Returns None (-> caller falls back to the difference-fingerprint tanimoto) when the
    TRUE centre is empty: atom-removing/adding transformations (nitro reduction, loss of a
    leaving group, ...) leave no shared-atom bond change to score against, so F1 would be a
    meaningless 0. The fingerprint fallback still captures those net changes.
    """
    if not true_c:
        return None  # no ground-truth reaction centre to score against
    T = set(true_c.items())
    P = set(pred_c.items())
    if not P:
        return 0.0
    inter = len(T & P)
    if inter == 0:
        return 0.0
    prec = inter / len(P)
    rec = inter / len(T)
    return 2 * prec * rec / (prec + rec)


def _reaction_diff_tanimoto(rxn_true: str, rxn_pred: str) -> float:
    """Mapper-free fallback: tanimoto between reaction *difference* fingerprints,
    which cancel the shared scaffold and capture the net transformation."""
    try:
        rt = rdChemReactions.ReactionFromSmarts(rxn_true, useSmiles=True)
        rp = rdChemReactions.ReactionFromSmarts(rxn_pred, useSmiles=True)
        if rt is None or rp is None:
            return 0.0
        ft = rdChemReactions.CreateDifferenceFingerprintForReaction(rt)
        fp = rdChemReactions.CreateDifferenceFingerprintForReaction(rp)

        return float(TanimotoSimilarity(ft, fp))
    except Exception:
        return 0.0


def reaction_center_reward_func(
    completions: Sequence[str],
    reactants: Sequence[str],
    ground_truth: Sequence[str],
    *,
    mapper: Optional[Mapper] = None,
    shaping_cap: float = 0.8,
    **kwargs,
) -> list[float]:
    """Reaction-center reward.

        reward = 1.0                       if canonical(pred) == canonical(gt)
               = shaping_cap * F1(centers) scoring only the changed bonds
               = shaping_cap * diff_fp_tan fallback if atom-mapping is unavailable
               = 0.0                       if pred/gt/shared invalid or over-length

    `reactants` is the SHARED side of the reaction for each example (forward: the
    reactants; retro: the product), placed on the LHS so atom indices are stable
    across the true and predicted reactions. `completions` provide the varying
    (predicted) side, scored against `ground_truth`.
    """
    if mapper is None:
        mapper = get_rxnmapper()

    # All three inputs may arrive as raw text with <smiles>...</smiles> tags (ground
    # truth is often a full sentence). extract_smiles is a no-op on a bare SMILES, so
    # applying it everywhere is safe and idempotent.
    preds = [extract_smiles(c) for c in completions]
    n = len(preds)

    can_shared = [canonical(extract_smiles(r)) for r in reactants]
    can_gt = [canonical(extract_smiles(g)) for g in ground_truth]
    can_pred = [canonical(p) for p in preds]

    rewards: list[float] = [0.0] * n
    need_map_idx: list[int] = []
    rxn_true: list[str] = []
    rxn_pred: list[str] = []

    for i in range(n):
        if can_gt[i] is None or can_pred[i] is None or can_shared[i] is None:
            continue  # invalid / over-length -> 0.0
        if can_pred[i] == can_gt[i]:  # exact match anchor
            rewards[i] = 1.0
            continue
        need_map_idx.append(i)
        rxn_true.append(f"{can_shared[i]}>>{can_gt[i]}")
        rxn_pred.append(f"{can_shared[i]}>>{can_pred[i]}")

    if not need_map_idx:
        return rewards

    mapped_true = mapper(rxn_true)
    mapped_pred = mapper(rxn_pred)

    def _split(m):
        left, _, right = m.partition(">>")
        return left, right

    for j, i in enumerate(need_map_idx):
        mt, mp = mapped_true[j], mapped_pred[j]
        score = None
        if mt and mp:
            tl, tr = _split(mt)
            pl, pr = _split(mp)
            tc = _changed_bonds(tl, tr)
            pc = _changed_bonds(pl, pr)
            if tc is not None and pc is not None:
                score = _bond_set_f1(tc, pc)
        if score is None:  # mapping failed or no detectable change -> fallback
            score = _reaction_diff_tanimoto(rxn_true[j], rxn_pred[j])
        rewards[i] = shaping_cap * float(score)

    return rewards
