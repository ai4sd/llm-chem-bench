"""
Route-diversity reward for retrosynthesis GRPO.

Pipeline per prompt-group of G completions:
  1. strict round-trip correctness  (canonical exact-match + anti-copy, via forward proxy)
  2. reagent-blocklist stripping     (so coupling agents / bases / solvents don't fake diversity)
  3. atom-map `product >> stripped-reactants` (RXNMapper) -> set of broken PRODUCT bonds
  4. group by broken-bond set          -> one distinct disconnection per set
  5. reward = correctness + diversity_weight * marginal-coverage credit (1 / group_size)

Design notes:
  - Route identity is the *disconnection* (which product bonds break), not the reactant
    string, so "amide coupling with EDC" and "amide coupling with HATU" -- same broken
    bond, differing only in stripped reagents -- count as ONE route.
  - The product is the shared side of the reaction, so its atom indices are stable across
    the group and broken-bond sets are directly comparable.
  - When atom mapping is unavailable we fall back to the canonical stripped-reactant string
    as the route key (identical reactant sets still group).
  - diversity_weight is your pass@1 <-> coverage dial (anneal high->low across training:
    explore early, sharpen late). It mirrors k-annealing in pass@k optimization.

Runtime deps: rdkit, rxnmapper (torch + transformers), numpy. The offline
`distinct_route_count` helper still uses DRFP (`pip install drfp --no-deps`); the training
reward no longer needs it.

TRL 0.25.0: reward funcs receive (prompts, completions, **kwargs) and return list[float];
None is allowed to skip a sample.
"""

from typing import Callable, List

import numpy as np
from rdkit import Chem, RDLogger

from lcb.modelling.reward_fwd_react_center import _changed_bonds, get_rxnmapper
from lcb.modelling.reward_utils import (
    canonicalize_smiles,
    extract_smiles,
    extract_smiles_from_prompt,
)

RDLogger.DisableLog("rdApp.*")


# ------------------------------------------------------------------ helpers
def _canon(s):
    if not s:
        return None
    c = canonicalize_smiles(s)
    m = Chem.MolFromSmiles(c) if c else None
    return c if (m and m.GetNumHeavyAtoms()) else None


# Common spectators (canonicalized at import). Extend for your data distribution.
_RAW_REAGENTS = [
    "CCN=C=NCCCN(C)C",  # EDC
    "C1CCC(CC1)N=C=NC2CCCCC2",  # DCC
    "O=C(N1CCCCC1)n1nnc2ccccc21",  # HATU-like acylium
    "c1ccc2c(c1)nnn2O",  # HOBt
    "CCN(CC)CC",
    "CCN(C(C)C)C(C)C",  # Et3N, DIPEA
    "CN(C)c1ccncc1",
    "c1ccncc1",  # DMAP, pyridine
    "CN(C)C=O",
    "C1CCOC1",
    "ClCCl",  # DMF, THF, DCM
    "CO",
    "CCO",
    "CC#N",
    "CS(C)=O",  # MeOH, EtOH, MeCN, DMSO
    "[K+].[K+].[O-]C([O-])=O",  # K2CO3
    "[Cs+].[Cs+].[O-]C([O-])=O",  # Cs2CO3
    "[OH-].[Na+]",
    "[Na+].[H-]",  # NaOH, NaH
    "O",
    "Cl",
    "[Cl-]",
]
COMMON_REAGENTS = frozenset(c for c in (_canon(s) for s in _RAW_REAGENTS) if c)


def strip_reagents(reactants, blocklist=COMMON_REAGENTS):
    """Drop reactant fragments whose canonical SMILES is a known spectator."""
    keep = [f for f in reactants.split(".") if _canon(f) not in blocklist]
    return ".".join(keep) if keep else reactants


def _tanimoto(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def route_fingerprints(reactant_list, product_list, n_bits=2048, radius=3):
    """DRFP for each (stripped-reactants >> product). Batched single encode call.
    Used by the offline `distinct_route_count` metric only; requires the drfp package."""
    from drfp import DrfpEncoder  # optional dep, only the offline metric needs it

    rxns = [f"{strip_reagents(r)}>>{p}" for r, p in zip(reactant_list, product_list)]
    fps = DrfpEncoder.encode(rxns, n_folded_length=n_bits, radius=radius)
    return [np.asarray(f, dtype=bool) for f in fps]


def cluster_labels(fps, tau=0.6):
    """Single-linkage connected components on (Tanimoto >= tau). Returns list[int] labels."""
    n = len(fps)
    lab = [-1] * n
    c = 0
    for i in range(n):
        if lab[i] >= 0:
            continue
        lab[i] = c
        stack = [i]
        while stack:
            a = stack.pop()
            for j in range(n):
                if lab[j] < 0 and _tanimoto(fps[a], fps[j]) >= tau:
                    lab[j] = c
                    stack.append(j)
        c += 1
    return lab


def distinct_route_count(reactants, products, tau=0.6, n_bits=2048, radius=3):
    """Convenience: number of distinct routes among a list of (reactants, product)."""
    if not reactants:
        return 0
    fps = route_fingerprints(reactants, products, n_bits, radius)
    return len(set(cluster_labels(fps, tau)))


def route_signatures(reactant_list, product_list, mapper=None):
    """Disconnection signature per (reactants, product): the set of PRODUCT bonds whose
    order changes between reactants and product, obtained by atom mapping. The product is
    the shared side, so signatures are directly comparable across a prompt-group (same
    product); two routes with the same changed-bond set are the SAME disconnection, so a
    reagent swap (EDC vs HATU, anhydride vs chloride) collapses to one route.

    The reaction is mapped in the natural ``reactants >> product`` direction (RXNMapper is
    trained that way); the changed bonds are then keyed by the PRODUCT atoms.

    Falls back to the canonical stripped-reactant string when atom mapping is unavailable,
    so identical reactant sets still group and distinct ones still count as separate.
    """
    if mapper is None:
        mapper = get_rxnmapper()
    stripped = [strip_reagents(r) for r in reactant_list]
    mapped = mapper([f"{r}>>{p}" for p, r in zip(product_list, stripped)])

    sigs = []
    for m, r in zip(mapped, stripped):
        changed = None
        if m:
            lhs, _, rhs = m.partition(">>")  # lhs=reactants, rhs=product
            changed = _changed_bonds(rhs, lhs)  # key by product (shared side)
        if changed:
            sigs.append(frozenset(changed.keys()))
        else:
            sigs.append(("react", _canon(r) or r))  # fallback: reactant-set identity
    return sigs


def distinct_route_count_rxnmapper(reactants, products, mapper=None):
    """Number of distinct disconnections among (reactants, product) pairs, via the
    rxnmapper reaction-centre signature (identical broken-bond set = one route).
    Matches the GRPO route-diversity reward. 0 for an empty list."""
    if not reactants:
        return 0
    return len(set(route_signatures(reactants, products, mapper=mapper)))


# ------------------------------------------------------------------ reward core
def _route_reward(
    prompts,
    completions,
    *,
    forward_proxy_predict,
    num_generations,
    w_correct=1.0,
    w_diversity=0.5,
    invalid=0.0,
    **kwargs,
):
    N = len(completions)
    products = [_canon(extract_smiles_from_prompt(p)) for p in prompts]
    reactants = [_canon(extract_smiles(c)) for c in completions]

    rt = [
        _canon(extract_smiles(x))
        for x in forward_proxy_predict([r or "" for r in reactants])
    ]

    # strict per-completion correctness: valid, not a product-copy, exact canonical round-trip
    correct = [
        bool(p and r and rr and p not in set(r.split(".")) and rr == p)
        for p, r, rr in zip(products, reactants, rt)
    ]

    rewards = [invalid] * N
    # process one group (contiguous block of G) at a time
    for g0 in range(0, N, num_generations):
        idx = list(range(g0, min(g0 + num_generations, N)))
        winners = [i for i in idx if correct[i]]
        if not winners:
            continue  # all-failed group -> constant invalid -> zero-variance -> no gradient
        # route identity = the disconnection (set of broken product bonds); identical
        # broken-bond sets are one route.
        sigs = route_signatures(
            [reactants[i] for i in winners], [products[i] for i in winners]
        )
        sizes = {}
        for s in sigs:
            sizes[s] = sizes.get(s, 0) + 1
        for pos, i in enumerate(winners):
            # marginal coverage credit: sole member of a route -> full novelty bonus;
            # one of c duplicates -> 1/c. Correctness term keeps pass@1 intact.
            rewards[i] = w_correct + w_diversity * (1.0 / sizes[sigs[pos]])
    return rewards


def make_route_reward(
    forward_proxy_predict: Callable[[List[str]], List[str]],
    num_generations: int,
    *,
    w_correct=1.0,
    w_diversity=0.5,
    invalid=0.0,
):
    """
    Build the TRL reward function. Bind your forward proxy + G here.

        reward_fn = make_route_reward(forward_proxy_predict, num_generations=8)
        trainer = GRPOTrainer(..., reward_funcs=reward_fn)

    For the pass@1<->coverage anneal, w_diversity is a plain attribute you can lower on a
    schedule from a TrainerCallback (reward_fn.set_diversity_weight(...)); the closure reads
    it live.
    """
    state = {"w_diversity": w_diversity}

    def reward_fn(prompts, completions, **kwargs):
        return _route_reward(
            prompts,
            completions,
            forward_proxy_predict=forward_proxy_predict,
            num_generations=num_generations,
            w_correct=w_correct,
            w_diversity=state["w_diversity"],
            invalid=invalid,
            **kwargs,
        )

    reward_fn.__name__ = "route_diversity_reward"
    # expose the anneal knob
    reward_fn.set_diversity_weight = lambda v: state.__setitem__("w_diversity", v)
    return reward_fn
