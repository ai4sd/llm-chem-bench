"""
Train the HOSE-code shift predictor (lcb.predictors.hose) on NMRGym.

The catch this script exists to solve: HOSEShiftPredictor.train() wants shifts already
assigned to atoms ({atom_idx: shift}), but NMRGym gives UNASSIGNED peak bags
(`c_shift` / `h_shift` are plain lists, and their length doesn't even match the atom
count). So before we can index a HOSE code we have to decide which environment produced
which peak. We do that with:

  1. a coarse chemical prior (rough ppm per environment: aliphatic / aromatic / carbonyl...),
  2. Hungarian matching of prior-ordered environments to the sorted observed peaks
     (padded so extra peaks or extra environments are simply left unmatched),
  3. index each matched (environment code -> observed shift) at every radius.

--em-iters > 0 then refines: rebuild using the DB's OWN predictions as the prior instead
of the coarse one, which disambiguates peaks the coarse prior lumps into one band (all
aromatics ~128 etc.). Converges in ~2 iters; measured 13C median error 2.5 -> 2.3 ppm.

Parallel: molecules are sharded across `--workers` processes (multiprocessing.Pool);
each shard returns a partial code->shifts dict, merged in the parent. Each EM iteration
re-shards with the current DB broadcast to workers. Single machine, no SLURM needed.

Output is a pickled dict {code: [shift, ...]} loadable via
    HOSEShiftPredictor(nmr_database_path=<out>.pkl)

# Note: peak->atom assignment is a heuristic (coarse prior + Hungarian), not ground
# truth -- NMRGym ships no assignments. Within a shift band the coarse prior can't order
# environments, so those pairings are arbitrary until EM refines them. Upgrade path if the
# predictor plateaus: more EM iters, or a real assigned DB (nmrshiftdb) to seed from.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import tqdm
from rdkit import Chem, RDLogger
from scipy.optimize import linear_sum_assignment

from lcb.predictors.hose import HOSEShiftPredictor

RDLogger.DisableLog("rdApp.*")

NUCLEI = {  # nucleus -> (element symbol to index, dict key holding the peak list)
    "13C": ("C", "c_shift"),
    "1H": ("H", "h_shift"),
}


# --------------------------------------------------------------------------- #
#  Coarse priors: only need to RANK environments into the right ppm band so    #
#  Hungarian routes peaks correctly; magnitudes are approximate.               #
# --------------------------------------------------------------------------- #
def carbon_prior(mol: Chem.Mol, i: int) -> float:
    """Coarse expected 13C shift for one carbon, used to seed peak assignment."""
    a = mol.GetAtomWithIdx(i)
    is_carbonyl = a.GetTotalNumHs() == 0 and any(
        n.GetSymbol() == "O"
        and mol.GetBondBetweenAtoms(i, n.GetIdx()).GetBondTypeAsDouble() == 2
        for n in a.GetNeighbors()
    )
    if is_carbonyl:
        return 195.0
    if a.GetIsAromatic():
        return 128.0
    hyb = a.GetHybridization().name
    if hyb == "SP":  # alkyne / nitrile carbon
        return 90.0
    if hyb == "SP2":  # alkene
        return 130.0
    return (
        60.0
        if any(n.GetSymbol() in ("O", "N", "S") for n in a.GetNeighbors())
        else 25.0
    )


def proton_prior(mol: Chem.Mol, i: int) -> float:
    """i indexes an H atom in the H-added mol; classify by its (single) parent."""
    h = mol.GetAtomWithIdx(i)
    nbrs = h.GetNeighbors()
    if not nbrs:
        return 5.0
    p = nbrs[0]
    if p.GetSymbol() in ("O", "N", "S"):  # heteroatom H (OH/NH) -- broad, exchangeable
        return 5.0
    # aldehyde H: parent C double-bonded to O
    if any(
        n.GetSymbol() == "O"
        and mol.GetBondBetweenAtoms(p.GetIdx(), n.GetIdx()).GetBondTypeAsDouble() == 2
        for n in p.GetNeighbors()
    ):
        return 9.7
    if p.GetIsAromatic():
        return 7.3
    if p.GetHybridization().name == "SP2":
        return 5.5
    if any(n.GetSymbol() in ("O", "N") for n in p.GetNeighbors()):
        return 3.6
    return 1.2


PRIORS = {"C": carbon_prior, "H": proton_prior}


# --------------------------------------------------------------------------- #
#  Assignment                                                                  #
# --------------------------------------------------------------------------- #
def environment_reps(
    predictor: HOSEShiftPredictor,  # noqa: ARG001 - kept for signature symmetry
    prep,
    element: str,
) -> list[int]:
    """One representative mol_h atom index per symmetry-distinct environment of `element`."""
    ranks = list(Chem.CanonicalRankAtoms(prep.mol_h, breakTies=False))
    groups: dict[int, list[int]] = defaultdict(list)
    for a in prep.mol_h.GetAtoms():
        if a.GetSymbol() == element:
            groups[ranks[a.GetIdx()]].append(a.GetIdx())
    return [min(v) for v in groups.values()]


def hungarian_pairs(
    prior_shifts: np.ndarray, observed: np.ndarray
) -> list[tuple[int, float]]:
    """[(env_position, observed_shift)] pairing nearest prior<->peak; extras left unmatched."""
    n = max(len(prior_shifts), len(observed))
    if n == 0:
        return []
    cost = np.full((n, n), 1e6)
    for r, pv in enumerate(prior_shifts):
        cost[r, : len(observed)] = np.abs(observed - pv)
    ri, ci = linear_sum_assignment(cost)
    return [
        (int(r), float(observed[c]))
        for r, c in zip(ri, ci)
        if r < len(prior_shifts) and c < len(observed)
    ]


# --------------------------------------------------------------------------- #
#  Worker: build a partial code->shifts dict from a shard of molecules         #
# --------------------------------------------------------------------------- #
_W: dict = {}  # per-process state set by _init


def _init(min_radius, max_radius, element, prior_db):
    _W["P"] = HOSEShiftPredictor(min_radius=min_radius, max_radius=max_radius)
    if prior_db:  # EM iteration: predict with the DB from the previous round
        _W["P"].db = defaultdict(list, prior_db)
    _W["element"] = element
    _W["use_db"] = bool(prior_db)


def _build_shard(pairs: list[tuple[str, list[float]]]) -> dict[str, list[float]]:
    P: HOSEShiftPredictor = _W["P"]
    element, use_db = _W["element"], _W["use_db"]
    coarse = PRIORS[element]
    local: dict[str, list[float]] = defaultdict(list)

    for smiles, shifts in pairs:
        if not shifts:
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        prep = P._prepare_mol_h(mol, P.max_radius)
        reps = environment_reps(P, prep, element)
        if not reps:
            continue
        if use_db:
            prior = np.array([
                P.predict_atom(prep.mol_h, i, _prepared=prep)[0] for i in reps
            ])
        else:
            prior = np.array([coarse(prep.mol_h, i) for i in reps])
        observed = np.sort(np.asarray(shifts, dtype=float))

        for pos, shift in hungarian_pairs(prior, observed):
            atom_i = reps[pos]
            seen: set[str] = set()
            for r in range(P.min_radius, P.max_radius + 1):
                code = P.environment_code(prep.mol_h, atom_i, r, _prepared=prep)
                if code and code not in seen:
                    seen.add(code)
                    local[code].append(shift)
    return dict(local)


def _merge(dbs) -> dict[str, list[float]]:
    out: dict[str, list[float]] = defaultdict(list)
    for db in dbs:
        for code, shifts in db.items():
            out[code].extend(shifts)
    return dict(out)


def _chunks(seq, n):
    k, r = divmod(len(seq), n)
    i = 0
    for w in range(n):
        size = k + (1 if w < r else 0)
        if size:
            yield seq[i : i + size]
            i += size


# --------------------------------------------------------------------------- #
def main():
    """Train the HOSE-code shift predictor and write the pickled database."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--data",
        required=True,
        type=Path,
        help="NMRGym .pkl (list of dicts with smiles + shift lists)",
    )
    ap.add_argument("--nucleus", required=True, choices=list(NUCLEI))
    ap.add_argument("--out", required=True, type=Path, help="output DB .pkl")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--min-radius", type=int, default=1)
    ap.add_argument("--max-radius", type=int, default=5)
    ap.add_argument(
        "--em-iters",
        type=int,
        default=0,
        help="refinement passes using the DB's own predictions",
    )
    ap.add_argument("--limit", type=int, default=0, help="debug: cap molecules")
    args = ap.parse_args()

    element, shift_key = NUCLEI[args.nucleus]
    rows = pd.read_pickle(args.data)
    if args.limit:
        rows = rows[: args.limit]
    pairs = [(r["smiles"], r.get(shift_key) or []) for r in rows if r.get("smiles")]
    print(
        f"{args.nucleus}: {len(pairs)} molecules, {args.workers} workers, "
        f"radius {args.min_radius}-{args.max_radius}, em-iters {args.em_iters}"
    )

    from multiprocessing import Pool

    def run_round(prior_db):
        shards = list(_chunks(pairs, args.workers))
        with Pool(
            args.workers,
            initializer=_init,
            initargs=(args.min_radius, args.max_radius, element, prior_db),
        ) as pool:
            partials = list(
                tqdm.tqdm(
                    pool.imap_unordered(_build_shard, shards),
                    total=len(shards),
                    desc="shards",
                )
            )
        return _merge(partials)

    db = run_round(None)  # pass 0: coarse prior
    print(f"  pass 0: {len(db)} codes")
    for it in range(args.em_iters):
        db = run_round(db)
        print(f"  em {it + 1}: {len(db)} codes")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out).open("wb") as f:
        pickle.dump(db, f)
    n_shifts = sum(len(v) for v in db.values())
    print(f"saved {len(db)} codes / {n_shifts} shifts -> {args.out}")
    print(f"load with: HOSEShiftPredictor(nmr_database_path=Path('{args.out}'))")


# --------------------------------------------------------------------------- #
#  Self-check: no data files. Build from two molecules, assert a code learned  #
#  the right shift band and Hungarian left the right things unmatched.         #
# --------------------------------------------------------------------------- #
def _selftest():
    # ethanol: 2 carbons, shifts ~18 (CH3) and ~58 (CH2-O). Coarse prior puts CH3~25,
    # CH2-O~60 -> Hungarian assigns the small peak to CH3, large to the O-carbon.
    _init(1, 3, "C", None)
    db = _build_shard([("CCO", [18.0, 58.0])])
    assert db, "no codes learned"
    P = HOSEShiftPredictor(min_radius=1, max_radius=3)
    P.db = defaultdict(list, db)
    # predict ethanol back: both carbons should land near their assigned bands
    preds = {round(p.shift) for p in P.predict_mol("CCO")}
    assert any(abs(s - 18) <= 5 for s in preds) and any(
        abs(s - 58) <= 5 for s in preds
    ), preds

    # Hungarian with more peaks than environments: extra peak dropped, no crash
    pairs = hungarian_pairs(np.array([25.0, 60.0]), np.array([18.0, 58.0, 200.0]))
    assert len(pairs) == 2, pairs
    print("selftest OK:", sorted(preds))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        _selftest()
    else:
        main()
