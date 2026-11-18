"""Reaction evaluators: forward (exact match) and retro (round-trip).

Both support pass@k: inference stores ``num_samples`` completions per row (the
``inferences`` column); we count how many are correct (``c``) and apply the
unbiased pass@k estimator (:func:`lcb.evaluation.smiles.pass_at_k`). n=1 files
without ``inferences`` fall back to the single ``inference`` string, reproducing
the old top-1 accuracy.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import tqdm
from loguru import logger

from ..data import retro_desired_product
from ..forward_model import ForwardModel
from ..smiles import (
    _default_workers,
    bootstrap_ci,
    canonicalize_many,
    canonicalize_multicomponent_many,
    clean_trace,
    extract_smiles_str,
    formula_from_prompt,
    molecular_formula,
    pass_at_k,
    tanimoto,
)


def _predicted_smiles(inference: str) -> str:
    """Best-effort *raw* SMILES from a model response (no canonicalization).

    Prefer an explicit ``<smiles>...</smiles>`` answer; otherwise fall back to
    the cleaned trace. Canonicalization happens later in one parallel pass, so
    this stays pure string work.
    """
    tagged = extract_smiles_str(inference)
    if tagged:
        return tagged
    cleaned = clean_trace(inference)
    # A valid SMILES has no internal whitespace; canonicalize() rejects any that
    # does. If the cleaned trace is prose with a trailing SMILES ("The product is:
    # <SMILES>", common when a model SFT'd to reply with only SMILES still adds a
    # lead-in), fall back to the last whitespace-delimited token. Monotonic: a
    # bare-SMILES trace has no internal whitespace and is returned unchanged, so
    # this only rescues extractions that would otherwise be invalid.
    if cleaned and any(c.isspace() for c in cleaned):
        return re.split(r"\s+", cleaned)[-1].strip(".,;:")
    return cleaned


def _samples(row) -> List[str]:
    """The list of completions for a row (``inferences``, else ``[inference]``)."""
    vals = row.get("inferences")
    if vals is None or (hasattr(vals, "__len__") and len(vals) == 0):
        return [row["inference"]]
    return list(vals)


def _pass_at_k_metrics(
    counts: List[int], ns: List[int], ks, prefix: str = "pass@", with_ci: bool = False
) -> Dict[str, float]:
    """Mean pass@k over rows, for each k, skipping k values that exceed n.

    ``prefix`` names the metric family (``pass@`` for round-trip/forward,
    ``exact_match@`` for retro exact match). ``with_ci=True`` also emits a
    ``<prefix><k>_ci95`` bootstrap 95% interval on the per-row pass@k values.
    """
    metrics: Dict[str, float] = {}
    if not counts:
        return {f"{prefix}{k}": 0.0 for k in ks}
    for k in ks:
        vals = [pass_at_k(n, c, k) for n, c in zip(ns, counts) if k <= n]
        if vals:
            metrics[f"{prefix}{k}"] = sum(vals) / len(vals)
            if with_ci:
                metrics[f"{prefix}{k}_ci95"] = bootstrap_ci(vals)
    return metrics


def evaluate_reaction_forward(
    df: pd.DataFrame,
    save_path: Optional[Path] = None,
    pass_at_ks=(1, 2, 5, 10),
    strip_stereo: bool = False,
    compute_tanimoto: bool = False,
    compute_formula: bool = False,
) -> Dict[str, float]:
    """Forward prediction / NMR-style pass@k: canonical exact match vs target.

    ``strip_stereo=True`` compares structures ignoring stereochemistry (used by
    the NMR eval, where stereo is not determined from the spectrum).
    ``compute_tanimoto=True`` also reports Morgan-Tanimoto similarity to the
    target: ``tanimoto_top1`` (first sample, comparable to the NMRAgent paper's
    top-1 Tanimoto) and ``tanimoto`` (best sample per row, the pass@k analogue).
    ``compute_formula=True`` (NMR only) checks whether the predicted structure's
    molecular formula matches the formula stated in the prompt -- a cheap
    constraint-satisfaction metric, since the formula is given as input.
    Invalid/unparseable predictions contribute 0.0.
    """
    df = df.copy()
    df["target_canon"] = canonicalize_many(
        df["target"].tolist(), strip_stereo=strip_stereo
    )
    if compute_formula:
        from ..data import first_user_content

        df["prompt_formula"] = df["messages"].map(
            lambda m: formula_from_prompt(first_user_content(m))
        )

    raw_per_row = [
        [_predicted_smiles(s) for s in _samples(r)] for _, r in df.iterrows()
    ]
    flat = [s for row in raw_per_row for s in row]
    canon_flat = canonicalize_many(flat, strip_stereo=strip_stereo)
    # Regroup the flat canonical list back onto rows.
    preds_per_row, pos = [], 0
    for row in raw_per_row:
        preds_per_row.append(canon_flat[pos : pos + len(row)])
        pos += len(row)

    def _score(idx):
        preds = preds_per_row[idx]
        raw = raw_per_row[idx]
        n = len(preds)
        target = df["target_canon"].iloc[idx]
        c = sum(p == target for p in preds) if target is not None else 0
        any_valid = any(p is not None for p in preds)
        out = {"n": n, "c": c, "valid": any_valid}
        if compute_tanimoto:
            sims = [tanimoto(p, target) or 0.0 for p in preds]
            out["tani_top1"] = sims[0] if sims else 0.0
            out["tani_max"] = max(sims) if sims else 0.0
        if compute_formula:
            want = df["prompt_formula"].iloc[idx]
            got = [molecular_formula(s) for s in raw]
            out["formula_top1"] = bool(want and got and got[0] == want)
            out["formula_any"] = bool(want and any(g == want for g in got))
        return out

    scored = pd.DataFrame([_score(i) for i in range(len(df))], index=df.index)
    df[["n", "c", "valid"]] = scored[["n", "c", "valid"]]

    n_rows = len(df)
    metrics = _pass_at_k_metrics(
        df["c"].tolist(), df["n"].tolist(), pass_at_ks, with_ci=True
    )
    metrics["accuracy"] = metrics.get("pass@1", 0.0)  # alias for headline avg
    metrics["validity"] = float(df["valid"].sum()) / n_rows if n_rows else 0.0
    if compute_tanimoto:
        df[["tani_top1", "tani_max"]] = scored[["tani_top1", "tani_max"]]
        metrics["tanimoto_top1"] = float(df["tani_top1"].mean()) if n_rows else 0.0
        metrics["tanimoto"] = float(df["tani_max"].mean()) if n_rows else 0.0
    if compute_formula:
        df[["formula_top1", "formula_any"]] = scored[["formula_top1", "formula_any"]]
        metrics["formula_match_top1"] = (
            float(df["formula_top1"].mean()) if n_rows else 0.0
        )
        metrics["formula_match"] = float(df["formula_any"].mean()) if n_rows else 0.0
    metrics["n_samples"] = n_rows
    if save_path is not None:
        _save(df, save_path)
    logger.info(f"[rxn_fwd] {metrics}")
    return metrics


_ROUTE_CHUNK = 1024  # reactions per RXNMapper batch / per pool task


def _visible_gpus() -> List[str]:
    """Device *ids* this process may use, honouring an existing cgroup/SLURM pin.

    Workers select from this list, so on a shared node we never grab a GPU that
    wasn't allocated to us. Empty list -> no GPU (serial CPU path).
    """
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        return [x.strip() for x in cvd.split(",") if x.strip() != ""]
    try:
        import torch

        return [str(i) for i in range(torch.cuda.device_count())]
    except Exception:
        return []


def _route_worker_init(counter, devices):
    """Pin each pool worker to one GPU before any CUDA init happens.

    A shared counter hands out ascending ids; worker ``w`` takes ``devices[w %
    len(devices)]``. Set here (pre-fork of the model) so RXNMapper's lazy build
    lands on the right device. ``spawn`` start method guarantees no inherited
    CUDA context from the parent's earlier forward-model run.
    """
    with counter.get_lock():
        wid = counter.value
        counter.value += 1
    if devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = devices[wid % len(devices)]


def _map_chunk(chunk):
    """Atom-map one chunk of (reactant, product) pairs -> list of signatures."""
    from lcb.modelling.reward_retro_route_diversity import (
        get_rxnmapper,
        route_signatures,
    )

    mapper = get_rxnmapper()  # lru_cache: built once per worker, reused across tasks
    return route_signatures([r for r, _ in chunk], [p for _, p in chunk], mapper=mapper)


def _route_signatures_bulk(pairs):
    """Disconnection signature for every (reactant, product) pair.

    Two speedups over the old one-GPU serial loop:
      * dedup -- a signature is a pure function of the pair, so identical pairs
        are mapped once and scattered back (zero metric change);
      * fan-out -- unique pairs are sharded over a process pool, one RXNMapper
        per worker, workers spread round-robin across all visible GPUs. RXNMapper
        is GPU for the transformer forward but single-threaded CPU/numpy for the
        attention->atom-map step, so throughput is CPU-bound: ``LCB_ROUTE_WORKERS``
        defaults to the core count (oversubscribing the GPUs), override after
        profiling. ``LCB_ROUTE_WORKERS=1`` forces the serial path.
    """
    # dedup on the raw pair (same raw reactants+product -> same stripped -> same sig)
    order, index = {}, []
    for pair in pairs:
        i = order.get(pair)
        if i is None:
            i = order[pair] = len(order)
        index.append(i)
    uniq = list(order)
    chunks = [uniq[i : i + _ROUTE_CHUNK] for i in range(0, len(uniq), _ROUTE_CHUNK)]

    try:
        workers = int(os.environ.get("LCB_ROUTE_WORKERS", "") or _default_workers())
    except ValueError:
        workers = _default_workers()
    devices = _visible_gpus()

    if workers <= 1 or len(uniq) < _ROUTE_CHUNK:  # serial: tiny inputs / debugging
        uniq_sigs = []
        for c in tqdm.tqdm(chunks, desc="route_diversity", unit="batch"):
            uniq_sigs.extend(_map_chunk(c))
    else:
        import multiprocessing as mp

        logger.info(
            f"[rxn_retro] route diversity: {len(uniq)} unique / {len(pairs)} "
            f"reactions over {workers} workers, GPUs={devices or 'cpu'}"
        )
        ctx = mp.get_context("spawn")  # avoid inheriting a CUDA context from the parent
        counter = ctx.Value("i", 0)
        with ctx.Pool(
            workers, initializer=_route_worker_init, initargs=(counter, devices)
        ) as pool:
            uniq_sigs = []
            for sigs in tqdm.tqdm(
                pool.imap(_map_chunk, chunks),
                total=len(chunks),
                desc="route_diversity",
                unit="batch",
            ):
                uniq_sigs.extend(sigs)

    return [uniq_sigs[i] for i in index]  # scatter unique sigs back to every pair


def _distinct_routes_per_row(correct_precursors_per_row):
    """Distinct-route count for each row over its *correct* precursor sets.

    Reuses the GRPO route-diversity metric (rxnmapper atom-mapping of
    ``product >> stripped-reactants`` -> set of broken product bonds; identical
    broken-bond set = one route), so reagent swaps (EDC vs HATU, solvent changes)
    collapse to one route. Returns a list aligned to rows.

    Raises ``RuntimeError`` if the atom mapper is unavailable. This used to be
    swallowed and reported as ``None`` ("metric skipped"), which meant an
    rxnmapper install problem silently dropped ``route_diversity`` from
    ``results.json`` while the run still looked complete.

    Mapping is deduped and fanned out across all GPUs (see
    :func:`_route_signatures_bulk`); signatures are then regrouped per row.
    """
    try:
        import lcb.modelling.reward_retro_route_diversity  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "route diversity requires the rxnmapper-backed route module "
            f"(lcb.modelling.reward_retro_route_diversity): {exc}. Install the "
            "rxnmapper extra, or run the retro evaluation with route diversity "
            "disabled."
        ) from exc

    flat_react, flat_prod, spans = [], [], []
    for product, precursors in correct_precursors_per_row:
        start = len(flat_react)
        flat_react.extend(precursors)
        flat_prod.extend([product] * len(precursors))
        spans.append((start, len(flat_react)))
    if not flat_react:
        return [0] * len(correct_precursors_per_row)

    sigs = _route_signatures_bulk(list(zip(flat_react, flat_prod)))
    # distinct disconnections among each row's correct precursors
    return [len(set(sigs[a:b])) for a, b in spans]


def evaluate_reaction_retro(
    df: pd.DataFrame,
    forward_model: ForwardModel,
    save_path: Optional[Path] = None,
    pass_at_ks=(1, 2, 5, 10),
) -> Dict[str, float]:
    """Retrosynthesis round-trip pass@k via a forward model.

    Each sampled precursor set is run forward; a sample is correct if the desired
    product (parsed from the prompt) appears among the forward model's ranked
    candidates. ``c`` = correct samples per row.

    On top of round-trip, reports ``route_diversity``: the mean number of
    distinct synthetic routes among the correct samples of each solved prompt
    (rxnmapper reaction-centre signature, same as the GRPO reward; needs >1 sample
    to be informative).
    """
    df = df.copy()
    df["product"] = df["messages"].map(retro_desired_product)
    # Recorded ("gold") precursors, for exact-match-to-reference retro accuracy.
    df["target_canon"] = (
        canonicalize_multicomponent_many(df["target"].tolist())
        if "target" in df
        else ""
    )

    # Extract raw predicted precursors per row (pure string work), then
    # canonicalize the whole flattened set in one parallel pass and regroup.
    raw_per_row = [
        [_predicted_smiles(s) for s in _samples(r)] for _, r in df.iterrows()
    ]
    flat_raw = [s for row in raw_per_row for s in row]
    canon_flat = canonicalize_multicomponent_many(flat_raw)
    samples_per_row, _pos = [], 0
    for row in raw_per_row:
        samples_per_row.append(canon_flat[_pos : _pos + len(row)])
        _pos += len(row)
    flat_precursors: List[str] = []
    back_ptr: List[tuple] = []  # (row_pos, sample_idx)
    for row_pos, cands in enumerate(samples_per_row):
        for sample_idx, precursor in enumerate(cands):
            if precursor:
                flat_precursors.append(precursor)
                back_ptr.append((row_pos, sample_idx))

    logger.info(
        f"[rxn_retro] valid precursor predictions: "
        f"{len(flat_precursors)}/{sum(len(c) for c in samples_per_row)}"
    )
    forward = forward_model.predict(flat_precursors) if flat_precursors else []

    # Regroup forward candidates back onto (row_pos, sample_idx).
    per_sample_candidates = {ptr: cands for ptr, cands in zip(back_ptr, forward)}

    ns, cs, valids = [], [], []
    exact_cs, copies, valid_counts = [], [], []
    # Per-sample booleans, persisted so a second forward model's run can be
    # combined into a consensus without recomputing this one (see
    # ``combine_retro_consensus``). ``recovered`` is forward-model specific;
    # ``exact``/``copy`` are model-independent.
    recovered_per_row, exact_per_row, copy_per_row, precursors_per_row = [], [], [], []
    correct_precursors_per_row = []  # (product, [correct precursor sets]) per row
    for row_pos, cands in enumerate(samples_per_row):
        product = df.iloc[row_pos]["product"]
        target = df.iloc[row_pos]["target_canon"]
        n = len(cands)
        c = 0
        exact_c = 0
        copy_c = 0
        n_valid = 0
        any_valid = False
        recovered, exact_flags, copy_flags = [], [], []
        correct_precursors = []
        for sample_idx, precursor in enumerate(cands):
            if not precursor:
                recovered.append(False)
                exact_flags.append(False)
                copy_flags.append(False)
                continue
            any_valid = True
            n_valid += 1
            fwd = per_sample_candidates.get((row_pos, sample_idx), [])
            rt = bool(product and product in fwd)
            recovered.append(rt)
            if rt:
                c += 1
                correct_precursors.append(precursor)
            ex = bool(target and precursor == target)
            exact_flags.append(ex)
            exact_c += ex
            # "Copy" = echoing the product back as the precursor (a trivial,
            # meaningless retro step that a permissive forward model rewards).
            cp = bool(product and precursor == product)
            copy_flags.append(cp)
            copy_c += cp
        ns.append(n)
        cs.append(c)
        exact_cs.append(exact_c)
        copies.append(copy_c)
        valid_counts.append(n_valid)
        valids.append(any_valid)
        recovered_per_row.append(recovered)
        exact_per_row.append(exact_flags)
        copy_per_row.append(copy_flags)
        precursors_per_row.append(cands)
        correct_precursors_per_row.append((product, correct_precursors))

    df["n"] = ns
    df["c"] = cs
    df["valid"] = valids
    df["pred_precursors"] = precursors_per_row
    df["recovered"] = recovered_per_row
    df["exact"] = exact_per_row
    df["copy"] = copy_per_row

    n_rows = len(df)
    metrics = _pass_at_k_metrics(cs, ns, pass_at_ks, with_ci=True)
    metrics["round_trip_accuracy"] = metrics.get("pass@1", 0.0)  # alias
    # Exact match to the recorded precursors (classic top-1 retro accuracy).
    metrics.update(
        _pass_at_k_metrics(
            exact_cs, ns, pass_at_ks, prefix="exact_match@", with_ci=True
        )
    )
    metrics["exact_match_accuracy"] = metrics.get("exact_match@1", 0.0)
    total_valid = sum(valid_counts)
    metrics["copy_rate"] = float(sum(copies)) / total_valid if total_valid else 0.0
    metrics["validity"] = float(sum(valids)) / n_rows if n_rows else 0.0
    metrics["n_samples"] = n_rows

    # Route diversity over the correct samples of each solved prompt.
    distinct = _distinct_routes_per_row(correct_precursors_per_row)
    if distinct is not None:
        df["distinct_routes"] = distinct
        solved = [d for d, (_, cp) in zip(distinct, correct_precursors_per_row) if cp]
        metrics["route_diversity"] = sum(solved) / len(solved) if solved else 0.0

    if save_path is not None:
        _save(df, save_path)
    logger.info(f"[rxn_retro] {metrics}")
    return metrics


def combine_retro_consensus(
    eval_paths: Dict[str, Path], pass_at_ks=(1, 2, 5, 10)
) -> Dict[str, float]:
    """Consensus round-trip across several forward models' saved retro evals.

    Each path is a ``eval_rxn_retro__<tag>.jsonl`` written by
    :func:`evaluate_reaction_retro` (they carry a per-sample ``recovered`` list).
    All must come from the *same* LLM inference file (same rows, same sample
    order) -- run the LLM once, then verify with each forward model, possibly on
    different machines (e.g. T5 on the cluster, OpenNMT locally).

    Reports, per k: each model's own round-trip, ``consensus_strict`` (a sample
    counts only if *every* forward model recovers the product) and
    ``consensus_any`` (recovered by *any* model). Model-independent
    ``exact_match``/``copy_rate`` are carried over from the first file.
    """
    frames = {tag: pd.read_json(p, lines=True) for tag, p in eval_paths.items()}
    tags = list(frames)
    n_rows = len(next(iter(frames.values())))
    for tag, f in frames.items():
        if len(f) != n_rows:
            raise ValueError(
                f"retro eval files disagree on row count: {tag} has {len(f)} vs {n_rows}. "
                "They must derive from the same LLM inference file."
            )

    ns = frames[tags[0]]["n"].tolist()
    # The files must also agree per row on how many samples were scored. They
    # normally do (one inference run, verified by each forward model), but if
    # they were produced with different --num-samples the shorter model's
    # missing samples are silently dropped from the consensus below, so warn
    # with enough detail to spot which file is the odd one out.
    for tag, f in frames.items():
        if "n" in f and f["n"].tolist() != ns:
            bad = [i for i, (a, b) in enumerate(zip(f["n"].tolist(), ns)) if a != b]
            logger.warning(
                f"[rxn_retro:consensus] {tag} reports a different sample count "
                f"than {tags[0]} on {len(bad)} row(s) (first: row {bad[0]}, "
                f"{f['n'].iloc[bad[0]]} vs {ns[bad[0]]}). The consensus uses "
                f"{tags[0]}'s counts, so extra samples are ignored and missing "
                "ones are judged on fewer models."
            )
        short = [
            i for i, (rec, n) in enumerate(zip(f["recovered"], ns)) if len(rec) < n
        ]
        if short:
            logger.warning(
                f"[rxn_retro:consensus] {tag} has fewer recovered flags than "
                f"n on {len(short)} row(s) (first: row {short[0]}). Those "
                "samples are judged without this model, so consensus_strict "
                "covers fewer models than `forward_models` lists."
            )
    strict_c, any_c = [], []
    per_model_c: Dict[str, List[int]] = {t: [] for t in tags}
    for i in range(n_rows):
        rec = {t: list(frames[t]["recovered"].iloc[i]) for t in tags}
        n = ns[i]
        s = a = 0
        for j in range(n):
            flags = [bool(rec[t][j]) for t in tags if j < len(rec[t])]
            if flags and all(flags):
                s += 1
            if any(flags):
                a += 1
        strict_c.append(s)
        any_c.append(a)
        for t in tags:
            per_model_c[t].append(sum(bool(x) for x in rec[t][:n]))

    metrics: Dict[str, float] = {"forward_models": tags, "n_samples": n_rows}
    for t in tags:
        m = _pass_at_k_metrics(per_model_c[t], ns, pass_at_ks)
        metrics[f"round_trip_{t}"] = m.get("pass@1", 0.0)
        metrics[f"round_trip_{t}@k"] = m
    metrics.update(
        _pass_at_k_metrics(
            strict_c, ns, pass_at_ks, prefix="consensus_strict@", with_ci=True
        )
    )
    metrics.update(
        _pass_at_k_metrics(any_c, ns, pass_at_ks, prefix="consensus_any@", with_ci=True)
    )
    metrics["round_trip_consensus_strict"] = metrics.get("consensus_strict@1", 0.0)
    metrics["round_trip_consensus_any"] = metrics.get("consensus_any@1", 0.0)

    # Model-independent metrics: same in every file; take the first that has them.
    base = frames[tags[0]]
    if "exact" in base:
        exact_cs = [sum(bool(x) for x in row) for row in base["exact"]]
        metrics.update(
            _pass_at_k_metrics(exact_cs, ns, pass_at_ks, prefix="exact_match@")
        )
        metrics["exact_match_accuracy"] = metrics.get("exact_match@1", 0.0)
    if "copy" in base:
        n_copy = sum(sum(bool(x) for x in row) for row in base["copy"])
        # valid = a non-empty predicted precursor string
        n_valid = (
            sum(sum(1 for x in row if x) for row in base["pred_precursors"])
            if "pred_precursors" in base
            else 0
        )
        metrics["copy_rate"] = float(n_copy) / n_valid if n_valid else 0.0

    rds = []
    for t in tags:
        f = frames[t]
        if "distinct_routes" not in f or "c" not in f:
            continue
        solved = [d for d, c in zip(f["distinct_routes"], f["c"]) if c > 0]
        rd = sum(solved) / len(solved) if solved else 0.0
        metrics[f"route_diversity_{t}"] = rd
        rds.append(rd)
    if rds:  # headline == the single model's value when there is only one FM
        metrics["route_diversity"] = sum(rds) / len(rds)

    logger.info(f"[rxn_retro:consensus] {metrics}")
    return metrics


def _save(df: pd.DataFrame, save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(save_path, orient="records", lines=True)
