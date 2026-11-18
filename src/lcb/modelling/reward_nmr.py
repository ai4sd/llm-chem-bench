"""
HOSE-code-grounded reward for GRPO on NMRGym-style 13C structure elucidation.

Design goals (in priority order), following the discussion:

  1. The *transferable* core is a predictor-only spectral-consistency score S(smiles)
     that exists at inference time. Ground truth is used only to CALIBRATE, POLICE
     and LOCALIZE that core -- never as the dominant term.
  2. Robust to an OOD HOSE predictor: per-environment confidence from `sigma` and the
     `code is None / radius < 0` fallback flag; an offset-invariant rank+histogram
     fallback that takes over when the predictor is untrustworthy on this molecule.
  3. Per-example reliability gating + GT-anchored normalisation: the predictor's fit
     to the *true* structure is both the reliability signal and the score ceiling.
  4. Anti-reward-hacking: explicitly penalise "spectrally great, structurally wrong",
     which is only detectable because we hold GT.
  5. Asymmetric completeness (every observed peak must be explained) and per-atom
     residuals exposed for fragment-level advantage shaping.

Predictor contract:  predictor(smiles: str) -> list[Prediction]
The Prediction dataclass is the one you already have (rep_atom, atom_indices, shift,
sigma, code, radius).

Perf note: compute the GT reference ONCE per GRPO group (one prompt = one spectrum =
one GT, shared by all rollouts) via `precompute_reference`, then score each rollout
with `compute_reward`.  Do NOT re-run the predictor on GT per rollout.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import DataStructs, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from lcb.predictors.hose import HOSEShiftPredictor, Prediction


# --------------------------------------------------------------------------- #
#  Config -- every knob lives here                                            #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RewardConfig:
    """Tunable constants of the NMR reward (tolerances, weights, penalties)."""

    # ppm / confidence
    sigma_floor: float = 1.5  # don't let over-confident tiny sigma dominate
    conf_fallback: float = (
        0.15  # confidence given to fallback envs (code None / radius<0)
    )
    sigma_ref: float = 4.0  # sigma at which confidence ~0.5

    # completeness (asymmetric: unexplained *observed* peaks hurt more)
    beta_recall: float = 1.5  # exponent on recall  (observed peaks explained)
    beta_precision: float = 0.5  # exponent on precision (predicted envs used)
    q_match_min: float = 0.20  # a pair counts as "matched" if quality >= this

    # reliability gating (r = predictor's matched-quality on the TRUE structure)
    r_floor: float = 0.05  # never fully zero out the absolute term
    struct_base: float = 0.25  # weight on structural(GT) term when predictor is useless
    struct_floor: float = 0.03  # tiny structural anchor even when predictor is great

    # main term weights (spectral dominates by design)
    w_spectral: float = 1.0
    w_rank_hist: float = 0.0  # set >0 only if you want rank/hist as an *extra* additive
    # nudge; by default they enter via the reliability blend.

    # anti-hacking:  high spectral_norm + low structural(GT)  ==> predictor exploit
    w_hack: float = 0.8
    tau_spec: float = 0.70  # only police candidates that score spectrally well
    tau_struct: float = 0.22  # ...but are structurally far from GT
    # (tau_spec/tau_struct = benchmark prior p75; see calibrate_grpo_reward.py)

    # exact match -- the terminal objective. The spectral reward tops out on a PLATEAU of
    # spectrally-consistent structures; GT is only one point on it. Without these two terms
    # the policy is rewarded for reaching the plateau, not for landing on GT.
    exact_match_bonus: float = 1.0  # sparse spike: canonical(cand) == canonical(GT)
    w_struct_plateau: float = (
        0.6  # make structural(GT) the tiebreaker *on the plateau*:
    )
    # its weight grows with spectral, pulling toward GT where
    # the spectrum alone can't discriminate.
    ignore_stereo_for_match: bool = (
        True  # NMRGym-style: 1D 13C rarely fixes stereochemistry
    )

    # gates
    invalid_reward: float = -0.20  # unparseable / disconnected SMILES
    formula_penalty: float = (
        -0.10
    )  # per-carbon slope: penalty grows with |C_cand - C_formula|
    formula_penalty_floor: float = (
        -1.0
    )  # cap so a wildly-wrong formula can't swamp within-group norm

    # histogram bins (13C regions, ppm): sp3 | O/N-CH | olefinic/aromatic | carbonyl
    hist_edges: tuple = (0.0, 60.0, 100.0, 160.0, 230.0)


# --------------------------------------------------------------------------- #
#  Small helpers                                                              #
# --------------------------------------------------------------------------- #
def _confidence(p: Prediction, cfg: RewardConfig) -> float:
    """Per-environment trust in [0,1]. Fallback envs and wide sigmas are down-weighted."""
    if p.code is None or p.radius < 0:
        return cfg.conf_fallback
    return 1.0 / (1.0 + (max(p.sigma, 1e-6) / cfg.sigma_ref) ** 2)


def _mol(smiles: str) -> Optional[Chem.Mol]:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    # reject disconnected fragments (salts / junk) -- structure elucidation wants one molecule
    if len(Chem.GetMolFrags(m)) != 1:
        return None
    return m


def _struct_key(mol: Chem.Mol, ignore_stereo: bool) -> str:
    """InChIKey identity key for exact-match testing (robust to SMILES canonicalisation quirks)."""
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    m = Chem.Mol(mol)
    if ignore_stereo:
        Chem.RemoveStereochemistry(m)
    try:
        return Chem.MolToInchiKey(m)
    except Exception:
        return Chem.MolToSmiles(m)


def _carbon_count(mol: Chem.Mol) -> int:
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6)


def _drop_stereo(smiles: str) -> str:
    """Flatten R/S and cis/trans so stereoisomers are one structure.

    Stereochemistry is deliberately ignored: 1D 13C rarely determines it. Drop this
    call to score stereoisomers separately.
    """
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return smiles
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _fp(mol: Chem.Mol):
    return _MORGAN.GetFingerprint(mol)


def _histogram(shifts: Sequence[float], edges) -> np.ndarray:
    h, _ = np.histogram(np.asarray(shifts, dtype=float), bins=edges)
    s = h.sum()
    return h / s if s > 0 else h.astype(float)


# --------------------------------------------------------------------------- #
#  Core: predictor-only spectral report  (no GT needed)                       #
# --------------------------------------------------------------------------- #
@dataclass
class SpectralReport:
    """Outcome of matching a candidate's predicted peaks against the observed ones."""

    matched_quality: float  # confidence-weighted mean pair quality, in [0,1]
    recall: float  # fraction of OBSERVED peaks explained
    precision: float  # fraction of PREDICTED envs used
    rank_score: float  # Spearman(matched shifts) mapped to [0,1]
    hist_score: float  # coarse region-histogram overlap, in [0,1]
    per_atom_error: dict  # atom_idx -> |predicted - matched observed| ppm
    n_pred: int = 0
    n_obs: int = 0


def spectral_report(
    preds: "list[Prediction]", observed: Sequence[float], cfg: RewardConfig
) -> SpectralReport:
    """
    Match predicted carbon ENVIRONMENTS (one entry per symmetry class) to OBSERVED
    13C peaks. Note we deliberately ignore observed peak *intensities* (13C integration
    is unreliable); symmetry/degeneracy errors instead surface as recall/precision
    drops because #environments won't line up with #peaks.
    """
    obs = np.asarray(sorted(observed), dtype=float)
    n_pred, n_obs = len(preds), len(obs)

    empty = SpectralReport(0.0, 0.0, 0.0, 0.5, 0.0, {}, n_pred, n_obs)
    if n_pred == 0 or n_obs == 0:
        return empty

    conf = np.array([_confidence(p, cfg) for p in preds])
    pshift = np.array([p.shift for p in preds])
    psig = np.array([max(p.sigma, cfg.sigma_floor) for p in preds])

    # pairwise quality  q_ij = exp(-0.5 * z^2),  z = (pred - obs)/sigma_eff
    z = (pshift[:, None] - obs[None, :]) / psig[:, None]
    Q = np.exp(-0.5 * z**2)  # (n_pred, n_obs) in (0,1]

    # Hungarian on a padded square cost matrix so unmatched rows/cols are allowed.
    n = max(n_pred, n_obs)
    cost = np.zeros((n, n))
    cost[:n_pred, :n_obs] = -(conf[:, None] * Q)  # maximise confidence-weighted quality
    ri, ci = linear_sum_assignment(cost)

    matched, per_atom = [], {}
    obs_hit = np.zeros(n_obs, dtype=bool)
    pred_used = np.zeros(n_pred, dtype=bool)
    for i, j in zip(ri, ci):
        if i < n_pred and j < n_obs:
            q = Q[i, j]
            matched.append((i, j, q, conf[i]))
            resid = abs(pshift[i] - obs[j])
            for a in preds[i].atom_indices:  # fold residual back onto atoms
                per_atom[a] = resid
            if q >= cfg.q_match_min:
                obs_hit[j] = True
                pred_used[i] = True

    # confidence-weighted matched quality
    if matched:
        wq = sum(q * c for _, _, q, c in matched)
        wc = sum(c for _, _, _, c in matched)
        matched_quality = float(wq / wc) if wc > 0 else 0.0
    else:
        matched_quality = 0.0

    recall = float(obs_hit.mean())  # every real peak should be explained
    precision = float(
        (conf * pred_used).sum() / conf.sum()
    )  # conf-weighted: cheap to leave a
    # low-conf env unused

    # rank term (offset-invariant): Spearman over confidently matched pairs
    good = [(pshift[i], obs[j]) for i, j, q, _ in matched if q >= cfg.q_match_min]
    if len(good) >= 3:
        rho, _ = spearmanr([g[0] for g in good], [g[1] for g in good])
        rank_score = 0.5 if (rho is None or math.isnan(rho)) else (rho + 1.0) / 2.0
    else:
        rank_score = 0.5

    # coarse region histogram (environment-level, comparable to observed peaks)
    hp = _histogram(pshift, cfg.hist_edges)
    ho = _histogram(obs, cfg.hist_edges)
    hist_score = 1.0 - 0.5 * float(np.abs(hp - ho).sum())  # in [0,1]

    return SpectralReport(
        matched_quality,
        recall,
        precision,
        rank_score,
        hist_score,
        per_atom,
        n_pred,
        n_obs,
    )


def _completeness(rep: SpectralReport, cfg: RewardConfig) -> float:
    """Asymmetric: missing an observed peak (recall) hurts more than an unused env."""
    return (rep.recall**cfg.beta_recall) * (rep.precision**cfg.beta_precision)


# --------------------------------------------------------------------------- #
#  GT reference: reliability + ceiling + fingerprint (compute ONCE per group) #
# --------------------------------------------------------------------------- #
@dataclass
class Reference:
    """Per-prompt quantities precomputed once from the ground-truth molecule."""

    reliability: float  # r in [0,1] = predictor's matched-quality on GT
    mq_gt: float  # ceiling used to normalise candidate matched-quality
    gt_fp: object
    gt_scaffold: str
    formula_c: int  # carbon count from the given molecular formula
    gt_key: str = ""  # InChIKey of GT, for exact-match testing
    ok: bool = True


def precompute_reference(
    gt_smiles: str,
    observed: Sequence[float],
    predictor: HOSEShiftPredictor,
    formula_c: int,
    cfg: RewardConfig,
) -> Reference:
    """Precompute the ground-truth anchors a prompt's rewards are scored against."""
    if cfg.ignore_stereo_for_match:
        gt_smiles = _drop_stereo(gt_smiles)
    gt_mol = _mol(gt_smiles)
    if gt_mol is None:
        raise ValueError(f"GT SMILES failed to parse: {gt_smiles!r}")
    rep_gt = spectral_report(predictor.predict_mol(gt_smiles), observed, cfg)
    mq_gt = rep_gt.matched_quality
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=gt_mol) or ""
    return Reference(
        reliability=float(np.clip(mq_gt, 0.0, 1.0)),
        mq_gt=mq_gt,
        gt_fp=_fp(gt_mol),
        gt_scaffold=scaf,
        formula_c=formula_c,
        gt_key=_struct_key(gt_mol, cfg.ignore_stereo_for_match),
    )


def _structural_similarity(mol: Chem.Mol, ref: Reference) -> float:
    """Graded structural agreement with GT (Tanimoto + scaffold bonus), in [0,1]."""
    tani = DataStructs.TanimotoSimilarity(_fp(mol), ref.gt_fp)
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or ""
    scaf_bonus = 0.15 if (scaf and scaf == ref.gt_scaffold) else 0.0
    return float(min(1.0, tani + scaf_bonus))


# --------------------------------------------------------------------------- #
#  The reward                                                                 #
# --------------------------------------------------------------------------- #
@dataclass
class RewardBreakdown:
    """Final reward plus every component that contributed to it."""

    reward: float
    valid: bool = True
    formula_ok: bool = True
    spectral: float = 0.0  # completeness * reliability-blended consistency
    spectral_abs_norm: float = 0.0  # GT-anchored absolute matched quality
    spectral_robust: float = 0.0  # rank/hist fallback
    completeness: float = 0.0
    structural: float = 0.0  # similarity to GT (police/anchor only)
    reliability: float = 0.0
    hack_penalty: float = 0.0
    exact: bool = False  # canonical(cand) == canonical(GT)
    exact_bonus: float = 0.0
    per_atom_error: dict = field(default_factory=dict)


def compute_reward(
    candidate_smiles: str,
    observed: Sequence[float],
    ref: Reference,
    predictor: HOSEShiftPredictor,
    cfg: RewardConfig = RewardConfig(),
) -> RewardBreakdown:
    """Score one candidate structure against an observed 13C spectrum."""
    # ---- gates -----------------------------------------------------------
    if cfg.ignore_stereo_for_match:
        candidate_smiles = _drop_stereo(candidate_smiles)
    mol = _mol(candidate_smiles)
    if mol is None:
        return RewardBreakdown(reward=cfg.invalid_reward, valid=False)
    dC = abs(_carbon_count(mol) - ref.formula_c)
    if dC != 0:
        # formula is GIVEN and is a hard constraint. Grade by |ΔC| so wrong-formula
        # rollouts have a gradient toward the right count (flat penalty => no signal).
        pen = max(cfg.formula_penalty_floor, cfg.formula_penalty * dC)
        return RewardBreakdown(
            reward=pen, formula_ok=False, structural=_structural_similarity(mol, ref)
        )

    # ---- predictor-only spectral core -----------------------------------
    rep = spectral_report(predictor.predict_mol(candidate_smiles), observed, cfg)
    completeness = _completeness(rep, cfg)

    # GT-anchored absolute term: candidate quality relative to what a *correct*
    # answer achieves under this (imperfect) predictor on this molecule.
    abs_norm = rep.matched_quality / max(ref.mq_gt, 1e-3)
    abs_norm = float(np.clip(abs_norm, 0.0, 1.2))
    robust = 0.5 * rep.rank_score + 0.5 * rep.hist_score

    # reliability gate: trust absolute ppm when the predictor explains GT well;
    # fall back to offset-invariant rank/hist when it doesn't.
    r = max(ref.reliability, cfg.r_floor)
    spectral = completeness * (r * abs_norm + (1.0 - r) * robust)

    # ---- structural anchor (GT) -- pulls toward the exact structure.
    # Weight rises (a) as predictor reliability falls (OOD fallback) AND (b) as the spectral
    # score saturates (on the plateau, where the spectrum can't discriminate). (b) is what
    # gives a *gradient* toward GT within the set of spectrally-consistent structures.
    structural = _structural_similarity(mol, ref)
    w_struct = (
        cfg.struct_floor + cfg.struct_base * (1.0 - r) + cfg.w_struct_plateau * spectral
    )

    # ---- anti-hacking: spectrally great but structurally wrong ------------
    hack = max(0.0, abs_norm - cfg.tau_spec) * max(0.0, cfg.tau_struct - structural)
    hack_penalty = cfg.w_hack * hack

    # ---- exact-match spike: the terminal objective -----------------------
    exact = _struct_key(mol, cfg.ignore_stereo_for_match) == ref.gt_key
    exact_bonus = cfg.exact_match_bonus if exact else 0.0

    # ---- compose ---------------------------------------------------------
    reward = (
        cfg.w_spectral * spectral
        + w_struct * structural
        + cfg.w_rank_hist * robust
        - hack_penalty
        + exact_bonus
    )

    return RewardBreakdown(
        reward=float(reward),
        spectral=float(spectral),
        spectral_abs_norm=abs_norm,
        spectral_robust=float(robust),
        completeness=float(completeness),
        structural=float(structural),
        exact=bool(exact),
        exact_bonus=float(exact_bonus),
        reliability=float(r),
        hack_penalty=float(hack_penalty),
        per_atom_error=rep.per_atom_error,
    )


def compute_group_rewards(
    candidates: Sequence[str],
    observed: Sequence[float],
    gt_smiles: str,
    formula_c: int,
    predictor: HOSEShiftPredictor,
    cfg: RewardConfig = RewardConfig(),
) -> "list[RewardBreakdown]":
    """Convenience wrapper for one GRPO group (GT reference computed once)."""
    ref = precompute_reference(gt_smiles, observed, predictor, formula_c, cfg)
    return [compute_reward(c, observed, ref, predictor, cfg) for c in candidates]


# --------------------------------------------------------------------------- #
#  GRPO trainer adapter                                                       #
# --------------------------------------------------------------------------- #
# Anchor on the carbon-spectrum label in any of the templates NMRGym uses
# ("13C-NMR chemical shifts:", "13C-NMR signals at", "Carbon-13 NMR peaks observed at:"),
# then capture the run of numbers/separators that immediately follows it (stops at the
# first letter, i.e. the trailing "Deduce/Identify the SMILES" sentence). Anchoring on the
# 13C label means the 1H list -- also pipe-separated -- is never captured, regardless of order.
_C13_LABEL = re.compile(
    r"(?:13\s*C|carbon[-\s]*13)[^0-9]*([0-9][0-9.\s|,]*)", re.IGNORECASE
)


def _parse_c13(prompt_text: str) -> list[float]:
    """Observed 13C peak list from an NMRGym prompt. [] if no carbon spectrum found."""
    m = _C13_LABEL.search(prompt_text)
    if not m:
        return []
    return [float(x) for x in re.findall(r"\d+\.\d+|\d+", m.group(1))]


def nmr_reward_func(
    completions,
    ground_truth,
    prompts,
    predictor: HOSEShiftPredictor,
    cfg: RewardConfig = RewardConfig(),
) -> "list[float]":
    """GRPO reward for the `nmr_eval` task.

    Observed 13C shifts are parsed from the prompt; `ground_truth` is the reference
    SMILES; the formula carbon-count constraint is taken from GT itself. The GT
    reference is cached per GT string so the predictor runs on GT once per group,
    not once per rollout. Never raises -- a bad rollout scores 0.0.
    """
    from lcb.modelling.reward_utils import extract_smiles

    ref_cache: dict = {}
    rewards: list[float] = []
    for completion, gt, prompt in zip(completions, ground_truth, prompts):
        observed = _parse_c13(prompt[0]["content"])
        gt = extract_smiles(gt)  # ground_truth is the full target text, not raw SMILES
        if gt not in ref_cache:
            try:
                gt_mol = _mol(gt)
                ref_cache[gt] = (
                    precompute_reference(
                        gt, observed, predictor, _carbon_count(gt_mol), cfg
                    )
                    if gt_mol is not None
                    else None
                )
            except Exception:
                ref_cache[gt] = None
        ref = ref_cache[gt]

        if ref is None or not observed:
            rewards.append(0.0)
            continue
        cand = extract_smiles(completion)
        if not cand:
            rewards.append(cfg.invalid_reward)
            continue
        try:
            rewards.append(compute_reward(cand, observed, ref, predictor, cfg).reward)
        except Exception:
            rewards.append(0.0)  # never crash the trainer
    return rewards
