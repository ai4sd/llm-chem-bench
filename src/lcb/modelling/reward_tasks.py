import ast
import re
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd
from rdkit import Chem

from lcb.evaluation.smiles import MAX_SMILES_LEN
from lcb.modelling.reward_fwd_react_center import reaction_center_reward_func
from lcb.modelling.reward_utils import (
    calculate_frag_reward,
    calculate_mw_reward,
    check_functional_groups,
    extract_smiles,
    extract_smiles_from_prompt,
    smiles_similarity,
)


def retro_reward_func(
    prompts: List[str],
    completions: List[str],
    forward_proxy_predict: Callable[[List[str]], List[str]],
):
    """
    Compute reward for retrosynthesis tasks:
    - Extracts product SMILES from prompts
    - Forward-predicts products via frozen T5 proxy on canonicalized reactants
    - Compares predicted products to true products (Tanimoto via smiles_similarity)
    """
    product_smiles = []
    reactant_smiles = []

    for prompt_content, completion_content in zip(prompts, completions):
        product_smiles.append(extract_smiles_from_prompt(prompt_content))
        reactant_smiles.append(extract_smiles(completion_content))

    round_trip_completions = forward_proxy_predict(reactant_smiles)
    rewards = smiles_similarity(product_smiles, round_trip_completions)
    return rewards


def forward_smiles_reward_func(
    prompts: List[str],  # noqa: ARG001
    completions: List[str],
    ground_truth: List[str],
    **kwargs,
):
    """
    Forward-prediction reward, standard SMILES-similarity option.
    Compares the predicted product (completion) to the true product (ground truth).
    """
    return smiles_similarity(ground_truth, completions)


def forward_reaction_center_reward_func(
    prompts: List[str],
    completions: List[str],
    ground_truth: List[str],
    mapper=None,
    **kwargs,
):
    """
    Forward-prediction reward, reaction-centre option.

    The reactants (from the prompt) are the shared side of the reaction; the
    predicted product (completion) is scored against the true product via
    atom-mapped reaction-centre F1. Exact (canonical) product match scores 1.0.
    """
    reactants = [extract_smiles_from_prompt(p) for p in prompts]
    return reaction_center_reward_func(
        completions=completions,
        reactants=reactants,
        ground_truth=ground_truth,
        mapper=mapper,
    )


def smiles_reward_func(ground_truth: List[str], completions: List[str]):
    """
    Compute reward for direct SMILES prediction tasks.
    Compares generated SMILES to ground truth SMILES using a similarity metric.
    """
    rewards = smiles_similarity(ground_truth, completions)
    return rewards


# pIC50 tolerance for the binding reward. ~oracle RMSE (bimca_20M_long: MAE 1.0,
# RMSE 1.3, Pearson 0.71) — don't demand precision finer than the oracle's own error.
# Calibration knob: widen toward the oracle RMSE if the binding gradient looks like noise.
BINDING_SIGMA = 1.3


def binding_shortfall_reward(desired: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """
    One-sided binding reward: full credit when predicted affinity meets or beats
    the target (predicted >= desired), decaying only for the shortfall below it.
    Robust to a rank-good/value-noisy oracle — needs direction, not exact value.
    """
    shortfall = np.clip(desired - predicted, 0.0, None)
    return np.exp(-shortfall / BINDING_SIGMA)


def binding_reward_func(
    ground_truth: List[str],  # noqa: ARG001
    completions: List[str],
    binding_proteins: List[str],
    desired_properties: List[Dict[str, Any]],
    protein_binding_affinity_pred: Callable,
    ligand_dataset: List[str],
    synthesizability_pred: Callable,
    synthesizability_threshold: float,
):
    """
    Compute reward for protein-ligand binding tasks.

    For each completion:
      - Filter by basic constraints (length, novelty, substructure, MW, fragment).
      - Canonicalize the SMILES.
      - Predict affinity and compare to desired affinity.
      - Convert the affinity error into a reward via exp(-0.5 * |Δaffinity|).

    The binding_desired_properties dict can contain:
      - 'mw': molecular weight constraint
      - 'fg': functional group constraint
      - 'fragment': desired fragment SMILES that must be present in the molecule

    Returns
    -------
    list[float]
        Reward per item in `ground_truths` (0.0 where no computation was done).
    """

    # --- 1. Filter and prepare inputs for affinity prediction ---
    predictions_passing_mol_filter = list()

    for idx, (completion, protein, desired_props) in enumerate(
        zip(completions, binding_proteins, desired_properties)
    ):
        smiles = extract_smiles(completion)

        # Basic sanity checks
        if not smiles:
            continue
        if len(smiles) > MAX_SMILES_LEN:
            continue

        # Filter invalid smiles
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue

        canon_smiles = Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True,
        )

        if canon_smiles in ligand_dataset or smiles in ligand_dataset:
            continue

        affinity = desired_props["affinity"]
        predictions_passing_mol_filter.append({
            "smiles": canon_smiles,
            "proteins": protein,
            "desired_affinity": affinity,
            "desired_properties": desired_props,
            "indices": idx,
        })

    # --- 2. If nothing passed the filters, return zero rewards ---
    rewards = [0] * len(completions)

    if len(predictions_passing_mol_filter) == 0:
        return rewards

    predictions_passing_mol_filter = pd.DataFrame(predictions_passing_mol_filter)
    mols = predictions_passing_mol_filter["smiles"].map(
        lambda smi: Chem.MolFromSmiles(smi)
    )
    mol_mask = ~mols.isna()
    predictions_passing_mol_filter = predictions_passing_mol_filter[mol_mask]

    # Calculate molecular weight reward
    predictions_passing_mol_filter["mw_reward"] = predictions_passing_mol_filter.apply(
        calculate_mw_reward, axis=1
    )

    # Calculate functional group reward
    predictions_passing_mol_filter["fg_reward"] = predictions_passing_mol_filter.apply(
        lambda row: (
            0.2
            * check_functional_groups(
                Chem.MolFromSmiles(row["smiles"]), row["desired_properties"]["fg"]
            )
            if row["desired_properties"]["fg"] is not None
            else 0.2
        ),
        axis=1,
    )

    # Calculate fragment reward
    predictions_passing_mol_filter["fragment_reward"] = (
        predictions_passing_mol_filter.apply(calculate_frag_reward, axis=1)
    )

    # Calculate synthesisability reward
    predicted_synthesizabilities = np.array(
        synthesizability_pred(
            smiles=predictions_passing_mol_filter["smiles"].to_list(),
        )
    )
    predictions_passing_mol_filter["synthesisability_reward"] = (
        predicted_synthesizabilities < synthesizability_threshold
    ) * 0.4

    # Sum up all rewards
    predictions_passing_mol_filter["design_reward"] = (
        predictions_passing_mol_filter["mw_reward"]
        + predictions_passing_mol_filter["fg_reward"]
        + predictions_passing_mol_filter["fragment_reward"]
        + predictions_passing_mol_filter["synthesisability_reward"]
    )

    for val, idx in zip(
        predictions_passing_mol_filter["design_reward"],
        predictions_passing_mol_filter["indices"],
    ):
        rewards[idx] = rewards[idx] + val

    # Only calculate binding affinities if most design requirements are met
    predictions_passing_design_filter = predictions_passing_mol_filter[
        predictions_passing_mol_filter["design_reward"] > 0.1
    ]
    predictions_passing_design_filter = predictions_passing_design_filter.reset_index(
        drop=True
    )

    if len(predictions_passing_design_filter) > 0:
        # --- 3. Predict affinities + convert to rewards ---
        predicted_affinities = protein_binding_affinity_pred(
            smiles=predictions_passing_design_filter["smiles"].to_list(),
            proteins=predictions_passing_design_filter["proteins"].to_list(),
        )

        filtered_ref_affinities = np.array(
            predictions_passing_design_filter["desired_affinity"].to_list(), dtype=float
        )
        predicted_affinities = np.array(predicted_affinities, dtype=float)

        binding_rewards = binding_shortfall_reward(
            filtered_ref_affinities, predicted_affinities
        )

        # Gate binding on the deterministic design constraints (MW, FG, fragment,
        # each max 0.2). Binding only counts once the fully-controllable, noise-free
        # constraints are met — forces the policy to collect that attainable reward
        # first instead of chasing the noisy oracle on half-formed molecules.
        design_gate = np.clip(
            (
                predictions_passing_design_filter["mw_reward"]
                + predictions_passing_design_filter["fg_reward"]
                + predictions_passing_design_filter["fragment_reward"]
            ).to_numpy()
            / 0.6,
            0.0,
            1.0,
        )
        binding_rewards = binding_rewards * design_gate

        # Calculate binding for competing proteins
        competing_binder_input = {
            "smiles": list(),
            "protein": list(),
            "indices": list(),
        }
        for idx, row in predictions_passing_design_filter.iterrows():
            if (
                row["desired_properties"].get("competing_binders", None) is not None
                and len(row["desired_properties"].get("competing_binders", None)) > 0
            ):
                for protein in row["desired_properties"]["competing_binders"]:
                    competing_binder_input["smiles"].append(row["smiles"])
                    competing_binder_input["protein"].append(protein)
                    competing_binder_input["indices"].append(idx)

        if len(competing_binder_input["smiles"]) > 0:
            predicted_competing_affinities = np.array(
                protein_binding_affinity_pred(
                    smiles=competing_binder_input["smiles"],
                    proteins=competing_binder_input["protein"],
                )
            )

            binder_indices = np.array(competing_binder_input["indices"])
            for unique_idx in np.unique(binder_indices):
                competitors = predicted_competing_affinities[
                    np.argwhere(binder_indices == unique_idx)
                ].flatten()
                competitors_score = np.mean((competitors > 3))
                binding_rewards[unique_idx] = max(
                    0, binding_rewards[unique_idx] - (0.5 * competitors_score)
                )

        # Scatter rewards back into full-size reward vector
        for val, idx in zip(
            binding_rewards, predictions_passing_design_filter["indices"]
        ):
            rewards[idx] = rewards[idx] + val

    return rewards


_ANSWER_TAG_RE = re.compile(r"\[ANSWER\](.*?)\[/ANSWER\]", re.IGNORECASE | re.DOTALL)
_STANDALONE_LETTER_RE = re.compile(r"(?<![A-Za-z])([A-Za-z])(?![A-Za-z])")


def _completion_text(completion) -> str:
    """Assistant text from conversational (list of msg dicts) or plain str."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return completion.get("content", "")
    if isinstance(completion, list) and completion:
        last = completion[-1]
        return last.get("content", "") if isinstance(last, dict) else str(last)
    return ""


def _last_boxed(text: str) -> str:
    """Contents of the LAST \\boxed{...}, with nested-brace handling. '' if none."""
    out, i, token = [], 0, r"\boxed"
    while True:
        s = text.find(token, i)
        if s == -1:
            break
        j = text.find("{", s + len(token))
        if j == -1:
            break
        depth, k = 0, j
        while k < len(text):
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
                if depth == 0:
                    out.append(text[j + 1 : k])
                    break
            k += 1
        i = k + 1
    return out[-1] if out else ""


def _clean_latex(s: str) -> str:
    """\\text{C} -> C, strip leftover commands, braces, $."""
    prev = None
    while prev != s:  # collapse nested wrappers
        prev = s
        s = re.sub(r"\\[a-zA-Z]+\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+", " ", s)
    return s.replace("{", " ").replace("}", " ").replace("$", " ")


def _letters(s: str) -> List[str]:
    """Uppercase option letters from a raw answer string.
    Handles 'A', 'A, C', 'A and C', 'AC'. [] if none."""
    found = _STANDALONE_LETTER_RE.findall(s)
    if found:
        return [c.upper() for c in found]
    stripped = re.sub(r"[^A-Za-z]", "", s)  # 'AC' -> ['A','C']
    if 2 <= len(stripped) <= 6 and stripped.isupper():
        return list(stripped)
    return []


def _pred_letters(text: str) -> List[str]:
    """Prediction letters: last [ANSWER]...[/ANSWER] block, else last \\boxed{...}."""
    tags = _ANSWER_TAG_RE.findall(text)
    if tags:
        return _letters(tags[-1])
    return _letters(_clean_latex(_last_boxed(text)))


def _gold_letters(gt) -> List[str]:
    """Parse gold from "['A']" / "['A','C']" / ['A'] / 'A' into uppercase letters."""
    if isinstance(gt, (list, tuple)):
        items = list(gt)
    else:
        try:
            parsed = ast.literal_eval(str(gt))
            items = list(parsed) if isinstance(parsed, (list, tuple)) else [parsed]
        except (ValueError, SyntaxError):
            items = [gt]
    letters = []
    for it in items:
        letters += [c.upper() for c in re.findall(r"[A-Za-z]", str(it))]
    return letters


def _set_f1(pred: List[str], gold: List[str]) -> float:
    pset, gset = set(pred), set(gold)
    tp = len(pset & gset)
    if not gset or tp == 0:
        return 0.0
    precision, recall = tp / len(pset), tp / len(gset)
    return 2 * precision * recall / (precision + recall)


def _prompt_text(prompt) -> str:
    """Concatenated text of a conversational prompt (list of msg dicts) or plain str."""
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, dict):
        return prompt.get("content", "")
    if isinstance(prompt, list):
        return " ".join(m.get("content", "") for m in prompt if isinstance(m, dict))
    return ""


def _format_followed(completion_text: str, prompt_text: str) -> bool:
    """True if the completion used the answer format the question asked for.

    chembench prompts require [ANSWER]...[/ANSWER]; mmlu/mmlu_pro require \\boxed{...}.
    We detect which by scanning the prompt, then require a well-formed instance of that
    format from which at least one option letter is extractable. If the prompt requests
    no known format, there is nothing to follow -> False (no bonus).
    """
    pt = prompt_text.lower()
    if "[answer]" in pt:
        tags = _ANSWER_TAG_RE.findall(completion_text)
        return bool(tags) and bool(_letters(tags[-1]))
    if "boxed" in pt:
        return bool(_letters(_clean_latex(_last_boxed(completion_text))))
    return False


# MQC reward = correctness F1 + a format bonus + a length-band term.
# Knobs below; correctness stays the dominant, [0,1] term.
_FORMAT_BONUS = 0.2  # for answering in the exact template the question requested
_UNTERMINATED_PENALTY = (
    0.5  # for runaway completions that never emit EOS (hit max length)
)
_LENGTH_BONUS = 0.3  # full credit once reasoning reaches the target floor
_MIN_REASONING_TOKENS = 1000  # target reasoning length; below this the bonus ramps down


def _length_reward(
    completion_text: str,
    completion_ids,
    eos_token_id,
    min_reasoning_tokens: int = _MIN_REASONING_TOKENS,
) -> float:
    """Shape completion length toward a terminated, ~1000-4000 token response.

    - Unterminated (never emits EOS -> hit max_completion_length mid-generation):
      -_UNTERMINATED_PENALTY. This is the "very long unterminated sequences" case.
    - Terminated: reward ramps linearly from 0 up to _LENGTH_BONUS as the response
      grows to `min_reasoning_tokens`, then stays flat. So a model that blurts the
      answer after a few tokens earns far less than one that reasons for ~1k+ tokens,
      while nothing extra is gained (and the cap avoids) going past the floor. The
      upper bound (~4000) is enforced by max_completion_length + the unterminated
      penalty: anything longer than the cap is unterminated and penalised.

    Length is measured in tokens from completion_ids; falls back to whitespace-word
    count (and to a </think> check for termination) when ids aren't available.
    """
    if completion_ids is not None and eos_token_id is not None:
        terminated = eos_token_id in completion_ids
    else:
        terminated = "</think>" in completion_text
    if not terminated:
        return -_UNTERMINATED_PENALTY

    n_tokens = (
        len(completion_ids)
        if completion_ids is not None
        else len(completion_text.split())
    )
    return _LENGTH_BONUS * min(1.0, n_tokens / max(1, min_reasoning_tokens))


def mqc_reward(
    completions: List[str],
    ground_truth: List[str],
    prompts: List[Any] = None,
    completion_ids: List[Any] = None,
    eos_token_id: int = None,
    min_reasoning_tokens: int = _MIN_REASONING_TOKENS,
    **kwargs,
) -> List[float]:
    """Reward for the multiple-choice tasks: correctness F1, plus format and
    reasoning-length bonuses."""
    n = len(completions)
    prompts = prompts if prompts is not None else [None] * n
    completion_ids = completion_ids if completion_ids is not None else [None] * n
    rewards = []
    for completion, gt, prompt, cids in zip(
        completions, ground_truth, prompts, completion_ids
    ):
        try:
            text = _completion_text(completion)
            reward = _set_f1(_pred_letters(text), _gold_letters(gt))
            if _format_followed(text, _prompt_text(prompt)):
                reward += _FORMAT_BONUS
            reward += _length_reward(text, cids, eos_token_id, min_reasoning_tokens)
            rewards.append(reward)
        except Exception:
            rewards.append(0.0)  # never crash the trainer
    return rewards
