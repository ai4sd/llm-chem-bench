from __future__ import annotations

import re
from typing import Any, List

import numpy as np
import torch
from loguru import logger
from rdkit import Chem
from rdkit.Chem import BRICS, rdMolDescriptors
from rdkit.Chem.AllChem import GetMorganFingerprintAsBitVect
from rdkit.DataStructs import FingerprintSimilarity

from lcb.evaluation.config import MW_TOL_DA
from lcb.evaluation.smiles import MAX_SMILES_LEN

default_func_groups = {
    "Acid anhydride": Chem.MolFromSmarts("[CX3](=[OX1])[OX2][CX3](=[OX1])"),
    "Acyl halide": Chem.MolFromSmarts("[CX3](=[OX1])[F,Cl,Br,I]"),
    "Alcohol": Chem.MolFromSmarts("[#6][OX2H]"),
    "Aldehyde": Chem.MolFromSmarts("[CX3H1](=O)[#6,H]"),
    "Alkene": Chem.MolFromSmarts("[CX3]=[CX3]"),
    "Alkyne": Chem.MolFromSmarts("[CX2]#[CX2]"),
    "Amide": Chem.MolFromSmarts("[NX3][CX3](=[OX1])[#6]"),
    "Amine": Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O)]"),
    "Carbamate": Chem.MolFromSmarts("[NX3][CX3](=[OX1])[OX2H0]"),
    "Carboxylic acid": Chem.MolFromSmarts("[CX3](=O)[OX2H]"),
    "Enamine": Chem.MolFromSmarts("[NX3][CX3]=[CX3]"),
    "Enol": Chem.MolFromSmarts("[OX2H][#6X3]=[#6]"),
    "Ester": Chem.MolFromSmarts("[#6][CX3](=O)[OX2H0][#6]"),
    "Ether": Chem.MolFromSmarts("[OD2]([#6])[#6]"),
    "Haloalkane": Chem.MolFromSmarts("[#6][F,Cl,Br,I]"),
    "Hydrazine": Chem.MolFromSmarts("[NX3][NX3]"),
    "Hydrazone": Chem.MolFromSmarts("[NX3][NX2]=[#6]"),
    "Imide": Chem.MolFromSmarts("[CX3](=[OX1])[NX3][CX3](=[OX1])"),
    "Imine": Chem.MolFromSmarts(
        "[$([CX3]([#6])[#6]),$([CX3H][#6])]=[$([NX2][#6]),$([NX2H])]"
    ),
    "Isocyanate": Chem.MolFromSmarts("[NX2]=[C]=[O]"),
    "Isothiocyanate": Chem.MolFromSmarts("[NX2]=[C]=[S]"),
    "Ketone": Chem.MolFromSmarts("[#6][CX3](=O)[#6]"),
    "Nitrile": Chem.MolFromSmarts("[NX1]#[CX2]"),
    "Phenol": Chem.MolFromSmarts("[OX2H][cX3]:[c]"),
    "Phosphine": Chem.MolFromSmarts("[PX3]"),
    "Sulfide": Chem.MolFromSmarts("[#16X2H0]"),
    "Sulfonamide": Chem.MolFromSmarts("[#16X4]([NX3])(=[OX1])(=[OX1])[#6]"),
    "Sulfonate": Chem.MolFromSmarts("[#16X4](=[OX1])(=[OX1])([#6])[OX2H0]"),
    "Sulfone": Chem.MolFromSmarts("[#16X4](=[OX1])(=[OX1])([#6])[#6]"),
    "Sulfonic acid": Chem.MolFromSmarts("[#16X4](=[OX1])(=[OX1])([#6])[OX2H]"),
    "Sulfoxide": Chem.MolFromSmarts("[#16X3]=[OX1]"),
    # thioaldehyde: C(=S)H, not the aldehyde pattern this used to repeat
    "Thial": Chem.MolFromSmarts("[CX3H1](=S)[#6,H]"),
    "Thioamide": Chem.MolFromSmarts("[NX3][CX3]=[SX1]"),
    "Thiol": Chem.MolFromSmarts("[#16X2H]"),
    "Pyridine": Chem.MolFromSmiles("c1ccncc1"),
}


def extract_smiles(completion: str | list[dict[str, str]]) -> str:
    """
    Extracts the SMILES string from either:
      - a completion (list of {'role', 'content'}) or
      - a plain text string containing <smiles>...</smiles/> tags.
    Returns an empty string if parsing fails.
    """
    # Get text depending on input type
    if isinstance(completion, list):
        # Last message = the generated turn. Equivalent to [0] for the
        # single-turn completions TRL passes today; would matter for multi-turn.
        text = completion[-1].get("content", "") if completion else ""
    elif isinstance(completion, str):
        text = completion
    else:
        return ""

    try:
        smiles = text.split("<smiles>", 1)[1]
    except IndexError:
        return text.strip()

    if "</smiles>" in smiles:
        smiles = smiles.split("</smiles>", 1)[0]
    elif "<smiles/>" in smiles:
        smiles = smiles.split("<smiles/>", 1)[0]

    return smiles.strip()


def extract_smiles_from_prompt(prompt: list[dict[str, str]]) -> str:
    """Extract SMILES from retro user message content."""
    return extract_smiles(prompt[0]["content"])


def canonical(smiles: str, max_len: int = MAX_SMILES_LEN) -> str | None:
    """Canonical isomeric SMILES, or None if empty, unparseable, or longer than max_len."""
    if not smiles or len(smiles) > max_len:  # inclusive, as in lcb.evaluation.smiles
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def canonicalize_smiles(s: str) -> str | None:
    """Per-fragment canonicalization. Returns None if any fragment is invalid."""
    try:
        parts = []
        for frag in s.split("."):
            mol = Chem.MolFromSmiles(frag)
            if mol is None:
                return None
            parts.append(Chem.MolToSmiles(mol, canonical=True))
        return ".".join(parts)
    except Exception:
        return None


def proxy_forward_predict(
    reactant_smiles: list[str],
    model,
    tokenizer,
    num_beams: int = 1,
    max_input_length: int = 256,
    max_target_length: int = 256,
) -> list[str]:
    """Forward product prediction with frozen T5 proxy; canonicalizes reactants per fragment."""
    if not reactant_smiles:
        return []  # empty batch -> T5 would reshape to [-1, 0] and crash

    canon = [canonicalize_smiles(s) for s in reactant_smiles]

    # Truthiness, not `is not None`: canonicalize_smiles("") returns "" (RDKit parses ""
    # to a valid empty mol), which must count as invalid. An all-invalid batch would
    # otherwise be all empty strings -> 0-length encode -> reshape [-1, 0] crash.
    valid_mask = [bool(c) for c in canon]
    # Placeholder for invalid rows: T5 cannot encode empty strings.
    inputs = [c if c else "C" for c in canon]

    enc = tokenizer(
        inputs,
        padding=True,
        truncation=True,
        max_length=max_input_length,
        return_tensors="pt",
    ).to(model.device)
    enc.pop("token_type_ids", None)

    with torch.no_grad():
        out = model.generate(
            **enc,
            max_length=max_target_length,
            num_beams=num_beams,
            early_stopping=True,
        )

    preds = [
        s.replace(" ", "")
        for s in tokenizer.batch_decode(out, skip_special_tokens=True)
    ]
    return [p if valid else "" for p, valid in zip(preds, valid_mask)]


def retro_forward_prediction(
    messages_batch: list[dict], model, tokenizer, training_args
):
    """
    Generates forward predictions (round-trip completions) for retrosynthesis validation.
    """
    # Save current training state
    was_training = model.training
    model.eval()

    # Tokenize batch of chat messages
    enc = tokenizer.apply_chat_template(
        messages_batch,
        tokenize=True,
        add_generation_prompt=True,
        padding=True,
        return_tensors="pt",
        return_attention_mask=True,
    )

    # Prepare model inputs on correct device
    if isinstance(enc, dict):
        inputs = {k: v.to(model.device) for k, v in enc.items()}
    else:
        inputs = {"input_ids": enc.to(model.device)}

    # Ensure tokenizer has a valid pad token
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Generate model outputs
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=training_args.max_completion_length,
            pad_token_id=tokenizer.pad_token_id,
        )

    # Decode predictions and clean up SMILES tags
    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    round_trip_completions = [extract_smiles(dec) for dec in decoded]

    # Restore previous training state
    model.train(was_training)

    return round_trip_completions


def smiles_similarity(
    ref_smiles: list[str],
    pred_smiles: list[str],
    *,
    radius: int = 3,
    n_bits: int = 2048,
    chirality: bool = True,
    shaping_cap: float = 0.3,
) -> list[float]:
    """Fingerprint-similarity reward with correctness strictly dominating shaping.

    SMILES are canonicalised (max length 256) before comparison.

        reward = 1.0                    if canonical(pred) == canonical(ref)
               = shaping_cap * tanimoto if pred valid but not an exact match
               = 0.0                    if pred invalid, too long, or ref unparseable
    """
    rewards = []
    for ref, pred in zip(ref_smiles, pred_smiles):
        can_ref = canonical(extract_smiles(ref))
        can_pred = canonical(extract_smiles(pred))

        if can_ref is None or can_pred is None:
            rewards.append(0.0)
            continue
        if can_ref == can_pred:
            rewards.append(1.0)
            continue

        fp_ref = GetMorganFingerprintAsBitVect(
            Chem.MolFromSmiles(can_ref),
            radius=radius,
            nBits=n_bits,
            useChirality=chirality,
        )
        fp_pred = GetMorganFingerprintAsBitVect(
            Chem.MolFromSmiles(can_pred),
            radius=radius,
            nBits=n_bits,
            useChirality=chirality,
        )
        rewards.append(shaping_cap * float(FingerprintSimilarity(fp_ref, fp_pred)))

    return rewards


def smiles_mw(mol: Chem.Mol) -> float:
    """
    Computes the molecular weight of a molecule.
    Args:
        mol: Molecule
    Returns:
        float: molecular weight
    """

    molecular_weight = rdMolDescriptors.CalcExactMolWt(mol)
    return molecular_weight


def calculate_mw_reward(
    row: Any, reward_scale: float = 0.2, sigma: float = MW_TOL_DA
) -> float:
    """
    Smooth molecular-weight reward: Gaussian in the MW error, so there is a
    gradient toward the target everywhere instead of a step at 10 Da.

        reward = reward_scale * exp(-0.5 * (mw_diff / sigma)**2)

    sigma is the Da error at which reward falls to ~0.6 of max; ~0.19/0.2 within
    10 Da, ~0 beyond 100 Da.

    Args:
        row: Dataframe row
        reward_scale: scales reward to [0, reward_scale]
        sigma: Da tolerance of the Gaussian
    Returns:
        float: Reward
    """
    # Calibration knob: widen sigma if MW targets get ignored.

    smiles = row["smiles"]
    desired_mol_weight = row["desired_properties"]["mw"]

    # Return maximum reward if property is not being optimised
    if desired_mol_weight is None:
        return reward_scale

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0

    mw_diff = abs(desired_mol_weight - smiles_mw(mol))
    return reward_scale * float(np.exp(-0.5 * (mw_diff / sigma) ** 2))


def check_functional_groups(mol: Chem.Mol, desired_functional_groups: List[str]):
    """
    Compare predicted molecules against reference functional group sets.

    Args:
        mol: Molecular to check
        desired_functional_groups: List of functional groups desired to be in the molecule
    Returns:
        float: Average match rate

    """

    if mol is None:
        return 0

    matches = []
    for functional_group in desired_functional_groups:
        # An unknown name counts as "not matched", exactly as the evaluation side
        # does (lcb.evaluation.properties.FunctionalGroupMatcher.has_group). It
        # used to raise KeyError here, which killed the whole training batch for
        # a single off-catalog name while evaluation scored it as unsatisfied.
        if functional_group not in default_func_groups:
            logger.warning(
                f"Unknown functional group {functional_group!r}; counting it as "
                "not matched. Known groups: see lcb.modelling.reward_utils."
                "default_func_groups"
            )
            matches.append(0.0)
            continue

        fg_pattern = default_func_groups[functional_group]
        if isinstance(fg_pattern, str):
            fg_pattern = Chem.MolFromSmiles(fg_pattern)
        if fg_pattern is None:
            matches.append(0.0)
            continue

        matched = mol.HasSubstructMatch(fg_pattern)
        matches.append(float(matched))

    # Compute average match rate
    avg_match = sum(matches) / len(matches) if matches else 0.0

    return avg_match


def extract_fragments(mol: Chem.Mol, min_size: int = 3, max_size: int = 8) -> List[str]:
    """
    Extract valid fragments from a molecule.

    Args:
        mol: RDKit Mol object
        min_size: Minimum number of heavy atoms in fragment
        max_size: Maximum number of heavy atoms in fragment

    Returns:
        List of fragment SMILES strings
    """
    if mol is None:
        return []

    fragments = []
    num_atoms = mol.GetNumHeavyAtoms()

    # Don't fragment if molecule is too small
    if num_atoms < min_size * 2:
        return []

    # Try to extract fragments using BRICS decomposition
    try:
        brics_frags = BRICS.BRICSDecompose(mol)
        for frag_smiles in brics_frags:
            frag_mol = Chem.MolFromSmiles(frag_smiles)
            if frag_mol is not None:
                n_heavy = frag_mol.GetNumHeavyAtoms()
                if min_size <= n_heavy <= max_size:
                    clean_smiles = re.sub(r"\[\d+\*\]", "*", frag_smiles)
                    fragments.append(clean_smiles)
    except:  # Noqa: E722
        pass

    return list(set(fragments))  # Remove duplicates


def calculate_frag_reward(row: Any, reward_scale: float = 0.2) -> float:
    """
    Calculates reward for the fragment as the maximum tanimonto similarities of all fragments in the mol to the desired one.

    Args:
        row: dataframe row
        reward_scale: scales reward from 0,1 to 0, reward_scale
    Returns:
        float: reward
    """

    desired_fragment = row["desired_properties"]["fragment"]
    if desired_fragment is None:
        return reward_scale

    mol = Chem.MolFromSmiles(row["smiles"])
    if mol is None:
        return 0

    desired_frag_mol = Chem.MolFromSmiles(desired_fragment)
    desired_frag_fp = GetMorganFingerprintAsBitVect(
        desired_frag_mol, radius=3, nBits=2048, useChirality=True
    )

    fragments_in_mol = extract_fragments(mol)

    if len(fragments_in_mol) == 0:
        return 0.0

    similarities = list()
    for frag in fragments_in_mol:
        mol_frag = Chem.MolFromSmiles(frag)
        frag_fp = GetMorganFingerprintAsBitVect(
            mol_frag, radius=3, nBits=2048, useChirality=True
        )

        tanimoto = FingerprintSimilarity(desired_frag_fp, frag_fp)
        similarities.append(tanimoto)

    return reward_scale * max(similarities)
