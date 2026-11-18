#!/usr/bin/env python3
"""Prompt and answer templates used to build the training and evaluation sets.

These are the prompts the model was trained and evaluated with. Each entry is a
`(prompt, answer)` pair: a record phrased with the third prompt also carries the
third answer, and the prep scripts pick one pair per record.

Treat the strings as fixed. They are the task definition, so editing the wording
changes what the model is asked and no longer matches the released checkpoints.
"""

from typing import List, Tuple

Template = Tuple[str, str]

# ---------------------------------------------------------------------------
# Reactions. `{reactants}`, `{product}` and `{reagents}` are already wrapped in
# <smiles> tags by the prep script.
# ---------------------------------------------------------------------------

FORWARD: List[Template] = [
    (
        "What product is formed when {reactants} react?",
        "The product formed is {product}",
    ),
    (
        "Given the reaction smiles {reactants}, predict the product of this reaction.",
        "The major product is: {product}",
    ),
    (
        "If {reactants} undergo a chemical reaction, what is the expected product?",
        "The expected product is {product}",
    ),
    (
        "Reactants: {reactants}. Determine the reaction product.",
        "{product}",
    ),
    (
        "Predict the outcome of the following reaction: {reactants}",
        "The reaction yields: {product}",
    ),
]

RETRO: List[Template] = [
    (
        "Perform retrosynthetis on {product}. What are the reactants?",
        "The reactants are: {reactants}",
    ),
    (
        "Product: {product}. Determine the starting materials.",
        "{reactants}",
    ),
    (
        "Given the product {product}, predict the reactants needed to synthesize it.",
        "The required reactants are: {reactants}",
    ),
    (
        "What reactants would you use to synthesize {product}?",
        "The reactants needed are {reactants}",
    ),
]

REAGENTS: List[Template] = [
    (
        "To transform {reactants} to {product}, what reagents should be used?",
        "The reagents needed are: {reagents}",
    ),
    (
        "Given the reaction {reactants} → {product}, predict the missing reagents "
        "needed to complete this transformation.",
        "The missing reagents are: {reagents}",
    ),
    (
        "Reaction: {reactants} → {product}. Determine the necessary reagents.",
        "{reagents}",
    ),
    (
        "What reagents are required to convert {reactants} into {product}?",
        "The required reagents are {reagents}",
    ),
    (
        "Complete the reaction conditions: {reactants} --?--> {product}",
        "Reaction conditions: {reagents}",
    ),
]

PROCEDURE: List[Template] = [
    (
        "What is the step-by-step protocol to perform this transformation: {reaction}?",
        "The step-by-step protocol is as follows: {procedure}",
    ),
    (
        "I need to synthesize the product from this reaction {reaction}. "
        "How should I proceed in the laboratory?",
        "To synthesize the product, follow this procedure: {procedure}",
    ),
    (
        "I want to do this reaction {reaction} in the lab. "
        "Give me the steps to run the reaction.",
        "Sure here are the steps to run the reaction: {procedure}",
    ),
    (
        "Can you provide a detailed experimental procedure for the following "
        "chemical reaction: {reaction}?",
        "Here is the experimental procedure: {procedure}",
    ),
]

# ---------------------------------------------------------------------------
# NMR structure elucidation. One bank per modality combination, shared by every
# NMR set in the paper: the simulated sets, NMRGym, and the two small
# experimental sets (verified identical in the released parquets).
# ---------------------------------------------------------------------------

NMR_13C: List[Template] = [
    (
        "Given the molecular formula {formula} and 13C-NMR chemical shifts: "
        "{c_nmr}, determine the corresponding molecule in SMILES notation.",
        "The molecule in SMILES notation is: {smiles}",
    ),
    (
        "Molecular formula: {formula}. Carbon-13 NMR peaks observed at: "
        "{c_nmr}. Deduce the SMILES string.",
        "{smiles}",
    ),
    (
        "A compound with formula {formula} exhibits the following 13C-NMR "
        "spectrum: {c_nmr}. What is its SMILES?",
        "The structure can be represented as {smiles}",
    ),
    (
        "What SMILES structure corresponds to a molecule with formula {formula} "
        "and these 13C-NMR shifts: {c_nmr}?",
        "The corresponding SMILES structure is: {smiles}",
    ),
    (
        "Spectroscopic analysis reveals a compound {formula} with 13C-NMR "
        "signals at {c_nmr} ppm. Identify the structure as SMILES.",
        "Based on the spectroscopic data, the SMILES is {smiles}",
    ),
]

NMR_1H_13C: List[Template] = [
    (
        "Given the molecular formula {formula}, 1H-NMR chemical shifts: {h_nmr}, "
        "and 13C-NMR chemical shifts: {c_nmr}, determine the corresponding "
        "SMILES notation.",
        "The SMILES notation is: {smiles}",
    ),
    (
        "Complete spectroscopic analysis shows a chemical formula of {formula} "
        "with 1H-NMR at {h_nmr} and 13C-NMR at {c_nmr}. Identify the structure "
        "as SMILES.",
        "Based on the spectroscopic data, the SMILES is {smiles}",
    ),
    (
        "A compound with formula {formula} exhibits the following NMR spectra - "
        "1H-NMR: {h_nmr} and 13C-NMR: {c_nmr}. What is its SMILES representation?",
        "The structure can be represented as {smiles}",
    ),
    (
        "Molecular formula: {formula}. Proton NMR: {h_nmr}. Carbon-13 NMR: "
        "{c_nmr}. Deduce the SMILES string.",
        "{smiles}",
    ),
    (
        "What SMILES structure corresponds to a molecule with formula {formula}, "
        "1H-NMR shifts: {h_nmr}, and 13C-NMR shifts: {c_nmr}?",
        "The corresponding SMILES structure is: {smiles}",
    ),
    (
        "I have a compound with formula {formula}. The 1H-NMR shows {h_nmr} and "
        "the 13C-NMR shows {c_nmr}. Can you tell me the SMILES?",
        "Sure! The SMILES representation is {smiles}",
    ),
]

# ---------------------------------------------------------------------------
# Multiple-choice chemistry (Stage 4). A single fixed instruction block; the
# reward parser in `lcb.modelling.reward_mqc` depends on the \boxed{} contract
# spelled out here, so this text and that parser have to stay in step.
# ---------------------------------------------------------------------------

MQC_PROMPT = (
    "The following is a multiple-choice question about chemistry. "
    "One or more options may be correct.\n"
    "\n"
    "{question}\n"
    "Options:\n"
    "{options}\n"
    "\n"
    "Instructions:\n"
    "- First, explain your reasoning step by step.\n"
    "- If the question requires a calculation, work out the value and then "
    "match it to the correct option.\n"
    "- Give your final answer as the option LETTER(S) only (A, B, C, ...), not "
    "the option's text, a number, or units.\n"
    "- Put the final answer inside \\boxed{{}}, separating multiple letters "
    "with commas, e.g. \\boxed{{C}} or \\boxed{{B, D}}.\n"
    "- Always produce the \\boxed{{}} in exactly this format, even if you are "
    "unsure, because your answer is parsed automatically."
)
