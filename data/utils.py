#!/usr/bin/env python3
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from sklearn.model_selection import train_test_split

DEFAULT_FUNC_GROUPS: Dict[str, Chem.Mol] = {
    "Acid anhydride": Chem.MolFromSmarts("[CX3](=[OX1])[OX2][CX3](=[OX1])"),
    "Acyl halide": Chem.MolFromSmarts("[CX3](=[OX1])[F,Cl,Br,I]"),
    "Alcohol": Chem.MolFromSmarts("[#6][OX2H]"),
    "Aldehyde": Chem.MolFromSmarts("[CX3H1](=O)[#6,H]"),
    "Alkane": Chem.MolFromSmarts("[CX4;H3,H2]"),
    "Alkene": Chem.MolFromSmarts("[CX3]=[CX3]"),
    "Alkyne": Chem.MolFromSmarts("[CX2]#[CX2]"),
    "Amide": Chem.MolFromSmarts("[NX3][CX3](=[OX1])[#6]"),
    "Amine": Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O)]"),
    "Arene": Chem.MolFromSmarts("[cX3]1[cX3][cX3][cX3][cX3][cX3]1"),
    "Azo compound": Chem.MolFromSmarts("[#6][NX2]=[NX2][#6]"),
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
}


def random_split(
    data: pd.DataFrame, seed: int
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Performs random split with approx 70/20/10 train, test, val.
    """

    train, test = train_test_split(data, test_size=0.2, random_state=seed)
    train, val = train_test_split(train, test_size=0.1, random_state=seed)

    return train, test, val


def canonicalise_smiles(smiles: str) -> Optional[str]:
    """
    Canonicalises smiles. Returns canonicalised smiles or None in case of invalids.
    """

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return mol
    else:
        return Chem.MolToSmiles(mol)


def pick(options: Sequence[Any], key: str) -> Any:
    """
    Deterministically choose one of `options` from the string `key`.

    The released datasets draw a prompt/answer template per record. Using a hash
    of the record itself rather than an RNG means a rerun -- or a rebuild of a
    single shard -- reproduces exactly the same choice, without having to thread
    a generator through every prep script. `hash()` is not usable here: Python
    salts string hashing per process.
    """

    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return options[int.from_bytes(digest, "big") % len(options)]


def chat_record(
    prompt: str,
    answer: Optional[str] = None,
    /,
    *,
    eval_func: Optional[str] = None,
    **extra: Any,
) -> Dict[str, Any]:
    """
    Build one chat record in the format the training and evaluation code reads.

    `messages` is a user turn and, when `answer` is given, an assistant turn.
    `eval_func` rides on the user turn; it is what the evaluation harness routes
    on (`smiles_eval`, `retro`, `nmr_eval`, `mol_gen_affinity`, `mqc`). Any
    further columns (`target`, `answer`, `protein`, ...) are passed through.

    When `eval_func` is None the key is left out altogether, which is how the
    sets that do not use it (procedure, chemrxiv_qa) are stored: a parquet
    message struct has one field layout for the whole file, so adding an
    always-null `eval_func` would change their schema.

    `prompt` and `answer` are positional-only so that a dataset which also wants
    an `answer` *column* -- the NMR sets and chemrxiv_qa both do -- can pass it
    through `extra` without colliding with the assistant turn.
    """

    # Field order follows the released files (content, eval_func, role).
    user: Dict[str, Any] = {"content": prompt}
    assistant: Dict[str, Any] = {"content": answer}
    if eval_func is not None:
        user["eval_func"] = eval_func
        assistant["eval_func"] = None
    user["role"] = "user"
    assistant["role"] = "assistant"

    messages = [user] if answer is None else [user, assistant]

    return {"messages": messages, **extra}


def write_parquet(file_name: Path, records: List[Dict[str, Any]]) -> Path:
    """
    Write chat records to a parquet file, creating the parent folder.

    Mirrors `write_jsonl`'s suffix handling so the two are interchangeable.
    """

    file_name = Path(file_name)
    suffix = file_name.suffix
    if suffix and suffix != ".parquet":
        raise ValueError(
            f"File has a different extension than expected: {suffix} instead of .parquet"
        )
    if not suffix:
        file_name = file_name.with_suffix(".parquet")

    file_name.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_parquet(file_name, index=False)
    return file_name


def molecular_formula(smiles: str) -> Optional[str]:
    """
    Molecular formula of a SMILES, or None when it does not parse.
    """

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return rdMolDescriptors.CalcMolFormula(mol)


def format_13c_peaks(shifts: Sequence[float]) -> str:
    """
    Format 13C shifts the way the released prompts do: one decimal, ` | ` joined.
    """

    return " | ".join(f"{float(shift):.1f}" for shift in shifts)


def format_1h_shifts(shifts: Sequence[float]) -> str:
    """
    Format bare 1H shifts: two decimals, ` | ` joined.

    This is the NMRGym form, whose 1H data is a plain peak list. Sets that carry
    binned peaks with multiplicity and integration use `format_1h_peaks`.
    """

    return " | ".join(f"{float(shift):.2f}" for shift in shifts)


def format_1h_peaks(peaks: Sequence[Dict[str, Any]]) -> str:
    """
    Format binned 1H peaks as `rangeMax rangeMin category nH`, ` | ` joined,
    e.g. `7.34 7.26 t 1H | 6.83 6.75 d 2H`.

    Each peak must carry `rangeMax`, `rangeMin`, `category` and `nH`, which is
    how the Multimodal Spectroscopic Dataset and NMRGym both ship them.
    """

    return " | ".join(
        "{:.2f} {:.2f} {} {}H".format(
            float(peak["rangeMax"]),
            float(peak["rangeMin"]),
            peak["category"],
            peak["nH"],
        )
        for peak in peaks
    )
