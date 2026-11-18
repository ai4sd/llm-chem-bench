#!/usr/bin/env python3
"""Build the NMRGym structure-elucidation sets (Stage 2 SFT and the Table 1 benchmarks).

Input: the NMRGym release, https://huggingface.co/datasets/meaw0415/NMRGym --
`nmrgym_spec_filtered_both_{train,test}.pkl`, each a pickled list of dicts with
at least `smiles`, `c_shift` and `h_shift` (the fingerprint, functional-group
and toxicity fields are not used). Access is gated by the dataset authors.

Output: `{13C,1H_13C}_{train,test}_nmr_gym_de_novo.parquet` under `--output`.

Note on the 1H format: NMRGym ships bare proton shifts, so they are written as a
plain ppm list (two decimals). The simulated sets in `prep_nmr_sim.py` carry
binned peaks with multiplicity and integration and are formatted differently.
Both use the same prompt bank in `data/templates.py`.
"""

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import click
from loguru import logger
from rdkit import RDLogger

from .templates import NMR_1H_13C, NMR_13C
from .utils import (
    chat_record,
    format_1h_shifts,
    format_13c_peaks,
    molecular_formula,
    pick,
    write_parquet,
)

# task -> (output stem, template bank, needs 1H shifts)
TASKS = {
    "13C": ("13C", NMR_13C, False),
    "1H_13C": ("1H_13C", NMR_1H_13C, True),
}

EVAL_FUNC = "nmr_eval"


def load_pickle(path: Path) -> List[Dict[str, Any]]:
    """Read one NMRGym pickle."""

    with path.open("rb") as handle:
        records = pickle.load(handle)
    logger.info(f"Loaded {len(records)} records from {path.name}")
    return records


def make_record(entry: Dict[str, Any], task: str, with_answer: bool) -> Optional[Dict]:
    """Turn one NMRGym molecule into a chat record, or None when unusable."""

    stem, bank, needs_h = TASKS[task]

    smiles = entry.get("smiles")
    if not smiles:
        return None

    formula = molecular_formula(smiles)
    if formula is None:
        return None

    c_nmr = format_13c_peaks(entry.get("c_shift") or [])
    if not c_nmr:
        return None

    fields = {
        "formula": formula,
        "c_nmr": c_nmr,
        "smiles": f"<smiles>{smiles}</smiles>",
    }
    if needs_h:
        h_nmr = format_1h_shifts(entry.get("h_shift") or [])
        if not h_nmr:
            return None
        fields["h_nmr"] = h_nmr

    prompt_template, answer_template = pick(bank, f"{stem}|{smiles}")
    answer = answer_template.format(**fields)

    return chat_record(
        prompt_template.format(**fields),
        answer if with_answer else None,
        eval_func=EVAL_FUNC,
        answer=answer,
        target=smiles,
    )


@click.command()
@click.option(
    "--input",
    "input_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    required=True,
    help="Folder holding the NMRGym pickles.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    required=True,
    help="Folder the parquet files are written to.",
)
@click.option(
    "--task",
    type=click.Choice(sorted(TASKS)),
    multiple=True,
    help="Restrict to these tasks. Both by default.",
)
def main(input_dir: Path, output: Path, task: tuple) -> None:
    """Build the NMRGym 13C and 1H+13C elucidation sets."""

    RDLogger.DisableLog("rdApp.*")
    wanted = sorted(set(task) if task else set(TASKS))

    splits = {}
    for split_name in ("train", "test"):
        path = input_dir / f"nmrgym_spec_filtered_both_{split_name}.pkl"
        if path.exists():
            splits[split_name] = load_pickle(path)
        else:
            logger.warning(f"No {split_name} pickle at {path}; skipping that split")

    if not splits:
        raise ValueError(f"No NMRGym pickles found in {input_dir}")

    for task_name in wanted:
        stem = TASKS[task_name][0]
        for split_name, entries in splits.items():
            # The released test files carry the prompt only.
            with_answer = split_name != "test"
            records = [
                record
                for record in (
                    make_record(entry, task_name, with_answer) for entry in entries
                )
                if record is not None
            ]

            dropped = len(entries) - len(records)
            name = f"{stem}_{split_name}_nmr_gym_de_novo.parquet"
            path = write_parquet(output / name, records)
            logger.info(f"Wrote {len(records)} rows to {path}")
            if dropped:
                logger.warning(
                    f"Dropped {dropped} {name} rows without a usable spectrum"
                )


if __name__ == "__main__":
    main()
