#!/usr/bin/env python3
"""Build the simulated NMR structure-elucidation sets (`nmr_13C_sim`, `nmr_1H_13C_sim`).

Input: the parquet shards of the Multimodal Spectroscopic Dataset
(Alberts et al. 2024, https://doi.org/10.5281/zenodo.11611177), which must
provide `smiles`, `c_nmr_peaks` and, for the 1H+13C task, `h_nmr_peaks`. Only
the NMR columns are used; the other modalities in that corpus are not part of
this work.

Output: `nmr_13C_{split}.parquet` and `nmr_1H_13C_{split}.parquet` under
`--output`.

`prep_nmr_gym.py` builds the same tasks from experimental NMRGym data and
`prep_nmr_experimental.py` from the two small measured sets; all three share the
prompt bank in `data/templates.py`.
"""

from pathlib import Path
from typing import Dict, List, Optional

import click
import pandas as pd
from loguru import logger
from rdkit import RDLogger

from .templates import NMR_1H_13C, NMR_13C
from .utils import (
    chat_record,
    format_1h_peaks,
    format_13c_peaks,
    molecular_formula,
    pick,
    random_split,
    write_parquet,
)

# task -> (output stem, template bank, needs 1H peaks)
TASKS = {
    "13C": ("nmr_13C", NMR_13C, False),
    "1H_13C": ("nmr_1H_13C", NMR_1H_13C, True),
}

EVAL_FUNC = "nmr_eval"


def load_data(input_dir: Path, columns: List[str]) -> pd.DataFrame:
    """Concatenate the dataset's parquet shards, keeping only `columns`."""

    shards = sorted(input_dir.glob("*.parquet"))
    if not shards:
        raise ValueError(f"No parquet shards found in {input_dir}")

    logger.info(f"Reading {len(shards)} shards from {input_dir}")
    return pd.concat(
        (pd.read_parquet(shard, columns=columns) for shard in shards),
        ignore_index=True,
    )


def make_record(row: pd.Series, task: str, with_answer: bool) -> Optional[Dict]:
    """
    Turn one spectrum into a chat record, or None when it cannot be formatted.

    A molecule whose SMILES does not parse has no formula, and a spectrum with
    no peaks would render an empty peak list into the prompt, so both are
    dropped rather than written out silently.
    """

    stem, bank, needs_h = TASKS[task]

    formula = molecular_formula(row["smiles"])
    if formula is None:
        return None

    c_nmr = format_13c_peaks(peak["delta (ppm)"] for peak in row["c_nmr_peaks"])
    if not c_nmr:
        return None

    fields = {
        "formula": formula,
        "c_nmr": c_nmr,
        "smiles": f"<smiles>{row['smiles']}</smiles>",
    }
    if needs_h:
        h_nmr = format_1h_peaks(row["h_nmr_peaks"])
        if not h_nmr:
            return None
        fields["h_nmr"] = h_nmr

    prompt_template, answer_template = pick(bank, f"{stem}|{row['smiles']}")
    answer = answer_template.format(**fields)

    return chat_record(
        prompt_template.format(**fields),
        answer if with_answer else None,
        eval_func=EVAL_FUNC,
        answer=answer,
        target=row["smiles"],
    )


@click.command()
@click.option(
    "--input",
    "input_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    required=True,
    help="Folder of Multimodal Spectroscopic Dataset parquet shards.",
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
@click.option(
    "--n-samples",
    type=int,
    default=None,
    help="Rows per task, sampled from the train split. The paper used 750,000. "
    "All available rows by default.",
)
@click.option(
    "--seed", type=int, default=3245, show_default=True, help="Split and sampling seed."
)
def main(
    input_dir: Path,
    output: Path,
    task: tuple,
    n_samples: Optional[int],
    seed: int,
) -> None:
    """Build the simulated 13C and 1H+13C elucidation sets."""

    RDLogger.DisableLog("rdApp.*")
    wanted = sorted(set(task) if task else set(TASKS))

    columns = ["smiles", "c_nmr_peaks"]
    if any(TASKS[name][2] for name in wanted):
        columns.append("h_nmr_peaks")
    data = load_data(input_dir, columns)

    # random_split returns train/test/val, in that order.
    train, test, validation = random_split(data, seed)
    splits = {"train": train, "eval": validation, "test": test}

    for task_name in wanted:
        stem = TASKS[task_name][0]
        for split_name, frame in splits.items():
            if (
                n_samples is not None
                and split_name == "train"
                and n_samples < len(frame)
            ):
                frame = frame.sample(n=n_samples, random_state=seed)

            with_answer = split_name != "test"
            records = [
                record
                for record in (
                    make_record(row, task_name, with_answer)
                    for _, row in frame.iterrows()
                )
                if record is not None
            ]

            dropped = len(frame) - len(records)
            path = write_parquet(output / f"{stem}_{split_name}.parquet", records)
            logger.info(f"Wrote {len(records)} rows to {path}")
            if dropped:
                logger.warning(
                    f"Dropped {dropped} {stem} {split_name} rows without a usable spectrum"
                )


if __name__ == "__main__":
    main()
