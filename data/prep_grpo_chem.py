#!/usr/bin/env python3
"""Apply the Stage-3 difficulty filter to the chemistry GRPO sets.

GRPO is wasted on prompts the policy already solves every time, and gives no
gradient on prompts it never solves. So before Stage 3 each candidate prompt was
annotated with how many of eight sampled completions recover the reference
answer (`target_occurence`, 0-8), and the mixture was trimmed on that score:

    retrosynthesis   drop `target_occurence == 0`, keep ~20% of `== 8`
    NMR              keep `target_occurence == 0`, keep ~20% of `== 8`

Retrosynthesis keeps its all-fail prompts out because a round-trip that never
closes is usually a broken reference rather than a hard problem; NMR keeps them
because there the hard cases are the point. This is the filter drawn in the
paper's data-filtering figure.

Input: parquets carrying `messages`, `target` and either `target_occurence` or
the raw samples to compute it from (`predicted_mols`, and for retrosynthesis
`predicted_reactants` whose forward round-trip gives `predicted_mols`). Produce
those with eight samples per prompt:

    python scripts/eval.py infer --model <stage-2 checkpoint> --data-dir <in> \\
        --output-dir <out> --num-samples 8
    # for retrosynthesis also pass --forward-model-path $ARTIFACTS/forward_proxy_15M

Output: one filtered parquet per input, named `<stem>_grpo.parquet`.
"""

from pathlib import Path
from typing import List, Optional

import click
import pandas as pd
from loguru import logger
from rdkit import RDLogger

from .utils import write_parquet

N_SAMPLES = 8

# task -> {target_occurence: fraction kept}; buckets not listed are kept whole.
FILTERS = {
    "retro": {0: 0.0, 8: 0.2},
    "nmr": {8: 0.2},
}

SCORE_COLUMN = "target_occurence"


def canonical_or_none(smiles: str) -> Optional[str]:
    """Canonical SMILES, or None when it does not parse."""

    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else Chem.MolToSmiles(mol)


def score_row(target: str, predictions: List[str]) -> int:
    """How many predictions canonically equal the target."""

    reference = canonical_or_none(target)
    if reference is None:
        return 0
    return sum(
        1
        for prediction in predictions
        if canonical_or_none(str(prediction)) == reference
    )


def annotate(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Make sure the frame has a `target_occurence` column.

    Already-annotated inputs -- for instance the stored annotation parquets --
    pass straight through. Otherwise the score is computed from `predicted_mols`,
    which for retrosynthesis is the forward model's product for each sampled
    reactant set, and for NMR the sampled molecules themselves.
    """

    if SCORE_COLUMN in frame.columns:
        return frame

    if "predicted_mols" not in frame.columns:
        raise ValueError(
            f"Input has neither {SCORE_COLUMN!r} nor 'predicted_mols'; "
            f"columns are {list(frame.columns)}"
        )

    logger.info(f"Computing {SCORE_COLUMN} from predicted_mols")
    frame = frame.copy()
    frame[SCORE_COLUMN] = [
        score_row(target, list(predictions))
        for target, predictions in zip(frame["target"], frame["predicted_mols"])
    ]
    return frame


def apply_filter(frame: pd.DataFrame, task: str, seed: int) -> pd.DataFrame:
    """Drop and downsample buckets according to the task's filter."""

    cuts = FILTERS[task]
    kept = []

    for bucket, group in frame.groupby(SCORE_COLUMN, sort=True):
        fraction = cuts.get(int(bucket), 1.0)
        if fraction >= 1.0:
            kept.append(group)
            logger.info(f"bucket {bucket}: kept all {len(group)}")
        elif fraction <= 0.0:
            logger.info(f"bucket {bucket}: dropped all {len(group)}")
        else:
            sampled = group.sample(frac=fraction, random_state=seed)
            kept.append(sampled)
            logger.info(
                f"bucket {bucket}: kept {len(sampled)} of {len(group)} (~{fraction:.0%})"
            )

    if not kept:
        return frame.iloc[0:0]
    return pd.concat(kept).sort_index()


@click.command()
@click.option(
    "--input",
    "input_paths",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    multiple=True,
    required=True,
    help="Annotated parquet(s). Repeatable; shards of one set can be passed together.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    required=True,
    help="Folder the filtered parquet is written to.",
)
@click.option(
    "--task",
    type=click.Choice(sorted(FILTERS)),
    required=True,
    help="Which filter to apply. `retro` also drops the all-fail bucket.",
)
@click.option(
    "--name",
    default=None,
    help="Output stem. Defaults to the first input's stem with `_grpo` appended.",
)
@click.option(
    "--seed", type=int, default=3245, show_default=True, help="Downsampling seed."
)
def main(
    input_paths: tuple, output: Path, task: str, name: Optional[str], seed: int
) -> None:
    """Filter a chemistry GRPO set by offline difficulty."""

    RDLogger.DisableLog("rdApp.*")

    frame = pd.concat(
        [annotate(pd.read_parquet(path)) for path in input_paths], ignore_index=True
    )
    logger.info(f"Read {len(frame)} annotated prompts from {len(input_paths)} files")

    counts = frame[SCORE_COLUMN].value_counts().sort_index().to_dict()
    logger.info(f"{SCORE_COLUMN} distribution: {counts}")

    filtered = apply_filter(frame, task, seed)

    # The training columns only; the annotation columns are working data.
    columns = [
        column
        for column in ("messages", "answer", "target")
        if column in filtered.columns
    ]
    records = filtered[columns].to_dict("records")

    stem = name or f"{input_paths[0].stem}_grpo"
    path = write_parquet(output / f"{stem}.parquet", records)
    logger.info(f"Wrote {len(records)} of {len(frame)} prompts to {path}")


if __name__ == "__main__":
    main()
