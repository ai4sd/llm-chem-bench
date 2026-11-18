#!/usr/bin/env python3
"""Build the reaction task sets: forward prediction, retrosynthesis, reagents.

Two input formats are supported and produce identical output:

`--source pistachio`
    The reaction-completion text pairs used for the paper: for each split a
    `{split}_input.txt.bz2` / `{split}_output.txt.bz2` pair whose lines are
    `[tag]<lhs>>><rhs>`, with the masked side filled in by the output file.
    Only `[forward]`, `[retro]` and `[rsc]` lines are used. Components inside a
    species group are `~`-separated and are flattened to `.`, which is what the
    released prompts carry. Pistachio is a commercial NextMove product and is
    not redistributed here.

`--source uspto`
    Any table (csv/tsv/parquet/json-lines) with a reaction-SMILES column of the
    form `reactants>reagents>products`, which is how USPTO-50k, USPTO-full and
    ORDerly all ship. This is the open substitute for Pistachio.

Output: `rxn_fwd_{split}.parquet`, `rxn_retro_{split}.parquet` and
`rxn_rsc_{split}.parquet` under `--output`, for every split found. Train and
eval records carry the assistant turn; test records carry the prompt only,
matching the released files.
"""

import bz2
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import click
import pandas as pd
from loguru import logger

from .templates import FORWARD, REAGENTS, RETRO
from .utils import canonicalise_smiles, chat_record, pick, write_parquet

# task -> (output stem, template bank, eval_func)
TASKS: Dict[str, Tuple[str, List[Tuple[str, str]], str]] = {
    "forward": ("rxn_fwd", FORWARD, "smiles_eval"),
    "retro": ("rxn_retro", RETRO, "retro"),
    "reagents": ("rxn_rsc", REAGENTS, "smiles_eval"),
}

# The tags in the Pistachio reaction-completion files.
TAG_TO_TASK = {"[forward]": "forward", "[retro]": "retro", "[rsc]": "reagents"}

SPLITS = ("train", "eval", "test")


def tag_smiles(smiles: str) -> str:
    """Wrap a SMILES the way the prompts do."""

    return f"<smiles>{smiles}</smiles>"


def clean(smiles: str) -> str:
    """Flatten `~`-joined species groups and strip whitespace."""

    return smiles.replace("~", ".").strip()


def read_pistachio(input_dir: Path, split: str) -> Iterator[Dict[str, str]]:
    """
    Yield one dict per usable line of a reaction-completion input/output pair.

    The masked side is in the output file, so the two files are read in step:
    `[forward]` masks the product, `[retro]` masks the reactants, and `[rsc]`
    masks the reagents while keeping the main reactant and the product.
    """

    input_path = input_dir / f"{split}_input.txt.bz2"
    output_path = input_dir / f"{split}_output.txt.bz2"
    if not input_path.exists():
        return

    with bz2.open(input_path, "rt") as inputs, bz2.open(output_path, "rt") as outputs:
        for source, completion in zip(inputs, outputs):
            source, completion = source.strip(), completion.strip()
            tag, _, masked = source.partition("]")
            task = TAG_TO_TASK.get(tag + "]")
            if task is None:
                continue

            left, _, right = masked.partition(">>")
            filled_left, _, filled_right = completion.partition(">>")

            if task == "forward":
                yield {
                    "task": task,
                    "reactants": clean(left),
                    "product": clean(filled_right),
                }
            elif task == "retro":
                yield {
                    "task": task,
                    "reactants": clean(filled_left),
                    "product": clean(right),
                }
            else:
                yield {
                    "task": task,
                    "reactants": clean(left),
                    "product": clean(right),
                    "reagents": clean(filled_left),
                }


def read_uspto(input_path: Path, column: Optional[str]) -> Iterator[Dict[str, str]]:
    """
    Yield one dict per task per row of a `reactants>reagents>products` table.

    Rows without reagents still give forward and retro records; the reagent task
    needs all three fields and skips them.
    """

    suffix = input_path.suffix.lower()
    if suffix == ".parquet":
        frame = pd.read_parquet(input_path)
    elif suffix in {".json", ".jsonl"}:
        frame = pd.read_json(input_path, lines=True)
    else:
        frame = pd.read_csv(input_path, sep="\t" if suffix == ".tsv" else ",")

    if column is None:
        candidates = [
            c for c in frame.columns if "rxn" in c.lower() or "reaction" in c.lower()
        ]
        if not candidates:
            raise ValueError(
                f"No reaction-SMILES column found in {input_path.name}; "
                f"pass --reaction-column. Columns: {list(frame.columns)}"
            )
        column = candidates[0]
        logger.info(f"Using reaction column {column!r}")

    for reaction in frame[column].astype(str):
        fields = reaction.strip().split(">")
        if len(fields) != 3:
            continue
        reactants, reagents, product = (clean(field) for field in fields)
        if not reactants or not product:
            continue

        yield {"task": "forward", "reactants": reactants, "product": product}
        yield {"task": "retro", "reactants": reactants, "product": product}
        if reagents:
            yield {
                "task": "reagents",
                "reactants": reactants,
                "product": product,
                "reagents": reagents,
            }


def make_record(row: Dict[str, str], task: str, with_answer: bool) -> Optional[Dict]:
    """
    Turn one reaction into a chat record, or None when a side does not parse.

    The SMILES are passed through as they come, only validated. The released
    sets do the same: their strings are the source strings with `~` flattened to
    `.` and nothing else. Re-canonicalising here would silently reorder species
    and rewrite some organometallics (`Cl[Pd](Cl)...` becomes
    `[Cl][Pd]([Cl])...`), so the prompts would no longer match the published
    ones even though the chemistry is identical.
    """

    stem, bank, eval_func = TASKS[task]
    target = {"forward": "product", "retro": "reactants", "reagents": "reagents"}[task]

    fields = {}
    for key in ("reactants", "product", "reagents"):
        if key not in row:
            continue
        if canonicalise_smiles(row[key]) is None:
            return None
        fields[key] = row[key]

    if target not in fields:
        return None

    # The template pair is chosen from the reaction itself, so a rerun -- or a
    # rebuild of one shard -- reproduces the same phrasing.
    prompt_template, answer_template = pick(bank, f"{stem}|{fields[target]}")
    tagged = {key: tag_smiles(value) for key, value in fields.items()}

    return chat_record(
        prompt_template.format(**tagged),
        answer_template.format(**tagged) if with_answer else None,
        eval_func=eval_func,
        target=fields[target],
    )


@click.command()
@click.option(
    "--input",
    "input_path",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="Pistachio reaction-completion folder, or a reaction-SMILES table.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    required=True,
    help="Folder the parquet files are written to.",
)
@click.option(
    "--source",
    type=click.Choice(sorted(("pistachio", "uspto"))),
    default="pistachio",
    show_default=True,
    help="Input format.",
)
@click.option(
    "--task",
    type=click.Choice(sorted(TASKS)),
    multiple=True,
    help="Restrict to these tasks. All three by default.",
)
@click.option(
    "--reaction-column",
    default=None,
    help="Reaction-SMILES column for --source uspto. Guessed when omitted.",
)
@click.option(
    "--split",
    type=click.Choice(SPLITS),
    default="train",
    show_default=True,
    help="Which split a --source uspto table holds. Ignored for pistachio, "
    "whose splits come from the file names.",
)
def main(
    input_path: Path,
    output: Path,
    source: str,
    task: Tuple[str, ...],
    reaction_column: Optional[str],
    split: str,
) -> None:
    """Build the forward, retrosynthesis and reagent-prediction sets."""

    wanted = set(task) if task else set(TASKS)

    if source == "pistachio":
        splits = {name: read_pistachio(input_path, name) for name in SPLITS}
    else:
        splits = {split: read_uspto(input_path, reaction_column)}

    for split_name, rows in splits.items():
        # The released test files carry the prompt only; train and eval also
        # carry the reference answer as an assistant turn.
        with_answer = split_name != "test"
        records: Dict[str, List[Dict]] = {name: [] for name in wanted}
        dropped = 0

        for row in rows:
            if row["task"] not in wanted:
                continue
            record = make_record(row, row["task"], with_answer)
            if record is None:
                dropped += 1
                continue
            records[row["task"]].append(record)

        for task_name, task_records in records.items():
            if not task_records:
                continue
            stem = TASKS[task_name][0]
            path = write_parquet(output / f"{stem}_{split_name}.parquet", task_records)
            logger.info(f"Wrote {len(task_records)} rows to {path}")

        if dropped:
            logger.warning(
                f"Dropped {dropped} {split_name} reactions that did not parse"
            )


if __name__ == "__main__":
    main()
