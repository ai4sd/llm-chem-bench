#!/usr/bin/env python3
"""Build the synthesis-procedure set (`procedure_train`): reaction -> lab protocol.

Two input shapes are accepted:

`--source paragraphs` (default)
    The normalised patent-procedure dump, one JSON object per line with
    `reactionSmiles` (atom-mapped, `reactants>reagents>products`, optionally
    carrying a `|f:...|` fragment-grouping flag) and `procedure` (the
    `Step N:` prose). This is the output of the upstream normalisation pipeline
    described below.

`--source table`
    A table that already has `canon_rSMILES` and `composite_procedure`, i.e. the
    column layout of the released `procedure_train` parquet.

Output: `procedure_{split}.parquet` under `--output`.

Provenance of the procedure text
--------------------------------
The prose procedures are not an extract of any public file, and two steps that
produced them are not in this repository.

**Upstream.** Pistachio patent paragraphs were rewritten into `Step N:`
instructions with quantities scaled to a standard basis -- typically 100 mmol of
the limiting reagent -- by a five-script pipeline (`script_03_k.py`,
`script_04_b.py`, `script_06_d.py`, `script_09_a2.py`, `script_10_a.py`) that
used a language model and flagged records needing manual review. Those scripts
were written by a collaborator and are not here. Their output is what
`--source paragraphs` consumes, and it is the dump this script expects.

Note that the symbolic action corpus that exists alongside it (the
`src-/tgt-*.txt` pairs of the paragraph2actions corpora) is *not* this input: it
holds action tokens (`ADD $1$ ; REFLUX for @4@ ; ...`) with placeholder
references and no quantities, so the prose cannot be derived from it. That
corpus fed a first-generation task which is not part of the paper.

**Downstream.** The released `composite_procedure` is not the dump's `procedure`
field either. It additionally prefixes a `Required Chemicals:` block listing
each species as a SMILES -- including species that appear only in the prose --
and replaces chemical names in the steps with `Chemical N` references:

    dump      Step 1: In a reaction vessel, suspend 3-(2-fluoro-4-iodo-...)-
              carboxylic acid amide (58823.5 mg, 100.0 mmol) in methanol.
    released  Step 1: Prepare a suspension of Chemical 1 (58823.5 mg,
              100.0 mmol) in methanol.

No record in the dump uses that style (0 of 20,000 sampled), and no code for the
rewrite is under version control. So `--source paragraphs` reproduces the task,
the record format and the prompts, but its answers keep chemical names where the
published ones use `Chemical N` references. Use `--source table` to rebuild from
an existing `composite_procedure` column unchanged.
"""

import json
import re
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import click
import pandas as pd
from loguru import logger
from rdkit import RDLogger

from .templates import PROCEDURE
from .utils import canonicalise_smiles, chat_record, pick, random_split, write_parquet

# Atom maps (`:12`) and the extended-SMILES fragment flag (`|f:1.2|`).
ATOM_MAP = re.compile(r":\d+(?=[\]])")
EXTENSION = re.compile(r"\s*\|[^|]*\|\s*$")


def strip_reaction(reaction_smiles: str) -> Optional[str]:
    """
    Turn a mapped `reactants>reagents>products` string into `lhs>>product`.

    Reactants and reagents are merged on the left, which is the form the
    released prompts carry.

    Each species is canonicalised on its own and the source order is kept.
    Stripping the atom maps alone leaves explicit bracket atoms behind
    (`[CH3][O][CH2]Cl`), which the released `canon_rSMILES` does not have, but
    canonicalising the whole side in one go would also re-sort the species,
    which it does not do either. Returns None when a side is missing or does not
    parse.
    """

    reaction_smiles = ATOM_MAP.sub("", EXTENSION.sub("", reaction_smiles.strip()))
    fields = reaction_smiles.split(">")
    if len(fields) != 3:
        return None

    reactants, reagents, products = (field.strip() for field in fields)
    left = ".".join(part for part in (reactants, reagents) if part)
    if not left or not products:
        return None

    sides = []
    for side in (left, products):
        species = [canonicalise_smiles(part) for part in side.split(".") if part]
        if not species or any(part is None for part in species):
            return None
        sides.append(".".join(species))

    return f"{sides[0]}>>{sides[1]}"


def read_paragraphs(
    input_path: Path, skip_manual_review: bool = True
) -> Iterator[Tuple[str, str]]:
    """
    Yield `(reaction, procedure)` from the normalised paragraph dump.

    Records the upstream pipeline flagged with `needs_manual_review` are dropped
    by default. The published set evidently did the same: in a 20,000-record
    sample of the dump, 9.4% of the clean records have a reaction that appears in
    `procedure_train` against 1.4% of the flagged ones.
    """

    for line in input_path.open():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue

        if skip_manual_review and record.get("needs_manual_review"):
            continue

        procedure = (record.get("procedure") or "").strip()
        reaction = strip_reaction(record.get("reactionSmiles") or "")
        if procedure and reaction:
            yield reaction, procedure


def read_table(input_path: Path) -> Iterator[Tuple[str, str]]:
    """Yield `(reaction, procedure)` from a released-style table."""

    suffix = input_path.suffix.lower()
    if suffix == ".parquet":
        frame = pd.read_parquet(
            input_path, columns=["canon_rSMILES", "composite_procedure"]
        )
    elif suffix in {".json", ".jsonl"}:
        frame = pd.read_json(input_path, lines=True)
    else:
        frame = pd.read_csv(input_path)

    for reaction, procedure in zip(
        frame["canon_rSMILES"], frame["composite_procedure"]
    ):
        if isinstance(reaction, str) and isinstance(procedure, str):
            yield reaction.strip(), procedure.strip()


def make_record(reaction: str, procedure: str) -> Dict:
    """Turn one reaction/procedure pair into a chat record."""

    prompt_template, answer_template = pick(PROCEDURE, f"procedure|{reaction}")
    tagged = f"<smiles>{reaction}</smiles>"

    return chat_record(
        prompt_template.format(reaction=tagged),
        answer_template.format(procedure=procedure),
        canon_rSMILES=reaction,
        composite_procedure=procedure,
    )


@click.command()
@click.option(
    "--input",
    "input_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Paragraph dump (json lines) or a released-style table.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    required=True,
    help="Folder the parquet files are written to.",
)
@click.option(
    "--source",
    type=click.Choice(sorted(("paragraphs", "table"))),
    default="paragraphs",
    show_default=True,
    help="Input shape.",
)
@click.option(
    "--skip-manual-review/--keep-manual-review",
    default=True,
    show_default=True,
    help="Drop dump records flagged `needs_manual_review`, as the published set did. "
    "Only applies to --source paragraphs.",
)
@click.option("--seed", type=int, default=3245, show_default=True, help="Split seed.")
def main(
    input_path: Path, output: Path, source: str, skip_manual_review: bool, seed: int
) -> None:
    """Build the reaction-to-procedure set."""

    RDLogger.DisableLog("rdApp.*")

    if source == "paragraphs":
        pairs = read_paragraphs(input_path, skip_manual_review=skip_manual_review)
    else:
        pairs = read_table(input_path)

    records: List[Dict] = [
        make_record(reaction, procedure) for reaction, procedure in pairs
    ]
    if not records:
        raise ValueError(f"No usable reaction/procedure pairs in {input_path}")

    logger.info(f"Built {len(records)} records")

    # random_split returns train/test/val, in that order.
    frame = pd.DataFrame({"record": records})
    train, test, validation = random_split(frame, seed)
    for split_name, split_frame in (
        ("train", train),
        ("eval", validation),
        ("test", test),
    ):
        path = write_parquet(
            output / f"procedure_{split_name}.parquet", list(split_frame["record"])
        )
        logger.info(f"Wrote {len(split_frame)} rows to {path}")


if __name__ == "__main__":
    main()
