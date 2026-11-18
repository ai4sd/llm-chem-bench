#!/usr/bin/env python3
"""Build the MMLU-chem and MMLU-Pro-chem evaluation sets.

Both are the chemistry slices of public benchmarks, taken from Hugging Face:

    MMLU      cais/mmlu           subjects `high_school_chemistry` + `college_chemistry`
    MMLU-Pro  TIGER-Lab/MMLU-Pro  rows whose `category` is `chemistry`

Output: `mmlu_chem.parquet` (303 rows) and `mmlu_pro_chem.parquet` (1,132 rows)
under `--output`.

The prompt is the bare question followed by one `LETTER: option` line per
choice and a trailing newline -- no instruction block. The multiple-choice
instructions (and the `\\boxed{}` contract) belong to the Stage-4 training
prompts in `prep_chem_mqc.py`; the benchmarks are scored by the harness's own
multiple-choice evaluator instead.
"""

from pathlib import Path
from string import ascii_uppercase
from typing import Dict, List, Sequence

import click
from loguru import logger

from .utils import chat_record, write_parquet

MMLU_SUBJECTS = ("high_school_chemistry", "college_chemistry")
MMLU_PRO_CATEGORY = "chemistry"

ANSWER_TYPE = "multipleChoice"


def format_prompt(question: str, options: Sequence[str]) -> str:
    """
    `question`, then one `A: option` line per choice, then a trailing newline.

    Options are stripped. In 188 of the 1,132 rows of the published
    MMLU-Pro-chem file the correct option is written with two spaces after its
    letter, because the option text it was taken from had a leading space --
    which marks the answer. Stripping keeps the spacing uniform whatever the
    upstream revision does.
    """

    lines = [question.strip()]
    lines += [
        f"{ascii_uppercase[index]}: {str(option).strip()}"
        for index, option in enumerate(options)
    ]
    return "\n".join(lines) + "\n"


def make_record(question: str, options: Sequence[str], answer_index: int) -> Dict:
    """One benchmark record: prompt only, with the answer letter as the target."""

    return chat_record(
        format_prompt(question, options),
        answer=None,
        question=question.strip(),
        answer_type=ANSWER_TYPE,
        target=[ascii_uppercase[answer_index]],
    )


def build_mmlu(split: str) -> List[Dict]:
    """The chemistry subjects of MMLU."""

    from datasets import load_dataset

    records = []
    for subject in MMLU_SUBJECTS:
        rows = load_dataset("cais/mmlu", subject, split=split)
        logger.info(f"cais/mmlu {subject} {split}: {len(rows)} rows")
        for row in rows:
            records.append(
                make_record(row["question"], row["choices"], int(row["answer"]))
            )
    return records


def build_mmlu_pro(split: str) -> List[Dict]:
    """The chemistry category of MMLU-Pro."""

    from datasets import load_dataset

    rows = load_dataset("TIGER-Lab/MMLU-Pro", split=split)
    rows = rows.filter(lambda row: row["category"] == MMLU_PRO_CATEGORY)
    logger.info(f"TIGER-Lab/MMLU-Pro {split} chemistry: {len(rows)} rows")

    records = []
    for row in rows:
        # MMLU-Pro gives the answer as a letter plus its index; the index is the
        # one to trust, because some rows have had options removed.
        records.append(
            make_record(row["question"], row["options"], int(row["answer_index"]))
        )
    return records


@click.command()
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    required=True,
    help="Folder the parquet files are written to.",
)
@click.option(
    "--split",
    default="test",
    show_default=True,
    help="Benchmark split to take. The paper evaluates on test.",
)
@click.option(
    "--benchmark",
    type=click.Choice(sorted(("mmlu", "mmlu_pro"))),
    multiple=True,
    help="Restrict to these benchmarks. Both by default.",
)
def main(output: Path, split: str, benchmark: tuple) -> None:
    """Build the chemistry slices of MMLU and MMLU-Pro."""

    wanted = set(benchmark) if benchmark else {"mmlu", "mmlu_pro"}

    builders = {
        "mmlu": (build_mmlu, "mmlu_chem"),
        "mmlu_pro": (build_mmlu_pro, "mmlu_pro_chem"),
    }
    for name in sorted(wanted):
        build, stem = builders[name]
        records = build(split)
        path = write_parquet(output / f"{stem}.parquet", records)
        logger.info(f"Wrote {len(records)} rows to {path}")


if __name__ == "__main__":
    main()
