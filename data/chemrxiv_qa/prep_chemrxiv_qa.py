#!/usr/bin/env python3
"""Turn generated ChemRxiv question/answer pairs into the `chemrxiv_qa` parquet.

Input: the json lines written by `generate_qa.py` and filtered by
`filter_questions.py` (`source`, `target`, `file`).

Output: `chemrxiv_qa.parquet` under `--output`, with `question`, `answer` and a
two-turn `messages` column. The prompt is the question itself, with no
instruction wrapper.
"""

import json
from pathlib import Path
from typing import Dict, List

import click
from loguru import logger

from ..utils import chat_record, write_parquet


def read_pairs(paths: List[Path]) -> List[Dict[str, str]]:
    """Read question/answer pairs from one or more json-lines files."""

    pairs = []
    for path in paths:
        with path.open() as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                question = (
                    record.get("source") or record.get("question") or ""
                ).strip()
                answer = (record.get("target") or record.get("answer") or "").strip()
                if question and answer:
                    pairs.append({"question": question, "answer": answer})
    return pairs


@click.command()
@click.option(
    "--input",
    "input_paths",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    multiple=True,
    required=True,
    help="json lines file(s) of question/answer pairs. Repeatable.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    required=True,
    help="Folder the parquet file is written to.",
)
@click.option(
    "--deduplicate/--no-deduplicate",
    default=True,
    show_default=True,
    help="Drop repeated questions. Overlapping paper chunks produce some.",
)
def main(input_paths: tuple, output: Path, deduplicate: bool) -> None:
    """Build the chemrxiv_qa set."""

    pairs = read_pairs(list(input_paths))
    logger.info(f"Read {len(pairs)} question/answer pairs")

    if deduplicate:
        seen = set()
        unique = []
        for pair in pairs:
            if pair["question"] in seen:
                continue
            seen.add(pair["question"])
            unique.append(pair)
        logger.info(f"Dropped {len(pairs) - len(unique)} duplicate questions")
        pairs = unique

    records = [
        chat_record(
            pair["question"],
            pair["answer"],
            question=pair["question"],
            answer=pair["answer"],
        )
        for pair in pairs
    ]

    path = write_parquet(output / "chemrxiv_qa.parquet", records)
    logger.info(f"Wrote {len(records)} rows to {path}")


if __name__ == "__main__":
    main()
