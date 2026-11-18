#!/usr/bin/env python3
"""Drop generated questions that cannot be answered without the source paper.

The question-generation prompt asks for self-contained questions, but a good
share still refer to "the figure shown" or "the proposed mechanism". This pass
shows each question to the model on its own (`prompts/q_filtering.txt`), which
answers with an analysis and then `Decision: Yes` or `Decision: No`, and keeps
only the `Yes` ones.

Input and output are both the json-lines format `generate_qa.py` writes
(`source`, `target`, `file`). Rejected questions go to `--rejected` when given,
so the filter can be inspected rather than taken on faith.

Pass an instruct model with `--model`, loaded locally with vLLM, or point
`--base-url` at any OpenAI-compatible endpoint.
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import click
from loguru import logger

from ..llm import generate

PROMPT_DIR = Path(__file__).parent / "prompts"

DEFAULT_MODEL = "ibm-granite/granite-3.3-8b-instruct"

MAX_TOKENS = 1024

DECISION = re.compile(r"Decision:\s*\**\s*(yes|no)", re.IGNORECASE)


def is_self_contained(completion: str) -> Optional[bool]:
    """
    True/False from the `Decision:` line, or None when there is no verdict.

    A missing verdict is not a rejection: it means the filter failed on that
    item, which the caller counts separately instead of quietly dropping it.
    """

    match = DECISION.search(completion)
    if match is None:
        return None
    return match.group(1).lower() == "yes"


def read_jsonl(path: Path) -> List[Dict[str, str]]:
    """Read the question/answer records."""

    records = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except ValueError:
                continue
    return records


def write_jsonl(path: Path, records: List[Dict[str, str]]) -> None:
    """Write question/answer records."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


@click.command()
@click.option(
    "--input",
    "input_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="json lines file from generate_qa.py.",
)
@click.option(
    "--output",
    "output_path",
    type=click.Path(path_type=Path),
    required=True,
    help="Kept questions.",
)
@click.option(
    "--rejected",
    "rejected_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Where to write the rejected questions, for inspection.",
)
@click.option("--model", default=DEFAULT_MODEL, show_default=True)
@click.option(
    "--base-url",
    default=None,
    help="OpenAI-compatible endpoint; local vLLM when omitted.",
)
@click.option(
    "--keep-undecided/--drop-undecided",
    default=False,
    show_default=True,
    help="What to do with items the filter gave no Decision line for.",
)
@click.option("--tensor-parallel-size", type=int, default=1, show_default=True)
def main(
    input_path: Path,
    output_path: Path,
    rejected_path: Optional[Path],
    model: str,
    base_url: Optional[str],
    keep_undecided: bool,
    tensor_parallel_size: int,
) -> None:
    """Keep only the questions answerable without the source paper."""

    records = read_jsonl(input_path)
    logger.info(f"Read {len(records)} question/answer pairs")
    if not records:
        return

    template = (PROMPT_DIR / "q_filtering.txt").read_text()
    completions = generate(
        [template.format(question=record["source"]) for record in records],
        model=model,
        base_url=base_url,
        max_tokens=MAX_TOKENS,
        tensor_parallel_size=tensor_parallel_size,
    )

    kept, rejected, undecided = [], [], 0
    for record, completion in zip(records, completions):
        verdict = is_self_contained(completion)
        if verdict is None:
            undecided += 1
            (kept if keep_undecided else rejected).append(record)
        elif verdict:
            kept.append(record)
        else:
            rejected.append(record)

    write_jsonl(output_path, kept)
    logger.info(f"Kept {len(kept)} of {len(records)} questions -> {output_path}")
    if undecided:
        logger.warning(
            f"{undecided} items produced no Decision line and were "
            f"{'kept' if keep_undecided else 'rejected'}"
        )
    if rejected_path is not None:
        write_jsonl(rejected_path, rejected)
        logger.info(f"Wrote {len(rejected)} rejected questions to {rejected_path}")


if __name__ == "__main__":
    main()
