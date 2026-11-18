#!/usr/bin/env python3
"""Build the Nemotron STEM and math sets (`nemotron_stem`, `nemotron_math`).

Input: the Nemotron post-training data,
https://huggingface.co/datasets/nvidia/Llama-Nemotron-Post-Training-Dataset
(~25.7M samples).

Output: `nemotron_stem.parquet` and `nemotron_math.parquet` under `--output`.

The math subset is a straight filter on the dataset's own category. The STEM
subset is the one that needs a model: Nemotron does not label its science
samples by discipline, so each question is classified in two passes, exactly as
in the pipeline that produced the released data.

1. **field determination** -- the question is shown to the model, which names a
   scientific field in free text ("Physical Chemistry"), read back off a
   `Field: ...` line.
2. **field classification** -- that field string is shown to the model again and
   collapsed to one of PHYSICS, CHEMISTRY, BIOLOGY, MEDICINE, ENGINEERING or
   SOCIAL SCIENCES. Anything that does not land on one of the six is marked
   FAILURE and dropped.

Keeping CHEMISTRY gives the paper's "tangentially related to chemistry" STEM
subset. The two prompts are in data/configs/prompts/.

The released sets were classified with `ibm-granite/granite-3.3-8b-instruct`
served locally with vLLM. It is an open-weight model on Hugging Face and must be
obtained separately; pass it with `--model`, or point `--base-url` at any
OpenAI-compatible endpoint. Two passes over millions of samples is a large
generation job -- use `--max-rows` to try it on a slice first.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import click
from loguru import logger

from .llm import generate
from .utils import write_parquet

PROMPT_DIR = Path(__file__).parent / "configs" / "prompts"

SCIENCE_FIELDS = (
    "PHYSICS",
    "CHEMISTRY",
    "BIOLOGY",
    "MEDICINE",
    "ENGINEERING",
    "SOCIAL SCIENCES",
)
FAILURE = "FAILURE"

DEFAULT_MODEL = "ibm-granite/granite-3.3-8b-instruct"

# Short completions: both passes answer with an analysis line and a verdict.
MAX_TOKENS = 512


def extract_field(text: str) -> str:
    """Read the free-text field off a `Field: ...` line."""

    try:
        return text.split("Field: ")[1].strip()
    except IndexError:
        return FAILURE


def conform_to_classes(text: str) -> str:
    """Collapse a field string to one of the six classes, or FAILURE."""

    field = extract_field(text)
    if field in SCIENCE_FIELDS:
        return field
    for domain in SCIENCE_FIELDS:
        if field.startswith(domain):
            return domain
    for domain in SCIENCE_FIELDS:
        if domain in field:
            return domain
    return FAILURE


def question_of(row: Dict[str, Any]) -> str:
    """The user question of a Nemotron row, whichever shape it is stored in."""

    if row.get("input"):
        value = row["input"]
        if isinstance(value, list) and value:
            return str(value[0].get("content", ""))
        return str(value)
    messages = row.get("messages") or []
    if messages:
        return str(messages[0].get("content", ""))
    return ""


def to_record(row: Dict[str, Any], question: str) -> Dict[str, Any]:
    """One chat record from a Nemotron question/answer pair."""

    answer = row.get("output")
    if isinstance(answer, list) and answer:
        answer = answer[0].get("content", "")

    return {
        "messages": [
            {"content": question, "role": "user"},
            {"content": str(answer or ""), "role": "assistant"},
        ],
        "category": row.get("category"),
    }


@click.command()
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    required=True,
    help="Folder the parquet files are written to.",
)
@click.option(
    "--dataset",
    default="nvidia/Llama-Nemotron-Post-Training-Dataset",
    show_default=True,
    help="Hugging Face dataset id, or a local path.",
)
@click.option("--split", default="train", show_default=True, help="Split to take.")
@click.option(
    "--subset",
    type=click.Choice(sorted(("stem", "math"))),
    multiple=True,
    help="Restrict to these subsets. Both by default.",
)
@click.option(
    "--model", default=DEFAULT_MODEL, show_default=True, help="Classifier model."
)
@click.option(
    "--base-url",
    default=None,
    help="OpenAI-compatible endpoint. Local vLLM is used when omitted.",
)
@click.option(
    "--max-rows",
    type=int,
    default=None,
    help="Cap on rows considered per subset, before classification.",
)
@click.option("--tensor-parallel-size", type=int, default=1, show_default=True)
def main(
    output: Path,
    dataset: str,
    split: str,
    subset: tuple,
    model: str,
    base_url: Optional[str],
    max_rows: Optional[int],
    tensor_parallel_size: int,
) -> None:
    """Filter the Nemotron post-training data down to chemistry STEM and math."""

    from datasets import load_dataset

    wanted = set(subset) if subset else {"stem", "math"}

    rows = load_dataset(dataset, split=split)
    logger.info(f"Loaded {len(rows)} samples from {dataset}")

    if "math" in wanted:
        math_rows = rows.filter(
            lambda row: str(row.get("category", "")).lower() == "math"
        )
        if max_rows is not None:
            math_rows = math_rows.select(range(min(max_rows, len(math_rows))))
        records = [to_record(row, question_of(row)) for row in math_rows]
        path = write_parquet(output / "nemotron_math.parquet", records)
        logger.info(f"Wrote {len(records)} rows to {path}")

    if "stem" not in wanted:
        return

    stem_rows = rows.filter(
        lambda row: str(row.get("category", "")).lower() in {"science", "stem"}
    )
    if max_rows is not None:
        stem_rows = stem_rows.select(range(min(max_rows, len(stem_rows))))
    logger.info(f"{len(stem_rows)} candidate STEM samples")

    questions = [question_of(row) for row in stem_rows]
    determination_prompt = (PROMPT_DIR / "field_determination.txt").read_text()
    classification_prompt = (PROMPT_DIR / "field_classification.txt").read_text()

    # Pass 1: free-text field per question.
    fields = [
        extract_field(completion)
        for completion in generate(
            [determination_prompt.format(question=question) for question in questions],
            model=model,
            base_url=base_url,
            max_tokens=MAX_TOKENS,
            tensor_parallel_size=tensor_parallel_size,
        )
    ]

    # Pass 2: collapse each distinct field string to one of the six classes.
    # Distinct strings only -- there are far fewer of them than questions.
    unique_fields = sorted({field for field in fields if field != FAILURE})
    logger.info(f"Classifying {len(unique_fields)} distinct field strings")
    classified = dict(
        zip(
            unique_fields,
            [
                conform_to_classes(completion)
                for completion in generate(
                    [
                        classification_prompt.format(field=field)
                        for field in unique_fields
                    ],
                    model=model,
                    base_url=base_url,
                    max_tokens=MAX_TOKENS,
                    tensor_parallel_size=tensor_parallel_size,
                )
            ],
        )
    )

    records: List[Dict[str, Any]] = []
    for row, question, field in zip(stem_rows, questions, fields):
        if classified.get(field) != "CHEMISTRY":
            continue
        record = to_record(row, question)
        record["field"] = field
        records.append(record)

    path = write_parquet(output / "nemotron_stem.parquet", records)
    logger.info(f"Wrote {len(records)} chemistry-related rows to {path}")
    logger.info(
        f"Dropped {len(stem_rows) - len(records)} samples classified as another field"
    )


if __name__ == "__main__":
    main()
