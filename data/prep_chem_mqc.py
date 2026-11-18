#!/usr/bin/env python3
"""Build the Stage-4 chemistry multiple-choice set (`chem_mqc`).

Input: a table (csv/parquet/json lines) of chemistry multiple-choice questions
with, at minimum, a question, a list of options and the correct answer. Column
names are configurable; the defaults match the released shards
(`question`, `options`, `answer`).

Output: `chem_mqc.parquet` under `--output`, plus `chem_mqc_removed.parquet`
holding whatever decontamination dropped, so the filter can be inspected.

Decontamination
---------------
The paper states:

    The training pool was deduplicated against the three evaluation benchmarks
    (MMLU-chem, MMLU-Pro-chem, and ChemBench) by embedding each sample with a
    SentenceTransformer model (all-MiniLM-L6-v2) and filtering any samples
    whose cosine similarity exceeds 0.85.

`--benchmark` takes the benchmark parquets to compare against (as built by
`prep_mmlu_chem.py`, plus a ChemBench export); pass it once per file. Without
any, no filtering is done and the script says so.

Provenance of the question pool
-------------------------------
The released pool is four shards totalling 119,657 rows. Only the smallest
carries provenance columns (`source_question`, `is_augmented`,
`qa_quality_score`) and its seeds look like chemistry forum posts rewritten into
multiple-choice form; the other three carry none, and no generator for them is
under version control. So this script formats and decontaminates a pool but does
not generate one. See data/README.md.
"""

from pathlib import Path
from string import ascii_uppercase
from typing import Any, Dict, List, Optional, Sequence

import click
import pandas as pd
from loguru import logger

from .templates import MQC_PROMPT
from .utils import chat_record, write_parquet

EVAL_FUNC = "mqc"

SIMILARITY_THRESHOLD = 0.85
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def read_table(path: Path) -> pd.DataFrame:
    """Read a csv, parquet or json-lines table."""

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".json", ".jsonl"}:
        return pd.read_json(path, lines=True)
    return pd.read_csv(path)


def answer_letters(answer: Any, options: Sequence[str]) -> List[str]:
    """
    Normalise an answer into a list of option letters.

    Accepts a letter (`"B"`), several letters (`"B, D"`), an index, or the option
    text itself, which is how the different source tables express it.
    """

    options = list(options)

    if isinstance(answer, (list, tuple)):
        candidates = [str(item) for item in answer]
    else:
        # Match the answer as a whole first. Splitting on commas up front would
        # tear apart any option text that happens to contain one.
        text = str(answer).strip()
        if text in options:
            return [ascii_uppercase[options.index(text)]]
        candidates = [part.strip() for part in text.replace(" and ", ",").split(",")]

    letters = []
    for candidate in candidates:
        candidate = candidate.strip()
        if len(candidate) == 1 and candidate.upper() in ascii_uppercase[: len(options)]:
            letters.append(candidate.upper())
        elif candidate.isdigit() and int(candidate) < len(options):
            letters.append(ascii_uppercase[int(candidate)])
        elif candidate in options:
            letters.append(ascii_uppercase[options.index(candidate)])

    # Sorted and de-duplicated: the reward compares letter sets, not order.
    return sorted(set(letters))


def make_record(question: str, options: Sequence[str], answer: Any) -> Optional[Dict]:
    """One MQC training record, or None when the answer cannot be resolved."""

    letters = answer_letters(answer, options)
    if not letters:
        return None

    option_block = "\n".join(
        f"{ascii_uppercase[index]}: {option}" for index, option in enumerate(options)
    )
    prompt = MQC_PROMPT.format(question=question.strip(), options=option_block)

    # The assistant turn carries the letter list as a string, as in the released
    # shards, and `target` carries it as a list for the reward function.
    return chat_record(prompt, str(letters), eval_func=EVAL_FUNC, target=letters)


def benchmark_questions(paths: Sequence[Path]) -> List[str]:
    """Pull the question text out of benchmark parquets."""

    questions: List[str] = []
    for path in paths:
        frame = read_table(path)
        if "question" in frame.columns:
            questions += [str(value) for value in frame["question"]]
        elif "messages" in frame.columns:
            questions += [str(messages[0]["content"]) for messages in frame["messages"]]
        else:
            raise ValueError(f"{path} has neither a `question` nor a `messages` column")
    logger.info(f"Loaded {len(questions)} benchmark questions from {len(paths)} files")
    return questions


def decontaminate(
    questions: Sequence[str],
    benchmarks: Sequence[str],
    threshold: float,
    model_name: str,
) -> List[bool]:
    """
    One flag per question: True to keep, False when too close to a benchmark item.

    Cosine similarity of normalised `all-MiniLM-L6-v2` embeddings, dropping
    anything above `threshold`.
    """

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    logger.info(
        f"Embedding {len(questions)} pool and {len(benchmarks)} benchmark questions"
    )
    pool_embeddings = model.encode(
        list(questions),
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    benchmark_embeddings = model.encode(
        list(benchmarks),
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    # Chunked so the similarity matrix never has to fit in memory at once.
    keep: List[bool] = []
    chunk = 2048
    for start in range(0, len(questions), chunk):
        block = pool_embeddings[start : start + chunk] @ benchmark_embeddings.T
        keep += [
            bool(value) for value in (block.max(dim=1).values <= threshold).tolist()
        ]

    logger.info(f"Decontamination keeps {sum(keep)} of {len(keep)} questions")
    return keep


@click.command()
@click.option(
    "--input",
    "input_paths",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    multiple=True,
    required=True,
    help="Question pool table(s). Repeatable.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    required=True,
    help="Folder the parquet files are written to.",
)
@click.option(
    "--benchmark",
    "benchmark_paths",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    multiple=True,
    help="Benchmark parquet(s) to decontaminate against. Repeatable.",
)
@click.option("--question-column", default="question", show_default=True)
@click.option("--options-column", default="options", show_default=True)
@click.option("--answer-column", default="answer", show_default=True)
@click.option(
    "--threshold",
    type=float,
    default=SIMILARITY_THRESHOLD,
    show_default=True,
    help="Drop pool questions whose cosine similarity to a benchmark item exceeds this.",
)
@click.option(
    "--embedding-model",
    default=EMBEDDING_MODEL,
    show_default=True,
    help="SentenceTransformer used for decontamination.",
)
def main(
    input_paths: tuple,
    output: Path,
    benchmark_paths: tuple,
    question_column: str,
    options_column: str,
    answer_column: str,
    threshold: float,
    embedding_model: str,
) -> None:
    """Format and decontaminate the Stage-4 multiple-choice pool."""

    frame = pd.concat([read_table(path) for path in input_paths], ignore_index=True)
    logger.info(f"Loaded {len(frame)} pool rows from {len(input_paths)} files")

    for column in (question_column, options_column, answer_column):
        if column not in frame.columns:
            raise ValueError(f"Column {column!r} missing; found {list(frame.columns)}")

    questions, records = [], []
    unresolved = 0
    for row in frame.itertuples():
        question = str(getattr(row, question_column))
        options = list(getattr(row, options_column))
        record = make_record(question, options, getattr(row, answer_column))
        if record is None:
            unresolved += 1
            continue
        questions.append(question)
        records.append(record)

    if unresolved:
        logger.warning(
            f"Dropped {unresolved} rows whose answer could not be matched to an option"
        )

    if benchmark_paths:
        keep = decontaminate(
            questions, benchmark_questions(benchmark_paths), threshold, embedding_model
        )
        kept = [record for record, flag in zip(records, keep) if flag]
        removed = [record for record, flag in zip(records, keep) if not flag]
    else:
        logger.warning(
            "No --benchmark given, so no decontamination was applied. The paper's pool was "
            "filtered against MMLU-chem, MMLU-Pro-chem and ChemBench."
        )
        kept, removed = records, []

    path = write_parquet(output / "chem_mqc.parquet", kept)
    logger.info(f"Wrote {len(kept)} rows to {path}")
    if removed:
        path = write_parquet(output / "chem_mqc_removed.parquet", removed)
        logger.info(f"Wrote {len(removed)} decontaminated rows to {path}")


if __name__ == "__main__":
    main()
