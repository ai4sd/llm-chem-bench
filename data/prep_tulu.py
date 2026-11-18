#!/usr/bin/env python3
"""Build the Tulu 3 instruction-following set (`tulu`) for stage-1 SFT.

Input: the public Tulu 3 SFT mixture,
https://huggingface.co/datasets/allenai/tulu-3-sft-mixture (~939k conversations).

Output: `tulu_{split}.parquet` under `--output`.

Two filters are applied, both read off the released `tulu_filtered_v2`:

* **length** -- the tokenised conversation must fit the training context. Every
  released row has `len <= 16382`, i.e. the stage-1 `max_length` of 16,384 less
  the two special tokens. This is the filter that removes most of the data.
* **English only** -- every released row has `eng_score == 1.0`. The detector
  used is not recorded; this script uses `langdetect` when it is installed and
  otherwise keeps every conversation, with a warning, since the length filter is
  the one that matters for training.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import click
from loguru import logger

from .utils import write_parquet

# stage-1 max_length (16,384) less BOS and EOS.
MAX_TOKENS = 16382

DEFAULT_TOKENIZER = "ibm-granite/granite-3.3-8b-base"


def conversation_text(messages: List[Dict[str, str]]) -> str:
    """`Q:`/`A:` rendering of a conversation, as carried in the released `text` column."""

    labels = {"user": "Q", "assistant": "A", "system": "S"}
    return "\n".join(
        f"{labels.get(message['role'], message['role'])}: {message['content']}"
        for message in messages
    )


def english_scorer():
    """
    Return a `text -> score in [0, 1]` callable, or None when unavailable.

    `langdetect` is in the `data` extra; without it the filter is skipped rather
    than silently approximated.
    """

    try:
        from langdetect import DetectorFactory, detect_langs
    except ImportError:
        logger.warning(
            "langdetect is not installed, so the English filter is skipped. "
            "Install the `data` extra to apply it."
        )
        return None

    DetectorFactory.seed = 0

    def score(text: str) -> float:
        try:
            return max(
                (lang.prob for lang in detect_langs(text[:5000]) if lang.lang == "en"),
                default=0.0,
            )
        except Exception:  # langdetect raises on inputs with no usable features
            return 0.0

    return score


@click.command()
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    required=True,
    help="Folder the parquet files are written to.",
)
@click.option(
    "--dataset",
    default="allenai/tulu-3-sft-mixture",
    show_default=True,
    help="Hugging Face dataset id, or a local path.",
)
@click.option("--split", default="train", show_default=True, help="Split to take.")
@click.option(
    "--tokenizer",
    default=DEFAULT_TOKENIZER,
    show_default=True,
    help="Tokenizer used to measure conversation length.",
)
@click.option(
    "--max-tokens",
    type=int,
    default=MAX_TOKENS,
    show_default=True,
    help="Drop conversations longer than this.",
)
@click.option(
    "--eng-score",
    type=float,
    default=1.0,
    show_default=True,
    help="Minimum English probability. Ignored when langdetect is unavailable.",
)
@click.option("--max-rows", type=int, default=None, help="Cap on rows written.")
def main(
    output: Path,
    dataset: str,
    split: str,
    tokenizer: str,
    max_tokens: int,
    eng_score: float,
    max_rows: Optional[int],
) -> None:
    """Filter the Tulu 3 mixture down to the stage-1 instruction data."""

    from datasets import load_dataset
    from transformers import AutoTokenizer

    rows = load_dataset(dataset, split=split)
    logger.info(f"Loaded {len(rows)} conversations from {dataset}")

    encoder = AutoTokenizer.from_pretrained(tokenizer)
    score = english_scorer()

    records: List[Dict[str, Any]] = []
    too_long = not_english = 0
    for row in rows:
        messages = [
            {"content": message["content"], "role": message["role"]}
            for message in row["messages"]
        ]
        text = conversation_text(messages)

        n_tokens = len(encoder(text, add_special_tokens=False)["input_ids"])
        if n_tokens > max_tokens:
            too_long += 1
            continue

        row_score = 1.0 if score is None else score(text)
        if row_score < eng_score:
            not_english += 1
            continue

        records.append({
            "id": row.get("id"),
            "messages": messages,
            "source": row.get("source"),
            "text": text,
            "eng_score": row_score,
            "len": n_tokens,
        })
        if max_rows is not None and len(records) >= max_rows:
            break

    path = write_parquet(output / f"tulu_{split}.parquet", records)
    logger.info(f"Wrote {len(records)} rows to {path}")
    logger.info(
        f"Dropped {too_long} over {max_tokens} tokens and {not_english} as non-English"
    )


if __name__ == "__main__":
    main()
