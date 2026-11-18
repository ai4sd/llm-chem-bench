#!/usr/bin/env python3
"""Generate question/answer pairs from ChemRxiv papers.

Two modes, selected with `--mode`.

`--mode papers`
    Show the whole paper and ask for 100 self-contained questions
    (`prompts/qa.txt`). Run `filter_questions.py` on its output afterwards.

`--mode chunks`
    Split each paper into ~10,000-character chunks with 500 characters of
    overlap and ask for one question/answer pair per chunk
    (`prompts/qa_chunk.txt`).

Output: json lines with `source` (question), `target` (answer) and `file` (the
paper stem). Papers already present in the output file are skipped, so a run can
be resumed.

No weights are included here. Pass an instruct model with `--model`
(`ibm-granite/granite-3.3-8b-instruct` suits `--mode papers`, a larger model
such as `meta-llama/llama-3-3-70b-instruct` suits `--mode chunks`);
`--base-url` sends the prompts to any OpenAI-compatible endpoint instead of
loading the weights locally.
"""

import json
import re
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import click
from loguru import logger

from ..llm import generate

PROMPT_DIR = Path(__file__).parent / "prompts"

CHUNK_SIZE = 10000
CHUNK_OVERLAP = 500

MODEL_BY_MODE = {
    "chunks": "meta-llama/llama-3-3-70b-instruct",
    "papers": "ibm-granite/granite-3.3-8b-instruct",
}

# One QA pair per chunk is short; 100 pairs for a whole paper is not.
MAX_TOKENS_BY_MODE = {"chunks": 1024, "papers": 16384}

# Innermost {...}, used to find JSON objects in a free-text completion.
JSON_OBJECT = re.compile(r"\{[^{}]*\}")


def split_text(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> List[str]:
    """
    Split on blank lines, then single newlines, packing into `chunk_size` pieces
    that overlap by `overlap` characters.

    Equivalent to the recursive character splitter the first pass used, with
    separators `["\\n\\n", "\\n"]`.
    """

    pieces = [piece for piece in re.split(r"\n\n", text) if piece.strip()]

    # Anything still over the limit is split again on single newlines, then hard.
    units: List[str] = []
    for piece in pieces:
        if len(piece) <= chunk_size:
            units.append(piece)
            continue
        for line in piece.split("\n"):
            while len(line) > chunk_size:
                units.append(line[:chunk_size])
                line = line[chunk_size:]
            if line.strip():
                units.append(line)

    chunks: List[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}" if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            current = (current[-overlap:] + "\n\n" + unit) if overlap else unit
        else:
            current = unit
    if current:
        chunks.append(current)

    return chunks


def parse_pairs(completion: str) -> List[Dict[str, str]]:
    """
    Pull question/answer pairs out of a completion.

    Both passes were asked for JSON objects, but neither reliably produced only
    JSON, so every brace-delimited object is tried and the ones carrying a
    question and an answer are kept. Accepts either key naming the passes used
    (`question`/`answer` and `source`/`target`).
    """

    completion = completion.replace("```json", "").replace("```", "")

    pairs = []
    for match in JSON_OBJECT.findall(completion):
        try:
            record = json.loads(match)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue

        question = record.get("question") or record.get("source")
        answer = record.get("answer") or record.get("target")
        if (
            isinstance(question, str)
            and isinstance(answer, str)
            and question
            and answer
        ):
            pairs.append({"source": question.strip(), "target": answer.strip()})

    return pairs


def done_already(output_path: Path) -> set:
    """Paper stems already present in the output file."""

    if not output_path.exists():
        return set()

    seen = set()
    with output_path.open() as handle:
        for line in handle:
            try:
                seen.add(json.loads(line)["file"])
            except (ValueError, KeyError):
                continue
    return seen


def prompts_for(papers: List[Path], mode: str, template: str) -> Iterator[tuple]:
    """Yield `(paper stem, prompt)` for every unit of work."""

    for paper in papers:
        text = paper.read_text(errors="replace")
        if mode == "papers":
            yield paper.stem, template.format(document=text)
        else:
            for chunk in split_text(text):
                yield paper.stem, template.format(document=chunk)


@click.command()
@click.option(
    "--input",
    "txt_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    required=True,
    help="Folder of .txt papers, as written by convert_pdf.py.",
)
@click.option(
    "--output",
    "output_path",
    type=click.Path(path_type=Path),
    required=True,
    help="json lines file; appended to, so runs can be resumed.",
)
@click.option(
    "--mode",
    type=click.Choice(sorted(MODEL_BY_MODE)),
    default="papers",
    show_default=True,
    help="`papers` asks for 100 questions per paper; `chunks` for one per chunk.",
)
@click.option("--model", default=None, help="Defaults to the model used for this mode.")
@click.option(
    "--base-url",
    default=None,
    help="OpenAI-compatible endpoint; local vLLM when omitted.",
)
@click.option(
    "--max-papers", type=int, default=None, help="Cap on papers processed this run."
)
@click.option("--tensor-parallel-size", type=int, default=1, show_default=True)
def main(
    txt_dir: Path,
    output_path: Path,
    mode: str,
    model: Optional[str],
    base_url: Optional[str],
    max_papers: Optional[int],
    tensor_parallel_size: int,
) -> None:
    """Generate question/answer pairs from a folder of papers."""

    model = model or MODEL_BY_MODE[mode]
    template = (
        PROMPT_DIR / ("qa.txt" if mode == "papers" else "qa_chunk.txt")
    ).read_text()

    seen = done_already(output_path)
    papers = [
        paper for paper in sorted(txt_dir.glob("*.txt")) if paper.stem not in seen
    ]
    if max_papers is not None:
        papers = papers[:max_papers]
    logger.info(f"{len(papers)} papers to process ({len(seen)} already done)")
    if not papers:
        return

    stems, prompts = zip(*prompts_for(papers, mode, template))
    completions = generate(
        prompts,
        model=model,
        base_url=base_url,
        max_tokens=MAX_TOKENS_BY_MODE[mode],
        tensor_parallel_size=tensor_parallel_size,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_path.open("a") as handle:
        for stem, completion in zip(stems, completions):
            for pair in parse_pairs(completion):
                pair["file"] = stem
                handle.write(json.dumps(pair) + "\n")
                written += 1

    logger.info(f"Wrote {written} question/answer pairs to {output_path}")


if __name__ == "__main__":
    main()
