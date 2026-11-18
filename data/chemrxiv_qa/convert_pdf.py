#!/usr/bin/env python3
"""Convert a folder of ChemRxiv PDFs to plain text, one `.txt` per paper.

Shared by both question-generation passes. Pages are separated by a form feed
(`\\x0c`), as PyMuPDF's own page separator.

Already-converted papers are skipped, so the job can be stopped and restarted.
"""

import multiprocessing
from pathlib import Path

import click


def pdf_to_txt(task: tuple) -> str:
    """Extract the text of one PDF. Returns a status line for the caller to log."""

    import pymupdf

    pdf_path, txt_path = task
    try:
        document = pymupdf.open(pdf_path)
    except Exception as error:  # a corrupt or encrypted PDF should not stop the run
        return f"failed {pdf_path.name}: {error}"

    with txt_path.open("wb") as handle:
        for page in document:
            handle.write(page.get_text().encode("utf8"))
            handle.write(b"\x0c")

    return f"wrote {txt_path.name}"


@click.command()
@click.option(
    "--input",
    "pdf_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    required=True,
    help="Folder of PDFs.",
)
@click.option(
    "--output",
    "txt_dir",
    type=click.Path(path_type=Path),
    required=True,
    help="Folder the .txt files are written to.",
)
@click.option("--processes", type=int, default=6, show_default=True)
def main(pdf_dir: Path, txt_dir: Path, processes: int) -> None:
    """Convert every PDF that does not yet have a .txt beside it."""

    txt_dir.mkdir(parents=True, exist_ok=True)

    # Build the output name from the stem, not by substituting "pdf" in the
    # path: that would also rewrite any parent directory containing "pdf".
    tasks = [
        (pdf_path, txt_dir / f"{pdf_path.stem}.txt")
        for pdf_path in sorted(pdf_dir.glob("*.pdf"))
        if not (txt_dir / f"{pdf_path.stem}.txt").exists()
    ]

    click.echo(f"{len(tasks)} PDFs to convert")
    if not tasks:
        return

    with multiprocessing.Pool(processes=processes) as pool:
        for status in pool.imap_unordered(pdf_to_txt, tasks):
            if status.startswith("failed"):
                click.echo(status, err=True)


if __name__ == "__main__":
    main()
