#!/usr/bin/env python3
"""Build the protein-conditioned molecular-design sets.

Input: the BindingDB dumps `bindingdb_all_{train,valid,test}.json`, one JSON
object per line, where `source` is `"<ligand SMILES> and <protein sequence>"`
and `target` is the pIC50 as a string. BindingDB is public
(https://www.bindingdb.org/).

Output under `--output`:

    mol_generation_train.parquet        Stage-1 SFT (Table 2)
    mol_generation_eval.parquet
    binding_test.parquet                the 10,000-prompt design benchmark (Table 1)
    mol_affinity_grpo_train_v2.parquet  Stage-3 RL pool (Table 3), with --grpo

Each prompt asks for a molecule against one protein at a target affinity, plus a
subset of these constraints, all read off the reference ligand:

    molecular weight   `round(MolWt / 10) * 10`
    fragment           one BRICS fragment, dummy-atom labels stripped
    functional groups  one to four of the groups the ligand actually contains

Which constraints appear, and which fragment and groups are named, is drawn
deterministically from the ligand itself (`data.utils.pick`), so a rerun
reproduces the same set. The paper's own draw was random and is not recoverable;
the prompt wording, the constraint vocabulary and the record format are.

There is no reference answer for this task -- it is open-ended generation scored
by the BiMCA oracle -- so in the benchmark and the RL pool the assistant turn and
`target` hold the answer *template*, with a literal `{smiles}` for the scorer to
fill. That is how the released `binding_test` is stored. Only the SFT splits fill
in the reference ligand.

The Stage-3 pool (`--grpo`) therefore gets no difficulty filter: the offline
`target_occurence` score that `prep_grpo_chem.py` applies to retrosynthesis and
NMR counts how many sampled completions recover a reference, and here there is
none. Its size is a cap rather than a filter output, which is why the paper
reports a round 1,000,000. Since BindingDB has fewer pairs than that (565,838 in
the train dump), each pair contributes several prompts with different constraint
sets; see `make_record`'s `variant`.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import click
from loguru import logger
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS, Descriptors

from .templates_design import DESIGN
from .utils import DEFAULT_FUNC_GROUPS, chat_record, pick, write_parquet

EVAL_FUNC = "mol_gen_affinity"

# BRICS labels its attachment points `[16*]`; the prompts carry a bare `*`.
BRICS_LABEL = re.compile(r"\[\d+\*\]")

# Output stem per split. The design benchmark is named after the task it scores.
STEM = {
    "train": "mol_generation_train",
    "eval": "mol_generation_eval",
    "test": "binding_test",
}

MAX_FUNC_GROUPS = 4

# Skip BRICS fragmentation above this size; see `fragments_of`.
MAX_HEAVY_ATOMS = 60

# The Stage-3 design pool. `dataset_weights` in configs/stage3_grpo_chem.yaml
# matches this stem, so it has to stay as-is.
GRPO_STEM = "mol_affinity_grpo_train_v2"
GRPO_ROWS = 1_000_000


def read_bindingdb(path: Path) -> Iterator[Tuple[str, str, float]]:
    """Yield `(ligand, protein, pIC50)` from one BindingDB dump."""

    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                ligand, _, protein = record["source"].partition(" and ")
                yield ligand.strip(), protein.strip(), float(record["target"])
            except (ValueError, KeyError):
                continue


def fragments_of(mol: Chem.Mol, max_heavy_atoms: int = MAX_HEAVY_ATOMS) -> List[str]:
    """
    BRICS fragments of a molecule, with the dummy-atom labels stripped.

    This is by far the slowest step in the script, so it only runs for records
    whose prompt actually names a fragment, and not at all for molecules above
    `max_heavy_atoms`: BRICS enumerates combinations of cut points, so a few
    large peptide-like ligands take longer than thousands of ordinary ones put
    together. Returning no fragments makes the caller fall back to a prompt
    without a fragment constraint.
    """

    if mol.GetNumHeavyAtoms() > max_heavy_atoms:
        return []

    return sorted({
        BRICS_LABEL.sub("*", fragment) for fragment in BRICS.BRICSDecompose(mol)
    })


def groups_of(mol: Chem.Mol) -> List[str]:
    """Names of the catalogued functional groups the molecule contains."""

    return [
        name
        for name, pattern in DEFAULT_FUNC_GROUPS.items()
        if mol.HasSubstructMatch(pattern)
    ]


def make_record(
    ligand: str,
    protein: str,
    affinity: float,
    split: str,
    variant: int = 0,
) -> Optional[Dict[str, Any]]:
    """
    Turn one BindingDB pair into a design record, or None when unusable.

    `variant` asks for a different set of constraints from the same pair, which
    is how the GRPO pool gets more prompts than there are pairs. Every choice
    below is keyed on it, so variant 1 of a pair differs from variant 0 in which
    constraints are named, not just in wording.
    """

    mol = Chem.MolFromSmiles(ligand)
    if mol is None or not protein:
        return None

    available_groups = sorted(groups_of(mol))
    key = f"{protein[:32]}|{ligand}"
    if variant:
        key = f"{key}|v{variant}"

    # Keep only the constraint combinations this ligand has enough groups for.
    usable = [
        signature
        for signature in sorted(DESIGN)
        if signature[2] <= min(len(available_groups), MAX_FUNC_GROUPS)
    ]
    if not usable:
        return None

    has_mw, has_fragment, n_groups = pick(usable, key)

    # BRICS is expensive, so it only runs when a fragment is actually named. A
    # molecule BRICS cannot cut falls back to the same combination without one.
    available_fragments: List[str] = []
    if has_fragment:
        available_fragments = fragments_of(mol)
        if not available_fragments:
            has_fragment = False
            if (has_mw, False, n_groups) not in DESIGN:
                return None

    prompt_template, answer_template = pick(
        DESIGN[(has_mw, has_fragment, n_groups)], key
    )

    properties: Dict[str, Any] = {
        "affinity": float(round(affinity)),
        "fg": None,
        "fragment": None,
        "mw": None,
    }
    fields: Dict[str, Any] = {
        "protein": protein,
        "affinity": f"{properties['affinity']}",
    }

    if has_mw:
        # Rounded to the nearest 10 Da, as in the released prompts.
        properties["mw"] = float(round(Descriptors.MolWt(mol) / 10) * 10)
        fields["mw"] = f"{properties['mw']}"

    if has_fragment:
        fragment = pick(available_fragments, key + "|fragment")
        properties["fragment"] = fragment
        fields["fragment"] = fragment

    if n_groups:
        # Rotate the available groups from a per-record offset, so different
        # records of the same ligand do not all name the same group.
        offset = available_groups.index(pick(available_groups, key + "|fg"))
        chosen = [
            available_groups[(offset + i) % len(available_groups)]
            for i in range(n_groups)
        ]
        properties["fg"] = chosen
        for index, name in enumerate(chosen):
            fields[f"fg{index}"] = name

    # Open-ended generation: the benchmark and the GRPO pool carry the answer
    # template rather than an answer, because there is no single correct
    # molecule to compare against -- the oracle scores whatever is generated.
    # Only the SFT splits fill in the reference ligand.
    answer = (
        answer_template
        if split in {"test", "grpo"}
        else answer_template.format(smiles=ligand)
    )

    return chat_record(
        prompt_template.format(**fields),
        answer,
        eval_func=EVAL_FUNC,
        target=answer,
        desired_properties=properties,
        protein=protein,
    )


@click.command()
@click.option(
    "--input",
    "input_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    required=True,
    help="Folder holding bindingdb_all_{train,valid,test}.json.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    required=True,
    help="Folder the parquet files are written to.",
)
@click.option(
    "--max-rows",
    type=int,
    default=None,
    help="Cap on rows per split. The paper used 532,922 training prompts and a "
    "10,000-row design benchmark. No cap by default.",
)
@click.option(
    "--grpo",
    is_flag=True,
    default=False,
    help="Also build the Stage-3 design pool `mol_affinity_grpo_train_v2` from "
    "the train dump, sized by --grpo-rows.",
)
@click.option(
    "--grpo-rows",
    type=int,
    default=GRPO_ROWS,
    show_default=True,
    help="Prompts in the Stage-3 design pool. The paper used 1,000,000.",
)
def main(
    input_dir: Path,
    output: Path,
    max_rows: Optional[int],
    grpo: bool,
    grpo_rows: int,
) -> None:
    """Build the molecular-design training set, the benchmark and the RL pool."""

    RDLogger.DisableLog("rdApp.*")

    sources = {
        "train": "bindingdb_all_train.json",
        "eval": "bindingdb_all_valid.json",
        "test": "bindingdb_all_test.json",
    }

    for split, file_name in sources.items():
        path = input_dir / file_name
        if not path.exists():
            logger.warning(f"No {split} dump at {path}; skipping that split")
            continue

        records: List[Dict[str, Any]] = []
        dropped = 0
        for ligand, protein, affinity in read_bindingdb(path):
            record = make_record(ligand, protein, affinity, split)
            if record is None:
                dropped += 1
                continue
            records.append(record)
            if max_rows is not None and len(records) >= max_rows:
                break

        written = write_parquet(output / f"{STEM[split]}.parquet", records)
        logger.info(f"Wrote {len(records)} rows to {written}")
        if dropped:
            logger.warning(f"Dropped {dropped} {split} pairs that could not be used")

    if not grpo:
        return

    train_path = input_dir / sources["train"]
    if not train_path.exists():
        logger.warning(f"No train dump at {train_path}; cannot build the GRPO pool")
        return

    # There are fewer BindingDB pairs than the pool wants, so each pair is asked
    # for several different constraint sets until the target size is reached.
    pairs = [
        (ligand, protein, affinity)
        for ligand, protein, affinity in read_bindingdb(train_path)
    ]
    logger.info(f"Building {grpo_rows} design prompts from {len(pairs)} pairs")

    records = []
    variant = 0
    while len(records) < grpo_rows:
        added = 0
        for ligand, protein, affinity in pairs:
            record = make_record(ligand, protein, affinity, "grpo", variant=variant)
            if record is None:
                continue
            records.append(record)
            added += 1
            if len(records) >= grpo_rows:
                break
        if added == 0:
            logger.warning("No usable pairs left; stopping short of the target size")
            break
        variant += 1

    written = write_parquet(output / f"{GRPO_STEM}.parquet", records)
    logger.info(
        f"Wrote {len(records)} rows to {written} ({variant + 1} variants per pair)"
    )


if __name__ == "__main__":
    main()
