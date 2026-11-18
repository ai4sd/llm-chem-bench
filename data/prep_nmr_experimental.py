#!/usr/bin/env python3
"""Build the two small measured-NMR benchmarks (NMR-Alberts, NMR-AstraZeneca).

Sources, both public and CC BY 4.0:

NMR-Alberts (15 molecules in the paper, 16 in the deposit)
    https://zenodo.org/records/15496312 -- `Experimental Data.zip`, holding 1H,
    13C and IR spectra for 16 measured molecules plus a reference mapping sample
    IDs to structures. Pass the unpacked folder with `--input`.

NMR-AstraZeneca (34 molecules)
    https://zenodo.org/records/16076914 -- inside
    `past_experiments.tar.xz.part{aa..ah}` (8 parts, concatenate before
    extracting), at
    `past_experiments/ChemXriv/8.0_Experimenta_Data/real_{13C,1H}_with_AZ_SMILES_v3.csv`.
    Note the typo in the upstream folder name, and that the `8.0_Sim_Data`
    folder next to it holds *simulated* spectra for the same compounds and must
    not be used. The two CSVs are `;`-delimited with columns
    `sample-id;shifts;SN_Number;AZ_Number;SMILES`; 13C `shifts` is a list of
    ppm values, 1H `shifts` a list of `[ppm, intensity]` pairs.

Output: `{13C,1H_13C}_{alberts,astra}_de_novo.parquet` under `--output`.

A caveat on the 1H prompts
--------------------------
Both deposits give raw proton peak lists, while the released prompts carry
*binned* peaks with a multiplicity and an integration
(`7.34 7.26 t 1H | 6.83 6.75 d 2H`). The code that did that binning is not
published with either deposit, so this script approximates it: peaks are
clustered by proximity, the cluster's intensities are integrated and rounded to
whole protons, and the multiplicity is named from the number of lines in the
cluster (1 -> s, 2 -> d, 3 -> t, 4 -> q, more -> m). The clustering window and
the proton scale are options.

That reproduces the format but not necessarily the exact strings of the released
15- and 34-row files, so expect small differences in the prompts. The 13C sets
need no such step and are exact. See data/README.md.
"""

import ast
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import click
import pandas as pd
from loguru import logger
from rdkit import RDLogger

from .templates import NMR_1H_13C, NMR_13C
from .utils import (
    chat_record,
    format_1h_peaks,
    format_13c_peaks,
    molecular_formula,
    pick,
    write_parquet,
)

EVAL_FUNC = "nmr_eval"

# Peaks within this many ppm of each other are treated as one multiplet.
CLUSTER_WINDOW = 0.06

MULTIPLICITY = {1: "s", 2: "d", 3: "t", 4: "q"}


def parse_shifts(value: Any) -> List[Any]:
    """Parse a `shifts` cell, which is a Python list literal in both deposits."""

    if isinstance(value, (list, tuple)):
        return list(value)
    try:
        parsed = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        return []
    return list(parsed) if isinstance(parsed, (list, tuple)) else []


def bin_1h_peaks(
    peaks: Sequence[Sequence[float]], n_protons: int, window: float = CLUSTER_WINDOW
) -> List[Dict[str, Any]]:
    """
    Cluster raw `[ppm, intensity]` pairs into multiplets with integrations.

    See the module docstring: this is an approximation of the upstream binning,
    not a reproduction of it. Clusters are integrated proportionally and the
    remainder is given to the largest cluster, so the integrations always sum to
    `n_protons` -- a prompt whose protons do not add up to the formula would be
    a worse error than a slightly misassigned one.
    """

    pairs: List[Tuple[float, float]] = []
    for peak in peaks:
        if isinstance(peak, (list, tuple)) and len(peak) >= 2:
            pairs.append((float(peak[0]), float(peak[1])))
        elif isinstance(peak, (int, float)):
            pairs.append((float(peak), 1.0))
    if not pairs or n_protons <= 0:
        return []

    pairs.sort(key=lambda pair: pair[0])

    clusters: List[List[Tuple[float, float]]] = [[pairs[0]]]
    for shift, intensity in pairs[1:]:
        if shift - clusters[-1][-1][0] <= window:
            clusters[-1].append((shift, intensity))
        else:
            clusters.append([(shift, intensity)])

    total = sum(intensity for cluster in clusters for _, intensity in cluster) or 1.0
    weights = [
        sum(intensity for _, intensity in cluster) / total for cluster in clusters
    ]

    # At least one proton per multiplet, then distribute what is left by weight.
    counts = [1] * len(clusters)
    remaining = n_protons - len(clusters)
    if remaining > 0:
        extra = [int(round(weight * remaining)) for weight in weights]
        # Fix up rounding so the total is exact.
        while sum(extra) > remaining:
            extra[extra.index(max(extra))] -= 1
        while sum(extra) < remaining:
            extra[weights.index(max(weights))] += 1
        counts = [count + bonus for count, bonus in zip(counts, extra)]

    binned = []
    for cluster, count in zip(clusters, counts):
        shifts = [shift for shift, _ in cluster]
        binned.append({
            "rangeMax": max(shifts),
            "rangeMin": min(shifts),
            "category": MULTIPLICITY.get(len(cluster), "m"),
            "nH": count,
        })

    # Released prompts list multiplets from downfield to upfield.
    binned.sort(key=lambda peak: peak["rangeMax"], reverse=True)
    return binned


def proton_count(smiles: str) -> int:
    """Total hydrogen count of a molecule, used as the integration budget."""

    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0
    return sum(
        atom.GetTotalNumHs() + (1 if atom.GetAtomicNum() == 1 else 0)
        for atom in mol.GetAtoms()
    )


def read_astra(input_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Read the AstraZeneca 13C and 1H CSVs, keyed by sample id."""

    spectra: Dict[str, Dict[str, Any]] = {}
    for nucleus, name in (
        ("c", "real_13C_with_AZ_SMILES_v3.csv"),
        ("h", "real_1H_with_AZ_SMILES_v3.csv"),
    ):
        path = input_dir / name
        if not path.exists():
            logger.warning(f"Missing {path}")
            continue
        frame = pd.read_csv(path, sep=";")
        # `sample-id` is not a valid attribute name, so index by label.
        for _, row in frame.iterrows():
            entry = spectra.setdefault(str(row["sample-id"]), {"smiles": row["SMILES"]})
            entry[nucleus] = parse_shifts(row["shifts"])
    return spectra


def read_alberts(input_dir: Path) -> Dict[str, Dict[str, Any]]:
    """
    Read the Alberts experimental deposit.

    The archive carries one file per sample plus a reference table mapping ids to
    structures. Layouts differ between releases, so this looks for any CSV with
    the same `shifts`/`SMILES` columns as the AstraZeneca files first, and falls
    back to a `*.csv` reference table with `smiles` plus `h_shift`/`c_shift`.
    """

    spectra = read_astra(input_dir)
    if spectra:
        return spectra

    for path in sorted(input_dir.rglob("*.csv")):
        frame = pd.read_csv(path)
        columns = {name.lower(): name for name in frame.columns}
        if "smiles" not in columns:
            continue
        for index, row in frame.iterrows():
            entry = spectra.setdefault(
                str(row.get(columns.get("sample-id", "")) or index), {}
            )
            entry["smiles"] = row[columns["smiles"]]
            if "c_shift" in columns:
                entry["c"] = parse_shifts(row[columns["c_shift"]])
            if "h_shift" in columns:
                entry["h"] = parse_shifts(row[columns["h_shift"]])

    return spectra


def make_records(
    spectra: Dict[str, Dict[str, Any]], task: str, window: float
) -> List[Dict[str, Any]]:
    """Build the records for one task from the parsed spectra."""

    bank = NMR_13C if task == "13C" else NMR_1H_13C
    records = []

    for sample_id, entry in sorted(spectra.items()):
        smiles = str(entry.get("smiles") or "")
        formula = molecular_formula(smiles) if smiles else None
        if formula is None:
            logger.warning(f"Skipping {sample_id}: SMILES does not parse")
            continue

        c_nmr = format_13c_peaks(entry.get("c") or [])
        if not c_nmr:
            logger.warning(f"Skipping {sample_id}: no 13C spectrum")
            continue

        fields = {
            "formula": formula,
            "c_nmr": c_nmr,
            "smiles": f"<smiles>{smiles}</smiles>",
        }
        if task != "13C":
            h_nmr = format_1h_peaks(
                bin_1h_peaks(entry.get("h") or [], proton_count(smiles), window)
            )
            if not h_nmr:
                logger.warning(f"Skipping {sample_id}: no 1H spectrum")
                continue
            fields["h_nmr"] = h_nmr

        prompt_template, answer_template = pick(bank, f"{task}|{smiles}")
        answer = answer_template.format(**fields)

        # Benchmarks carry the prompt only.
        records.append(
            chat_record(
                prompt_template.format(**fields),
                None,
                eval_func=EVAL_FUNC,
                answer=answer,
                target=smiles,
            )
        )

    return records


@click.command()
@click.option(
    "--input",
    "input_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    required=True,
    help="Unpacked folder for one deposit.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    required=True,
    help="Folder the parquet files are written to.",
)
@click.option(
    "--dataset",
    type=click.Choice(sorted(("alberts", "astra"))),
    required=True,
    help="Which deposit --input holds.",
)
@click.option(
    "--cluster-window",
    type=float,
    default=CLUSTER_WINDOW,
    show_default=True,
    help="ppm window within which 1H peaks are treated as one multiplet.",
)
def main(input_dir: Path, output: Path, dataset: str, cluster_window: float) -> None:
    """Build the measured 13C and 1H+13C benchmarks for one deposit."""

    RDLogger.DisableLog("rdApp.*")

    spectra = read_astra(input_dir) if dataset == "astra" else read_alberts(input_dir)
    if not spectra:
        raise ValueError(
            f"No spectra found under {input_dir}; see this script's docstring"
        )
    logger.info(f"Read {len(spectra)} {dataset} samples")

    for task in ("13C", "1H_13C"):
        records = make_records(spectra, task, cluster_window)
        path = write_parquet(output / f"{task}_{dataset}_de_novo.parquet", records)
        logger.info(f"Wrote {len(records)} rows to {path}")


if __name__ == "__main__":
    main()
