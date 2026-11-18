"""Boltz-2 co-folding wrapper used to rescore RIPK3 design candidates."""

import hashlib
import json
import subprocess
from pathlib import Path
from typing import List

import pandas as pd
from loguru import logger

RIPK3_AA = "MSCVKLWPSGAPAPLVSIEELENQELVGKGGFGTVFRAQHRKWGYDVAVKIVNSKAISREVKAMASLDNEFVLRLEGVIEKVNWDQDPKPALVTKFMENGSLSGLLQSQCPRPWPLLCRLLKEVVLGMFYLHDQNPVLLHRDLKPSNVLLDPELHVKLADFGLSTFQGGSQSGTGSGEPGGTLGYLAPELFVNVNRKASTASDVYSFGILMWAVLAGREVELPTEPSLVYEAVCNRQNRPSLAELPQAGPETPGLEGLKELMQLCWSSEPKDRPSFQECLPKTDEVFQMVENNMNAAVSTVKDFLSQLRSSNRRFSIPESGQGGTEMDGFRRTIENQHSRNDVMVSEWLNKLNLEEPPSSVPKKCPSLTKRSRAQEEQVPQAWTAGTSSDSMAQPPQTPETSTFRNQMPSPTSTGTPSPGPRGNQGAERQGMNWSCRTPEPNPVTGRPLVNIYNCSGVQVGDNNYLTMQQTTALPTWGLAPSGKGRGLQHPPPVGSQEGPKDPEAWSRPQGWYNHSGK"


def run_boltz2(
    molecules: List[str],
    output_folder: Path,
    boltz_input_template: Path,
    msa_path: Path,
    aa_squence: str = RIPK3_AA,
    cache_dir: str = "~/.cache/boltz",
    devices: int = 1,
) -> pd.DataFrame:
    """ "
    Runs boltz2 for a set of molecules.
    Args:
        molecules: List of smiles
        output_folder: Output folder where boltz saves it's results
        boltz_input_template: Boltz input yaml template path
        aa_squence: Amino acid sequence of the protein of interest
        msa_path: Path to the MSA of the protein
        cache_dir: boltz cache dir, saves ckpt etc to there
        devices: num gpus
    Returns:
        Dataframe with the affinity and affinity probability
    """

    # Generate Boltz input files
    logger.info("Generating input files")
    with boltz_input_template.open("r") as f:
        boltz_template = f.read()

    boltz_input_folder = output_folder / "boltz_input_files"
    boltz_input_folder.mkdir(parents=True, exist_ok=True)

    msa_path = msa_path.resolve()
    for molecule in molecules:
        boltz_input = boltz_template.format(
            aa_sequence=aa_squence, msa=str(msa_path), smiles=molecule
        )

        file_name = hashlib.md5(molecule.encode()).hexdigest() + ".yaml"

        with (boltz_input_folder / file_name).open("w") as f:
            f.write(boltz_input)

    # Run boltz
    logger.info("Running boltz")
    subprocess.run(
        [
            "boltz",
            "predict",
            str(boltz_input_folder),
            "--out_dir",
            str(output_folder),
            "--cache",
            str(Path(cache_dir).expanduser()),
            "--devices",
            str(devices),
            "--max_parallel_samples",
            str(64),
        ],
        check=True,
    )

    # Process results
    logger.info("Processing boltz results")
    boltz_output = output_folder / "boltz_results_boltz_input_files" / "predictions"
    assert boltz_output.is_dir(), "Boltz did not produce any output files. Stopping"

    results = list()
    for molecule in molecules:
        mol_hash = hashlib.md5(molecule.encode()).hexdigest()
        affinity_file = boltz_output / mol_hash / f"affinity_{mol_hash}.json"

        if not affinity_file.is_file():
            logger.warning(f"Boltz failed to produce output for {molecule}.")

        with affinity_file.open("r") as aff_file:
            affinity_results = json.load(aff_file)

        affinity_pIC50 = (6 - affinity_results["affinity_pred_value"]) * 1.364  # noqa: N806

        results.append({
            "SMILES": molecule,
            "boltz_pIC50": affinity_pIC50,
            "boltz_affinity_prob": affinity_results["affinity_probability_binary"],
        })

    results = pd.DataFrame(results)
    return results
