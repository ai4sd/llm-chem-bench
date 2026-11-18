"""End-to-end tests for the dataset-preparation scripts.

Each script is run over a handful of hand-written rows and the output parquet is
checked for the things a silent change would break: the record layout, the
`eval_func` the harness routes on, the target, and that the prompt really came
from the published template bank.

The scripts that call a language model (`prep_nemotron.py`, `chemrxiv_qa`'s
generation and filtering) are import-only here: they need vLLM or an endpoint.
"""

import bz2
import json
import pickle
import re

import pandas as pd
import pytest
from click.testing import CliRunner

from data import templates
from data.templates_design import DESIGN

PLACEHOLDER = re.compile(r"\{[a-z_0-9]+\}")


def prompts_of(bank, **fields):
    """Every prompt in `bank` rendered with `fields`."""
    return {prompt.format(**fields) for prompt, _ in bank}


def run(module, args):
    """Invoke a script's CLI and fail loudly with its output."""
    result = CliRunner().invoke(module.main, args)
    assert result.exit_code == 0, result.output
    return result


# --------------------------------------------------------------------------
# reactions
# --------------------------------------------------------------------------


@pytest.fixture
def pistachio_dir(tmp_path):
    """A two-reaction reaction-completion pair, in the published line format."""
    lines = [
        ("[forward]CC#N.O>>", ">>CCO"),
        ("[retro]>>CCO", "CC#N.O>>"),
        ("[rsc]CC#N>>CCO", "O~[Na+]>>"),
        ("[unspecified]CC#N.O>>CCO", ">>"),
    ]
    folder = tmp_path / "pistachio"
    folder.mkdir()
    with (
        bz2.open(folder / "test_input.txt.bz2", "wt") as inputs,
        bz2.open(folder / "test_output.txt.bz2", "wt") as outputs,
    ):
        for source, completion in lines:
            inputs.write(source + "\n")
            outputs.write(completion + "\n")
    return folder


def test_prep_reactions_builds_all_three_tasks(pistachio_dir, tmp_path):
    from data import prep_rxn_train

    out = tmp_path / "out"
    run(prep_rxn_train, ["--input", str(pistachio_dir), "--output", str(out)])

    forward = pd.read_parquet(out / "rxn_fwd_test.parquet")
    retro = pd.read_parquet(out / "rxn_retro_test.parquet")
    reagents = pd.read_parquet(out / "rxn_rsc_test.parquet")

    assert list(forward["target"]) == ["CCO"]
    assert list(retro["target"]) == ["CC#N.O"]
    # `~` groups the species of one reagent and is flattened to `.`.
    assert list(reagents["target"]) == ["O.[Na+]"]

    assert forward.iloc[0]["messages"][0]["eval_func"] == "smiles_eval"
    assert retro.iloc[0]["messages"][0]["eval_func"] == "retro"

    assert forward.iloc[0]["messages"][0]["content"] in prompts_of(
        templates.FORWARD,
        reactants="<smiles>CC#N.O</smiles>",
        product="<smiles>CCO</smiles>",
    )


def test_prep_reactions_test_split_has_no_assistant_turn(pistachio_dir, tmp_path):
    """The published benchmarks carry the prompt only."""
    from data import prep_rxn_train

    out = tmp_path / "out"
    run(prep_rxn_train, ["--input", str(pistachio_dir), "--output", str(out)])

    assert len(pd.read_parquet(out / "rxn_fwd_test.parquet").iloc[0]["messages"]) == 1


def test_prep_reactions_train_split_carries_the_answer(pistachio_dir, tmp_path):
    from data import prep_rxn_train

    for name in ("input", "output"):
        (pistachio_dir / f"train_{name}.txt.bz2").write_bytes(
            (pistachio_dir / f"test_{name}.txt.bz2").read_bytes()
        )

    out = tmp_path / "out"
    run(prep_rxn_train, ["--input", str(pistachio_dir), "--output", str(out)])

    messages = pd.read_parquet(out / "rxn_fwd_train.parquet").iloc[0]["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert "CCO" in messages[1]["content"]


def test_prep_reactions_keeps_source_smiles_verbatim(tmp_path):
    """
    Re-canonicalising would reorder species and rewrite some organometallics,
    so the published prompts no longer match. Only `~` is rewritten.
    """
    from data import prep_rxn_train

    reactants = (
        "Cl[Pd](Cl)([P](c1ccccc1)(c1ccccc1)c1ccccc1)[P](c1ccccc1)(c1ccccc1)c1ccccc1"
    )
    folder = tmp_path / "pistachio"
    folder.mkdir()
    with (
        bz2.open(folder / "test_input.txt.bz2", "wt") as inputs,
        bz2.open(folder / "test_output.txt.bz2", "wt") as outputs,
    ):
        inputs.write(f"[forward]{reactants}.O=C([O-])[O-]~[Na+]~[Na+]>>\n")
        outputs.write(">>CCO\n")

    out = tmp_path / "out"
    run(prep_rxn_train, ["--input", str(folder), "--output", str(out)])

    prompt = pd.read_parquet(out / "rxn_fwd_test.parquet").iloc[0]["messages"][0][
        "content"
    ]
    assert reactants in prompt
    assert "O=C([O-])[O-].[Na+].[Na+]" in prompt
    assert "~" not in prompt


def test_prep_reactions_reads_a_uspto_table(tmp_path):
    from data import prep_rxn_train

    table = tmp_path / "uspto.csv"
    pd.DataFrame({"reaction_smiles": ["CC#N.O>O.[Na+]>CCO"]}).to_csv(table, index=False)

    out = tmp_path / "out"
    run(
        prep_rxn_train,
        [
            "--input",
            str(table),
            "--output",
            str(out),
            "--source",
            "uspto",
            "--split",
            "train",
        ],
    )

    assert list(pd.read_parquet(out / "rxn_fwd_train.parquet")["target"]) == ["CCO"]
    assert list(pd.read_parquet(out / "rxn_rsc_train.parquet")["target"]) == ["O.[Na+]"]


def test_prep_reactions_drops_unparseable_reactions(tmp_path):
    from data import prep_rxn_train

    table = tmp_path / "uspto.csv"
    pd.DataFrame({"reaction_smiles": ["not>a>molecule", "CC#N.O>>CCO"]}).to_csv(
        table, index=False
    )

    out = tmp_path / "out"
    run(
        prep_rxn_train,
        [
            "--input",
            str(table),
            "--output",
            str(out),
            "--source",
            "uspto",
            "--split",
            "train",
        ],
    )

    assert len(pd.read_parquet(out / "rxn_fwd_train.parquet")) == 1


# --------------------------------------------------------------------------
# NMR
# --------------------------------------------------------------------------


@pytest.fixture
def msd_dir(tmp_path):
    """A Multimodal-Spectroscopic-Dataset-shaped shard."""
    row = {
        "smiles": "Cc1cccc(C)n1",
        "c_nmr_peaks": [
            {"delta (ppm)": value} for value in (157.4, 136.3, 119.9, 24.3)
        ],
        "h_nmr_peaks": [
            {"rangeMax": 7.34, "rangeMin": 7.26, "category": "t", "nH": 1},
            {"rangeMax": 2.42, "rangeMin": 2.37, "category": "d", "nH": 6},
        ],
    }
    folder = tmp_path / "msd"
    folder.mkdir()
    pd.DataFrame([row] * 20).to_parquet(folder / "shard_0.parquet", index=False)
    return folder


def test_prep_nmr_sim_builds_both_tasks(msd_dir, tmp_path):
    from data import prep_nmr_sim

    out = tmp_path / "out"
    run(prep_nmr_sim, ["--input", str(msd_dir), "--output", str(out)])

    for stem in ("nmr_13C", "nmr_1H_13C"):
        for split in ("train", "eval", "test"):
            assert (out / f"{stem}_{split}.parquet").exists()

    frame = pd.read_parquet(out / "nmr_13C_train.parquet")
    assert set(frame.columns) == {"messages", "answer", "target"}
    assert frame.iloc[0]["messages"][0]["eval_func"] == "nmr_eval"
    assert frame.iloc[0]["target"] == "Cc1cccc(C)n1"
    assert frame.iloc[0]["messages"][0]["content"] in prompts_of(
        templates.NMR_13C,
        formula="C7H9N",
        c_nmr="157.4 | 136.3 | 119.9 | 24.3",
        smiles="<smiles>Cc1cccc(C)n1</smiles>",
    )


def test_prep_nmr_sim_formats_1h_peaks_with_multiplicities(msd_dir, tmp_path):
    from data import prep_nmr_sim

    out = tmp_path / "out"
    run(prep_nmr_sim, ["--input", str(msd_dir), "--output", str(out)])

    prompt = pd.read_parquet(out / "nmr_1H_13C_train.parquet").iloc[0]["messages"][0][
        "content"
    ]
    assert "7.34 7.26 t 1H | 2.42 2.37 d 6H" in prompt


def test_prep_nmr_sim_drops_a_molecule_without_a_spectrum(tmp_path):
    from data import prep_nmr_sim

    folder = tmp_path / "msd"
    folder.mkdir()
    rows = [{"smiles": "CCO", "c_nmr_peaks": [], "h_nmr_peaks": []}] * 10
    rows += [
        {
            "smiles": "Cc1cccc(C)n1",
            "c_nmr_peaks": [{"delta (ppm)": 157.4}],
            "h_nmr_peaks": [
                {"rangeMax": 7.3, "rangeMin": 7.2, "category": "t", "nH": 1}
            ],
        }
    ] * 10
    pd.DataFrame(rows).to_parquet(folder / "shard_0.parquet", index=False)

    out = tmp_path / "out"
    run(prep_nmr_sim, ["--input", str(folder), "--output", str(out)])

    frame = pd.read_parquet(out / "nmr_13C_train.parquet")
    assert set(frame["target"]) == {"Cc1cccc(C)n1"}


@pytest.fixture
def gym_dir(tmp_path):
    """An NMRGym-shaped pickle pair."""
    entries = [
        {"smiles": "Cc1cccc(C)n1", "c_shift": [157.4, 136.3], "h_shift": [4.9, 5.851]}
    ] * 5
    folder = tmp_path / "gym"
    folder.mkdir()
    for split in ("train", "test"):
        with (folder / f"nmrgym_spec_filtered_both_{split}.pkl").open("wb") as handle:
            pickle.dump(entries, handle)
    return folder


def test_prep_nmr_gym_uses_bare_proton_shifts(gym_dir, tmp_path):
    """NMRGym ships unbinned 1H data, so it is written as a plain ppm list."""
    from data import prep_nmr_gym

    out = tmp_path / "out"
    run(prep_nmr_gym, ["--input", str(gym_dir), "--output", str(out)])

    prompt = pd.read_parquet(out / "1H_13C_train_nmr_gym_de_novo.parquet").iloc[0][
        "messages"
    ][0]["content"]
    assert "4.90 | 5.85" in prompt
    assert " t 1H" not in prompt


def test_prep_nmr_gym_test_split_has_no_assistant_turn(gym_dir, tmp_path):
    from data import prep_nmr_gym

    out = tmp_path / "out"
    run(prep_nmr_gym, ["--input", str(gym_dir), "--output", str(out)])

    train = pd.read_parquet(out / "13C_train_nmr_gym_de_novo.parquet")
    test = pd.read_parquet(out / "13C_test_nmr_gym_de_novo.parquet")
    assert len(train.iloc[0]["messages"]) == 2
    assert len(test.iloc[0]["messages"]) == 1
    # The answer column is kept on both, as in the published files.
    assert test.iloc[0]["answer"]


def test_prep_nmr_experimental_bins_raw_proton_peaks():
    """
    The measured deposits give `[ppm, intensity]` pairs; the prompts need
    multiplets whose integrations add up to the molecule's proton count.
    """
    from data.prep_nmr_experimental import bin_1h_peaks, proton_count

    peaks = [[7.30, 1.0], [7.33, 1.0], [2.40, 3.0]]
    binned = bin_1h_peaks(peaks, n_protons=9)

    assert sum(peak["nH"] for peak in binned) == 9
    # Two lines within the window are one doublet; the lone line is a singlet.
    assert [peak["category"] for peak in binned] == ["d", "s"]
    # Downfield first.
    assert binned[0]["rangeMax"] > binned[1]["rangeMax"]
    assert proton_count("Cc1cccc(C)n1") == 9


def test_prep_nmr_experimental_handles_an_empty_spectrum():
    from data.prep_nmr_experimental import bin_1h_peaks

    assert bin_1h_peaks([], n_protons=4) == []
    assert bin_1h_peaks([[1.0, 1.0]], n_protons=0) == []


def test_prep_nmr_experimental_builds_both_tasks(tmp_path):
    from data import prep_nmr_experimental

    folder = tmp_path / "astra"
    folder.mkdir()
    pd.DataFrame({
        "sample-id": ["AZ1"],
        "shifts": ["[157.4, 136.3, 24.3]"],
        "SN_Number": ["SN1"],
        "AZ_Number": ["AZ1"],
        "SMILES": ["Cc1cccc(C)n1"],
    }).to_csv(folder / "real_13C_with_AZ_SMILES_v3.csv", sep=";", index=False)
    pd.DataFrame({
        "sample-id": ["AZ1"],
        "shifts": ["[[7.30, 1.0], [2.40, 3.0]]"],
        "SN_Number": ["SN1"],
        "AZ_Number": ["AZ1"],
        "SMILES": ["Cc1cccc(C)n1"],
    }).to_csv(folder / "real_1H_with_AZ_SMILES_v3.csv", sep=";", index=False)

    out = tmp_path / "out"
    run(
        prep_nmr_experimental,
        ["--input", str(folder), "--output", str(out), "--dataset", "astra"],
    )

    frame = pd.read_parquet(out / "13C_astra_de_novo.parquet")
    assert frame.iloc[0]["target"] == "Cc1cccc(C)n1"
    assert len(frame.iloc[0]["messages"]) == 1
    assert frame.iloc[0]["messages"][0]["content"] in prompts_of(
        templates.NMR_13C,
        formula="C7H9N",
        c_nmr="157.4 | 136.3 | 24.3",
        smiles="<smiles>Cc1cccc(C)n1</smiles>",
    )
    assert (out / "1H_13C_astra_de_novo.parquet").exists()


# --------------------------------------------------------------------------
# molecular design
# --------------------------------------------------------------------------


@pytest.fixture
def bindingdb_dir(tmp_path):
    """A BindingDB dump in the published `"<ligand> and <protein>"` shape."""
    folder = tmp_path / "bindingdb"
    folder.mkdir()
    ligands = [
        "CC(=O)Nc1ccc(O)cc1",
        "COc1ccc(CC(=O)O)cc1",
        "CCOC(=O)c1ccc(N)cc1",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    ]
    protein = "MKVLAAGIVGLNLGSAEKDPGSADSEAEG"
    with (folder / "bindingdb_all_test.json").open("w") as handle:
        for index, ligand in enumerate(ligands):
            handle.write(
                json.dumps({
                    "source": f"{ligand} and {protein}",
                    "target": f"{6 + index * 0.4:.3f}",
                })
                + "\n"
            )
    return folder


def test_prep_mol_generation_builds_the_benchmark(bindingdb_dir, tmp_path):
    from data import prep_mol_generation_train

    out = tmp_path / "out"
    run(
        prep_mol_generation_train, ["--input", str(bindingdb_dir), "--output", str(out)]
    )

    frame = pd.read_parquet(out / "binding_test.parquet")
    assert set(frame.columns) == {"messages", "target", "desired_properties", "protein"}
    assert len(frame) == 4
    assert frame.iloc[0]["messages"][0]["eval_func"] == "mol_gen_affinity"


def test_prep_mol_generation_leaves_the_smiles_placeholder_in_the_benchmark(
    bindingdb_dir, tmp_path
):
    """
    Design has no single right answer, so the benchmark carries the answer
    template for the scorer to fill, as the published `binding_test` does.
    """
    from data import prep_mol_generation_train

    out = tmp_path / "out"
    run(
        prep_mol_generation_train, ["--input", str(bindingdb_dir), "--output", str(out)]
    )

    row = pd.read_parquet(out / "binding_test.parquet").iloc[0]
    assert "{smiles}" in row["target"]
    assert row["messages"][1]["content"] == row["target"]


def test_prep_mol_generation_derives_constraints_from_the_ligand(
    bindingdb_dir, tmp_path
):

    from data import prep_mol_generation_train

    out = tmp_path / "out"
    run(
        prep_mol_generation_train, ["--input", str(bindingdb_dir), "--output", str(out)]
    )

    for row in pd.read_parquet(out / "binding_test.parquet").itertuples():
        properties = row.desired_properties
        # Affinity is the rounded pIC50, so it is a whole number of log units.
        assert properties["affinity"] == round(properties["affinity"])
        if properties["mw"] is not None:
            assert properties["mw"] % 10 == 0
        if properties["fragment"] is not None:
            # Dummy-atom labels are stripped to a bare `*`.
            assert "*" in properties["fragment"]
            assert not re.search(r"\[\d+\*\]", properties["fragment"])
        if properties["fg"] is not None:
            assert len(properties["fg"]) == len(set(properties["fg"]))


def test_prep_mol_generation_prompt_names_every_requested_group(
    bindingdb_dir, tmp_path
):
    """
    The published training set has 263 rows whose prompt names two groups while
    `desired_properties` lists four, so the reward checked constraints the
    prompt never stated. A rebuild must not reintroduce that.
    """
    from data import prep_mol_generation_train

    out = tmp_path / "out"
    run(
        prep_mol_generation_train, ["--input", str(bindingdb_dir), "--output", str(out)]
    )

    for row in pd.read_parquet(out / "binding_test.parquet").itertuples():
        groups = row.desired_properties["fg"]
        if groups is None:
            continue
        prompt = row.messages[0]["content"]
        for name in groups:
            assert name in prompt, (name, prompt)


def test_prep_mol_generation_builds_the_grpo_pool(bindingdb_dir, tmp_path):
    """
    `mol_affinity_grpo_train_v2` wants more prompts than BindingDB has pairs, so
    each pair is asked for several different constraint sets.
    """
    from data import prep_mol_generation_train

    # The pool is built from the train dump; the fixture only writes a test one.
    (bindingdb_dir / "bindingdb_all_train.json").write_text(
        (bindingdb_dir / "bindingdb_all_test.json").read_text()
    )

    # The fixture has 4 pairs, so 10 rows forces repeated variants.
    out = tmp_path / "out"
    run(
        prep_mol_generation_train,
        [
            "--input",
            str(bindingdb_dir),
            "--output",
            str(out),
            "--grpo",
            "--grpo-rows",
            "10",
        ],
    )

    frame = pd.read_parquet(out / "mol_affinity_grpo_train_v2.parquet")
    assert len(frame) == 10
    # Distinct prompts, not one prompt repeated.
    assert frame.messages.map(lambda m: m[0]["content"]).nunique() == 10
    # No reference answer: the oracle scores whatever the policy generates.
    assert all("{smiles}" in target for target in frame["target"])
    assert frame.iloc[0]["messages"][0]["eval_func"] == "mol_gen_affinity"


def test_prep_mol_generation_grpo_pool_is_off_by_default(bindingdb_dir, tmp_path):
    from data import prep_mol_generation_train

    out = tmp_path / "out"
    run(
        prep_mol_generation_train, ["--input", str(bindingdb_dir), "--output", str(out)]
    )

    assert not (out / "mol_affinity_grpo_train_v2.parquet").exists()


def test_fragments_of_skips_oversized_molecules():
    """
    BRICS enumerates combinations of cut points, so a few large ligands cost
    more than thousands of ordinary ones. Oversized molecules yield no
    fragments, and the caller then builds a prompt without one.
    """
    from rdkit import Chem

    from data.prep_mol_generation_train import fragments_of

    aspirin = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
    assert fragments_of(aspirin)
    assert fragments_of(aspirin, max_heavy_atoms=5) == []


def test_prep_mol_generation_prompts_come_from_the_bank(bindingdb_dir, tmp_path):
    from data import prep_mol_generation_train

    out = tmp_path / "out"
    run(
        prep_mol_generation_train, ["--input", str(bindingdb_dir), "--output", str(out)]
    )

    for row in pd.read_parquet(out / "binding_test.parquet").itertuples():
        properties = row.desired_properties
        groups = list(properties["fg"]) if properties["fg"] is not None else []
        fields = {"protein": row.protein, "affinity": f"{properties['affinity']}"}
        if properties["mw"] is not None:
            fields["mw"] = f"{properties['mw']}"
        if properties["fragment"] is not None:
            fields["fragment"] = properties["fragment"]
        for index, name in enumerate(groups):
            fields[f"fg{index}"] = name

        signature = (
            properties["mw"] is not None,
            properties["fragment"] is not None,
            len(groups),
        )
        assert row.messages[0]["content"] in prompts_of(DESIGN[signature], **fields)


# --------------------------------------------------------------------------
# procedure
# --------------------------------------------------------------------------


def test_prep_procedure_canonicalises_and_merges_the_reaction_sides():
    """
    Stripping atom maps alone leaves explicit bracket atoms behind, which the
    published `canon_rSMILES` does not have. Reagents join the left side.
    """
    from data.prep_procedure_train import strip_reaction

    mapped = "[CH3:1][OH:2].[Na+]>CN(C)C=O>[CH3:1][O:2][CH3:3] |f:1.2|"
    # Species order follows the source; only the spellings are canonicalised.
    assert strip_reaction(mapped) == "CO.[Na+].CN(C)C=O>>COC"
    assert strip_reaction("[CH3:1][OH:2]>>[CH3:1][O:2][CH3:3]") == "CO>>COC"
    assert strip_reaction("CC#N.O>>") is None
    assert strip_reaction("nonsense") is None


def test_prep_procedure_builds_all_splits(tmp_path):
    from data import prep_procedure_train

    dump = tmp_path / "paragraphs.jsonl"
    with dump.open("w") as handle:
        for index in range(20):
            handle.write(
                json.dumps({
                    "reactionSmiles": "[CH3:1][OH:2]>CN(C)C=O>[CH3:1][O:2][CH3:3]",
                    "procedure": f"Step 1: Do thing {index}.",
                    "needs_manual_review": False,
                })
                + "\n"
            )

    out = tmp_path / "out"
    run(prep_procedure_train, ["--input", str(dump), "--output", str(out)])

    frame = pd.read_parquet(out / "procedure_train.parquet")
    assert set(frame.columns) == {"messages", "canon_rSMILES", "composite_procedure"}
    # This set does not use eval_func, so the key must be absent entirely.
    assert "eval_func" not in frame.iloc[0]["messages"][0]
    assert frame.iloc[0]["messages"][0]["content"] in prompts_of(
        templates.PROCEDURE,
        reaction=f"<smiles>{frame.iloc[0]['canon_rSMILES']}</smiles>",
    )
    for split in ("train", "eval", "test"):
        assert (out / f"procedure_{split}.parquet").exists()


def test_prep_procedure_skips_records_flagged_for_manual_review(tmp_path):
    """The published set excludes them; `--keep-manual-review` opts back in."""
    from data import prep_procedure_train

    dump = tmp_path / "paragraphs.jsonl"
    with dump.open("w") as handle:
        for index in range(20):
            handle.write(
                json.dumps({
                    "reactionSmiles": "[CH3:1][OH:2]>>[CH3:1][O:2][CH3:3]",
                    "procedure": f"Step 1: Clean record {index}.",
                    "needs_manual_review": False,
                })
                + "\n"
            )
        handle.write(
            json.dumps({
                "reactionSmiles": "[CH3:1][OH:2]>>[CH3:1][O:2][CH3:3]",
                "procedure": "Step 1: Flagged record.",
                "needs_manual_review": True,
            })
            + "\n"
        )

    out = tmp_path / "out"
    run(prep_procedure_train, ["--input", str(dump), "--output", str(out)])
    kept = pd.concat(
        pd.read_parquet(out / f"procedure_{split}.parquet")
        for split in ("train", "eval", "test")
    )
    assert "Flagged record." not in " ".join(kept["composite_procedure"])

    out = tmp_path / "out-kept"
    run(
        prep_procedure_train,
        ["--input", str(dump), "--output", str(out), "--keep-manual-review"],
    )
    kept = pd.concat(
        pd.read_parquet(out / f"procedure_{split}.parquet")
        for split in ("train", "eval", "test")
    )
    assert "Flagged record." in " ".join(kept["composite_procedure"])


# --------------------------------------------------------------------------
# multiple choice
# --------------------------------------------------------------------------


def test_prep_chem_mqc_formats_and_resolves_answers(tmp_path):
    from data import prep_chem_mqc

    table = tmp_path / "pool.parquet"
    pd.DataFrame({
        "question": ["Which is an acid?", "Which are bases?", "Pick one"],
        "options": [["HCl", "NaOH"], ["NaOH", "KOH", "HCl"], ["x", "y"]],
        # a letter, several letters, and the option text
        "answer": ["A", "A, B", "y"],
    }).to_parquet(table, index=False)

    out = tmp_path / "out"
    run(prep_chem_mqc, ["--input", str(table), "--output", str(out)])

    frame = pd.read_parquet(out / "chem_mqc.parquet")
    assert [list(target) for target in frame["target"]] == [["A"], ["A", "B"], ["B"]]
    assert frame.iloc[0]["messages"][0]["eval_func"] == "mqc"
    assert "\\boxed{}" in frame.iloc[0]["messages"][0]["content"]
    # The assistant turn carries the letter list as a string, as published.
    assert frame.iloc[0]["messages"][1]["content"] == "['A']"


def test_prep_chem_mqc_keeps_answers_containing_commas(tmp_path):
    """Splitting on commas first would tear apart an option's own text."""
    from data.prep_chem_mqc import answer_letters

    options = ["red, green", "blue"]
    assert answer_letters("red, green", options) == ["A"]
    assert answer_letters("blue", options) == ["B"]


def test_prep_chem_mqc_drops_unresolvable_answers(tmp_path):
    from data import prep_chem_mqc

    table = tmp_path / "pool.parquet"
    pd.DataFrame({
        "question": ["q1", "q2"],
        "options": [["a", "b"], ["a", "b"]],
        "answer": ["A", "zzz"],
    }).to_parquet(table, index=False)

    out = tmp_path / "out"
    run(prep_chem_mqc, ["--input", str(table), "--output", str(out)])

    assert len(pd.read_parquet(out / "chem_mqc.parquet")) == 1


# --------------------------------------------------------------------------
# multiple-choice benchmarks
# --------------------------------------------------------------------------


def test_mmlu_prompt_format_is_bare_question_and_options():
    """No instruction block: the benchmarks use the harness's own scorer."""
    from data.prep_mmlu_chem import format_prompt, make_record

    prompt = format_prompt("Why?", ["a", "b", "c"])
    assert prompt == "Why?\nA: a\nB: b\nC: c\n"

    record = make_record("Why?", ["a", "b", "c"], 2)
    assert record["target"] == ["C"]
    assert record["answer_type"] == "multipleChoice"
    assert len(record["messages"]) == 1
    assert "eval_func" not in record["messages"][0]


def test_mmlu_option_spacing_is_single():
    """
    188 of the 1,132 published MMLU-Pro-chem prompts put two spaces after the
    correct option's letter, which marks the answer. Do not reproduce that.
    """
    from data.prep_mmlu_chem import format_prompt

    prompt = format_prompt("Why?", [" a", "b"])
    assert "A:  a" not in prompt
    assert re.findall(r"^[A-J]:  ", prompt, re.M) == []


# --------------------------------------------------------------------------
# stage-3 difficulty filter
# --------------------------------------------------------------------------


def frame_with_scores(counts):
    """One row per prompt, `counts` mapping target_occurence to a row count."""
    rows = []
    for score, number in counts.items():
        for index in range(number):
            rows.append({
                "messages": [{"content": f"p{score}-{index}", "role": "user"}],
                "target": "CCO",
                "target_occurence": score,
            })
    return pd.DataFrame(rows)


def test_grpo_filter_drops_all_fail_for_retro_and_downsamples_all_succeed():
    from data.prep_grpo_chem import apply_filter

    frame = frame_with_scores({0: 100, 4: 100, 8: 1000})
    filtered = apply_filter(frame, "retro", seed=0)
    counts = filtered["target_occurence"].value_counts().to_dict()

    assert 0 not in counts
    assert counts[4] == 100
    assert 150 <= counts[8] <= 250


def test_grpo_filter_keeps_all_fail_for_nmr():
    """NMR keeps its hardest prompts; only the all-succeed bucket is thinned."""
    from data.prep_grpo_chem import apply_filter

    frame = frame_with_scores({0: 100, 4: 100, 8: 1000})
    filtered = apply_filter(frame, "nmr", seed=0)
    counts = filtered["target_occurence"].value_counts().to_dict()

    assert counts[0] == 100
    assert counts[4] == 100
    assert 150 <= counts[8] <= 250


def test_grpo_filter_is_reproducible_for_a_seed():
    from data.prep_grpo_chem import apply_filter

    frame = frame_with_scores({8: 500})
    first = apply_filter(frame, "nmr", seed=7)
    second = apply_filter(frame, "nmr", seed=7)
    assert list(first.index) == list(second.index)


def test_grpo_annotation_counts_canonical_matches():
    from data.prep_grpo_chem import annotate, score_row

    # A non-canonical spelling of ethanol still counts as a match.
    assert score_row("CCO", ["OCC", "CCO", "CC", "garbage"]) == 2
    assert score_row("not a molecule", ["CCO"]) == 0

    frame = pd.DataFrame({
        "messages": [[{"content": "p", "role": "user"}]],
        "target": ["CCO"],
        "predicted_mols": [["OCC", "CC"]],
    })
    assert annotate(frame)["target_occurence"].tolist() == [1]


def test_grpo_annotation_requires_something_to_score():
    from data.prep_grpo_chem import annotate

    with pytest.raises(ValueError, match="predicted_mols"):
        annotate(pd.DataFrame({"messages": [[]], "target": ["CCO"]}))


def test_grpo_filter_writes_only_training_columns(tmp_path):
    from data import prep_grpo_chem

    path = tmp_path / "annotated.parquet"
    frame_with_scores({0: 10, 8: 10}).to_parquet(path, index=False)

    out = tmp_path / "out"
    run(
        prep_grpo_chem,
        [
            "--input",
            str(path),
            "--output",
            str(out),
            "--task",
            "nmr",
            "--name",
            "set_grpo",
        ],
    )

    frame = pd.read_parquet(out / "set_grpo.parquet")
    assert set(frame.columns) == {"messages", "target"}
    assert "target_occurence" not in frame.columns


# --------------------------------------------------------------------------
# chemrxiv_qa
# --------------------------------------------------------------------------


def test_chemrxiv_chunking_respects_size_and_overlap():
    from data.chemrxiv_qa.generate_qa import split_text

    text = "\n\n".join("paragraph " * 200 for _ in range(10))
    chunks = split_text(text, chunk_size=1000, overlap=100)

    assert len(chunks) > 1
    assert all(len(chunk) <= 1200 for chunk in chunks)
    assert "".join(chunks) != text  # overlap means the pieces are not a partition


def test_chemrxiv_chunking_splits_an_oversized_paragraph():
    from data.chemrxiv_qa.generate_qa import split_text

    chunks = split_text("x" * 5000, chunk_size=1000, overlap=0)
    assert len(chunks) >= 5


def test_chemrxiv_parses_pairs_from_messy_completions():
    from data.chemrxiv_qa.generate_qa import parse_pairs

    completion = (
        "Here you go:\n```json\n"
        '{"question": "What is a catalyst?", "answer": "A rate accelerant."}\n'
        '{"source": "Define pKa.", "target": "Negative log Ka."}\n'
        '{"question": "no answer here"}\n'
        "not json at all\n```"
    )
    pairs = parse_pairs(completion)

    assert pairs == [
        {"source": "What is a catalyst?", "target": "A rate accelerant."},
        {"source": "Define pKa.", "target": "Negative log Ka."},
    ]


def test_chemrxiv_decision_parsing():
    from data.chemrxiv_qa.filter_questions import is_self_contained

    assert is_self_contained("Analysis: fine.\nDecision: Yes") is True
    assert is_self_contained("Analysis: refers to a figure.\nDecision: No") is False
    assert is_self_contained("Decision: **Yes**") is True
    # No verdict is not the same as a rejection.
    assert is_self_contained("I am not sure.") is None


def test_chemrxiv_prep_builds_the_published_columns(tmp_path):
    from data.chemrxiv_qa import prep_chemrxiv_qa

    pairs = tmp_path / "qa.jsonl"
    with pairs.open("w") as handle:
        handle.write(json.dumps({"source": "Q1?", "target": "A1", "file": "p1"}) + "\n")
        handle.write(
            json.dumps({"source": "Q1?", "target": "dup", "file": "p2"}) + "\n"
        )
        handle.write(json.dumps({"source": "Q2?", "target": "A2", "file": "p1"}) + "\n")

    out = tmp_path / "out"
    run(prep_chemrxiv_qa, ["--input", str(pairs), "--output", str(out)])

    frame = pd.read_parquet(out / "chemrxiv_qa.parquet")
    assert set(frame.columns) == {"messages", "question", "answer"}
    assert len(frame) == 2  # the duplicate question is dropped
    assert "eval_func" not in frame.iloc[0]["messages"][0]
    assert frame.iloc[0]["messages"][0]["content"] == "Q1?"
    assert frame.iloc[0]["messages"][1]["content"] == "A1"


# --------------------------------------------------------------------------
# field classification helpers
# --------------------------------------------------------------------------


def test_nemotron_field_parsing_and_conforming():
    from data.prep_nemotron import conform_to_classes, extract_field

    assert (
        extract_field("Analysis: about acids.\nField: Physical Chemistry")
        == "Physical Chemistry"
    )
    assert extract_field("no verdict") == "FAILURE"

    assert conform_to_classes("Field: CHEMISTRY") == "CHEMISTRY"
    assert conform_to_classes("Field: CHEMISTRY/Organic") == "CHEMISTRY"
    assert conform_to_classes("Field: Analytical CHEMISTRY") == "CHEMISTRY"
    assert conform_to_classes("Field: Basket Weaving") == "FAILURE"
    assert conform_to_classes("no verdict") == "FAILURE"


# --------------------------------------------------------------------------
# every script parses its own --help
# --------------------------------------------------------------------------


def test_prep_scripts_expose_a_cli():
    from data import (
        prep_chem_mqc,
        prep_grpo_chem,
        prep_mmlu_chem,
        prep_mol_generation_train,
        prep_nemotron,
        prep_nmr_experimental,
        prep_nmr_gym,
        prep_nmr_sim,
        prep_procedure_train,
        prep_rxn_train,
        prep_tulu,
    )
    from data.chemrxiv_qa import (
        convert_pdf,
        filter_questions,
        generate_qa,
        prep_chemrxiv_qa,
    )

    for module in (
        prep_chem_mqc,
        prep_grpo_chem,
        prep_mmlu_chem,
        prep_mol_generation_train,
        prep_nemotron,
        prep_nmr_experimental,
        prep_nmr_gym,
        prep_nmr_sim,
        prep_procedure_train,
        prep_rxn_train,
        prep_tulu,
        convert_pdf,
        filter_questions,
        generate_qa,
        prep_chemrxiv_qa,
    ):
        result = CliRunner().invoke(module.main, ["--help"])
        assert result.exit_code == 0, module.__name__
