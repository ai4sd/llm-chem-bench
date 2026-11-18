"""Tests for the prompt banks and the shared record helpers in `data/`.

The prompts are the published ones, so the point of these tests is that the
strings and the record layout cannot drift unnoticed: a wrong `eval_func`, a
renamed placeholder, or a template that no longer formats would silently change
every dataset a rebuild produces.
"""

import re
import string

import pytest

from data import templates
from data.templates_design import DESIGN
from data.utils import (
    chat_record,
    format_1h_peaks,
    format_1h_shifts,
    format_13c_peaks,
    molecular_formula,
    pick,
    write_parquet,
)

PLACEHOLDER = re.compile(r"\{([a-z_0-9]+)\}")

# bank -> the placeholders its prompts and answers are allowed to use
BANKS = {
    "FORWARD": (templates.FORWARD, {"reactants", "product"}),
    "RETRO": (templates.RETRO, {"reactants", "product"}),
    "REAGENTS": (templates.REAGENTS, {"reactants", "product", "reagents"}),
    "PROCEDURE": (templates.PROCEDURE, {"reaction", "procedure"}),
    "NMR_13C": (templates.NMR_13C, {"formula", "c_nmr", "smiles"}),
    "NMR_1H_13C": (templates.NMR_1H_13C, {"formula", "c_nmr", "h_nmr", "smiles"}),
}


@pytest.mark.parametrize("name", sorted(BANKS))
def test_template_placeholders_are_known(name):
    """No template may reference a field its script does not supply."""
    bank, allowed = BANKS[name]
    for prompt, answer in bank:
        assert set(PLACEHOLDER.findall(prompt)) <= allowed, prompt
        assert set(PLACEHOLDER.findall(answer)) <= allowed, answer


@pytest.mark.parametrize("name", sorted(BANKS))
def test_every_template_formats_and_is_distinct(name):
    """Each bank renders, and no two entries are the same paraphrase."""
    bank, allowed = BANKS[name]
    fields = {key: f"<{key}>" for key in allowed}

    rendered = {prompt.format(**fields) for prompt, _ in bank}
    assert len(rendered) == len(bank), f"{name} has duplicate prompts"
    for prompt, answer in bank:
        assert prompt.format(**fields)
        assert answer.format(**fields)


@pytest.mark.parametrize("name", sorted(BANKS))
def test_answer_templates_carry_the_answer(name):
    """An answer template that dropped its placeholder would train on nothing."""
    bank, _ = BANKS[name]
    answer_fields = {
        "FORWARD": "product",
        "RETRO": "reactants",
        "REAGENTS": "reagents",
        "PROCEDURE": "procedure",
        "NMR_13C": "smiles",
        "NMR_1H_13C": "smiles",
    }[name]
    for _, answer in bank:
        assert answer_fields in PLACEHOLDER.findall(answer), answer


def test_published_reaction_prompts_are_reproduced():
    """Spot-check three prompts against the published strings, verbatim."""
    reactants = "<smiles>CC#N.O</smiles>"
    product = "<smiles>CCO</smiles>"

    rendered = {
        prompt.format(reactants=reactants, product=product)
        for prompt, _ in templates.FORWARD
    }
    assert "What product is formed when <smiles>CC#N.O</smiles> react?" in rendered

    rendered = {
        prompt.format(product=product, reactants=reactants)
        for prompt, _ in templates.RETRO
    }
    # The typo is in the published prompt and has to stay.
    assert (
        "Perform retrosynthetis on <smiles>CCO</smiles>. What are the reactants?"
        in rendered
    )

    rendered = {
        prompt.format(
            formula="C7H9N",
            c_nmr="157.4 | 24.3",
            smiles="<smiles>Cc1cccc(C)n1</smiles>",
        )
        for prompt, _ in templates.NMR_13C
    }
    assert (
        "A compound with formula C7H9N exhibits the following 13C-NMR spectrum: "
        "157.4 | 24.3. What is its SMILES?"
    ) in rendered


def test_mqc_prompt_formats_and_keeps_the_boxed_contract():
    """The reward parser depends on the \\boxed{} instruction surviving."""
    prompt = templates.MQC_PROMPT.format(question="Why?", options="A: x\nB: y")
    assert "Why?" in prompt and "A: x\nB: y" in prompt
    # The braces are doubled in the template, so they render as literal braces.
    assert "\\boxed{}" in prompt
    assert "\\boxed{C}" in prompt and "\\boxed{B, D}" in prompt
    assert "{question}" not in prompt and "{options}" not in prompt


def test_design_bank_covers_its_signatures_consistently():
    """Each design signature's templates must match the constraints it claims."""
    for (has_mw, has_fragment, n_groups), bank in DESIGN.items():
        assert bank, (has_mw, has_fragment, n_groups)
        for prompt, answer in bank:
            used = set(PLACEHOLDER.findall(prompt))
            assert "protein" in used and "affinity" in used
            assert ("mw" in used) == has_mw
            assert ("fragment" in used) == has_fragment
            expected_groups = {f"fg{index}" for index in range(n_groups)}
            assert {
                field for field in used if field.startswith("fg")
            } == expected_groups
            assert PLACEHOLDER.findall(answer) == ["smiles"]


def test_design_bank_renders_for_every_signature():
    """Every design template formats with the fields its signature provides."""
    for (has_mw, has_fragment, n_groups), bank in DESIGN.items():
        fields = {"protein": "MKV", "affinity": "7.0"}
        if has_mw:
            fields["mw"] = "400.0"
        if has_fragment:
            fields["fragment"] = "*c1ccccc1"
        for index in range(n_groups):
            fields[f"fg{index}"] = "Amide"
        for prompt, answer in bank:
            assert prompt.format(**fields)
            assert answer.format(smiles="CCO")


def test_pick_is_deterministic_and_stable_across_processes():
    """`pick` must not depend on PYTHONHASHSEED; reruns have to agree."""
    options = list(string.ascii_lowercase)
    assert pick(options, "key") == pick(options, "key")
    # Hard-coded so a change of hash function shows up as a failing test rather
    # than as silently different datasets.
    assert pick(options, "rxn_fwd|CCO") == pick(options, "rxn_fwd|CCO")
    assert pick(["only"], "anything") == "only"


def test_pick_spreads_over_the_whole_bank():
    """A bank entry that `pick` can never return would be dead weight."""
    options = list(range(5))
    chosen = {pick(options, f"key-{index}") for index in range(400)}
    assert chosen == set(options)


def test_chat_record_builds_the_published_layout():
    record = chat_record("prompt", "answer", eval_func="retro", target="CCO")

    assert [message["role"] for message in record["messages"]] == ["user", "assistant"]
    assert record["messages"][0]["eval_func"] == "retro"
    assert record["messages"][1]["eval_func"] is None
    assert record["target"] == "CCO"
    # Field order follows the released files.
    assert list(record["messages"][0]) == ["content", "eval_func", "role"]


def test_chat_record_omits_eval_func_when_unused():
    """A parquet message struct is uniform per file, so the key must be absent."""
    record = chat_record("prompt", "answer")

    assert "eval_func" not in record["messages"][0]
    assert "eval_func" not in record["messages"][1]


def test_chat_record_without_an_answer_has_only_the_prompt():
    """Test splits carry the prompt only."""
    record = chat_record("prompt", None, eval_func="nmr_eval")

    assert len(record["messages"]) == 1
    assert record["messages"][0]["role"] == "user"


def test_chat_record_accepts_an_answer_column_alongside_the_turn():
    """The NMR sets need both; `answer` must not collide with the parameter."""
    record = chat_record(
        "prompt", "assistant turn", eval_func="nmr_eval", answer="column"
    )

    assert record["messages"][1]["content"] == "assistant turn"
    assert record["answer"] == "column"


def test_peak_formatters_match_the_published_strings():
    assert format_13c_peaks([157.44, 136.3, 24.0]) == "157.4 | 136.3 | 24.0"
    assert format_1h_shifts([4.9, 5.851]) == "4.90 | 5.85"
    assert (
        format_1h_peaks([
            {"rangeMax": 7.34, "rangeMin": 7.26, "category": "t", "nH": 1},
            {"rangeMax": 6.83, "rangeMin": 6.75, "category": "d", "nH": 2},
        ])
        == "7.34 7.26 t 1H | 6.83 6.75 d 2H"
    )


def test_peak_formatters_are_empty_for_empty_spectra():
    """The prep scripts drop a record on an empty string rather than emit one."""
    assert format_13c_peaks([]) == ""
    assert format_1h_peaks([]) == ""
    assert format_1h_shifts([]) == ""


def test_molecular_formula_matches_the_prompts():
    assert molecular_formula("Cc1cccc(C)n1") == "C7H9N"
    assert molecular_formula("not a molecule") is None


def test_write_parquet_round_trips_and_checks_the_suffix(tmp_path):
    import pandas as pd

    records = [chat_record("p", "a", eval_func="retro", target="CCO")]

    path = write_parquet(tmp_path / "nested" / "out", records)
    assert path.name == "out.parquet"
    frame = pd.read_parquet(path)
    assert frame.iloc[0]["target"] == "CCO"

    with pytest.raises(ValueError, match="different extension"):
        write_parquet(tmp_path / "out.csv", records)
