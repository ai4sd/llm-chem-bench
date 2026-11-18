"""Checks lifted verbatim from the former ``if __name__ == "__main__"`` blocks.

These ran as ad-hoc self-checks inside library modules; they are kept here so the
coverage survives the cleanup. The later tests pass should fold them into the
matching ``test_*.py`` module and turn the asserts into proper assertions.
"""

from lcb.evaluation.config import TaskType
from lcb.evaluation.evaluators.multiple_choice import _first, _predicted_letter
from lcb.evaluation.forward_model import _contiguous_split, _parse_mt_gpus
from lcb.evaluation.prompts import detect_prompt_format
from lcb.evaluation.smiles import (
    bootstrap_ci,
    canonicalize,
    canonicalize_many,
    canonicalize_multicomponent,
    canonicalize_multicomponent_many,
    extract_smiles_str,
    formula_from_prompt,
    molecular_formula,
    pass_at_k,
    tanimoto,
)
from lcb.modelling.reward_nmr import _parse_c13


def test_smiles_selfcheck():
    for k in (1, 2, 5, 10):
        assert pass_at_k(10, 0, k) == 0.0
        assert pass_at_k(10, 10, k) == 1.0
    assert abs(pass_at_k(10, 1, 1) - 0.1) < 1e-9
    assert pass_at_k(10, 5, 10) == 1.0  # n-c=5 < k=10 -> guaranteed
    # monotonic non-decreasing in k for fixed (n, c)
    vals = [pass_at_k(10, 3, k) for k in (1, 2, 5, 10)]
    assert vals == sorted(vals), vals

    # tanimoto: identical -> 1.0, disjoint -> low, invalid -> None
    assert tanimoto("c1ccccc1", "c1ccccc1") == 1.0
    assert tanimoto("CCO", "c1ccccc1O") < 1.0
    assert tanimoto("CCO", "not_a_smiles") is None
    assert tanimoto("CCO", None) is None

    assert molecular_formula("CCO") == "C2H6O"
    assert molecular_formula("not_a_smiles") is None
    assert (
        formula_from_prompt("A compound with formula C19H20O7 exhibits") == "C19H20O7"
    )
    assert formula_from_prompt("no formula here") is None
    # Parallel canon must match serial exactly and preserve order/None.
    xs = ["CCO", "c1ccccc1", "not_a_smiles", None, "OCC"]
    assert canonicalize_many(xs) == [canonicalize(x) for x in xs]
    big = xs * 2000  # exceed _PARALLEL_MIN so the Pool path runs
    assert canonicalize_many(big) == [canonicalize(x) for x in big]
    assert canonicalize_multicomponent_many(["CCO.c1ccccc1", "x", None]) == [
        canonicalize_multicomponent(s) for s in ["CCO.c1ccccc1", "x", None]
    ]
    assert extract_smiles_str("ans <smiles>CCO</smiles>") == "CCO"
    assert extract_smiles_str("no tag") is None

    ci = bootstrap_ci([1.0] * 50)
    assert ci == [1.0, 1.0], ci
    lo, hi = bootstrap_ci([0.0, 1.0] * 50)
    assert 0.0 <= lo <= hi <= 1.0
    assert bootstrap_ci([]) is None


def test_prompts_selfcheck():
    assert detect_prompt_format("OpenDFM/ChemDFM-13B-v1.0") is not None
    assert detect_prompt_format("/data/runs/ChemDFM-13B-v1.0/checkpoint") is not None
    assert detect_prompt_format("OpenDFM/ChemDFM-v2.0-14B") is None
    assert detect_prompt_format("ibm-granite/granite-3.3-8b-instruct") is None
    assert detect_prompt_format("") is None

    fmt = detect_prompt_format("ChemDFM-13B-v1.0")
    fwd = fmt[TaskType.REACTION_FORWARD](
        "What product is formed when <smiles>CC(=O)O.CCO</smiles> react?"
    )
    assert "CC(=O)O.CCO>>___" in fwd, fwd
    assert "<smiles>" not in fwd
    assert "product" in fwd

    retro = fmt[TaskType.REACTION_RETRO](
        "What reactants would you use to synthesize <smiles>CC(=O)OCC</smiles>?"
    )
    assert "___>>CC(=O)OCC" in retro, retro
    assert "reactants" in retro
    assert "<smiles>" not in retro

    # No tag present -> fall back to the whole trimmed prompt as the SMILES.
    assert "CCO>>___" in fmt[TaskType.REACTION_FORWARD]("CCO")


def test_multiple_choice_selfcheck():
    assert (
        _predicted_letter("<think>reasoning about B and C</think> The answer is D.")
        == "D"
    )
    assert _predicted_letter("Option A looks wrong, so Answer: C") == "C"
    assert _predicted_letter("lots of prose, finally (B)") == "B"
    assert _predicted_letter("no letters here at all") is None
    assert _first(["D"]) == "D" and _first("c") == "C" and _first(None) is None


def test_forward_model_selfcheck():
    # subprocess/translate needs the real fork + GPU, so isn't unit-checkable here.
    for n in (1, 2, 3, 4, 7):
        for total in (0, 1, 5, 10, 13):
            items = list(range(total))
            chunks = _contiguous_split(items, n)
            assert len(chunks) == n, (n, total)
            assert [x for c in chunks for x in c] == items  # covers all, in order
            sizes = [len(c) for c in chunks]
            assert max(sizes) - min(sizes) <= 1, sizes  # balanced
    assert _parse_mt_gpus(None) is None
    assert _parse_mt_gpus("cpu") == [] and _parse_mt_gpus("") == []
    assert _parse_mt_gpus("0,2, 3") == ["0", "2", "3"]


def test_reward_nmr_selfcheck():
    # 1H must never leak into the 13C list, across every template phrasing seen in NMRGym.
    cases = [
        (
            "... with 1H-NMR at 7.77 2H | 1.47 8H and 13C-NMR at 154.2 | 150.9 | 28.0. Identify the structure as SMILES.",
            [154.2, 150.9, 28.0],
        ),
        (
            "Given the molecular formula C4H7O2-, 1H-NMR chemical shifts: 181.75 | 2.10 | 0.96, and "
            "13C-NMR chemical shifts: 36.1 | 20.5, determine the SMILES notation.",
            [36.1, 20.5],
        ),
        (
            "Molecular formula: C6H3N9O12. Carbon-13 NMR peaks observed at: 147.3 | 126.2. Deduce the SMILES string.",
            [147.3, 126.2],
        ),
    ]
    for p, want in cases:
        got = _parse_c13(p)
        assert got == want, (p, got, want)
    assert _parse_c13("no spectrum here") == []
