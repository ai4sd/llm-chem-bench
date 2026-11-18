"""Benchmark routing (`lcb.evaluation.config`).

Routing decides which evaluator scores a parquet, and a miss is **silent**:
`discover_parquets` simply skips a file it cannot route, so a mis-named
benchmark disappears from the results instead of erroring. These tests pin the
first-match-wins ordering and the column-based override.
"""

import pytest

from lcb.evaluation.config import (
    PARQUET_BENCHMARKS,
    HarnessConfig,
    TaskType,
    benchmark_matches,
    detect_parquet_benchmark,
    effective_max_tokens,
)

COLS = ["messages", "target"]


@pytest.mark.parametrize(
    ("stem", "expected"),
    [
        # Specific retro sets must win over the generic `retro` pattern.
        ("uspto50k_test_retro", "uspto50k_retro"),
        ("orderly_retro_test", "orderly_retro"),
        ("rxn_retro_test", "rxn_retro"),
        ("some_retro_thing", "rxn_retro"),
        ("rxn_fwd_test", "rxn_fwd"),
        ("rxn_forward_test", "rxn_fwd"),
        # 1H+13C must win over the 13C-only pattern, which is a substring of it.
        ("1H_13C_test_nmr_gym_de_novo", "nmr_gym_1H_13C_de_novo"),
        ("13C_test_nmr_gym_de_novo", "nmr_gym_13C_de_novo"),
        ("1H_13C_alberts_de_novo", "nmr_alberts_1H_13C_de_novo"),
        ("13C_astra_de-novo", "nmr_astra_13C_de_novo"),
        # mmlu_pro must win over mmlu.
        ("mmlu_pro_chem_test", "mmlu_pro_chem"),
        ("mmlu_chem_test", "mmlu_chem"),
        ("binding_test", "molecular_design"),
        ("mol_design_test", "molecular_design"),
    ],
)
def test_filename_routing_precedence(stem, expected):
    spec = detect_parquet_benchmark(stem, COLS)
    assert spec is not None, f"{stem} did not route anywhere"
    assert spec.name == expected


def test_unroutable_stem_returns_none():
    assert detect_parquet_benchmark("mystery_data", COLS) is None
    # An NMR-looking stem without a dataset tag and "de novo" does not route.
    assert detect_parquet_benchmark("nmr_13C_benchmark", COLS) is None


def test_design_columns_override_the_filename():
    """A parquet carrying both design columns routes to molecular design even
    when its name says something else entirely."""
    spec = detect_parquet_benchmark(
        "rxn_retro_test", ["messages", "desired_properties", "protein"]
    )
    assert spec is not None and spec.task_type is TaskType.MOLECULAR_DESIGN


def test_matches_stem_is_case_insensitive_and_needs_a_pattern():
    retro = next(b for b in PARQUET_BENCHMARKS if b.name == "rxn_retro")
    assert retro.matches_stem("RXN_RETRO_TEST")
    # A spec with no filename pattern never matches by name (text benchmarks).
    from lcb.evaluation.config import TEXT_BENCHMARKS

    assert not TEXT_BENCHMARKS[0].matches_stem("chembench")


def test_benchmark_matches_filters_by_name_substring_or_task_type():
    name, tt = "rxn_retro", TaskType.REACTION_RETRO

    assert benchmark_matches(name, tt, None)  # no filter -> everything runs
    assert benchmark_matches(name, tt, [])  # empty filter likewise
    assert benchmark_matches(name, tt, ["retro"])  # substring of the name
    assert benchmark_matches(name, tt, [tt.value])  # or the task-type value
    assert benchmark_matches(name, tt, ["RETRO"])  # case-insensitive
    assert not benchmark_matches(name, tt, ["nmr"])


def _config(max_tokens: int, max_model_len=None) -> HarnessConfig:
    cfg = HarnessConfig()
    cfg.sampling.max_tokens = max_tokens
    cfg.vllm.max_model_len = max_model_len
    return cfg


def test_effective_max_tokens_reserves_room_for_the_prompt():
    # No context limit declared -> unchanged.
    assert effective_max_tokens(_config(400)) == 400
    # Roomy context -> unchanged.
    assert effective_max_tokens(_config(400, 32768)) == 400
    # Tight context -> capped below the window, never under the floor.
    capped = effective_max_tokens(_config(100000, 4096))
    assert 256 <= capped < 4096
    # Pathologically small context still yields the 256 floor.
    assert effective_max_tokens(_config(100000, 300)) == 256


def test_all_specs_have_unique_names():
    names = [b.name for b in PARQUET_BENCHMARKS]
    assert len(names) == len(set(names))


def test_harness_config_mw_tolerance_matches_the_properties_default():
    """The design MW tolerance is duplicated in several places; they must agree
    or an evaluation and the paper's stated tolerance drift apart."""
    from lcb.evaluation.properties import MW_TOL_DA

    assert HarnessConfig().mw_tol_da == MW_TOL_DA
