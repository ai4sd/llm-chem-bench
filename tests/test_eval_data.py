"""Benchmark loading and subsampling (`lcb.evaluation.data`).

`subsample` determinism matters beyond tidiness: inference and evaluation
subsample independently, so if a given `(df, max_samples, seed)` ever stopped
yielding the same rows in the same order, the two stages would score different
subsets and a resumed run would not line up with its own earlier output.
"""

import numpy as np
import pandas as pd
import pytest

from lcb.evaluation.data import (
    discover_parquets,
    first_user_content,
    load_benchmark,
    retro_desired_product,
    sanitize_messages,
    subsample,
)


def frame(n=20):
    df = pd.DataFrame({"i": range(n), "target": [f"t{i}" for i in range(n)]})
    df.attrs["spec"] = "sentinel"
    return df


def test_subsample_is_deterministic_in_rows_and_order():
    df = frame()

    a = subsample(df, 5, seed=42)
    b = subsample(df, 5, seed=42)

    assert list(a["i"]) == list(b["i"])
    assert len(a) == 5


def test_subsample_with_a_different_seed_picks_a_different_subset():
    df = frame(100)
    a = subsample(df, 10, seed=1)
    b = subsample(df, 10, seed=2)
    assert list(a["i"]) != list(b["i"])


def test_subsample_preserves_attrs():
    """`.attrs` carries the benchmark spec; a reset_index can drop it."""
    out = subsample(frame(), 5, seed=42)
    assert out.attrs.get("spec") == "sentinel"


def test_subsample_is_a_noop_when_not_needed():
    df = frame(3)
    assert subsample(df, None) is df
    assert subsample(df, 10) is df  # already smaller than the cap


def test_sanitize_messages_keeps_only_role_and_content():
    msgs = [{"role": "user", "content": "hi", "eval_func": "retro"}]
    assert sanitize_messages(msgs) == [{"role": "user", "content": "hi"}]


def test_sanitize_messages_accepts_numpy_object_arrays():
    """Parquet round-trips chat records as numpy arrays of dicts."""
    msgs = np.array([{"role": "user", "content": "hi"}], dtype=object)
    assert sanitize_messages(msgs) == [{"role": "user", "content": "hi"}]


def test_first_user_content_reads_the_first_message():
    assert first_user_content([{"role": "user", "content": "question"}]) == "question"
    assert first_user_content([]) == ""


def test_retro_desired_product_comes_from_the_prompt_tags():
    msgs = [
        {
            "role": "user",
            "content": "What reactants would you use to synthesize <smiles>CCO</smiles>?",
        }
    ]
    assert retro_desired_product(msgs) == "CCO"


def test_retro_desired_product_without_tags_is_not_a_structure():
    """Round-trip scoring needs the tagged product; an untagged prompt must not
    silently yield a plausible-looking molecule."""
    msgs = [{"role": "user", "content": "Give me the precursors please"}]
    assert retro_desired_product(msgs) != "CCO"


def test_discover_parquets_maps_names_and_skips_unroutable(tmp_path, write_parquet):
    write_parquet(
        "rxn_fwd_test",
        pd.DataFrame({
            "messages": [[{"role": "user", "content": "q"}]],
            "target": ["C"],
        }),
    )
    write_parquet(
        "mystery_file",
        pd.DataFrame({
            "messages": [[{"role": "user", "content": "q"}]],
            "target": ["C"],
        }),
    )

    found = discover_parquets(tmp_path)

    assert "rxn_fwd" in found
    # An unroutable file is skipped silently rather than raising.
    assert len(found) == 1


def test_load_benchmark_attaches_the_spec(tmp_path, write_parquet):
    path = write_parquet(
        "rxn_retro_test",
        pd.DataFrame({
            "messages": [[{"role": "user", "content": "q"}]],
            "target": ["C"],
        }),
    )

    df = load_benchmark(path)

    assert df.attrs["spec"].name == "rxn_retro"
    # stored as a string, for JSON-serialisable results metadata
    assert str(df.attrs["source_path"]) == str(path)


def test_load_benchmark_rejects_an_unroutable_file(tmp_path, write_parquet):
    path = write_parquet(
        "mystery_file", pd.DataFrame({"messages": [[]], "target": ["C"]})
    )
    with pytest.raises(Exception):
        load_benchmark(path)
