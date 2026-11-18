"""GRPO dataset mixing (`lcb.data`).

The stage-3 mixture proportions in the paper are realised by `_apply_weight`
duplicating each pool, so "weight 8" has to mean exactly eight copies — a
rounding bug here silently reweights the RL budget. `transform_record_grpo`
turns training records into the prompt/ground-truth pair the trainer consumes.
"""

import pytest
from datasets import Dataset

from lcb.data import GRPO_FEATURES, _apply_weight, transform_record_grpo


@pytest.fixture
def pool():
    return Dataset.from_dict({"x": list(range(10))})


def test_integer_weight_duplicates_the_pool_exactly(pool):
    assert len(_apply_weight(pool, 1.0)) == 10
    assert len(_apply_weight(pool, 2.0)) == 20
    assert len(_apply_weight(pool, 8.0)) == 80
    # Two copies really are copies, not a reshuffle.
    doubled = _apply_weight(pool, 2.0)
    assert sorted(doubled["x"]) == sorted(list(range(10)) * 2)


def test_fractional_weight_samples_a_subset(pool):
    assert len(_apply_weight(pool, 0.5)) == 5
    # 2.5 -> two full copies plus half of one.
    assert len(_apply_weight(pool, 2.5)) == 25


def test_non_positive_weight_drops_the_pool(pool):
    assert len(_apply_weight(pool, 0.0)) == 0
    assert len(_apply_weight(pool, -1.0)) == 0


def test_transform_record_grpo_builds_the_prompt_and_ground_truth():
    record = {
        "messages": [
            {"role": "user", "content": "question", "eval_func": "nmr_eval"},
            {"role": "assistant", "content": "answer"},
        ],
    }

    out = transform_record_grpo(record)

    # `prompt` is a one-element list of the user turn, with the task copied from
    # `eval_func`; `ground_truth` is the assistant's content.
    assert out["prompt"] == [
        {
            "role": "user",
            "content": "question",
            "task": "nmr_eval",
            "desired_properties": None,
            "protein": None,
        }
    ]
    assert out["ground_truth"] == "answer"


def test_transform_record_grpo_carries_design_fields_from_the_top_level():
    """`desired_properties` and `protein` are record columns, not message keys."""
    record = {
        "messages": [
            {"role": "user", "content": "design", "eval_func": "mol_gen_affinity"},
            {"role": "assistant", "content": "CCO"},
        ],
        "protein": "MSEQ",
        "desired_properties": {
            "affinity": 7.0,
            "fg": ["Amine"],
            "fragment": "c1ccccc1",
            "mw": 200,
        },
    }

    out = transform_record_grpo(record)

    assert out["prompt"][0]["protein"] == "MSEQ"
    assert out["prompt"][0]["desired_properties"]["affinity"] == 7.0


def test_transformed_records_satisfy_the_grpo_schema():
    """`load_data_grpo` casts to `GRPO_FEATURES`; the cast is strict about the
    `desired_properties` field types (int mw, float affinity)."""
    records = [
        {
            "messages": [
                {"role": "user", "content": "design", "eval_func": "mol_gen_affinity"},
                {"role": "assistant", "content": "CCO"},
            ],
            "protein": "MSEQ",
            "desired_properties": {
                "affinity": 7.0,
                "fg": ["Amine"],
                "fragment": "c1ccccc1",
                "mw": 200,
            },
        },
        {
            "messages": [
                {"role": "user", "content": "retro", "eval_func": "retro"},
                {"role": "assistant", "content": "CCO.CCBr"},
            ],
            "protein": None,
            "desired_properties": None,
        },
    ]
    ds = Dataset.from_list(records)
    ds = ds.map(transform_record_grpo, remove_columns=ds.column_names)

    cast = ds.cast(GRPO_FEATURES)  # must not raise

    assert cast.column_names == ["prompt", "ground_truth"]
    assert cast[0]["prompt"][0]["task"] == "mol_gen_affinity"
    # A non-design task carries nulls in both optional fields.
    assert cast[1]["prompt"][0]["desired_properties"] is None
    assert cast[1]["prompt"][0]["protein"] is None


def test_float_molecular_weight_breaks_the_cast():
    """Documents a real constraint on anything producing GRPO data: `mw` must be
    an int. The released design parquets store it as a double, so they do not
    round-trip through this cast unchanged."""
    ds = Dataset.from_list([
        {
            "prompt": [
                {
                    "role": "user",
                    "content": "design",
                    "task": "mol_gen_affinity",
                    "protein": "MSEQ",
                    "desired_properties": {
                        "affinity": 7.0,
                        "fg": ["Amine"],
                        "fragment": None,
                        "mw": 200.5,  # non-integral
                    },
                }
            ],
            "ground_truth": "CCO",
        }
    ])

    with pytest.raises(Exception):
        ds.cast(GRPO_FEATURES)
