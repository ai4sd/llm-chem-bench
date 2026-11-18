import numpy as np
import pandas as pd

from lcb.evaluation.config import TaskType, detect_parquet_benchmark
from lcb.evaluation.data import (
    first_user_content,
    retro_desired_product,
    sanitize_messages,
    subsample,
)
from lcb.evaluation.smiles import canonicalize


def test_detect_by_columns_molecular_design():
    spec = detect_parquet_benchmark(
        "anything", ["messages", "desired_properties", "protein"]
    )
    assert spec is not None and spec.task_type is TaskType.MOLECULAR_DESIGN


def test_detect_by_filename():
    assert (
        detect_parquet_benchmark(
            "rxn_retro_benchmark", ["messages", "target"]
        ).task_type
        is TaskType.REACTION_RETRO
    )
    assert (
        detect_parquet_benchmark("rxn_fwd_benchmark", ["messages", "target"]).task_type
        is TaskType.REACTION_FORWARD
    )
    # The NMR patterns require a dataset tag (gym/alberts/astra) *and* "de novo";
    # a bare "nmr_13C_..." stem deliberately does not route anywhere.
    assert (
        detect_parquet_benchmark(
            "1H_13C_test_nmr_gym_de_novo", ["messages", "target"]
        ).name
        == "nmr_gym_1H_13C_de_novo"
    )
    assert (
        detect_parquet_benchmark(
            "13C_test_nmr_gym_de_novo", ["messages", "target"]
        ).name
        == "nmr_gym_13C_de_novo"
    )
    assert detect_parquet_benchmark("nmr_13C_benchmark", ["messages", "target"]) is None


def test_detect_unknown():
    assert detect_parquet_benchmark("mystery", ["messages", "target"]) is None


def test_sanitize_messages_strips_extra_keys():
    msgs = [{"content": "hi", "eval_func": "retro", "role": "user"}]
    assert sanitize_messages(msgs) == [{"role": "user", "content": "hi"}]


def test_sanitize_messages_numpy_array():
    msgs = np.array(
        [{"content": "hi", "eval_func": "retro", "role": "user"}], dtype=object
    )
    assert sanitize_messages(msgs) == [{"role": "user", "content": "hi"}]


def test_retro_desired_product():
    msgs = [
        {
            "content": "What reactants would you use to synthesize <smiles>O=[N+]([O-])c1cc(Cl)c(Br)c(Cl)c1</smiles>?",
            "eval_func": "retro",
            "role": "user",
        }
    ]
    assert retro_desired_product(msgs) == canonicalize(
        "O=[N+]([O-])c1cc(Cl)c(Br)c(Cl)c1"
    )


def test_first_user_content():
    msgs = [{"content": "question text", "role": "user"}]
    assert first_user_content(msgs) == "question text"


def test_subsample_preserves_attrs_and_caps():
    df = pd.DataFrame({"a": range(100)})
    df.attrs["spec"] = "sentinel"
    out = subsample(df, 10)
    assert len(out) == 10
    assert out.attrs["spec"] == "sentinel"
    # No cap when under the limit.
    assert len(subsample(df, None)) == 100
