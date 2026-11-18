"""Shared dataset-preparation helpers (`data/utils.py`).

These scripts build the training corpora, so a silent bug here corrupts data
rather than crashing. The record builders and the prompt banks are covered in
test_data_templates.py; the per-script behaviour in test_data_prep_scripts.py.
"""

import pandas as pd

from data import utils


def test_random_split_is_deterministic_and_disjoint():
    df = pd.DataFrame({"i": range(100)})

    train_a, test_a, val_a = utils.random_split(df, seed=42)
    train_b, test_b, val_b = utils.random_split(df, seed=42)

    assert list(train_a["i"]) == list(train_b["i"])
    assert list(test_a["i"]) == list(test_b["i"])
    assert list(val_a["i"]) == list(val_b["i"])

    # Every row lands in exactly one split.
    everything = list(train_a["i"]) + list(test_a["i"]) + list(val_a["i"])
    assert sorted(everything) == list(range(100))
    assert len(set(everything)) == 100


def test_random_split_is_roughly_70_20_10():
    train, test, val = utils.random_split(pd.DataFrame({"i": range(100)}), seed=0)
    assert len(train) > len(test) > len(val)
    assert len(train) + len(test) + len(val) == 100


def test_canonicalise_smiles_returns_none_for_invalid():
    assert utils.canonicalise_smiles("C(C)O") == utils.canonicalise_smiles("CCO")
    assert utils.canonicalise_smiles("not-a-molecule") is None


def test_default_functional_group_smarts_all_compile():
    assert utils.DEFAULT_FUNC_GROUPS
    for name, patt in utils.DEFAULT_FUNC_GROUPS.items():
        assert patt is not None, name
