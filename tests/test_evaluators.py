"""Evaluator tests that don't need vLLM/torch/lcb (use fakes)."""

import numpy as np
import pandas as pd

from lcb.evaluation.evaluators import reaction
from lcb.evaluation.evaluators.molecular_design import evaluate_molecular_design
from lcb.evaluation.evaluators.reaction import (
    evaluate_reaction_forward,
    evaluate_reaction_retro,
)
from lcb.evaluation.smiles import canonicalize


def test_reaction_forward_exact_match():
    df = pd.DataFrame({
        "inference": [
            "answer <smiles>OCC</smiles>",
            "<smiles>c1ccccc1</smiles>",
            "garbage",
        ],
        "target": ["CCO", "C1=CC=CC=C1", "CCO"],
    })
    metrics = evaluate_reaction_forward(df)
    assert metrics["accuracy"] == 2 / 3
    assert metrics["n_samples"] == 3


class _FakeForwardModel:
    """Reconstructs the product for any non-empty precursor set.

    Order-insensitive on purpose: a real forward model does not care about the
    ordering of dot-separated precursors, so the round-trip evaluator must not
    depend on it either.
    """

    def __init__(self, product_canon):
        self.product_canon = product_canon

    def predict(self, precursors):
        return [[self.product_canon] if p else [] for p in precursors]


def test_reaction_retro_round_trip(monkeypatch):
    product = "O=[N+]([O-])c1cc(Cl)c(Br)c(Cl)c1"
    product_canon = canonicalize(product)
    precursors = "CCO.CCBr"

    df = pd.DataFrame({
        "messages": [
            [
                {
                    "content": f"What reactants would you use to synthesize <smiles>{product}</smiles>?",
                    "role": "user",
                }
            ],
            [
                {
                    "content": f"What reactants would you use to synthesize <smiles>{product}</smiles>?",
                    "role": "user",
                }
            ],
        ],
        "inference": [f"<smiles>{precursors}</smiles>", "totally invalid ((("],
    })
    # Forward model reconstructs the product only for the valid precursors.
    fwd = _FakeForwardModel(product_canon)
    # Route diversity is a separate concern and needs the atom mapper; feed it
    # canned signatures so this test stays about the round-trip itself.
    monkeypatch.setattr(
        reaction, "_route_signatures_bulk", lambda pairs: ["sig"] * len(pairs)
    )
    metrics = evaluate_reaction_retro(df, fwd)

    assert metrics["round_trip_accuracy"] == 0.5  # one of two correct
    assert metrics["validity"] == 0.5
    # One correct precursor set on one solved row -> one distinct route.
    assert metrics["route_diversity"] == 1.0


def test_molecular_design_without_scorers():
    # Molecule that satisfies the structural gates; anthranilic-acid-like.
    desired = {
        "affinity": 4.0,
        "fg": np.array(["Carboxylic acid"], dtype=object),
        "fragment": "c1ccccc1",  # benzene ring substructure
        "mw": 137.0,  # anthranilic acid ~137
    }
    df = pd.DataFrame({
        "inference": ["<smiles>Nc1ccccc1C(=O)O</smiles>", "no smiles here"],
        "desired_properties": [desired, desired],
        "protein": ["MSEQ", "MSEQ"],
    })
    metrics = evaluate_molecular_design(df, scorers=None, mw_tol_da=30.0)

    assert metrics["validity"] == 0.5
    assert metrics["mw_match_rate"] == 0.5
    assert metrics["fg_match_rate"] == 0.5
    assert metrics["fragment_match_rate"] == 0.5
    # Without scorers, success ignores affinity/synth gates.
    assert metrics["success_rate"] == 0.5
    assert metrics["n_samples"] == 2


def test_completed_rows_drops_partial_trailing_line(tmp_path):
    from lcb.evaluation.inference import _completed_rows

    p = tmp_path / "inference_x.jsonl"
    p.write_text(
        '{"a": 1}\n{"a": 2}\n{"a": 3'
    )  # last line unterminated (killed mid-flush)
    assert _completed_rows(p) == 2
    # File is rewritten to only the complete rows, so resume appends cleanly.
    assert p.read_text() == '{"a": 1}\n{"a": 2}\n'
    assert _completed_rows(tmp_path / "missing.jsonl") == 0


class _FakeTopicQuestions:
    def __init__(self, tasks):
        self.tasks = list(tasks)


class _FakeRegistry:
    """Minimal stand-in for chembench TaskRegistry (dict of topic -> questions)."""

    def __init__(self, topics):
        self.topics = dict(topics)

    def get_all_topics(self):
        return list(self.topics)

    def get_topic(self, topic):
        return self.topics.get(topic)


def test_limit_chembench_registry_is_deterministic():
    from lcb.evaluation.evaluators.chembench import _limit_chembench_registry

    def make():
        return _FakeRegistry({
            "a": _FakeTopicQuestions(range(3)),
            "b": _FakeTopicQuestions(range(3)),
            "c": _FakeTopicQuestions(range(3)),
        })

    reg = make()
    _limit_chembench_registry(reg, 4)
    # 3 from "a", 1 from "b", "c" dropped entirely.
    assert list(reg.topics) == ["a", "b"]
    assert len(reg.topics["a"].tasks) == 3
    assert len(reg.topics["b"].tasks) == 1

    # Same cap -> same trimmed set (reproducible).
    reg2 = make()
    _limit_chembench_registry(reg2, 4)
    assert {t: len(q.tasks) for t, q in reg2.topics.items()} == {"a": 3, "b": 1}


def test_route_diversity_per_row_regroups_signatures(monkeypatch):
    """Per-row distinct-route counts come from regrouping flat signatures.

    The mapping itself is stubbed: what matters here is that each row's slice of
    the flat signature list is taken correctly and de-duplicated, so a reagent
    swap (same signature) collapses to one route while genuinely different
    disconnections count separately.
    """
    from lcb.evaluation.evaluators import reaction

    # Row 1 has three correct precursor sets, two of which share a signature;
    # row 2 has one; row 3 is unsolved.
    rows = [("P1", ["A", "A2", "B"]), ("P2", ["C"]), ("P3", [])]
    sigs = ["s1", "s1", "s2", "s3"]  # flat, in row order
    monkeypatch.setattr(reaction, "_route_signatures_bulk", lambda pairs: sigs)

    assert reaction._distinct_routes_per_row(rows) == [2, 1, 0]


def test_route_diversity_all_rows_unsolved_is_zero(monkeypatch):
    from lcb.evaluation.evaluators import reaction

    def _boom(pairs):  # must not be reached: there is nothing to map
        raise AssertionError("mapper called for an empty input")

    monkeypatch.setattr(reaction, "_route_signatures_bulk", _boom)
    assert reaction._distinct_routes_per_row([("P1", []), ("P2", [])]) == [0, 0]


def test_nmr_strips_stereochemistry():
    from lcb.evaluation.evaluators.nmr import evaluate_nmr

    # Prediction and target are the same skeleton but differ in stereo (@ vs @@
    # and E/Z). NMR must score these as correct; forward (stereo-aware) must not.
    df = pd.DataFrame({
        "messages": [
            [{"role": "user", "content": "A compound with formula C3H7NO2 ..."}],
            [{"role": "user", "content": "A compound with formula C2H2F2 ..."}],
        ],
        "inference": ["<smiles>C[C@H](N)C(=O)O</smiles>", "<smiles>F/C=C/F</smiles>"],
        "target": ["C[C@@H](N)C(=O)O", "F/C=C\\F"],
    })
    assert evaluate_nmr(df)["accuracy"] == 1.0
    assert evaluate_reaction_forward(df)["accuracy"] == 0.0
