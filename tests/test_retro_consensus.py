"""Retro consensus merge (`combine_retro_consensus`).

This produces the headline retrosynthesis number in the paper (the T5 +
Molecular Transformer consensus) and had no test. It reads the per-forward-model
`eval_rxn_retro__<tag>.jsonl` files written by `evaluate_reaction_retro`, so the
tests here write small jsonl files and assert the merge arithmetic.
"""

import json

import pytest

from lcb.evaluation.evaluators.reaction import combine_retro_consensus


def _write_eval(path, rows):
    """Write rows as a retro eval jsonl of the shape the merge expects."""
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return path


def _row(recovered, n=None, exact=None, copy=None, preds=None, distinct=None, c=None):
    n = len(recovered) if n is None else n
    row = {
        "n": n,
        "recovered": recovered,
        "exact": exact if exact is not None else [False] * len(recovered),
        "copy": copy if copy is not None else [False] * len(recovered),
        "pred_precursors": preds if preds is not None else ["CCO"] * len(recovered),
        "c": sum(bool(x) for x in recovered) if c is None else c,
    }
    if distinct is not None:
        row["distinct_routes"] = distinct
    return row


def test_strict_requires_every_model_any_requires_one(tmp_path):
    # Two rows, two samples each. Sample 0: both models recover. Sample 1: only t5.
    t5 = _write_eval(
        tmp_path / "eval_rxn_retro__t5.jsonl",
        [_row([True, True]), _row([True, True])],
    )
    mt = _write_eval(
        tmp_path / "eval_rxn_retro__mt.jsonl",
        [_row([True, False]), _row([True, False])],
    )

    m = combine_retro_consensus({"t5": t5, "mt": mt}, pass_at_ks=(1,))

    assert m["forward_models"] == ["t5", "mt"]
    assert m["n_samples"] == 2
    # Per-model round trips are pass@1 estimates, not "any hit" rates: t5
    # recovers 2/2 samples -> 1.0, mt recovers 1/2 -> 0.5.
    assert m["round_trip_t5"] == 1.0
    assert m["round_trip_mt"] == pytest.approx(0.5)
    # Strict: one of two samples per row is recovered by both -> pass@1 = 0.5.
    assert m["consensus_strict@1"] == pytest.approx(0.5)
    # Any: both samples qualify.
    assert m["consensus_any@1"] == pytest.approx(1.0)
    assert m["round_trip_consensus_strict"] == m["consensus_strict@1"]
    assert m["round_trip_consensus_any"] == m["consensus_any@1"]


def test_row_count_mismatch_is_rejected(tmp_path):
    """The files must come from one LLM inference run; a mismatch is fatal."""
    t5 = _write_eval(tmp_path / "eval_rxn_retro__t5.jsonl", [_row([True])])
    mt = _write_eval(
        tmp_path / "eval_rxn_retro__mt.jsonl", [_row([True]), _row([False])]
    )

    with pytest.raises(ValueError, match="row count"):
        combine_retro_consensus({"t5": t5, "mt": mt})


def test_short_recovered_list_silently_narrows_the_consensus(tmp_path):
    """A documented sharp edge: per-row sample counts are not validated.

    Row counts are checked, but if one model's `recovered` list is shorter than
    `n`, the missing samples are dropped from that model's vote instead of
    failing — so `consensus_strict` is computed over fewer models than the
    `forward_models` field advertises.
    """
    # n says 2 samples, but mt only reports 1.
    t5 = _write_eval(tmp_path / "eval_rxn_retro__t5.jsonl", [_row([True, True], n=2)])
    mt = _write_eval(tmp_path / "eval_rxn_retro__mt.jsonl", [_row([True], n=2)])

    m = combine_retro_consensus({"t5": t5, "mt": mt}, pass_at_ks=(1,))

    # Sample 1 is judged on t5 alone and still counts as strict consensus.
    assert m["consensus_strict@1"] == pytest.approx(1.0)


def test_exact_match_and_copy_rate_come_from_the_first_file(tmp_path):
    """Model-independent metrics are carried over, and copy_rate's denominator
    is the number of valid predictions, not the number of rows."""
    rows = [
        _row(
            [True, False],
            exact=[True, False],
            copy=[False, True],
            preds=["CCO", "CCC"],
        )
    ]
    t5 = _write_eval(tmp_path / "eval_rxn_retro__t5.jsonl", rows)
    mt = _write_eval(tmp_path / "eval_rxn_retro__mt.jsonl", rows)

    m = combine_retro_consensus({"t5": t5, "mt": mt}, pass_at_ks=(1,))

    # 1 of the row's 2 samples is an exact match -> pass@1 = 0.5.
    assert m["exact_match_accuracy"] == pytest.approx(0.5)
    assert m["copy_rate"] == pytest.approx(1 / 2)  # 1 copy over 2 valid predictions


def test_route_diversity_is_averaged_over_models_on_solved_rows(tmp_path):
    """Headline `route_diversity` is the mean of per-model means, over rows with
    at least one correct sample."""
    t5 = _write_eval(
        tmp_path / "eval_rxn_retro__t5.jsonl",
        [_row([True], distinct=2, c=1), _row([False], distinct=0, c=0)],
    )
    mt = _write_eval(
        tmp_path / "eval_rxn_retro__mt.jsonl",
        [_row([True], distinct=4, c=1), _row([False], distinct=0, c=0)],
    )

    m = combine_retro_consensus({"t5": t5, "mt": mt}, pass_at_ks=(1,))

    # Unsolved rows are excluded, so each model's mean is its single solved row.
    assert m["route_diversity_t5"] == pytest.approx(2.0)
    assert m["route_diversity_mt"] == pytest.approx(4.0)
    assert m["route_diversity"] == pytest.approx(3.0)


def test_single_model_consensus_equals_that_model(tmp_path):
    t5 = _write_eval(
        tmp_path / "eval_rxn_retro__t5.jsonl",
        [_row([True, False]), _row([False, False])],
    )

    m = combine_retro_consensus({"t5": t5}, pass_at_ks=(1,))

    assert m["consensus_strict@1"] == m["consensus_any@1"] == m["round_trip_t5"]


def test_sample_count_mismatch_is_warned_about(tmp_path, loguru_messages):
    """Differing per-row sample counts must at least be flagged.

    Row counts are validated and raise; per-row sample counts are not, and the
    shorter model's missing samples are silently dropped from the consensus, so
    the mismatch is reported as a warning naming the offending file and row.
    """
    t5 = _write_eval(tmp_path / "eval_rxn_retro__t5.jsonl", [_row([True, True], n=2)])
    mt = _write_eval(tmp_path / "eval_rxn_retro__mt.jsonl", [_row([True], n=1)])

    combine_retro_consensus({"t5": t5, "mt": mt}, pass_at_ks=(1,))

    warnings = "".join(loguru_messages)
    assert "different sample count" in warnings
    assert "fewer recovered flags" in warnings
    assert "mt" in warnings  # names the odd file out
