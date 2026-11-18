"""pass@k aggregation (`lcb.evaluation.evaluators.reaction._pass_at_k_metrics`).

This is the function every reported accuracy goes through, so the tests below
pin its edge behaviour rather than just a happy path. The important one is the
`k <= n` filter: a `k` that no row has enough samples for is **omitted** from
the returned dict, and callers then do `metrics.get("pass@1", 0.0)` — which
turns "not measurable" into a real-looking 0.0 in `results.json`.
"""

import pytest

from lcb.evaluation.evaluators.reaction import _pass_at_k_metrics
from lcb.evaluation.smiles import pass_at_k


def test_single_sample_rows_give_plain_accuracy():
    # Three rows, one sample each, two correct.
    metrics = _pass_at_k_metrics(counts=[1, 1, 0], ns=[1, 1, 1], ks=(1,))
    assert metrics["pass@1"] == pytest.approx(2 / 3)


def test_k_larger_than_n_is_omitted_not_zero_filled():
    """The headline risk: an unmeasurable k is absent, and `.get(k, 0.0)` lies.

    With one sample per row, pass@5 cannot be estimated. The function omits the
    key entirely — so anything that defaults a missing key to 0.0 reports a
    0% accuracy that was never measured.
    """
    metrics = _pass_at_k_metrics(counts=[1, 1], ns=[1, 1], ks=(1, 5))

    assert "pass@1" in metrics
    assert "pass@5" not in metrics
    # The trap, made explicit:
    assert metrics.get("pass@5", 0.0) == 0.0
    assert metrics["pass@1"] == 1.0  # every row was in fact solved


def test_mixed_sample_counts_average_only_eligible_rows():
    # Row 0 has 4 samples (2 correct), row 1 has 1 sample (0 correct).
    metrics = _pass_at_k_metrics(counts=[2, 0], ns=[4, 1], ks=(1, 2))

    # pass@1 averages both rows; pass@2 only the row with n >= 2.
    assert metrics["pass@1"] == pytest.approx((pass_at_k(4, 2, 1) + 0.0) / 2)
    assert metrics["pass@2"] == pytest.approx(pass_at_k(4, 2, 2))


def test_empty_input_zero_fills_every_k():
    """With no rows at all the keys are present and zero (unlike the k>n case)."""
    metrics = _pass_at_k_metrics(counts=[], ns=[], ks=(1, 2, 5))
    assert metrics == {"pass@1": 0.0, "pass@2": 0.0, "pass@5": 0.0}


def test_prefix_names_the_metric_family():
    metrics = _pass_at_k_metrics([1], [1], ks=(1,), prefix="exact_match@")
    assert list(metrics) == ["exact_match@1"]


def test_with_ci_adds_a_bootstrap_interval_bracketing_the_mean():
    metrics = _pass_at_k_metrics(
        counts=[1, 0, 1, 0], ns=[1, 1, 1, 1], ks=(1,), with_ci=True
    )

    lo, hi = metrics["pass@1_ci95"]
    assert 0.0 <= lo <= metrics["pass@1"] <= hi <= 1.0


def test_pass_at_k_estimator_edges():
    assert pass_at_k(10, 0, 1) == 0.0
    assert pass_at_k(10, 10, 1) == 1.0
    # n - c < k means at least one correct sample is always drawn.
    assert pass_at_k(10, 5, 10) == 1.0
    # Monotone non-decreasing in k for fixed (n, c).
    vals = [pass_at_k(10, 3, k) for k in (1, 2, 5, 10)]
    assert vals == sorted(vals)
