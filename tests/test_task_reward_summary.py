"""Check per-task GRPO reward summarisation."""

from lcb.modelling.trainer import summarise_task_rewards


def test_rows_per_task_with_stats():
    per_task = {"retro": [0.0, 1.0], "mqc": [0.5], "empty": []}
    rows = summarise_task_rewards(step=7, timestamp=100, per_task=per_task)

    # empty task dropped; one row each for the others
    tasks = {r[2]: r for r in rows}
    assert set(tasks) == {"retro", "mqc"}

    step, ts, task, count, mean, std, mn, mx = tasks["retro"]
    assert (step, ts, count, mean, std, mn, mx) == (7, 100, 2, 0.5, 0.5, 0.0, 1.0)

    # single-sample task -> std 0
    assert tasks["mqc"][5] == 0.0


if __name__ == "__main__":
    test_rows_per_task_with_stats()
    print("ok")
