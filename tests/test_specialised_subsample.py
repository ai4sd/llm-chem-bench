"""Check the main/specialised subsample bucketing in load_data."""

from types import SimpleNamespace

from datasets import Dataset

from lcb.data import load_data


def _make_dataset(tmp_path, name, n):
    """Write a tiny arrow dataset of n conversational rows under tmp_path/name."""
    rows = {
        "messages": [
            [
                {"role": "user", "content": f"q{i}"},
                {"role": "assistant", "content": f"a{i}"},
            ]
            for i in range(n)
        ]
    }
    Dataset.from_dict(rows).save_to_disk(str(tmp_path / name))


def test_specialised_kept_whole_main_downsampled(tmp_path):
    _make_dataset(tmp_path, "main", 100)
    _make_dataset(tmp_path, "special", 40)

    args = SimpleNamespace(
        data_path=str(tmp_path),
        train_subsample=0.1,
        specialised_datasets=["special"],
        dataset_num_proc=1,
    )

    combined = load_data(args)

    # 0.1 * 100 (main) + 40 (special kept whole) = 50
    assert len(combined) == 50


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        test_specialised_kept_whole_main_downsampled(Path(d))
    print("ok")
