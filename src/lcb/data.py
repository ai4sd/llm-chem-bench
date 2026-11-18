from pathlib import Path

import numpy as np
from datasets import (
    Dataset,
    DatasetDict,
    Features,
    Sequence,
    Value,
    concatenate_datasets,
    load_dataset,
)
from loguru import logger

from .args import NTLTrainingArguments

GRPO_FEATURES = Features({
    "prompt": [  # list-of-struct: note the [ ... ] wrapper
        {
            "role": Value("string"),
            "content": Value("string"),
            "task": Value("string"),
            "desired_properties": {
                "affinity": Value("float64"),
                "fg": Sequence(Value("string")),
                "fragment": Value("string"),
                "mw": Value("int64"),
            },
            "protein": Value("string"),
        }
    ],
    "ground_truth": Value("string"),
})


def transform_record_grpo(r):
    """Transform a conversational record into a GRPO-compatible prompt and ground truth structure."""
    messages = r["messages"]
    return {
        "prompt": [
            {
                "role": messages[0]["role"],
                "content": messages[0]["content"],
                "task": messages[0]["eval_func"],
                "desired_properties": r.get("desired_properties"),
                "protein": r.get("protein"),
            }
        ],
        "ground_truth": messages[1]["content"],
    }


def load_data(training_args: NTLTrainingArguments) -> DatasetDict:
    """Loads training data. Expects either folders and parquet files in training_args.data_path."""

    data_dir = Path(training_args.data_path)

    datasets = list()
    for entity in data_dir.glob("*"):
        if entity.is_dir():
            dataset = Dataset.load_from_disk(entity)
        elif entity.suffix == ".parquet":
            dataset = load_dataset("parquet", data_files=[str(entity)])
            dataset = dataset[list(dataset.keys())[0]]
        else:
            logger.warning(f"Could not load {entity}. Skipping")
            continue

        # Ensure all datasets are in the same format. If not -> Arrow complains about mismatching dtypes
        dataset = dataset.select_columns(["messages"])
        dataset = dataset.map(
            lambda row: {
                "message": [
                    {
                        "role": message["role"],
                        "content": message["content"],
                        "reasoning": message["reasoning"]
                        if "reasoning" in message and message["reasoning"]
                        else "",
                    }
                    for message in row["messages"]
                ]
            },
            remove_columns="messages",
            num_proc=training_args.dataset_num_proc,
        )

        # Subsample on individual dataset level: retain the distributions between datasets.
        # Specialised datasets are kept whole so we adapt on them without dilution.
        subsample = (
            1.0
            if entity.stem in training_args.specialised_datasets
            else training_args.train_subsample
        )
        n_samples = (
            int(subsample * len(dataset))
            if subsample <= 1.0
            else min(int(subsample), len(dataset))
        )
        if subsample > len(dataset):
            logger.warning(
                f"Tried to sample {subsample} items from dataset {entity.stem} of size {len(dataset)}."
            )

        selected_idx = np.random.choice(len(dataset), n_samples, replace=False)
        subsampled_dataset = dataset.select(selected_idx)

        datasets.append(subsampled_dataset.rename_column("message", "messages"))

    comb_dataset = concatenate_datasets(datasets)
    comb_dataset = comb_dataset.shuffle()

    return comb_dataset


def _apply_weight(dataset: Dataset, weight: float) -> Dataset:
    """Duplicate/subsample a dataset for one epoch by a float weight.

    weight=2.0 -> two full copies; 0.5 -> a random half; 2.5 -> two copies + a random 50%.
    weight<=0 drops the dataset.
    """
    if weight <= 0:
        return dataset.select([])
    full = int(weight)
    frac = weight - full
    parts = [dataset] * full
    if frac > 0:
        k = int(round(frac * len(dataset)))
        if k > 0:
            idx = np.random.choice(len(dataset), k, replace=False)
            parts.append(dataset.select(idx))
    return concatenate_datasets(parts) if parts else dataset.select([])


def load_data_grpo(training_args: NTLTrainingArguments) -> DatasetDict:
    """Loads training data. Expects either folders and parquet files in training_args.data_path."""

    data_dir = Path(training_args.data_path)
    weights = training_args.dataset_weights or {}
    seen_stems = set()

    datasets = list()
    for entity in data_dir.glob("*"):
        logger.debug(f"Loading GRPO dataset {entity}")
        if entity.is_dir():
            dataset = Dataset.load_from_disk(entity)
        elif entity.suffix == ".parquet":
            dataset = load_dataset("parquet", data_files=[str(entity)])
            dataset = dataset[list(dataset.keys())[0]]
        else:
            logger.warning(f"Could not load {entity}. Skipping")
            continue

        # Skip transform if data is cached and already in GRPO format
        if "prompt" in dataset.column_names and "ground_truth" in dataset.column_names:
            logger.info(f"Dataset {entity} already in GRPO format, skipping transform")
        else:
            dataset = dataset.map(
                transform_record_grpo, remove_columns=dataset.column_names
            )
        dataset = dataset.cast(GRPO_FEATURES)

        # Subsample on individual dataset level: retain the distributions between datasets
        subsample = training_args.train_subsample
        n_samples = (
            int(subsample * len(dataset))
            if subsample <= 1.0
            else min(int(subsample), len(dataset))
        )
        if subsample > len(dataset):
            logger.warning(
                f"Tried to sample {subsample} items from dataset {entity.stem} of size {len(dataset)}."
            )

        selected_idx = np.random.choice(len(dataset), n_samples, replace=False)
        subsampled_dataset = dataset.select(selected_idx)

        # Per-dataset duplication/weighting for a single epoch.
        seen_stems.add(entity.stem)
        weight = weights.get(entity.stem, 1.0)
        weighted_dataset = _apply_weight(subsampled_dataset, weight)
        logger.info(
            f"Dataset {entity.stem}: {len(subsampled_dataset)} rows x weight {weight} "
            f"-> {len(weighted_dataset)} rows"
        )

        datasets.append(weighted_dataset)

    unknown = set(weights) - seen_stems
    if unknown:
        logger.warning(
            f"dataset_weights has keys with no matching dataset stem (ignored): {sorted(unknown)}"
        )

    comb_dataset = concatenate_datasets(datasets)
    comb_dataset = comb_dataset.shuffle()

    return comb_dataset
