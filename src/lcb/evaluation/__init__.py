"""Chemistry LLM evaluation harness.

Two phases:

1. ``infer``    -- run vLLM chat inference over the benchmark parquet files,
                   writing one ``inference_<benchmark>.jsonl`` per benchmark.
2. ``evaluate`` -- read those jsonl files and compute per-benchmark metrics.

See ``README.md`` for the full task list and usage.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
