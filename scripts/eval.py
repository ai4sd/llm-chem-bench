#!/usr/bin/env python
"""Entry point for the chemistry evaluation harness.

Exposes the harness click CLI (subcommands: infer / evaluate / run /
list-benchmarks). Use instead of ``python -m lcb.evaluation``, e.g.::

    python scripts/eval.py run --model /path/to/model \
        --data-dir data/ --output-dir results/
"""

from lcb.evaluation.__main__ import cli

if __name__ == "__main__":
    cli()
