"""Per-task evaluators.

Each evaluator consumes an inference jsonl (original columns + ``inference``)
and returns a metrics dict.
"""

from .molecular_design import evaluate_molecular_design
from .multiple_choice import evaluate_multiple_choice
from .nmr import evaluate_nmr
from .reaction import evaluate_reaction_forward, evaluate_reaction_retro

__all__ = [
    "evaluate_nmr",
    "evaluate_reaction_forward",
    "evaluate_reaction_retro",
    "evaluate_molecular_design",
    "evaluate_multiple_choice",
]
