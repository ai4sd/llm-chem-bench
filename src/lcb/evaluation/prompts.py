"""Per-model native prompt formats for baselines SFT'd on a rigid template.

Some baselines (ChemDFM-13B-v1.0) were instruction-tuned on one specific reaction
prompt format and collapse when fed the harness's generic ``<smiles>``-tagged
prompt plus an answer instruction. This module rewrites the outgoing prompt into
the model's own format at inference time. Only the message SENT to the model
changes; :func:`lcb.evaluation.inference.infer_benchmark` keeps saving the original
``messages``, so target/product extraction during evaluation is unaffected.

Confirmed on ChemDFM-13B-v1.0 forward prediction (scripts/confirm_chemdfm_fwd.py,
1k rows, same extraction both arms): generic prompt 6.1% acc / 75.6% valid ->
native prompt 24.0% acc / 96.8% valid. Matches the paper's format (arXiv:2401.14818
App. B.4 / Fig. 7b; 0-shot 49% on USPTO-MIT -- the residual gap here is the
Pistachio vs USPTO-MIT dataset shift, not the prompt).
"""

from __future__ import annotations

import re
from typing import Callable, Dict, Optional

from .config import TaskType

# Same tag the input SMILES are wrapped in throughout the benchmark prompts.
_SMILES_TAG_RE = re.compile(r"<smiles>(.*?)</smiles>", re.DOTALL)


def _smiles_in(user: str) -> str:
    """The reaction SMILES from the first ``<smiles>`` tag (whole prompt if none)."""
    m = _SMILES_TAG_RE.search(user)
    return m.group(1).strip() if m else user.strip()


# ---------------------------------------------------------------------------
# ChemDFM (arXiv:2401.14818, App. B.4 / Fig. 7b): plain reaction SMILES,
# '.'-separated, the missing substance written as '___'. No <smiles> tags.
# ---------------------------------------------------------------------------
_CHEMDFM_FRAME = (
    "You are an expert chemist. Here is an incomplete chemical reaction:\n"
    "{equation}\n"
    "The reaction is written as reactant1.reactant2...>>product, where the missing "
    '{missing} {is_are} represented by "___". Complete the missing part with the '
    "SMILES of the proper {missing}. Reply with only the SMILES string, no other text."
)


def _chemdfm_fwd(user: str) -> str:
    """Forward: reactants known, product is '___'."""
    return _CHEMDFM_FRAME.format(
        equation=f"{_smiles_in(user)}>>___", missing="product", is_are="is"
    )


def _chemdfm_retro(user: str) -> str:
    """Retro: product known, reactants are '___' (dot-separated on completion)."""
    return _CHEMDFM_FRAME.format(
        equation=f"___>>{_smiles_in(user)}", missing="reactants", is_are="are"
    )


# name -> {task_type -> builder(original_user_content) -> rewritten_user_content}
PROMPT_FORMATS: Dict[str, Dict[TaskType, Callable[[str], str]]] = {
    "chemdfm": {
        TaskType.REACTION_FORWARD: _chemdfm_fwd,
        TaskType.REACTION_RETRO: _chemdfm_retro,
    },
}

# Ordered (model-path substring regex, format name); first match wins. Matches
# ChemDFM-13B-v1.0 only -- v2.0-14B already scores well on the generic path, so
# native format is left off it (unvalidated). Add a line here to opt v2 in later.
_MODEL_PATTERNS = [
    (re.compile(r"chemdfm-13b-v1"), "chemdfm"),
]


def detect_prompt_format(model: str) -> Optional[Dict[TaskType, Callable[[str], str]]]:
    """The native task->builder map for ``model``, or ``None`` for the generic path."""
    ml = (model or "").lower()
    for pat, name in _MODEL_PATTERNS:
        if pat.search(ml):
            return PROMPT_FORMATS[name]
    return None
