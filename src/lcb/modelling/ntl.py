from functools import partial
from typing import Callable, Dict, Optional

import torch
import torch.nn.functional as F
from ntloss import NTLoss, NTLossDotProduct, NumberLevelLoss
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_outputs import CausalLMOutputWithPast

from lcb.args import NTLTrainingArguments

LOSS_FACTORY = {
    "ntl": NTLoss,
    "ntl-mse": partial(NTLossDotProduct, loss_function=F.mse_loss),
    "ntl-mae": partial(NTLossDotProduct, loss_function=F.l1_loss),
    "nl-ntl": NumberLevelLoss,
}


def initialise_loss_func(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    training_args: NTLTrainingArguments,
) -> Callable:
    """Initialises nt loss function."""
    # Initialise loss
    if training_args.ntl_weight > 0.0:
        ntl = LOSS_FACTORY[training_args.ntl_type](
            tokenizer=tokenizer, reweigh=training_args.use_logit_weight
        )
    else:
        ntl = None

    loss_func = partial(
        nt_loss_func,
        ntl=ntl,
        ntl_weight=training_args.ntl_weight,
        model_loss_func=model.loss_function,
        vocab_size=model.vocab_size,
    )

    return loss_func


def nt_loss_func(
    outputs: CausalLMOutputWithPast,
    labels: torch.Tensor,
    ntl_weight: Optional[bool] = None,
    ntl: Optional[NTLoss] = None,
    model_loss_func: Optional[Callable] = None,
    vocab_size: Optional[int] = None,
    **kwargs,
) -> Dict[str, torch.Tensor]:
    """
    Loss function that computes the standard loss of the model and optionally add the nt term.
    """

    labels = nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]
    ce_loss = model_loss_func(
        outputs.logits, labels, vocab_size, shift_labels=labels, **kwargs
    )

    nt_loss = torch.Tensor([0]).to(ce_loss.device)
    if ntl_weight > 0 and ntl:
        # shift labels
        nt_loss = ntl(outputs.logits, labels)

    total_loss = ce_loss + nt_loss * ntl_weight

    return (total_loss, ce_loss, nt_loss)
