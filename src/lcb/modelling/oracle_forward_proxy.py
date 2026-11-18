from functools import partial
from pathlib import Path
from typing import Callable, List, Union

import torch
from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration

from lcb.modelling.reward_utils import proxy_forward_predict


def _assert_proxy_not_zero_sharded(model) -> None:
    for name, p in model.named_parameters():
        assert p.shape and p.numel() > 0 and not hasattr(p, "ds_tensor"), (
            f"T5 proxy param {name} got sharded by ZeRO-3 "
            f"(shape={tuple(p.shape)}, numel={p.numel()}). "
            "Check transformers._hf_deepspeed_config_weak_ref patch in create_forward_proxy."
        )


def create_forward_proxy(
    model_path: Union[str, Path],
    num_beams: int = 1,
    max_input_length: int = 256,
    max_target_length: int = 256,
    device: torch.device | None = None,
) -> Callable[[List[str]], List[str]]:
    """Load frozen T5 forward proxy; return batch predictor for retro reward.

    GRPO runs Granite 8B under DeepSpeed ZeRO-3. Without special handling,
    ``from_pretrained`` on a second model registers T5 weights with ZeRO and
    ``embed_tokens`` ends up 0-D/sharded (RuntimeError: 'weight' must be 2-D).

    Workaround: temporarily clear HuggingFace's active DeepSpeed config weakref
    so ``PreTrainedModel.from_pretrained`` does not enter ``zero.Init`` for T5.
    See https://github.com/huggingface/transformers/issues/28510 and
    https://github.com/huggingface/trl/issues/600.

    Note: uses private API ``transformers.integrations.deepspeed._hf_deepspeed_config_weak_ref``;
    may break on transformers upgrades — ``_assert_proxy_not_zero_sharded`` fails fast.
    """
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_path)

    saved_ref = None
    hf_ds = None
    try:
        from transformers.integrations import deepspeed as hf_ds

        saved_ref = getattr(hf_ds, "_hf_deepspeed_config_weak_ref", None)
        if saved_ref is not None:
            hf_ds._hf_deepspeed_config_weak_ref = None

        try:
            import deepspeed

            with deepspeed.zero.Init(enabled=False):
                model = T5ForConditionalGeneration.from_pretrained(model_path)
        except (ImportError, AttributeError):
            model = T5ForConditionalGeneration.from_pretrained(model_path)
    finally:
        if hf_ds is not None and saved_ref is not None:
            hf_ds._hf_deepspeed_config_weak_ref = saved_ref

    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    _assert_proxy_not_zero_sharded(model)

    if device is None:
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
        else:
            device = torch.device("cpu")
    model.to(device)

    return partial(
        proxy_forward_predict,
        model=model,
        tokenizer=tokenizer,
        num_beams=num_beams,
        max_input_length=max_input_length,
        max_target_length=max_target_length,
    )
