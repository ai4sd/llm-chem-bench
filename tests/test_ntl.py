"""Number Token Loss wiring (`lcb.modelling.ntl`).

The loss itself lives in the external `ntloss` package; what is tested here is
this repo's part: that the factory selects the configured variant, that the
auxiliary term is only added when `ntl_weight > 0`, and that the returned triple
decomposes as `total == ce + ntl_weight * ntl`. Runs on CPU with a tiny
hand-made tokenizer and logits, no model download.
"""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ntloss")

from lcb.modelling.ntl import LOSS_FACTORY, nt_loss_func  # noqa: E402


def tiny_digit_tokenizer():
    """A real (but tiny) fast tokenizer over the ten digits, built offline.

    `ntloss` drives a HuggingFace tokenizer API (`add_tokens`, `get_vocab`,
    `len`), so a hand-rolled stub is not enough; this builds a WordLevel
    tokenizer in-process, the same way scripts/train_forward_proxy.py does, so
    nothing is downloaded.
    """
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {str(d): d for d in range(10)}
    vocab["[PAD]"] = 10
    vocab["[UNK]"] = 11
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]"
    )


def _ce_only(logits, labels, vocab_size, shift_labels=None, **kwargs):  # noqa: ARG001
    """Stand-in for `model.loss_function` (plain cross-entropy)."""
    target = shift_labels if shift_labels is not None else labels
    return torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), target.reshape(-1), ignore_index=-100
    )


def _outputs_and_labels(vocab_size: int, seed: int = 0):
    torch.manual_seed(seed)
    logits = torch.randn(1, 4, vocab_size)
    labels = torch.tensor([[1, 2, 3, 4]])
    return SimpleNamespace(logits=logits), labels


def test_loss_factory_exposes_the_configured_variants():
    """The config's `ntl_type` values must all resolve to a loss class."""
    assert set(LOSS_FACTORY) == {"ntl", "ntl-mse", "ntl-mae", "nl-ntl"}


def test_zero_weight_leaves_the_cross_entropy_untouched():
    tok = tiny_digit_tokenizer()
    outputs, labels = _outputs_and_labels(len(tok))

    total, ce, nt = nt_loss_func(
        outputs,
        labels,
        ntl_weight=0.0,
        ntl=None,
        model_loss_func=_ce_only,
        vocab_size=len(tok),
    )

    assert torch.isclose(total, ce)
    assert float(nt) == 0.0


def test_total_loss_is_ce_plus_weighted_number_token_loss():
    tok = tiny_digit_tokenizer()
    ntl = LOSS_FACTORY["ntl"](tokenizer=tok, reweigh=False)
    outputs, labels = _outputs_and_labels(len(tok))
    weight = 0.3

    total, ce, nt = nt_loss_func(
        outputs,
        labels,
        ntl_weight=weight,
        ntl=ntl,
        model_loss_func=_ce_only,
        vocab_size=len(tok),
    )

    # The decomposition is what the trainer logs as `ce` and `ntl`.
    assert torch.isclose(total, ce + weight * nt, atol=1e-6)
    assert float(nt) > 0.0, "a digit-only batch should carry a number-token penalty"
    assert not torch.isclose(total, ce), "the auxiliary term must change the loss"
