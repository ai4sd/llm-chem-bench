from lcb.evaluation.smiles import (
    canonicalize,
    canonicalize_multicomponent,
    clean_trace,
    exact_match_accuracy,
    extract_product_from_message,
    extract_smiles_from_tags,
    smi_detokenize,
    smi_tokenize,
)


def test_canonicalize_equivalent_forms():
    # Ethanol written two ways canonicalizes identically.
    assert canonicalize("OCC") == canonicalize("CCO")


def test_canonicalize_invalid():
    assert canonicalize("not_a_smiles") is None
    assert canonicalize("") is None
    assert canonicalize(None) is None


def test_canonicalize_multicomponent_drops_invalid():
    out = canonicalize_multicomponent("CCO.garbage(((.CC")
    parts = out.split(".")
    assert canonicalize("CCO") in parts
    assert canonicalize("CC") in parts
    assert len(parts) == 2


def test_canonicalize_multicomponent_too_long():
    assert canonicalize_multicomponent("C" * 600) == ""


def test_extract_smiles_from_tags_last_wins():
    text = "first <smiles>CCO</smiles> then <smiles>c1ccccc1</smiles>"
    assert extract_smiles_from_tags(text) == canonicalize("c1ccccc1")


def test_extract_smiles_from_tags_none():
    assert extract_smiles_from_tags("no tags here") is None
    assert extract_smiles_from_tags(None) is None


def test_extract_product_from_message():
    content = "What reactants would you use to synthesize <smiles>O=[N+]([O-])c1cc(Cl)c(Br)c(Cl)c1</smiles>?"
    assert extract_product_from_message(content) == canonicalize(
        "O=[N+]([O-])c1cc(Cl)c(Br)c(Cl)c1"
    )


def test_clean_trace_strips_reasoning_and_tags():
    trace = "let me think...</think> the answer is <smiles>CCO</smiles>"
    assert clean_trace(trace) == "CCO"


def test_clean_trace_answer_tokens():
    trace = "reasoning assistantfinal<|answer_start|>CCN<|answer_end|>"
    assert clean_trace(trace) == "CCN"


def test_clean_trace_plain():
    assert clean_trace("just text") == "just text"
    assert clean_trace(None) == ""


def test_smiles_tokenizer_roundtrip():
    smi = "O=[N+]([O-])c1cc(Cl)c(Br)c(Cl)c1"
    assert smi_detokenize(smi_tokenize(smi)) == smi
    # Bracket atoms and two-letter atoms stay as single tokens.
    tokens = smi_tokenize(smi).split(" ")
    assert "[N+]" in tokens
    assert "Cl" in tokens
    assert "Br" in tokens


def test_exact_match_accuracy():
    preds = ["OCC", "c1ccccc1", "bad"]
    targets = ["CCO", "C1=CC=CC=C1", "CCO"]
    assert exact_match_accuracy(preds, targets) == 2 / 3


def test_length_bound_is_the_same_everywhere():
    """One inclusive bound, one comparison, shared by eval and the rewards.

    The value used to be duplicated under two names in `evaluation.smiles` and
    compared with a mix of `>` and `>=`, so a 256-character SMILES was accepted
    by `canonicalize` but rejected by `canonicalize_multicomponent` and by the
    design reward's filter.
    """
    from lcb.evaluation.smiles import (
        MAX_SMILES_LEN,
        canonicalize,
        canonicalize_multicomponent,
        molecular_formula,
    )
    from lcb.modelling.reward_tasks import MAX_SMILES_LEN as REWARD_TASKS_BOUND
    from lcb.modelling.reward_utils import MAX_SMILES_LEN as REWARD_UTILS_BOUND
    from lcb.modelling.reward_utils import canonical

    assert MAX_SMILES_LEN == REWARD_UTILS_BOUND == REWARD_TASKS_BOUND

    at_bound = "C" * MAX_SMILES_LEN
    over_bound = "C" * (MAX_SMILES_LEN + 1)

    # Exactly at the bound: accepted by every path.
    assert canonicalize(at_bound) is not None
    assert canonical(at_bound) is not None
    assert canonicalize_multicomponent(at_bound) != ""
    assert molecular_formula(at_bound) is not None

    # One over: rejected by every path.
    assert canonicalize(over_bound) is None
    assert canonical(over_bound) is None
    assert canonicalize_multicomponent(over_bound) == ""
    assert molecular_formula(over_bound) is None
