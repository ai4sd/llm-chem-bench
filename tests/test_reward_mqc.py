"""Multiple-choice reward (`lcb.modelling.reward_tasks`).

This stack is pure string handling and had no coverage, yet `mqc_reward`
catches every exception and returns 0.0 — so a systematic parsing bug would
read as "the model is bad at multiple choice" rather than failing. The tests
below therefore pin the parsers directly, then the assembled reward.
"""

import pytest

from lcb.modelling.reward_tasks import (
    _FORMAT_BONUS,
    _LENGTH_BONUS,
    _completion_text,
    _format_followed,
    _gold_letters,
    _last_boxed,
    _length_reward,
    _letters,
    _pred_letters,
    _set_f1,
    mqc_reward,
)


# --------------------------------------------------------------------------- #
#  Answer extraction
# --------------------------------------------------------------------------- #
def test_completion_text_takes_the_assistant_turn():
    """Conversational completions are scored on the last message."""
    assert _completion_text("plain string") == "plain string"
    assert (
        _completion_text([
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "the answer"},
        ])
        == "the answer"
    )


def test_last_boxed_handles_nesting_and_takes_the_last_one():
    assert _last_boxed(r"first \boxed{A} then \boxed{C}") == "C"
    # Nested braces must not truncate the match early.
    assert _last_boxed(r"\boxed{\text{B}}") == r"\text{B}"
    assert _last_boxed("no box here") == ""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("A", ["A"]),
        ("a", ["A"]),
        ("A, C", ["A", "C"]),
        ("A and C", ["A", "C"]),
        ("AC", ["A", "C"]),
        ("", []),
        ("none of these", []),
    ],
)
def test_letters_parses_the_answer_spellings(raw, expected):
    assert _letters(raw) == expected


def test_pred_letters_prefers_the_answer_tag_over_a_box():
    text = r"reasoning \boxed{B} ... [ANSWER]A, C[/ANSWER]"
    assert _pred_letters(text) == ["A", "C"]
    # Without tags it falls back to the last box.
    assert _pred_letters(r"\boxed{B}") == ["B"]


def test_gold_letters_parses_the_stringified_list_form():
    """Gold answers arrive as a repr of a list in the parquet files."""
    assert _gold_letters("['A']") == ["A"]
    assert _gold_letters("['A','C']") == ["A", "C"]
    assert _gold_letters(["A", "C"]) == ["A", "C"]
    assert _gold_letters("B") == ["B"]


# --------------------------------------------------------------------------- #
#  Scoring
# --------------------------------------------------------------------------- #
def test_set_f1_rewards_partial_overlap():
    assert _set_f1(["A"], ["A"]) == 1.0
    assert _set_f1(["A", "C"], ["A", "C"]) == 1.0
    assert _set_f1([], ["A"]) == 0.0
    assert _set_f1(["B"], ["A"]) == 0.0
    # Two predicted, one correct, gold has one -> precision .5, recall 1 -> F1 2/3.
    assert _set_f1(["A", "B"], ["A"]) == pytest.approx(2 / 3)


def test_format_followed_is_driven_by_what_the_prompt_asked_for():
    boxed_prompt = "Answer with \\boxed{} around the letter."
    tag_prompt = "Reply inside [ANSWER][/ANSWER] tags."

    assert _format_followed(r"\boxed{A}", boxed_prompt)
    assert not _format_followed("[ANSWER]A[/ANSWER]", boxed_prompt)
    assert _format_followed("[ANSWER]A[/ANSWER]", tag_prompt)
    assert not _format_followed(r"\boxed{A}", tag_prompt)
    # A prompt that requests no known format earns no bonus either way.
    assert not _format_followed(r"\boxed{A}", "Just answer the question.")


def test_length_reward_penalises_an_unterminated_completion():
    """Hitting the generation cap without EOS is the case this guards."""
    unterminated = _length_reward("long rambling text", [1] * 5000, eos_token_id=2)
    assert unterminated < 0


def test_length_reward_ramps_to_a_flat_bonus():
    short = _length_reward("x", [1, 2], eos_token_id=2)
    mid = _length_reward("x", [1] * 500 + [2], eos_token_id=2)
    at_floor = _length_reward("x", [1] * 999 + [2], eos_token_id=2)
    beyond = _length_reward("x", [1] * 3000 + [2], eos_token_id=2)

    assert 0 <= short < mid < at_floor
    assert at_floor == pytest.approx(_LENGTH_BONUS, rel=1e-2)
    # Flat past the floor: nothing extra for rambling on.
    assert beyond == pytest.approx(_LENGTH_BONUS)


def test_length_reward_falls_back_to_the_think_tag_without_ids():
    assert _length_reward("reasoning </think> answer", None, None) > 0
    assert _length_reward("no end tag", None, None) < 0


def test_mqc_reward_combines_correctness_format_and_length():
    prompt = [{"role": "user", "content": "Pick one. Use \\boxed{}."}]
    completion = r"thinking... \boxed{A}"
    ids = [1] * 999 + [2]

    rewards = mqc_reward(
        completions=[completion],
        ground_truth=["['A']"],
        prompts=[prompt],
        completion_ids=[ids],
        eos_token_id=2,
    )

    # Correct (F1 1.0) + format bonus + the full length bonus.
    assert rewards[0] == pytest.approx(1.0 + _FORMAT_BONUS + _LENGTH_BONUS, rel=1e-2)


def test_mqc_reward_wrong_answer_keeps_only_the_shaping_terms():
    prompt = [{"role": "user", "content": "Pick one. Use \\boxed{}."}]
    rewards = mqc_reward(
        completions=[r"\boxed{B}"],
        ground_truth=["['A']"],
        prompts=[prompt],
        completion_ids=[[1] * 999 + [2]],
        eos_token_id=2,
    )

    # No correctness credit, but the answer was well-formed and long enough.
    assert rewards[0] == pytest.approx(_FORMAT_BONUS + _LENGTH_BONUS, rel=1e-2)


def test_mqc_reward_tolerates_missing_prompts_and_ids():
    """TRL does not always pass every optional column."""
    rewards = mqc_reward(
        completions=[r"\boxed{A}", "nothing"],
        ground_truth=["['A']", "['B']"],
    )
    assert len(rewards) == 2
    assert rewards[0] > rewards[1]
