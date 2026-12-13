"""Answer extraction and logprob choice — the two places silent errors hide (E3/E4)."""

from __future__ import annotations

import pytest

from pega_bench.prompts import choose_from_scores, extract_letter

UNPARSEABLE = None


@pytest.mark.parametrize(
    "text,expected",
    [
        ("B", "B"),
        (" B ", "B"),
        ("(C)", "C"),
        ("B.", "B"),
        ("d", "D"),
        ("答案是 (B)", "B"),
        ("Answer: C", "C"),
        ("The answer is A.", "A"),
        ("(C) because inertia is conserved", "C"),
        ("I think the correct option is D", "D"),
        ("A. First option is right", "A"),
    ],
)
def test_extracts_unambiguous_letters(text, expected):
    assert extract_letter(text)[0] == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        None,
        "A and B are both plausible",
        "Between A and C",
        "I cannot answer this question.",
        "甲",  # Chinese option labels are not mapped: guessing would be worse
        "42",
    ],
)
def test_refuses_ambiguous_or_empty(text):
    letter, why = extract_letter(text)
    assert letter is UNPARSEABLE
    assert why in {"empty_response", "ambiguous", "no_option_letter"}


def test_two_distinct_letters_is_never_a_guess():
    assert extract_letter("(A) or (D)") == (None, "ambiguous")


def test_choose_from_scores_picks_argmax_and_reports_margin():
    letter, margin = choose_from_scores([0.1, 0.2, 0.6, 0.1])
    assert letter == "C"
    assert margin == pytest.approx(0.4)


def test_choose_from_scores_tie_resolves_to_lowest_letter():
    letter, margin = choose_from_scores([0.25, 0.25, 0.25, 0.25])
    assert letter == "A"
    assert margin == pytest.approx(0.0)


def test_choose_from_scores_rejects_wrong_arity():
    with pytest.raises(ValueError):
        choose_from_scores([1.0, 0.0])
