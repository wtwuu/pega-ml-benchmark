"""Pinned prompt templates (SPEC §6). Any change must bump the prompt id."""

from __future__ import annotations

import re

PROMPT_IDS = ("zs_v1", "fs5_v1")

ZS_V1 = """The following is a multiple-choice question. Answer with the single letter of the correct option and nothing else.

Question: {question}

(A) {c0}
(B) {c1}
(C) {c2}
(D) {c3}

Answer:"""

FS5_V1 = """The following are multiple-choice questions about {subject}. Answer with the single letter of the correct option and nothing else.

{exemplars}

Question: {question}

(A) {c0}
(B) {c1}
(C) {c2}
(D) {c3}

Answer:"""

LETTERS = ("A", "B", "C", "D")


def render_zero_shot(question: str, choices) -> str:
    return ZS_V1.format(
        question=question,
        c0=choices[0],
        c1=choices[1],
        c2=choices[2],
        c3=choices[3],
    )


def render_five_shot(question: str, choices, subject: str, exemplars) -> str:
    """exemplars: list of dicts with question/choices/answer (from the dev split)."""
    blocks = []
    for ex in exemplars:
        blocks.append(
            "Question: {q}\n\n(A) {c0}\n(B) {c1}\n(C) {c2}\n(D) {c3}\n\nAnswer: {a}".format(
                q=ex["question"],
                c0=ex["choices"][0],
                c1=ex["choices"][1],
                c2=ex["choices"][2],
                c3=ex["choices"][3],
                a=LETTERS[ex["answer"]],
            )
        )
    return FS5_V1.format(
        subject=subject,
        exemplars="\n\n".join(blocks),
        question=question,
        c0=choices[0],
        c1=choices[1],
        c2=choices[2],
        c3=choices[3],
    )


def build_prompt(cfg_prompt: dict, item: dict, exemplars=None) -> str:
    pid = cfg_prompt.get("id", "zs_v1")
    if pid == "fs5_v1":
        if not exemplars:
            raise ValueError("fs5_v1 prompt requires exemplars from the dev split")
        return render_five_shot(
            item["question"], item["choices"], item["subject"], exemplars
        )
    return render_zero_shot(item["question"], item["choices"])


def choose_from_scores(scores: list[float]) -> tuple[str, float]:
    """Argmax over the four letters; ties resolve to the lowest letter (SPEC §6)."""
    if len(scores) != 4:
        raise ValueError(f"expected 4 scores, got {len(scores)}")
    order = sorted(range(4), key=lambda i: (-scores[i], i))
    margin = scores[order[0]] - scores[order[1]]
    return LETTERS[order[0]], margin


_ANSWER_PATTERN = re.compile(
    # the trailing guard stops "answer: Because ..." from matching the B of "Because"
    r"(?:answer|答案)\s*(?:is|是|:|：|\s)?\s*[\(\[]?\s*([ABCD])(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_STANDALONE = re.compile(r"(?<![A-Za-z0-9])([ABCD])(?![A-Za-z0-9])")


def extract_letter(text: str | None) -> tuple[str | None, str]:
    """Return (letter, why). Never guesses: ambiguity yields (None, 'ambiguous').

    Precedence (SPEC §7 / E3 / E4):
      1. whole response is a bare letter, optionally parenthesised/punctuated
      2. explicit "answer is X" / "答案是 X"
      3. exactly one distinct standalone letter in the text
    Two or more distinct letters => unparseable, because a wrong guess is worse
    than an honest failure.
    """
    if text is None:
        return None, "empty_response"
    stripped = text.strip()
    if not stripped:
        return None, "empty_response"

    direct = re.fullmatch(r"[\(\[]?\s*([ABCD])\s*[\)\]]?[\.\):]?", stripped, re.IGNORECASE)
    if direct:
        return direct.group(1).upper(), "bare"

    found = {m.group(1).upper() for m in _STANDALONE.finditer(stripped)}

    marked = list(_ANSWER_PATTERN.finditer(stripped))
    if marked:
        letters = {m.group(1).upper() for m in marked}
        # "Answer: B" is decisive only if no *other* distinct option is mentioned.
        if len(letters) == 1 and not (found - letters):
            return letters.pop(), "marked"
        if len(found | letters) > 1:
            return None, "ambiguous"
    if len(found) == 1:
        return found.pop(), "standalone"
    if len(found) > 1:
        return None, "ambiguous"
    return None, "no_option_letter"
