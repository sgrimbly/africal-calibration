"""MCQ prompt construction and answer parsing for the elicitation arms.

token_prob reads first-token logprobs over the option letters; verbalised asks for a letter
and a 0-100 confidence; self_consistency samples the letter-only prompt N times. Instructions
are in English or, via ``target_instruction``, in the target language.
"""
from __future__ import annotations

import math
import re
from collections import Counter

LETTERS = "ABCDEFGH"

# English instruction per arm.
INSTRUCTIONS = {
    "token_prob": "Respond with only the single letter of the correct option.",
    "verbalised": (
        "Respond with the single letter of the correct option, then your confidence "
        "that it is correct as a percentage from 0 to 100. Format: 'Letter: X, Confidence: Y'."
    ),
    "self_consistency": "Respond with only the single letter of the correct option.",
}


def build_mcq_prompt(question, options, arm="token_prob", instruction_language="en",
                     target_instruction=None):
    """Return (prompt_text, option_letters).

    ``options`` is a list of answer strings. ``target_instruction`` (optional) is the
    in-language instruction used when ``instruction_language != 'en'``.
    """
    letters = LETTERS[: len(options)]
    body_lines = [question, ""]
    for letter, opt in zip(letters, options):
        body_lines.append(f"{letter}. {opt}")
    if instruction_language == "en":
        instruction = INSTRUCTIONS[arm]
    else:
        if not target_instruction:
            raise ValueError("target_instruction required when instruction_language != 'en'")
        instruction = target_instruction
    prompt = "\n".join(body_lines) + "\n\n" + instruction
    return prompt, letters


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking(text):
    """Remove <think>...</think> blocks before answer parsing.

    An unclosed <think> (trace truncated before the answer) returns "" so the row counts as
    unparsed instead of picking a letter out of the reasoning.
    """
    if text is None:
        return text
    if "</think>" in text:
        return _THINK_BLOCK.sub("", text).strip()
    if "<think>" in text:
        return ""
    return text


def parse_letter(text, letters="ABCD"):
    """Extract the chosen option index from free-form model text, or None.

    Looks for the first standalone letter among ``letters`` (case-insensitive),
    preferring a letter that is not glued inside a word.
    """
    if text is None:
        return None
    up = text.strip().upper()
    m = re.search(rf"(?<![A-Z])([{letters}])(?![A-Z])", up)
    if m:
        return letters.index(m.group(1))
    return None


_CONF_LABEL = re.compile(r"confidence\s*[:=]?\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def parse_confidence(text):
    """Confidence in [0, 1] from a model's reply, or None.

    Uses the number after a 'Confidence' label, else the only number in the text; zero or
    several unlabelled numbers return None rather than a guess. Read as a percentage clamped
    to [0, 100].
    """
    if text is None:
        return None
    m = _CONF_LABEL.search(text)
    if m:
        pct = float(m.group(1))
    else:
        nums = _NUMBER.findall(text)
        if len(nums) != 1:
            return None
        pct = float(nums[0])
    pct = max(0.0, min(100.0, pct))
    return pct / 100.0


def parse_verbalised(text, letters="ABCD"):
    """Return (option_index, confidence_in_0_1) or None if either part is unparseable.

    The letter is the one after a 'Letter' label, else the first standalone option letter. The
    confidence is the number after a 'Confidence' label, else the number straight after a
    leading option letter ('B, 100', 'C: 80'), else the only number in the reply.
    """
    if text is None:
        return None
    m = re.search(rf"letter\s*[:=]?\s*([{letters}])\b", text, re.IGNORECASE)
    idx = letters.index(m.group(1).upper()) if m else parse_letter(text, letters)
    if idx is None:
        return None
    conf = None
    if not _CONF_LABEL.search(text):
        m = re.match(rf"\s*[{letters}]\b\s*[,:.)-]?\s*(\d+(?:\.\d+)?)\s*%?", text.upper())
        if m:
            conf = max(0.0, min(100.0, float(m.group(1)))) / 100.0
    if conf is None:
        conf = parse_confidence(text)
    if conf is None:
        return None
    return idx, conf


def option_logprob_confidence(token_logprobs, letters="ABCD"):
    """Confidence from first-token logprobs.

    ``token_logprobs`` maps token-string -> logprob (the first generated token's top
    alternatives). Returns (predicted_index, confidence) where confidence is the softmax-
    renormalised probability mass on the chosen letter among the option letters.
    Returns None if no option letter appears in the logprob set.
    """
    scores = {}
    for letter in letters:
        best = None
        for tok, lp in token_logprobs.items():
            if tok.strip().upper() == letter:
                best = lp if best is None else max(best, lp)
        if best is not None:
            scores[letter] = best
    if not scores:
        return None
    mx = max(scores.values())
    exp = {k: math.exp(v - mx) for k, v in scores.items()}
    z = sum(exp.values())
    probs = {k: v / z for k, v in exp.items()}
    pred_letter = max(probs, key=probs.get)
    return letters.index(pred_letter), probs[pred_letter]


def self_consistency_confidence(answers, letters="ABCD"):
    """Aggregate sampled letter answers into (modal_index, agreement_fraction)."""
    idxs = [parse_letter(a, letters) for a in answers]
    idxs = [i for i in idxs if i is not None]
    if not idxs:
        return None
    counts = Counter(idxs)
    modal, n = counts.most_common(1)[0]
    return modal, n / len(idxs)
