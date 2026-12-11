"""May a written paragraph be shown, or does it say something the prediction and the measured effects do not?

    check(paragraph, pred, effects) -> CheckResult(ok, problems); never raises

It fails closed: whatever cannot be attributed is a problem. The paragraph is read sentence by sentence:
- a sentence naming an input group (GROUP_KEYWORDS) needs one direction (raise or lower), one target (revenue or score) and
  no negation; each group in it must be among top(effects, target) on that side. Its only numbers are "×n" (revenue) or
  "±n points" (score). Each input has a size of its own, close to its effect, closing its item; items are joined by
  ", " or " and ", and nothing follows the last one;
- the other sentences hold the prediction: in order, the money figures are the p50, p10 and p90 of revenue and the other
  figures the p50, p10 and p90 of the score. They have no direction word, "×" or "point", and say "revenue" or "score"
  only beside a figure.

Problems start with "length:", "direction:", "target:", "negation:", "not reported:", "number:", "no input named:" 
"figures:", or are one "pred:" problem when the prediction itself is unusable.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from llm_movies.explain.effects import Effect, top
from llm_movies.explain.templates import LOWER_WORDS, RAISE_WORDS, TARGET_WORDS, word_count
from llm_movies.prompt.render import money

MIN_WORDS, MAX_WORDS = 60, 150  # looser than the template's 80 to 120
MAX_LOG_REVENUE = 700  # math.exp overflows a little above

GROUP_KEYWORDS: dict[str, tuple[str, ...]] = {
    "director": ("director", "directors", "directing"),
    "cast": ("cast", "actor", "actors", "actress", "actresses"),
    "writers": ("writer", "writers", "screenwriter", "screenwriters", "writing team", "screenplay", "script"),
    "production": ("production", "producer", "producers", "composer", "company", "companies", "studio", "studios"),
    "distributor": ("distributor", "distributors", "distribution"),
    "budget": ("budget", "spending"),
    "release_timing": ("release", "timing", "competition"),
    "genres_themes": ("genre", "genres", "theme", "themes"),
    "source_franchise": ("franchise", "source", "source material", "series", "sequel"),
    "rating_runtime": ("age rating", "certificate", "certification", "runtime", "running time", "length"),
    "language_countries": ("language", "languages", "country", "countries"),
    "text": ("synopsis", "tagline", "plot", "plot summary", "story summary"),
    "source_strength": ("source strength", "underlying property"),
}
_GROUP_OF = {word: group for group, words in GROUP_KEYWORDS.items() for word in words}


def _any_of(words: Iterable[str]) -> re.Pattern[str]:
    """Whole words or phrases, the longest tried first."""
    return re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, words), key=len, reverse=True)) + r")\b")


_KEYWORD = _any_of(_GROUP_OF)
_RAISE = _any_of((*RAISE_WORDS, "raise", "raises", "raising", "lift", "lifts", "lifting", "boost", "boosts", "boosting",
                  "increase", "increases", "increased", "increasing"))
_LOWER = _any_of((*LOWER_WORDS, "lower", "lowers", "lowering", "reduce", "reduces", "reducing", "trim", "trims", "trimming",
                  "decrease", "decreases", "decreased", "decreasing"))
_TARGETS = {target: _any_of(words) for target, words in TARGET_WORDS.items()}
_NEGATION = re.compile(r"\b(?:not|no|never|without|nothing|neither|nor|cannot|unable|hardly|barely|little|fail\w*)\b|n't\b")
_NUMBER_WORDS = re.compile(
    r"%|\w*fold\b|\b(?:twice|thrice|doubl\w*|tripl\w*|quadrupl\w*|half|halv\w*|quarters?|thirds?|tenths?|percent\w*|per cent|"
    r"zero|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|(?:thir|four|fif|six|seven|eigh|nine)teen|"
    r"(?:twen|thir|for|fif|six|seven|eigh|nine)ty|dozens?|hundreds?|thousands?|millions?|billions?)\b"
)

# the paragraph is lower-cased before any of these is applied
_END = r"(?![\w%]|[.,]\d)"  # nothing that would make the number a different one
_TIMES = re.compile(r"×(\d+(?:\.\d+)?)" + _END)
_POINTS = re.compile(r"(?<![\w.])([+\-−])(\d+(?:\.\d+)?) points\b")
_FIXED = re.compile(r"(?<![\d.])80% range\b|\bout of 10(?!\.?\d)")
_MONEY = re.compile(r"(?<![-+−×])\$(\d+(?:\.\d+)?)([kmb])?" + _END)
_BARE = re.compile(r"(?<![\w.,$+\-−×])\d+(?:\.\d+)?" + _END)
_POINT = re.compile(r"\bpoints?\b")
_SIZE_WORD = re.compile(r"\b(?:one|points?)\b")
# a sentence naming inputs reads "<opening> item, item and item." where an item ends with the size of the one input it names
_OPENER = re.compile(r"^(?:but |(?:here|meanwhile|also|however), )")
_NEXT_ITEM = re.compile(r"\)?(?:, | and )")
_SEPARATOR = re.compile(r"[,;:&—–]|\b(?:and|or|plus|with|but|as well as)\b")
_WITHIN_NAME = re.compile(r"(?: \w+)? and ")  # "the franchise and source material", "the release plan and timing"
_SCALE = {"": 1.0, "k": 1e3, "m": 1e6, "b": 1e9}


@dataclass(frozen=True)
class CheckResult:
    ok: bool
    problems: list[str]


def _mentions(sentence: str) -> list[tuple[int, str]]:
    """(position, group) of every input named in the sentence."""
    return [(m.start(), _GROUP_OF[m.group()]) for m in _KEYWORD.finditer(sentence)]


def _has_number(text: str) -> bool:
    """A digit, a numeric character such as "½", or a number word."""
    return any(c.isnumeric() for c in text) or _NUMBER_WORDS.search(text) is not None


def _amount(match: re.Match[str]) -> float:
    return float(match[1]) * _SCALE[match[2] or ""]


def _names_one_input(item: str) -> bool:
    """One input is named, and no separator could bring in a second thing for the item's size to cover."""
    names = list(_KEYWORD.finditer(item))
    if len({_GROUP_OF[m.group()] for m in names}) != 1:
        return False
    outside = f"{item[: names[0].start()]} | {item[names[-1].end() :]}"
    return not _SEPARATOR.search(outside) and all(_WITHIN_NAME.fullmatch(item[a.end() : b.start()]) for a, b in pairwise(names))


def _unsized(sentence: str, sizes: list[re.Match[str]]) -> bool:
    """Whether some input is named without a size of its own, or something is said beside the items."""
    opener = _OPENER.match(sentence)
    start = opener.end() if opener else 0
    for i, size in enumerate(sizes):
        if i:
            link = _NEXT_ITEM.match(sentence, start)
            if link is None:
                return True
            start = link.end()
        if not _names_one_input(sentence[start : size.start()]):
            return True
        start = size.end()
    return not sizes or sentence[start:] not in (").", ".")


def _group_sentence(sentence: str, mentions: list[tuple[int, str]], effects: list[Effect]) -> list[str]:
    up = _RAISE.search(sentence) is not None
    targets = [target for target, words in _TARGETS.items() if words.search(sentence)]
    problems = []
    if up == (_LOWER.search(sentence) is not None):
        problems.append(f"direction: needs either a raising or a lowering word: {sentence!r}")
    if len(targets) != 1:
        problems.append(f"target: needs either revenue or score: {sentence!r}")
    if _NEGATION.search(sentence):
        problems.append(f"negation: {sentence!r}")
    if problems:
        return problems

    target = targets[0]
    listed = {e.group: e for e in top(effects, target)[0 if up else 1]}
    side = "raising" if up else "lowering"
    problems = [f"not reported: {g} is not a {side} effect on {target}" for _, g in mentions if g not in listed]

    pattern = _TIMES if target == "revenue" else _POINTS
    sizes = list(pattern.finditer(sentence))
    if _unsized(sentence, sizes):
        problems.append(f"number: each input needs a size of its own, closing its item: {sentence!r}")
    for match in sizes:
        before = [group for start, group in mentions if start < match.start()]
        if not before:
            problems.append(f"number: {match[0]} comes before any input")
            continue
        effect = listed.get(before[-1])
        if effect is None:  # already reported
            continue
        if target == "revenue":
            n = float(match[1])
            true = (n > 1 if up else n < 1) and abs(n - effect.revenue_x) <= 0.15 * effect.revenue_x
        else:
            n = float(match[2]) * (1 if match[1] == "+" else -1)
            true = (n > 0 if up else n < 0) and abs(n - effect.score_delta) <= 0.1
        if not true:
            problems.append(f"number: {match[0]} is not the effect of {effect.group} on {target}")

    rest = pattern.sub(" ", sentence)
    if _has_number(rest) or "×" in rest or _SIZE_WORD.search(rest):  # "each one" is fine where no input is named
        problems.append(f"number: a number that cannot be checked in {sentence!r}")
    return problems


def _plain_sentence(sentence: str, amounts: list[float], scores: list[float]) -> list[str]:
    """A sentence naming no input: its figures are added to `amounts` and `scores`."""
    problems = []
    if _RAISE.search(sentence) or _LOWER.search(sentence) or "×" in sentence or _POINT.search(sentence):
        problems.append(f"no input named: {sentence!r}")
    rest = _FIXED.sub(" ", sentence)
    money_here = [_amount(m) for m in _MONEY.finditer(rest)]
    rest = _MONEY.sub(" ", rest)
    scores_here = [float(m) for m in _BARE.findall(rest)]
    if not money_here + scores_here and any(words.search(sentence) for words in _TARGETS.values()):
        problems.append(f"target: revenue or score without a prediction figure: {sentence!r}")
    amounts += money_here
    scores += scores_here
    if _has_number(_BARE.sub(" ", rest)):
        problems.append(f"number: a number that cannot be checked in {sentence!r}")
    return problems


def _figures(amounts: list[float], scores: list[float], pred: np.ndarray) -> list[str]:
    (low, revenue, high), (score_low, score, score_high) = pred.tolist()
    problems = []
    # against the printed amount, not exp(p): $1.49M is printed "$1M"
    want = [_amount(_MONEY.search(money(math.exp(p)).lower())) for p in (revenue, low, high)]
    if len(amounts) != 3 or any(abs(a - w) > 0.1 * w for a, w in zip(amounts, want, strict=True)):
        problems.append(f"figures: revenue should be {[money(w) for w in want]} (expected, low, high), found {amounts}")
    want = [score, score_low, score_high]
    if len(scores) != 3 or any(abs(s - w) > 0.1 for s, w in zip(scores, want, strict=True)):
        problems.append(f"figures: score should be {[round(w, 1) for w in want]} (expected, low, high), found {scores}")
    return problems


def check(paragraph: str, pred: np.ndarray, effects: list[Effect]) -> CheckResult:
    real = isinstance(pred, np.ndarray) and pred.dtype.kind in "iuf"
    if not real or pred.shape != (2, 3) or not np.isfinite(pred).all() or (np.abs(pred[0]) > MAX_LOG_REVENUE).any():
        return CheckResult(False, ["pred: not a finite (2, 3) prediction with a usable log revenue"])
    problems = []
    if not MIN_WORDS <= word_count(paragraph) <= MAX_WORDS:
        problems.append(f"length: {word_count(paragraph)} words, not {MIN_WORDS} to {MAX_WORDS}")
    text = " ".join(paragraph.replace("’", "'").lower().split())
    amounts: list[float] = []
    scores: list[float] = []
    for sentence in re.split(r"(?<=[.!?]) ", text):
        mentions = _mentions(sentence)
        problems += _group_sentence(sentence, mentions, effects) if mentions else _plain_sentence(sentence, amounts, scores)
    problems += _figures(amounts, scores, pred)
    return CheckResult(not problems, problems)
