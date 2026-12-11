"""A plain English paragraph for a prediction and its effects, built from fixed sentences (the writer model learns from them).

    template_paragraph(pred, effects, seed=0) -> 80 to 120 words
    named_effects(pred, effects, seed=0)      -> the effects, with every size that paragraph leaves out set to none
    format_x(1.8) -> "×1.8", format_points(-0.2) -> "−0.2 points", word_count(text)

`pred` is the film's calibrated (2, 3): natural-log revenue and score, columns p10, p50, p90. Order of sentences: the
expected values with their 80% ranges; what raises and what lowers revenue, then the same for the score (a list with no
effect has no sentence), followed by EFFECTS_NOTE, or NO_EFFECTS alone when there is no effect at all; padding caveats; the
closing sentence.

For the faithfulness checker: a sentence that names a group has exactly one word of RAISE_WORDS or LOWER_WORDS and the
words of exactly one target in TARGET_WORDS, and each GROUP_PHRASES phrase in it is followed by " (number)". The fixed
sentences use no word of any phrase, so no phrase can be read into them.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable

import numpy as np

from llm_movies.explain.effects import Effect, top
from llm_movies.prompt.render import money

MIN_WORDS, MAX_WORDS = 80, 120

# no word is shared between two groups, with a direction or target word, or with a fixed sentence
GROUP_PHRASES: dict[str, list[str]] = {
    "director": ["the director's track record", "the choice of director"],
    "cast": ["the lead actors", "the main cast"],
    "writers": ["the screenwriters", "the writing team"],
    "production": ["the production backing", "the production lineup"],
    "distributor": ["the distributor", "the distribution partner"],
    "budget": ["the budget", "the spending level"],
    "release_timing": ["the release plan and timing", "the release strategy and timing"],
    "genres_themes": ["the genres and themes", "the mix of genre and theme"],
    "source_franchise": ["the franchise and source material", "the series and source background"],
    "rating_runtime": ["the age rating and length", "the certificate and runtime"],
    "language_countries": ["the language and countries of origin", "the countries and language"],
    "text": ["the synopsis and tagline", "the plot summary and tagline"],
    "source_strength": ["the fame of the underlying property", "the reputation of the underlying property"],
}
RAISE_WORDS = ("raised", "lifted", "boosted")
LOWER_WORDS = ("lowered", "reduced", "trimmed")
TARGET_WORDS = {"revenue": ("revenue",), "score": ("score",)}

OPENINGS = (
    ("This movie is expected to earn {revenue} in worldwide revenue (80% range {low} to {high}) and an audience score of "
     "{score} out of 10 (80% range {score_low} to {score_high})."),
    ("The expected worldwide revenue for this movie is {revenue}, with an 80% range of {low} to {high}, and the expected "
     "audience score is {score} out of 10, with an 80% range of {score_low} to {score_high}."),
    ("We expect worldwide revenue of about {revenue}, inside an 80% range of {low} to {high}, and an audience score of about "
     "{score} out of 10, inside an 80% range of {score_low} to {score_high}."),
)
# the first sentence of each list stands alone; the others refer back to the raising sentence of the same target
_STARTS = {
    ("revenue", "raise"): ("Revenue is", "Expected revenue is", "Here, revenue is"),
    ("revenue", "lower"): ("Revenue is", "But revenue is", "Meanwhile, revenue is"),
    ("score", "raise"): ("The score is", "The audience score is", "The expected score is"),
    ("score", "lower"): ("The score is", "But the score is", "Meanwhile, the score is"),
}
EFFECTS_NOTE = "Each effect stands on its own, so they do not add up."  # each is measured with the others unchanged
NO_EFFECTS = "No single input stands out as shifting either estimate by much."
CLOSINGS = (
    "Both ranges are wide because box office is hard to predict before a movie opens.",
    "The ranges stay wide, since box office is hard to call before a movie reaches theatres.",
    "These ranges are broad because ticket sales are hard to predict before a movie opens.",
)
CAVEATS = (
    "These figures are estimates and not promises, so treat each one as a guide rather than a certainty.",
    "Word of mouth, critics and sheer luck can still move the final results a long way.",
    "A surprise hit or a sharp flop is still possible, even when an estimate looks confident.",
    "Outcomes near the edges of each range are less common than outcomes near the middle, but they do happen.",
    "Only what is known beforehand goes into this view, and plenty can change after that.",
)


def word_count(text: str) -> int:
    return len(text.split())


def _decimals(value: float, close_enough: Callable[[float], bool]) -> str:
    """The value with as few decimals (at least one) as keeps it close enough."""
    for digits in range(1, 7):
        text = f"{value:.{digits}f}"
        if close_enough(float(text)):
            break
    return text


def format_x(x: float) -> str:
    """A revenue multiplier, within 15% of x and never printed as 0 or as 1 (no change)."""
    return "×" + _decimals(x, lambda v: v not in (0.0, 1.0) and abs(v - x) <= 0.15 * x)


def format_points(d: float) -> str:
    """A signed score change, within 0.1 of d and never printed as 0."""
    size = _decimals(abs(d), lambda v: v != 0.0 and abs(v - abs(d)) <= 0.1)
    return f"{'+' if d > 0 else '−'}{size} points"


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def template_paragraph(pred: np.ndarray, effects: list[Effect], seed: int = 0) -> str:
    return _compose(pred, effects, seed)[0]


def named_effects(pred: np.ndarray, effects: list[Effect], seed: int = 0) -> list[Effect]:
    """The effects as template_paragraph states them for this seed: a size it does not print (negligible, beyond the top
    three, or dropped for length) becomes revenue_x 1.0 or score_delta 0.0."""
    named = _compose(pred, effects, seed)[1]
    return [
        Effect(e.group, e.revenue_x if e.group in named["revenue"] else 1.0, e.score_delta if e.group in named["score"] else 0.0)
        for e in effects
    ]


def _compose(pred: np.ndarray, effects: list[Effect], seed: int) -> tuple[str, dict[str, set[str]]]:
    """(the paragraph, per target the groups it names)."""
    rng = random.Random(seed)
    (low, revenue, high), (score_low, score, score_high) = pred.tolist()
    opening = rng.choice(OPENINGS).format(
        revenue=money(math.exp(revenue)), low=money(math.exp(low)), high=money(math.exp(high)),
        score=f"{score:.1f}", score_low=f"{score_low:.1f}", score_high=f"{score_high:.1f}",
    )
    phrases = {group: rng.choice(options) for group, options in GROUP_PHRASES.items()}
    verbs = {"raise": rng.sample(RAISE_WORDS, 2), "lower": rng.sample(LOWER_WORDS, 2)}  # one per target

    lists: list[tuple[str, str, list[tuple[str, str]]]] = []  # per effect sentence: target, beginning, (group, item)
    for k, target in enumerate(("revenue", "score")):
        raising, lowering = top(effects, target)
        for direction, listed in (("raise", raising), ("lower", lowering)):
            if not listed:
                continue
            starts = _STARTS[target, direction]
            start = rng.choice(starts if direction == "raise" or raising else starts[:1])
            items = [
                (e.group, f"{phrases[e.group]} ({format_x(e.revenue_x) if target == 'revenue' else format_points(e.score_delta)})")
                for e in listed
            ]
            lists.append((target, f"{start} {verbs[direction][k]} by", items))
    closing = rng.choice(CLOSINGS)
    caveats = rng.sample(CAVEATS, len(CAVEATS))

    def text(padding: list[str]) -> str:
        sentences = (f"{beginning} {_join([item for _, item in items])}." for _, beginning, items in lists)
        middle = [*sentences, EFFECTS_NOTE] if lists else [NO_EFFECTS]
        return " ".join([opening, *middle, *padding, closing])

    # too long: drop third effects one at a time, then second ones, from the last sentence back
    for keep in (2, 1):
        for *_, items in reversed(lists):
            if len(items) > keep and word_count(text([])) > MAX_WORDS:
                items.pop()
    padding: list[str] = []
    while word_count(text(padding)) < MIN_WORDS:
        padding.append(caveats[len(padding)])
    named = {target: {group for t, _, items in lists if t == target for group, _ in items} for target in TARGET_WORDS}
    return text(padding), named
