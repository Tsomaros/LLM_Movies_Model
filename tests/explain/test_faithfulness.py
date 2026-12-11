import math
import random

import numpy as np
import pytest
from random_sets import random_sets

from llm_movies.explain import faithfulness, templates
from llm_movies.explain.effects import Effect
from llm_movies.explain.faithfulness import GROUP_KEYWORDS, CheckResult, check
from llm_movies.explain.neutral import GROUPS
from llm_movies.explain.templates import GROUP_PHRASES, RAISE_WORDS, template_paragraph

PRED = np.array([[math.log(80e6), math.log(200e6), math.log(500e6)], [5.2, 6.5, 7.6]])
EFFECTS = [  # no "text" entry, so naming the synopsis is a mistake
    Effect("director", 2.0, 0.5),
    Effect("cast", 1.5, 0.3),
    Effect("budget", 0.5, -0.4),
    Effect("distributor", 0.8, -0.2),
]
GOOD = template_paragraph(PRED, EFFECTS, seed=1)


def changed(old: str, new: str) -> str:
    assert old in GOOD, f"{old!r} is not in: {GOOD}"
    return GOOD.replace(old, new, 1)


def assert_problem(paragraph: str, prefix: str, text: str = "") -> None:
    result = check(paragraph, PRED, EFFECTS)
    assert not result.ok
    assert any(p.startswith(prefix) and text in p for p in result.problems), result.problems


def test_the_unchanged_paragraph_passes():
    assert check(GOOD, PRED, EFFECTS) == CheckResult(True, [])


def test_templates_always_pass():
    seen = ""
    for seed in range(4):
        for i, (pred, effects) in enumerate(random_sets(seed=seed)):
            paragraph = template_paragraph(pred, effects, seed=seed * 1000 + i)
            result = check(paragraph, pred, effects)
            assert result.ok, (result.problems, paragraph, pred, effects)
            seen += paragraph
    assert all(phrase in seen for phrases in GROUP_PHRASES.values() for phrase in phrases)


def test_score_range_ending_at_ten_and_money_rounded_far_from_the_true_value_pass():
    pred = np.array([[math.log(1.49e6), math.log(1.49e6), math.log(1.49e6)], [9.0, 9.96, 10.0]])
    for seed in range(12):  # every opening
        paragraph = template_paragraph(pred, [], seed=seed)
        assert "$1M" in paragraph and "10.0 out of 10" in paragraph
        assert check(paragraph, pred, []) == CheckResult(True, [])


def test_flipped_verb_fails():
    sentence = next(s for s in GOOD.split(". ") if "×2.0" in s)
    verb = next(w for w in RAISE_WORDS if w in sentence)
    assert_problem(changed(sentence, sentence.replace(verb, "lowered")), "not reported:", "director")


def test_wrong_multiplier_fails():
    assert check(changed("×2.0", "×2.29"), PRED, EFFECTS).ok  # within 15%
    assert_problem(changed("×2.0", "×2.31"), "number:", "×2.31")
    assert_problem(changed("×2.0", "×1.0"), "number:", "×1.0")


def test_wrong_points_fail():
    assert check(changed("+0.5 points", "+0.59 points"), PRED, EFFECTS).ok
    assert_problem(changed("+0.5 points", "+0.61 points"), "number:", "+0.61 points")
    assert_problem(changed("+0.5 points", "−0.5 points"), "number:", "−0.5 points")
    assert check(changed("−0.4 points", "-0.4 points"), PRED, EFFECTS).ok  # ASCII minus


def test_number_on_the_wrong_side_fails_even_within_tolerance():
    effects = [Effect("director", 1.06, 0.05)]
    paragraph = template_paragraph(PRED, effects)
    assert check(paragraph, PRED, effects).ok
    for old, new in (("×1.1", "×0.99"), ("+0.1 points", "−0.01 points")):
        assert old in paragraph
        result = check(paragraph.replace(old, new), PRED, effects)
        assert any(p.startswith("number:") and new in p for p in result.problems), result.problems


def test_extra_group_fails():
    assert_problem(changed("(×2.0)", "(×2.0), the screenwriters"), "not reported:", "writers")


def test_dropped_field_mention_fails():
    assert_problem(changed("(×2.0)", "(×2.0), the synopsis"), "not reported:", "text")


def test_wrong_revenue_figure_fails():
    assert check(changed("$200M", "$220M"), PRED, EFFECTS).ok
    assert_problem(changed("$200M", "$221M"), "figures: revenue")
    assert_problem(changed("$80M", "$60M"), "figures: revenue")
    assert_problem(changed("$500M", "$600M"), "figures: revenue")
    assert_problem(changed("$200M", "a lot"), "figures: revenue")
    assert_problem(GOOD + " That is $200M.", "figures: revenue")


def test_wrong_score_figure_fails():
    assert_problem(changed("6.5", "6.8"), "figures: score")
    assert_problem(changed("7.6", "8.6"), "figures: score")
    assert_problem(GOOD + " Call it 6.5 overall.", "figures: score")


@pytest.mark.parametrize("old, new, prefix", [
    ("(×2.0)", "(1.8x)", "number:"),
    ("(×2.0)", "(×2.0x)", "number:"),
    ("(×2.0)", "(+0.5 points)", "number:"),
    ("(×2.0)", "(twice)", "number:"),
    ("(×2.0)", "(a half more)", "number:"),
    ("(×2.0)", "(tenfold)", "number:"),
    ("(×2.0)", "(½ more)", "number:"),
    ("(×2.0)", "(80% more)", "number:"),
    ("(×2.0)", "(×2,000)", "number:"),
    ("+0.5 points", "three-tenths of a point", "number:"),
    ("+0.5 points", "one point", "number:"),
    ("+0.5 points", "0.5 points", "number:"),
])
def test_checker_odd_numbers_fail(old, new, prefix):
    assert_problem(changed(old, new), prefix)


@pytest.mark.parametrize("sentence, prefix", [
    ("Revenue could be 80% more.", "number:"),
    ("Revenue could double.", "number:"),
    ("Revenue could be -200 dollars.", "number:"),
    ("The synopsis raised revenue.", "not reported:"),
    ("Revenue is raised by the marketing push (×2.0).", "no input named:"),
    ("That adds ×2.0.", "no input named:"),
    ("The buzz is worth +0.3 points.", "no input named:"),
    ("Marketing boosts it a lot.", "no input named:"),
    ("The director matters for revenue.", "direction:"),
    ("The director raised and lowered revenue.", "direction:"),
    ("The director boosts things.", "target:"),
    ("The director lifts revenue and the score.", "target:"),
    ("The director has not raised revenue.", "negation:"),
    ("The director hasn’t raised revenue.", "negation:"),
    ("Revenue, ×2.0, is raised by the director.", "number:"),
])
def test_checker_odd_sentences_fail(sentence, prefix):
    assert_problem(f"{GOOD} {sentence}", prefix)


def test_a_mention_without_a_number_and_other_verb_forms_pass():
    assert check(f"{GOOD} The director also boosts revenue. The budget trims the score.", PRED, EFFECTS).ok


@pytest.mark.parametrize("paragraph", ["", "Too short.", f"{GOOD} {GOOD}"])
def test_length_is_limited(paragraph):
    assert any(p.startswith("length:") for p in check(paragraph, PRED, EFFECTS).problems)


def test_checker_odd_shapes_fail_safely():
    for old, new in (("(×2.0)", "(1.8x)"), ("(×2.0)", "(80% more)"), ("+0.5 points", "three-tenths of a point"), ("(×2.0)", "(twice)")):
        assert_problem(changed(old, new), "number:")
    assert_problem(changed("(×2.0)", "(×2.0), the synopsis"), "not reported:", "text")

    rng = random.Random(0)
    pieces = [*"0123456789.,!?()+-−×$%½²' \n\x00KMBx", "the cast", "revenue", "score", "raised", "lowered", " points", "80% range",
              "out of 10", "not", "synopsis", "n’t", "١", "Ⅻ", "％"]
    sets = random_sets(50)
    for i in range(1500):
        pred, effects = sets[i % len(sets)]
        if i % 3:
            text = list(template_paragraph(pred, effects, seed=i))
            for _ in range(rng.randint(1, 8)):
                at = rng.randrange(len(text))
                text[at : at + rng.randint(0, 3)] = rng.choices(pieces, k=rng.randint(0, 2))
        else:
            text = rng.choices(pieces, k=rng.randint(0, 150))
        result = check("".join(text), pred, effects)
        assert result.ok == (not result.problems)
    assert not check("$" + "9" * 5000 + " ×" + "9" * 5000, PRED, EFFECTS).ok


def keyword_groups(text: str) -> set[str]:
    return {group for _, group in faithfulness._mentions(text.lower())}


def test_keywords_cover_every_group_without_overlap():
    assert set(GROUP_KEYWORDS) == set(GROUP_PHRASES) == set(GROUPS)
    words = [word for keywords in GROUP_KEYWORDS.values() for word in keywords]
    assert len(words) == len(set(words)) and all(word == word.lower() for word in words)
    for group, keywords in GROUP_KEYWORDS.items():
        for text in (*keywords, *GROUP_PHRASES[group]):
            assert keyword_groups(text) == {group}, text


def test_keywords_match_whole_words_longest_first():
    assert keyword_groups("the forecast broadcasts") == set()
    assert keyword_groups("the source strength") == {"source_strength"}
    assert keyword_groups("the source") == {"source_franchise"}


def test_fixed_sentences_name_no_input_direction_or_extra_number():
    starts = [start for options in templates._STARTS.values() for start in options]
    for sentence in (*templates.OPENINGS, *templates.CLOSINGS, *templates.CAVEATS, templates.NO_EFFECTS, templates.EFFECTS_NOTE, *starts):
        text = sentence.lower()
        assert keyword_groups(text) == set(), sentence
        assert not faithfulness._RAISE.search(text) and not faithfulness._LOWER.search(text), sentence
        assert not faithfulness._has_number(faithfulness._FIXED.sub(" ", text)), sentence
