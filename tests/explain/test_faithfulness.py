import math
import random
from types import SimpleNamespace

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


def sentence_problems(sentence: str, effects: list[Effect]) -> list[str]:
    """The kinds of problem one sentence has by itself (a lone sentence is also too short and lacks the figures)."""
    problems = check(sentence, PRED, effects).problems
    return [p.split(":")[0] for p in problems if not p.startswith(("length:", "figures:"))]


def swapped(a: str, b: str) -> str:
    assert a in GOOD and b in GOOD
    return GOOD.replace(a, "@", 1).replace(b, a, 1).replace("@", b)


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
    assert check(changed("×2.0", "×1.71"), PRED, EFFECTS).ok  # 2.0 - 0.29, the limit is 0.30
    assert_problem(changed("×2.0", "×1.69"), "number:", "×1.69")
    assert_problem(changed("×2.0", "×2.31"), "number:", "×2.31")
    assert_problem(changed("×2.0", "×1.0"), "number:", "×1.0")


def test_wrong_points_fail():
    assert check(changed("+0.5 points", "+0.59 points"), PRED, EFFECTS).ok
    assert_problem(changed("+0.5 points", "+0.61 points"), "number:", "+0.61 points")
    assert check(changed("+0.5 points", "+0.41 points"), PRED, EFFECTS).ok
    assert_problem(changed("+0.5 points", "+0.39 points"), "number:", "+0.39 points")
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


@pytest.mark.parametrize("sentence, kinds", [
    # true values 0.95 and -0.05: each wrong number is within tolerance, but on the raising side or says "no change"
    ("The director lowered revenue (×0.99).", []),
    ("The director lowered revenue (×1.01).", ["number"]),
    ("The director lowered revenue (×1.0).", ["number"]),
    ("The director lowered the score (−0.01 points).", []),
    ("The director lowered the score (+0.01 points).", ["number"]),
    ("The director lowered the score (−0.0 points).", ["number"]),
])
def test_number_on_the_wrong_side_of_a_lowering_effect_fails(sentence, kinds):
    assert sentence_problems(sentence, [Effect("director", 0.95, -0.05)]) == kinds


@pytest.mark.parametrize("sentence, kinds", [
    # true values 1.96 and 0.46, which the template prints as ×2.0 and +0.5: limits are 1.96 ± 0.294 and 0.46 ± 0.1
    ("The director raised revenue (×2.25).", []),
    ("The director raised revenue (×2.27).", ["number"]),
    ("The director raised the score (+0.37 points).", []),
    ("The director raised the score (+0.58 points).", ["number"]),
])
def test_tolerance_is_against_the_true_effect_not_the_printed_one(sentence, kinds):
    assert sentence_problems(sentence, [Effect("director", 1.96, 0.46)]) == kinds


def test_each_number_belongs_to_the_group_named_before_it():
    swapped_numbers = "Revenue is raised by the director (×1.5) and the main cast (×2.0)."  # true: 2.0 and 1.5
    assert sentence_problems(swapped_numbers, EFFECTS) == ["number", "number"]


@pytest.mark.parametrize("sentence, kinds", [
    ("The main cast raised revenue (×1.5).", []),
    ("The main cast raised the score (+0.3 points).", ["not reported"]),
    ("The main cast lowered the score (−0.3 points).", []),
    ("The main cast lowered revenue (×0.7).", ["not reported"]),
])
def test_a_group_is_judged_on_the_sentence_target(sentence, kinds):
    assert sentence_problems(sentence, [Effect("cast", 1.5, -0.3)]) == kinds


@pytest.mark.parametrize("target", ["revenue", "the score"])
def test_only_the_top_three_effects_may_be_named(target):
    effects = [Effect("director", 4.0, 0.4), Effect("cast", 3.0, 0.3), Effect("writers", 2.0, 0.2),
               Effect("production", 1.5, 0.1)]
    third, fourth = ("×2.0", "×1.5") if target == "revenue" else ("+0.2 points", "+0.1 points")
    assert sentence_problems(f"The screenwriters raised {target} ({third}).", effects) == []
    assert sentence_problems(f"The production backing raised {target} ({fourth}).", effects) == ["not reported"]


@pytest.mark.parametrize("target", ["revenue", "the score"])
def test_a_negligible_effect_may_not_be_named(target):
    effects = [Effect("budget", 1.04, 0.019)]  # under the floors: ln 1.04 = 0.039 < 0.05 and 0.019 < 0.02
    number = "×1.04" if target == "revenue" else "+0.02 points"
    assert sentence_problems(f"The budget raised {target} ({number}).", effects) == ["not reported"]


@pytest.mark.parametrize("sentence", [
    "The director never raised revenue.",
    "No director raised revenue.",
    "Without the director, revenue is raised.",
    "Nothing about the director raised revenue.",
    "Neither director raised revenue.",
    "Nor has the director raised revenue.",
    "The director cannot have raised revenue.",
    "The director can't have raised revenue.",
])
def test_every_negation_word_fails(sentence):
    assert sentence_problems(sentence, EFFECTS) == ["negation"]


def test_a_multiplier_in_a_score_sentence_fails():
    assert sentence_problems("The director raised the score (×2.0).", EFFECTS) == ["number", "number"]


def test_a_points_figure_in_words_with_no_group_fails():
    assert not check(f"{GOOD} That adds 1 point to the score.", PRED, EFFECTS).ok  # the digit form is caught
    assert not check(f"{GOOD} That adds one point to the score.", PRED, EFFECTS).ok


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
    assert check(changed("$200M", "$180M"), PRED, EFFECTS).ok
    assert_problem(changed("$200M", "$179M"), "figures: revenue")
    assert_problem(changed("$200M", "-$200M"), "number:")


@pytest.mark.parametrize("a, b, prefix", [
    ("$200M", "$80M", "figures: revenue"),  # expected and low
    ("$80M", "$500M", "figures: revenue"),  # low and high
    ("6.5", "5.2", "figures: score"),
    ("5.2", "7.6", "figures: score"),
])
def test_figures_out_of_order_fail(a, b, prefix):
    assert_problem(swapped(a, b), prefix)


def test_wrong_score_figure_fails():
    assert_problem(changed("6.5", "6.8"), "figures: score")
    assert_problem(changed("7.6", "8.6"), "figures: score")
    assert_problem(GOOD + " Call it 6.5 overall.", "figures: score")
    assert check(changed("6.5", "6.59"), PRED, EFFECTS).ok  # within 0.1
    assert check(changed("6.5", "6.41"), PRED, EFFECTS).ok
    assert_problem(changed("6.5", "6.61"), "figures: score")
    assert_problem(changed("6.5", "6.39"), "figures: score")
    assert_problem(changed("6.5", "good"), "figures: score")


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
    ("(×2.0)", "(triple)", "number:"),
    ("(×2.0)", "(a quarter more)", "number:"),
    ("(×2.0)", "(three times)", "number:"),
    ("(×2.0)", "(dozens of times)", "number:"),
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
    ("Marketing trims it a lot.", "no input named:"),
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


def test_other_verb_forms_and_openers_pass():
    extra = ("The director also boosts revenue (×2.0). However, the budget trims the score (−0.4 points). "
             "But revenue is reduced by the budget (×0.5) and the distributor (×0.8).")
    assert check(f"{GOOD} {extra}", PRED, EFFECTS) == CheckResult(True, [])


@pytest.mark.parametrize("sentence, prefix", [
    ("That adds one point to the score.", "no input named:"),
    ("The director raised the score by a couple of points.", "number:"),
    ("The director raised the score by a full point.", "number:"),
    ("The director raised the score (+0.5 points) by one.", "number:"),
    ("Marketing pushes revenue up.", "target:"),
    ("It also hurts the score.", "target:"),
    ("The director and the marketing push raised revenue.", "number:"),
    ("Revenue is raised by the marketing push and the director (×2.0).", "number:"),
    ("The director (×2.0) and the marketing push raised revenue.", "number:"),
    ("The director raised revenue (×2.0) at the expense of audience ratings.", "number:"),
    ("The budget lowered the score (−0.4 points) but helped at the box office.", "number:"),
    ("The main cast raised revenue many times over.", "number:"),
    ("The director and the marketing push and the director raised revenue (×2.0).", "number:"),
    ("The director and the marketing push raised revenue (×2.0).", "number:"),
    ("Revenue is raised by the director and the main cast (×1.5).", "number:"),
    ("Revenue is raised by the director (×2.0), the marketing push and the main cast (×1.5).", "number:"),
    ("Revenue is raised by the director (×2.0) with the main cast (×1.5).", "number:"),
    ("The director failed to lift revenue (×2.0).", "negation:"),
    ("The director did little to boost revenue (×2.0).", "negation:"),
    ("The budget barely lowered revenue (×0.5).", "negation:"),
    ("The budget hardly lowered revenue (×0.5).", "negation:"),
    ("The director was unable to raise revenue (×2.0).", "negation:"),
    ("The director fails to lift revenue (×2.0).", "negation:"),
    ("The director is failing to lift revenue (×2.0).", "negation:"),
])
def test_wrong_sentences_fail(sentence, prefix):
    assert_problem(f"{GOOD} {sentence}", prefix)


@pytest.mark.parametrize("sentence", [
    "The director and the marketing push raised revenue.",
    "Revenue is raised by the marketing push and the director (×2.0).",
    "The director (×2.0) and the marketing push raised revenue.",
    "The director raised revenue (×2.0) at the expense of audience ratings.",
    "The budget lowered the score (−0.4 points) but helped at the box office.",
    "The main cast raised revenue many times over.",
    "The director and the marketing push and the director raised revenue (×2.0).",
    "The director and the marketing push raised revenue (×2.0).",
    "Revenue is raised by the director and the main cast (×1.5).",
    "Revenue is raised by the director (×2.0), the marketing push and the main cast (×1.5).",
    "Revenue is raised by the director (×2.0) with the main cast (×1.5).",
    # each separator alone could bring a second thing under the director's size
    *(f"Revenue is raised by the marketing push{sep}the director (×2.0)."
      for sep in (", ", "; ", ": ", " & ", " — ", " – ", " or ", " plus ", " with ", " but ", " as well as ")),
    "Marketing, the director raised revenue (×2.0).",  # not one of the openers
    "Revenue is raised by the director and cast (×1.5).",  # two inputs share the size, which is true of the second
    "The director and the marketing push and directing raised revenue (×2.0).",
    "Revenue is raised by the director (×2.0) alongside the marketing push, the main cast (×1.5).",
])
def test_an_input_without_its_own_size_is_reported_as_such(sentence):
    assert_problem(f"{GOOD} {sentence}", "number:", "size of its own")


@pytest.mark.parametrize("sentence", [
    # one input, its true size closing the sentence: only the word itself is wrong
    "The director gained a point to raise the score (+0.5 points).",
    "Only one director raised revenue (×2.0).",
])
def test_a_size_in_words_beside_a_true_size_fails(sentence):
    assert_problem(f"{GOOD} {sentence}", "number:", "cannot be checked")


def test_a_size_without_parentheses_may_close_the_sentence():
    assert check(f"{GOOD} The director raised revenue ×2.0.", PRED, EFFECTS) == CheckResult(True, [])


@pytest.mark.parametrize("pred", [
    np.full((2, 3), np.nan),
    np.array([[18.0, np.inf, 20.0], [5.2, 6.5, 7.6]]),
    np.array([[18.0, 19.0, 20.0], [5.2, -np.inf, 7.6]]),
    np.array([[18.0, 1000.0, 20.0], [5.2, 6.5, 7.6]]),
    np.array([[-1000.0, 19.0, 20.0], [5.2, 6.5, 7.6]]),
    np.array([[18.0, 19.0, 700.5], [5.2, 6.5, 7.6]]),  # just over the limit, in the p90
    np.array([[-700.5, 19.0, 20.0], [5.2, 6.5, 7.6]]),
    PRED.astype(bool),
    PRED.T,
    PRED.tolist(),
    None,
    SimpleNamespace(dtype=PRED.dtype, shape=PRED.shape),  # looks like an array and is not one
    PRED.astype(complex),
    PRED.astype(object),
    PRED.astype(str),
])
def test_an_unusable_prediction_fails_without_raising(pred):
    result = check(GOOD, pred, EFFECTS)
    assert not result.ok and result.problems[0].startswith("pred:")


@pytest.mark.parametrize("paragraph", ["", "Too short.", f"{GOOD} {GOOD}"])
def test_length_is_limited(paragraph):
    assert any(p.startswith("length:") for p in check(paragraph, PRED, EFFECTS).problems)


@pytest.mark.parametrize("words, allowed", [(59, False), (60, True), (150, True), (151, False)])
def test_length_limits_are_60_and_150_words(words, allowed):
    problems = check(" ".join(["indeed"] * words), PRED, EFFECTS).problems
    assert any(p.startswith("length:") for p in problems) is not allowed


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
        if i % 3 == 0:  # random pieces never hold the six figures, so they must not be shown
            assert not result.ok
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
    for word in ("synopsis", "tagline", "story summary"):  # the dropped field, in the brief's words
        assert keyword_groups(word) == {"text"}, word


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
