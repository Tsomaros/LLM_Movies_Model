import hashlib
import math
import random
import re

import numpy as np
import pytest
from random_sets import random_sets

from llm_movies.explain import templates
from llm_movies.explain.effects import Effect, top
from llm_movies.explain.neutral import GROUPS
from llm_movies.explain.templates import (
    CAVEATS,
    CLOSINGS,
    EFFECTS_NOTE,
    GROUP_PHRASES,
    LOWER_WORDS,
    NO_EFFECTS,
    OPENINGS,
    RAISE_WORDS,
    TARGET_WORDS,
    format_points,
    format_x,
    template_paragraph,
    word_count,
)
from llm_movies.prompt.render import money

SETS = random_sets()
TARGETS = ("revenue", "score")
JARGON = ("quantile", "pinball", "p10", "p50", "p90", "lora", "median", "percentile", "calibrat", "neutral", "adapter")


def sentences(paragraph: str) -> list[str]:
    return re.split(r"(?<=\.) ", paragraph)


def stems(text: str) -> set[str]:
    """Content words, roughly stemmed, so that "opens"/"opening" or "company"/"companies" style variants still meet."""
    out = set()
    for word in re.findall(r"[a-z]+(?:'s)?", text.lower()):
        word = word.removesuffix("'s")
        for suffix in ("ing", "ed", "es", "s"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                word = word[: -len(suffix)]
                break
        out.add(word.removesuffix("e"))
    return out - {"th", "and", "of", "or"}


PHRASE_STEMS = {group: set().union(*map(stems, phrases)) for group, phrases in GROUP_PHRASES.items()}


def words_in(sentence: str, words) -> bool:
    return any(re.search(rf"\b{w}\b", sentence.lower()) for w in words)


def mentions(paragraph: str) -> dict[tuple[str, str], list[tuple[str, str]]]:
    """(target, direction) -> [(group, the text in brackets after its phrase)] for every phrase in the paragraph."""
    found = {}
    for sentence in sentences(paragraph):
        hits = sorted(  # every occurrence, so a repeated phrase is seen
            (m.start(), group, p)
            for group, phrases in GROUP_PHRASES.items()
            for p in phrases
            for m in re.finditer(re.escape(p), sentence)
        )
        if not hits:
            continue
        targets = [t for t in TARGETS if words_in(sentence, TARGET_WORDS[t])]
        directions = [d for d, w in (("raise", RAISE_WORDS), ("lower", LOWER_WORDS)) if words_in(sentence, w)]
        assert len(targets) == 1 and len(directions) == 1, sentence
        assert len([w for w in re.findall(r"[a-z]+", sentence.lower()) if w in (*RAISE_WORDS, *LOWER_WORDS)]) == 1, sentence
        assert sentence.count("(") == len(hits), sentence  # no number without a phrase
        key = (targets[0], directions[0])
        assert key not in found, paragraph
        found[key] = []
        for start, group, phrase in hits:
            number = re.match(r" \(([^)]*)\)", sentence[start + len(phrase) :])
            assert number, sentence
            found[key].append((group, number[1]))
    return found


def expected(effects):
    out = {}
    for target in TARGETS:
        number = (lambda e: format_x(e.revenue_x)) if target == "revenue" else (lambda e: format_points(e.score_delta))
        for direction, listed in zip(("raise", "lower"), top(effects, target), strict=True):
            if listed:
                out[target, direction] = [(e.group, number(e)) for e in listed]
    return out


def check_length_and_periods(paragraph: str):
    assert 80 <= len(paragraph.split()) <= 120, (len(paragraph.split()), paragraph)  # not the module's own word_count
    assert paragraph.endswith(".")
    assert not re.search(r"(?<!\d)\.(?! |$)|\.(?!\d| |$)", paragraph), paragraph
    for sentence in sentences(paragraph):
        assert sentence[0].isupper(), paragraph


def test_word_count_counts_whitespace_tokens():
    assert word_count("Revenue  is raised\nby $1.2B (×1.8).") == 6
    # one kind of gap at a time: in the line above a double space and a newline cancel out for split(" ")
    assert word_count("is  raised") == 2
    assert word_count("raised\nby") == 2


def test_word_count_80_to_120():
    for seed, (pred, effects) in enumerate(SETS):
        check_length_and_periods(template_paragraph(pred, effects, seed))


def test_longest_phrases_still_fit(monkeypatch):
    longest = {g: [max(p, key=word_count)] for g, p in GROUP_PHRASES.items()}
    monkeypatch.setattr(templates, "GROUP_PHRASES", longest)
    by_length = sorted(GROUPS, key=lambda g: word_count(longest[g][0]), reverse=True)
    # both targets get three raising and three lowering effects among the longest phrases
    effects = [Effect(g, 2.0 if i % 2 else 0.5, 0.5 if i % 2 else -0.5) for i, g in enumerate(by_length[:6])]
    pred = SETS[0][0]
    for seed in range(50):
        paragraph = template_paragraph(pred, effects, seed)
        check_length_and_periods(paragraph)
        for key, listed in expected(effects).items():
            assert longest[listed[0][0]][0] in paragraph, key


def test_mentions_every_top_effect_with_number():
    for seed, (pred, effects) in enumerate(SETS):
        paragraph = template_paragraph(pred, effects, seed)
        found, want = mentions(paragraph), expected(effects)
        assert set(found) == set(want), paragraph
        assert (NO_EFFECTS in paragraph) == (not want), paragraph
        for key, listed in want.items():
            # a prefix of the top list (shortening drops from the end), so the first effect is always there
            assert found[key] and found[key] == listed[: len(found[key])], paragraph


@pytest.mark.parametrize("pick", [0, -1])  # the first and the last phrasing of every group
def test_effects_are_dropped_only_to_fit_thirds_first(monkeypatch, pick):
    # one phrasing per group, so the length of a dropped item is known
    pinned = {g: [p[pick]] for g, p in GROUP_PHRASES.items()}
    monkeypatch.setattr(templates, "GROUP_PHRASES", pinned)
    shortened, seconds = 0, 0
    for seed in range(2000):
        pred, effects = SETS[seed % len(SETS)]
        paragraph = template_paragraph(pred, effects, seed)
        found, want = mentions(paragraph), expected(effects)
        short = [k for k in want if len(found[k]) < len(want[k])]
        if not short:
            continue
        shortened += 1
        assert len(paragraph.split()) > 120 - 10, paragraph  # one more item (at most 10 words) would not fit
        assert not [c for c in CAVEATS if c in paragraph], paragraph
        last = [k for k in short if len(found[k]) == 1]  # the lists the last drop can have come from
        if last:
            seconds += 1
            assert all(len(found[k]) <= 2 for k in want), paragraph
        # putting the last dropped item back must break the limit; "a" -> "a and b" also adds the word "and"
        restored = []
        for k in last or short:
            group, number = want[k][len(found[k])]
            restored.append(len(f"{pinned[group][0]} ({number})".split()) + (len(found[k]) == 1))
        assert len(paragraph.split()) + max(restored) > 120, paragraph
    assert shortened and seconds  # both kinds of drop occur


def test_mentions_nothing_else():
    banned = set().union(*PHRASE_STEMS.values())
    for text in [*OPENINGS, *CLOSINGS, *CAVEATS, NO_EFFECTS, EFFECTS_NOTE]:
        assert not stems(re.sub(r"\{\w+\}", " ", text)) & banned, text
    for seed, (pred, effects) in enumerate(SETS):
        paragraph = template_paragraph(pred, effects, seed)
        listed = {(*key, group) for key, items in expected(effects).items() for group, _ in items}
        assert {(*key, group) for key, items in mentions(paragraph).items() for group, _ in items} <= listed
        # the opening, effect sentences, fixed sentences, then a closing: no other sentence
        parts = sentences(paragraph)
        assert parts[-1] in CLOSINGS, paragraph
        for part in parts[1:-1]:
            assert part in (NO_EFFECTS, EFFECTS_NOTE, *CAVEATS) or mentions(part), (part, paragraph)
        rest = paragraph
        for phrases in GROUP_PHRASES.values():
            for phrase in phrases:
                rest = rest.replace(phrase, " ")
        assert not stems(rest) & banned, (stems(rest) & banned, paragraph)


def test_no_phrase_word_hides_inside_a_fixed_sentence():
    banned = {w for ps in GROUP_PHRASES.values() for p in ps for w in re.findall(r"[a-z]+", p.lower())} - {"the", "and", "of", "s"}
    starts = [start for options in templates._STARTS.values() for start in options]
    for text in [*OPENINGS, *CLOSINGS, *CAVEATS, NO_EFFECTS, EFFECTS_NOTE, *starts, *RAISE_WORDS, *LOWER_WORDS]:
        plain = re.sub(r"\{\w+\}", " ", text).lower()
        assert not [word for word in banned if word in plain], text


def test_random_sets_cover_the_edge_cases():
    effects = [e for _, listed in SETS for e in listed]
    assert {0, 13} <= {len(listed) for _, listed in SETS}
    assert {math.exp(0.05), math.exp(-0.05)} <= {e.revenue_x for e in effects}
    assert {0.02, -0.02} <= {e.score_delta for e in effects}
    assert min(e.revenue_x for e in effects) < 0.05 and max(e.revenue_x for e in effects) > 10
    revenues = [math.exp(pred[0, 1]) for pred, _ in SETS]
    assert any(949e3 < r < 1e6 for r in revenues) and any(r > 1.19e9 for r in revenues)
    scores = [pred[1, 1] for pred, _ in SETS]
    assert min(scores) <= 0.1 and max(scores) >= 9.9
    assert any({e.group for part in top(listed, "revenue") for e in part} & {e.group for part in top(listed, "score") for e in part}
               for _, listed in SETS)


def test_fixed_sentences_carry_no_target_with_a_direction():
    for text in [*CLOSINGS, *CAVEATS, NO_EFFECTS, EFFECTS_NOTE, *OPENINGS]:
        assert not words_in(text, (*RAISE_WORDS, *LOWER_WORDS)), text
    for text in [*CLOSINGS, *CAVEATS, NO_EFFECTS, EFFECTS_NOTE]:
        assert not words_in(text, [w for words in TARGET_WORDS.values() for w in words]), text
    assert len(set(CAVEATS)) == len(CAVEATS)
    assert not set(RAISE_WORDS) & set(LOWER_WORDS)


def test_group_phrases_cannot_be_confused():
    assert set(GROUP_PHRASES) == set(GROUPS)
    reserved = stems(" ".join([*RAISE_WORDS, *LOWER_WORDS, *(w for words in TARGET_WORDS.values() for w in words)]))
    for group, phrases in GROUP_PHRASES.items():
        assert 2 <= len(phrases) <= 3
        assert not PHRASE_STEMS[group] & reserved, group
        for other, theirs in GROUP_PHRASES.items():
            if other != group:
                assert not PHRASE_STEMS[group] & PHRASE_STEMS[other], (group, other)
                assert not any(a in b for a in phrases for b in theirs), (group, other)


def test_no_group_word_begins_another_groups_word():
    words = {g: set(re.findall(r"[a-z]+", " ".join(ps).lower())) - {"the", "and", "of", "s"} for g, ps in GROUP_PHRASES.items()}
    for group, mine in words.items():
        for other, theirs in words.items():
            if other != group:
                assert not [(a, b) for a in mine for b in theirs if b.startswith(a)], (group, other)


def test_effects_note_follows_the_effect_sentences_and_only_them():
    assert EFFECTS_NOTE == "Each effect stands on its own, so they do not add up."
    for seed, (pred, effects) in enumerate(SETS):
        paragraph = template_paragraph(pred, effects, seed)
        parts = sentences(paragraph)
        effect_at = [i for i, part in enumerate(parts) if mentions(part)]
        assert parts.count(EFFECTS_NOTE) == bool(effect_at), paragraph
        if effect_at:
            assert parts.index(EFFECTS_NOTE) == effect_at[-1] + 1, paragraph


def test_longest_wording_with_one_effect_per_list_fits(monkeypatch):
    def longest(options):
        return [max(options, key=lambda text: len(text.split()))]

    phrases = {g: longest(p) for g, p in GROUP_PHRASES.items()}
    monkeypatch.setattr(templates, "GROUP_PHRASES", phrases)
    monkeypatch.setattr(templates, "OPENINGS", longest(OPENINGS))
    monkeypatch.setattr(templates, "CLOSINGS", longest(CLOSINGS))
    monkeypatch.setattr(templates, "_STARTS", {key: longest(starts) for key, starts in templates._STARTS.items()})
    # four different groups with the longest phrases, one per list
    a, b, c, d = sorted(GROUPS, key=lambda g: len(phrases[g][0].split()), reverse=True)[:4]
    effects = [Effect(a, 2.0, 0.0), Effect(b, 0.5, 0.0), Effect(c, 1.0, 0.5), Effect(d, 1.0, -0.5)]
    for seed in range(20):
        paragraph = template_paragraph(SETS[0][0], effects, seed)
        check_length_and_periods(paragraph)
        assert len(mentions(paragraph)) == 4 and EFFECTS_NOTE in paragraph


def test_seed_deterministic():
    pred, effects = SETS[4]
    state = random.getstate()
    first = template_paragraph(pred, effects, 3)
    assert random.getstate() == state
    random.seed(12345)
    assert template_paragraph(pred, effects, 3) == first
    random.setstate(state)
    # nor does numpy's global generator play a part
    np_state = np.random.get_state()
    np.random.seed(999)
    before = np.random.get_state()[1].copy(), np.random.get_state()[2]
    assert template_paragraph(pred, effects, 3) == first
    assert np.array_equal(np.random.get_state()[1], before[0]) and np.random.get_state()[2] == before[1]
    np.random.set_state(np_state)
    paragraphs = [template_paragraph(pred, effects, seed) for seed in range(20)]
    assert len(set(paragraphs)) >= 18
    assert len({sentences(p)[0] for p in paragraphs}) >= 3
    assert len({sentences(p)[-1] for p in paragraphs}) >= 3


def test_seed_picks_phrasings_and_verbs():
    effects = [Effect("director", 2.0, 0.5), Effect("cast", 0.5, -0.5)]
    text = " ".join(template_paragraph(SETS[0][0], effects, seed) for seed in range(100))
    for wording in (*GROUP_PHRASES["director"], *GROUP_PHRASES["cast"], *RAISE_WORDS, *LOWER_WORDS):
        assert wording in text, wording


def test_a_lone_lowering_sentence_does_not_refer_back():
    effects = [Effect("director", 0.5, -0.5)]
    for seed in range(100):
        paragraph = template_paragraph(SETS[0][0], effects, seed)
        for sentence in sentences(paragraph):
            assert not sentence.startswith(("On the other hand", "Meanwhile", "But")), sentence
        # no connective of any kind: both effect sentences open on their own subject
        found = [part for part in sentences(paragraph) if mentions(part)]
        assert len(found) == 2, paragraph
        assert found[0].startswith("Revenue is ") and found[1].startswith("The score is "), paragraph


def test_closings_say_why_the_ranges_are_wide():
    for text in CLOSINGS:
        assert re.search(r"ranges (are|stay) (wide|broad)", text), text
        assert re.search(r"hard to (predict|call) before", text), text


def test_opening_states_the_prediction():
    pred = np.array([[math.log(210e6), math.log(480e6), math.log(1.1e9)], [5.94, 6.8, 7.46]])
    for seed in range(20):
        opening = sentences(template_paragraph(pred, [], seed))[0]
        for text in (money(480e6), money(210e6), money(1.1e9), "6.8", "5.9", "7.5", "80%"):
            assert text in opening
        # each number in its place: expected, then low and high, for revenue and then the score (to one decimal)
        assert re.findall(r"\$[\d.]+[KMB]?|\d+\.\d+", opening) == ["$480M", "$210M", "$1.1B", "6.8", "5.9", "7.5"]
        assert "$210M to $1.1B" in opening and "5.9 to 7.5" in opening and "6.8 out of 10" in opening
        assert words_in(opening, TARGET_WORDS["revenue"]) and words_in(opening, TARGET_WORDS["score"])


def test_no_effects_still_valid_paragraph():
    quiet = [Effect("director", 1.0, 0.0), Effect("budget", 1.04, -0.019)]
    for seed, (pred, _) in enumerate(SETS[:50]):
        for effects in ([], quiet):
            paragraph = template_paragraph(pred, effects, seed)
            check_length_and_periods(paragraph)
            assert NO_EFFECTS in paragraph
            assert EFFECTS_NOTE not in paragraph  # negligible effects get no sentence, so there is nothing to add up
            assert mentions(paragraph) == {}
            assert len(set(sentences(paragraph))) == len(sentences(paragraph))


def test_no_model_jargon():
    texts = [template_paragraph(pred, effects, seed) for seed, (pred, effects) in enumerate(SETS)]
    texts += [*OPENINGS, *CLOSINGS, *CAVEATS, NO_EFFECTS, EFFECTS_NOTE, *(p for phrases in GROUP_PHRASES.values() for p in phrases)]
    for text in texts:
        assert not [word for word in JARGON if word in text.lower()], text


@pytest.mark.parametrize(
    ("got", "want"),
    [
        (format_x(1.8), "×1.8"),
        (format_x(0.6), "×0.6"),
        (format_x(0.951), "×0.95"),
        (format_x(0.04), "×0.04"),
        (format_points(0.3), "+0.3 points"),
        (format_points(-0.2), "−0.2 points"),
        (format_points(-0.02), "−0.02 points"),
    ],
)
def test_formats(got, want):
    assert got == want


def test_format_x_is_close_and_never_looks_like_no_change():
    values = [x for x in np.geomspace(1e-4, 1e3, 40001) if abs(math.log(x)) >= 0.05]
    for x in [*values, math.exp(0.05), math.exp(-0.05)]:
        text = format_x(x)
        assert re.fullmatch(r"×\d+\.\d+", text), text
        printed = float(text[1:])
        assert abs(printed - x) <= 0.15 * x, (x, text)
        assert printed not in (0.0, 1.0) and (printed > 1) == (x > 1), (x, text)


def test_format_points_is_close_and_never_zero():
    values = [d for d in np.linspace(-10, 10, 40001) if abs(d) >= 0.02]
    for d in [*values, 0.02, -0.02]:
        text = format_points(d)
        match = re.fullmatch(r"([+−])(\d+\.\d+) points", text)
        assert match, text
        printed = float(match[2])
        assert printed != 0.0 and abs(printed - abs(d)) <= 0.1, (d, text)
        assert (match[1] == "+") == (d > 0), (d, text)


def test_paragraphs_are_byte_identical_to_the_recorded_ones():
    # the hash was recorded before named_effects was factored out; the writer data and the fallback must not shift
    text = "".join(template_paragraph(p, e, seed=s) + "\n" for i, (p, e) in enumerate(SETS) for s in (0, i))
    assert hashlib.sha256(text.encode()).hexdigest() == "9bc513b4b686df26ccce9692c6de36edbb5aadf687cbf49dbc5477b4ba07e9cf"
