"""Tests for the fo_case_fix component.

Run: uv run pytest
"""

import pytest

import spacy

import spacy_bragd  # noqa: F401  # registers the factories


pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def nlp():
    try:
        nlp = spacy.blank("fo")
        nlp.add_pipe("bragd_tagger")
        nlp.add_pipe("fo_case_fix")
        return nlp
    except Exception as e:
        pytest.skip(f"BRAGD model unavailable: {e}")


def get_case(nlp, sentence, target):
    doc = nlp(sentence)
    tokens = [t for t in doc if t.text == target]
    assert tokens, f"token '{target}' not found in: {sentence!r}"
    t = tokens[0]
    case = t.morph.get("Case")
    return (case[0] if case else None, t.tag_)


def check(nlp, desc, sentence, target, expected_case=None, expect_dat=False):
    case_val, tag = get_case(nlp, sentence, target)
    if expect_dat:
        assert case_val == "Dat", f"{desc}: expected Dat, got case={case_val}, tag={tag}"
        assert tag[3] == "D", f"{desc}: expected tag[3]=='D', got tag={tag}"
    elif expected_case:
        assert case_val == expected_case, (
            f"{desc}: expected {expected_case}, got case={case_val}, tag={tag}"
        )
    else:
        assert case_val != "Dat", f"{desc}: should NOT be Dat, got tag={tag}"


def test_override_compound(nlp):
    check(nlp, "kjálkabeini (compound) → Dat", "Hann sló hana á kjálkabeini.", "kjálkabeini", expect_dat=True)


def test_override_proper(nlp):
    check(nlp, "Jákupi (proper) → Dat", "Hann fór til Jákupi.", "Jákupi", expect_dat=True)


def test_known_dative(nlp):
    check(nlp, "sambandi (known dative) → Dat", "Hann er í sambandi.", "sambandi", expect_dat=True)


def test_known_dative_vegi(nlp):
    check(nlp, "vegi (known dative) → Dat", "Hann gekk eftir vegi.", "vegi", expect_dat=True)


def test_bare_stem_acc(nlp):
    check(nlp, "hús (bare-stem acc) → Acc", "Eg sæ hús.", "hús", expected_case="Acc")


def test_plural_i_not_overridden(nlp):
    check(nlp, "Beini (plural -i) → NOT Dat", "Beini eru stór.", "Beini")


@pytest.mark.parametrize(
    ("word", "sentence"),
    [
        ("arbeiði", "Hann fekk arbeiði."),
        ("gildi", "Tað er eitt gildi."),
        ("virksemi", "Tað er mikið virksemi."),
        ("høvi", "Hann fekk høvi."),
        ("loyvi", "Hann fekk loyvi."),
        ("samtykki", "Hann gav samtykki."),
    ],
)
def test_weak_neuter_i_not_overridden(nlp, word, sentence):
    check(nlp, f"{word} (weak neuter -i) → NOT Dat", sentence, word)
