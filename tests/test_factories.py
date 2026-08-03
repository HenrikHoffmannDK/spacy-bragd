"""Unit tests: factory registration via entry points (no model required)."""

import pytest

import spacy_bragd  # noqa: F401  # registers the factories


def test_factories_registered():
    from spacy.language import Language

    assert Language.has_factory("bragd_tagger")
    assert Language.has_factory("fo_case_fix")


def test_package_version():
    import importlib.metadata

    assert importlib.metadata.version("spacy-bragd")


def test_feature_structure_matches_documented_73_dimensions():
    from spacy_bragd.bragd_tagger import FEATURE_COLUMNS, FEATURE_GROUPS

    assert len(FEATURE_COLUMNS) == 73

    # Documented bit ranges, one-hot groups, from
    # https://github.com/Maltoknidepilin/BRAGD#feature-structure-73-dimensions
    ranges = {
        "word_class": (0, 14),
        "subcategory": (15, 29),
        "gender": (30, 33),
        "number": (34, 36),
        "case": (37, 41),
        "article": (42, 43),
        "proper_noun": (44, 45),
        "degree": (46, 50),
        "declension": (51, 53),
        "mood": (54, 60),
        "voice": (61, 63),
        "tense": (64, 66),
        "person": (67, 70),
        "definiteness": (71, 72),
    }
    assert set(FEATURE_GROUPS) == set(ranges)

    for group, (start, end) in ranges.items():
        labels = FEATURE_GROUPS[group]
        assert FEATURE_COLUMNS[start : end + 1] == labels
        assert len(labels) == end - start + 1
        assert len(set(labels)) == len(labels)  # one-hot: labels unique per group
