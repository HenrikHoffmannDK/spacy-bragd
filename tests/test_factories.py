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
