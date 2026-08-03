"""spacy-bragd: Faroese morphological tagger components for spaCy.

Importing this package registers the ``bragd_tagger`` and ``fo_case_fix``
factories with spaCy. They are also exposed as ``spacy_factories`` entry
points, so they are available automatically after ``pip install spacy-bragd``
without an explicit import.

Usage:
    import spacy

    nlp = spacy.blank("fo")
    nlp.add_pipe("bragd_tagger")
    nlp.add_pipe("fo_case_fix")
"""

from . import bragd_tagger, fo_case_fix  # noqa: F401

__all__ = ["bragd_tagger", "fo_case_fix"]
