"""Faroese case post-processing fix for the BragdTagger component.

Temporary post-processing fix for the BragdTagger model's case
misclassification on unseen nouns ending in -i.

The Setur/BRAGD model confidently misclassifies unseen nouns (compounds,
proper nouns) ending in -i as accusative when they should be dative.

Morphology background:
  - Strong masc/neut indefinite singular accusative = bare stem (never -i).
    An Acc tag on a strong -i noun is impossible → must be dative.
  - Weak neuter -i class nouns have -i in ALL singular cases (nom/acc/dat).
    For these, Acc + -i is correct and must NOT be overridden.
  - Proper nouns follow strong declension, so Acc + -i is always wrong.

This component runs after bragd_tagger in the pipeline and overrides
Acc → Dat for masc/proper nouns ending in -i, and for neuter common nouns
ending in -i that are NOT in the known weak neuter -i exclusion list.

Remove this component from the pipeline (and this file) when the BRAGD
model is retrained to fix this bias.
"""

from spacy.language import Language

# 175 known weak neuter -i nouns where acc sing = -i is morphologically correct.
# Generated from teldni_tokens.jsonl — do NOT override these to Dat.
# This list is corpus-specific and can be expanded as new false positives appear.
KNOWN_WEAK_NEUTER_I_NOUNS = {
    "afturgjaldingarevni",
    "ambulatoriivirksemi",
    "ansni",
    "apoteksvirksemi",
    "arbeiði",
    "arbeiðsbýti",
    "arbeiðsevni",
    "arbeiðsføri",
    "arbeiðshøli",
    "arbeiðsloysi",
    "arbeiðsloyvi",
    "arbeiðsumhvørvi",
    "atgeingi",
    "avlamni",
    "bachelorstøði",
    "barnloysi",
    "barnsburðarfarloyvi",
    "beinasemi",
    "beinbroyskni",
    "beinkrími",
    "blindni",
    "bmi",
    "breki",
    "bústaðarumhvørvi",
    "býarumhvørvi",
    "býti",
    "demokrati",
    "diabetesambulatoriuvirksemi",
    "dirvi",
    "dyslipidæmi",
    "dømi",
    "eftiransni",
    "eldrasambýli",
    "eldraøki",
    "empati",
    "evni",
    "eyðkenni",
    "fitievni",
    "framleiðslukervi",
    "frælsi",
    "frítíðarvirksemi",
    "frívirði",
    "frøðiheiti",
    "fulltíðararbeiði",
    "fylki",
    "fyri",
    "fyribilsarbeiði",
    "fyrireikingararbeiði",
    "fyrisitingarvirksemi",
    "fólkatekki",
    "føði",
    "gildi",
    "gjøgnumskygni",
    "grundstykki",
    "grundstøði",
    "grønmeti",
    "góðgæti",
    "heildarpsykiatri",
    "heilivágsnevndararbeiði",
    "heimahjálparaarbeiði",
    "heiðursmerki",
    "hásæti",
    "høli",
    "høvi",
    "húski",
    "innihaldsevni",
    "inntøkubýti",
    "klæði",
    "kommisiónsarbeiði",
    "koppingarevni",
    "kostískoyti",
    "kredittvirði",
    "landi",
    "landsstýri",
    "likamsvirkni",
    "loyvi",
    "lyfti",
    "lyndi",
    "læknavirksemi",
    "lívsvirði",
    "løguarbeiði",
    "lýdni",
    "maktarloysi",
    "millumtjóðavirksemi",
    "mosjónsvirksemi",
    "málsøki",
    "mótvirði",
    "nei",
    "netverkssamstarvi",
    "náttarbýli",
    "nøgdsemi",
    "ortopædi",
    "orðaskifti",
    "ovurviðkvæmi",
    "pleyguloyvi",
    "potentiali",
    "reinføri",
    "ræði",
    "ríki",
    "rúsevni",
    "samarbeiði",
    "sambýli",
    "samskifti",
    "samtykki",
    "sermerki",
    "sernámsfrøði",
    "sinni",
    "sjálvræði",
    "sjálvsræði",
    "sjálvsvirði",
    "sjálvvirði",
    "sjúkrahúsvirksemi",
    "skeinkiloyvi",
    "skeiðvirksemi",
    "skifti",
    "skizofreni",
    "skrivstovuarbeiði",
    "snarræði",
    "starvsøki",
    "stuðulsarbeiði",
    "stykki",
    "støði",
    "stýri",
    "symtykki",
    "sæti",
    "søluloyvi",
    "søtmeti",
    "tagnarlyfti",
    "tempoarbeiði",
    "tilfeingi",
    "tilknýti",
    "tilmæli",
    "toymi",
    "tunglyndi",
    "turriklæði",
    "umhugsni",
    "umhvørvi",
    "ummæli",
    "umskifti",
    "umsorganararbeiði",
    "umsorganararbeiði",
    "umsorganarstøði",
    "umsorgararbeiði",
    "uppgávubýti",
    "upptøkuøki",
    "valdømi",
    "vavi",
    "vegakervi",
    "veldi",
    "vikuskifti",
    "virki",
    "virkisføri",
    "virkisøki",
    "virksemi",
    "virði",
    "viðgerðarsambandi",
    "viðgerðarumhvørvi",
    "viðtaluhøli",
    "viðurskifti",
    "víkarbyrgi",
    "ynski",
    "yrki",
    "ábyrgdarbýti",
    "ábyrgdarøki",
    "årti",
    "ættarbregði",
    "ítrivsvirksemi",
    "óarbeiðsføri",
    "ógegni",
    "øki",
    "ørindi",
    "útbýti",
    "útgangsstøði",
    "úttalilsi",
    "ﬁtievni",
}


@Language.component("fo_case_fix")
def fo_case_fix(doc):
    for token in doc:
        tag = token.tag_
        if not (
            len(tag) >= 5
            and tag[0] == "S"  # Substantive (noun)
            and tag[2] == "S"  # Singular
            and tag[3] == "A"  # Accusative
            and tag[4] == "a"  # Indefinite
            and tag[1] in ("M", "N")  # Masc or Neut
            and token.text.lower().endswith("i")
        ):
            continue

        is_proper = len(tag) >= 6 and tag[5] == "P"

        # Skip neuter common nouns that are known weak -i class
        # (acc sing = -i is correct for these).
        if (
            tag[1] == "N"
            and not is_proper
            and token.text.lower() in KNOWN_WEAK_NEUTER_I_NOUNS
        ):
            continue

        # Override Acc → Dat in the tag
        token.tag_ = tag[:3] + "D" + tag[4:]

        # Override Acc → Dat in the morphology
        morph_dict = token.morph.to_dict()
        morph_dict["Case"] = "Dat"
        token.set_morph(morph_dict)

    return doc
