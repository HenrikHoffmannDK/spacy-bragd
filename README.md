# spacy-bragd

Faroese morphological tagger components for [spaCy](https://spacy.io),
wrapping the [BRAGD](https://github.com/Maltoknidepilin/BRAGD) XLM-R
token-classification model ([Setur/BRAGD](https://huggingface.co/Setur/BRAGD)
on Hugging Face).

The package ships two pipeline components:

- **`bragd_tagger`** — transformer-based tagger that sets `pos_`, `tag_` and
  `morph` (gender, number, case, mood, tense, person, definiteness, …) plus
  token extension attributes.
- **`fo_case_fix`** — post-processing fix that overrides Acc → Dat for strong
  masculine and proper nouns ending in `-i` (an error case the BRAGD model
  makes on unseen nouns).

Both components are exposed as `spacy_factories` entry points, so they are
available automatically once the package is installed — no import required.

## Installation

```bash
pip install git+https://github.com/HenrikHoffmannDK/spacy-bragd
```

The `Setur/BRAGD` model weights and `tag_mappings.json` are downloaded from
Hugging Face Hub on first use.

## Usage

```python
import spacy

nlp = spacy.blank("fo")
nlp.add_pipe("bragd_tagger")
nlp.add_pipe("fo_case_fix")

doc = nlp("børnini eru á stovni frá kl. 8-17.")
for token in doc:
    print(token.text, token.tag_, token.pos_, token.morph)
```

Both components register automatically via spaCy entry points, so no import of
this package is needed. Requires spaCy 3.8+ (includes the `fo` language class).
The tagger loads on GPU if available (`cuda`), otherwise on CPU.

## Config

The model is configurable per component:

```python
nlp.add_pipe("bragd_tagger", config={"model_name": "Setur/BRAGD"})
```

## Development

```bash
uv sync --extra dev
uv run pytest
```
