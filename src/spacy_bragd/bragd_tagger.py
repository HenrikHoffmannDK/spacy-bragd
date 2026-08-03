import json
import warnings

import spacy
import torch
from huggingface_hub import hf_hub_download
from spacy.language import Language
from spacy.tokens import Doc, Token
from transformers import PreTrainedTokenizerFast, XLMRobertaForTokenClassification

# 1. Register spaCy Extension Attributes
extensions = [
    "subcategory",
    "gender",
    "number",
    "case",
    "article",
    "proper_noun",
    "degree",
    "declension",
    "mood",
    "voice",
    "tense",
    "person",
    "definiteness",
    "verbform",
]
for ext in extensions:
    Token.set_extension(ext, default=None, force=True)


@Language.factory("bragd_tagger")
class BragdTagger:
    def __init__(self, nlp: Language, name: str, model_name: str = "Setur/BRAGD"):
        # Device Agnostic Loading
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(model_name)
        self.model = XLMRobertaForTokenClassification.from_pretrained(model_name).to(
            self.device
        )
        self.model.eval()

        # 73-bit Feature Labels
        self.FEATURE_COLUMNS = [
            "S",
            "A",
            "P",
            "N",
            "V",
            "L",
            "D",
            "C",
            "F",
            "X",
            "T",
            "W",
            "K",
            "M",
            "R",
            "D",
            "B",
            "E",
            "I",
            "P",
            "Q",
            "N",
            "G",
            "R",
            "X",
            "S",
            "C",
            "O",
            "T",
            "s",
            "M",
            "F",
            "N",
            "g",
            "S",
            "P",
            "n",
            "N",
            "A",
            "D",
            "G",
            "c",
            "A",
            "a",
            "P",
            "r",
            "P",
            "C",
            "S",
            "A",
            "d",
            "S",
            "W",
            "e",
            "I",
            "M",
            "N",
            "S",
            "P",
            "E",
            "U",
            "A",
            "M",
            "v",
            "P",
            "A",
            "t",
            "1",
            "2",
            "3",
            "p",
            "D",
            "I",
        ]

        self.WORD_CLASS_MAP = {
            0: "NOUN",
            1: "ADJ",
            2: "PRON",
            3: "NUM",
            4: "VERB",
            5: "VERB",
            6: "ADV",
            7: "CCONJ",
            8: "X",
            9: "X",
            10: "X",
            11: "X",
            12: "PUNCT",
            13: "SYM",
            14: "DET",
        }

        # Readable Mapping Dictionary
        self.READABLE = {
            "gender": {"M": "masc", "F": "fem", "N": "neut", "g": "common"},
            "number": {"S": "sing", "P": "plur", "n": "none"},
            "case": {"N": "nom", "A": "acc", "D": "dat", "G": "gen", "c": "none"},
            "mood": {
                "I": "inf",
                "M": "imp",
                "N": "ind",
                "S": "subj",
                "P": "part",
                "E": "indic",
                "U": "supine",
            },
            "tense": {"P": "pres", "A": "past", "t": "none"},
            "person": {"1": "1st", "2": "2nd", "3": "3rd", "p": "none"},
            "voice": {"A": "act", "M": "mid"},
            "definiteness": {"D": "def", "I": "ind"},
        }

        # Load standard tag mappings
        map_path = hf_hub_download(model_name, "tag_mappings.json")
        with open(map_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        self.possible_tags, vectors = [], []
        for vec_str, tag in raw_data.items():
            self.possible_tags.append(tag)
            clean = (
                vec_str.replace("[", "")
                .replace("]", "")
                .replace("(", "")
                .replace(")", "")
            )
            vectors.append([float(x.strip()) for x in clean.split(",") if x.strip()])
        self.tag_tensor = torch.tensor(vectors, dtype=torch.float32)

    def _get_feat_val(self, bin_vec, attr, start, end):
        segment = bin_vec[start : end + 1]
        if 1 in segment:
            # Find the first index that has a 1
            idx_in_segment = segment.index(1)
            label = self.FEATURE_COLUMNS[start + idx_in_segment]

            category_map = self.READABLE.get(attr, {})
            return category_map.get(label, label)
        return None

    def __call__(self, doc: Doc) -> Doc:
        # 1. Tokenization with Offset Mapping
        encoding = self.tokenizer(
            doc.text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            return_offsets_mapping=True,
        ).to(self.device)  # Ensure tensors are on the right device

        input_ids = encoding["input_ids"]
        offsets = encoding["offset_mapping"][0].tolist()

        max_covered = max((end for start, end in offsets), default=0)
        if max_covered < len(doc.text):
            warnings.warn(
                "BragdTagger truncated the document at 512 subwords; tokens "
                "past this limit will be tagged 'X'/'UNK'.",
                UserWarning,
            )

        with torch.no_grad():
            logits = self.model(input_ids).logits
            probs = torch.sigmoid(logits)[0]

        for token in doc:
            # Handle Punctuation manually
            if token.is_punct:
                token.pos_ = "PUNCT"
                token.tag_ = "K-E" if token.text in ".!?" else "K-C"
                continue

            # 2. Alignment: Find the subword that best matches the spaCy token
            t_start, t_end = token.idx, token.idx + len(token.text)
            best_idx, max_overlap = -1, -1
            for idx, (start, end) in enumerate(offsets):
                if start == 0 and end == 0:
                    continue
                overlap = min(t_end, end) - max(t_start, start)
                if overlap > max_overlap:
                    max_overlap, best_idx = overlap, idx

            if best_idx != -1 and max_overlap > 0:
                vector = probs[best_idx]

                # 3. Determine the closest canonical tag, then derive POS and
                # every morphological feature from THAT tag's canonical vector.
                # Reading features from the independently thresholded
                # probabilities instead lets the tag and the morphology
                # disagree (e.g. two tokens both tagged "DGd" resolving to
                # different cases).
                dist = torch.norm(self.tag_tensor - vector.cpu(), dim=1)
                best_tag_idx = int(torch.argmin(dist).item())
                token.tag_ = self.possible_tags[best_tag_idx]

                bin_vec = (self.tag_tensor[best_tag_idx] > 0.5).int().tolist()

                wc_bits = bin_vec[:15]
                if 1 in wc_bits:
                    token.pos_ = self.WORD_CLASS_MAP.get(wc_bits.index(1), "X")

                pc = token.tag_[0]  # Primary Category
                sc = token.tag_[1] if len(token.tag_) > 1 else ""

                # 4. Build Morphological Dictionary (Standard spaCy/UD names)
                morph_dict = {}

                # --- POS Overrides & VerbForm ---
                if pc == "V":
                    token.pos_ = "VERB"
                    morph_dict["VerbForm"] = "Inf" if "I" in token.tag_ else "Fin"
                elif pc == "L" or (pc == "A" and sc == "P"):
                    token.pos_ = "VERB"
                    morph_dict["VerbForm"] = "Part"
                elif pc == "C":
                    token.pos_ = "SCONJ" if sc == "S" else "CCONJ"
                elif pc == "S" and token.tag_.endswith("P"):
                    token.pos_ = "PROPN"
                elif pc == "D":
                    token.pos_ = "ADP"

                # --- Feature Extraction ---
                # Nominals (Noun, Adj, Pron, Num, Participle)
                if pc in ["S", "A", "P", "R", "N", "L"] or (pc == "A" and sc == "P"):
                    g = self._get_feat_val(bin_vec, "gender", 30, 33)
                    n = self._get_feat_val(bin_vec, "number", 34, 36)
                    c = self._get_feat_val(bin_vec, "case", 37, 41)
                    if g:
                        morph_dict["Gender"] = g.capitalize()
                    if n:
                        morph_dict["Number"] = n.capitalize()
                    if c:
                        morph_dict["Case"] = c.capitalize()

                    d = self._get_feat_val(bin_vec, "definiteness", 71, 72)
                    if d:
                        morph_dict["Definite"] = d.capitalize()

                    if pc == "P":  # Person for Pronouns
                        p = self._get_feat_val(bin_vec, "person", 67, 70)
                        if p:
                            morph_dict["Person"] = p

                # Finite Verbs
                elif pc == "V":
                    m = self._get_feat_val(bin_vec, "mood", 54, 60)
                    t = self._get_feat_val(bin_vec, "tense", 64, 66)
                    n = self._get_feat_val(bin_vec, "number", 34, 36)
                    p = self._get_feat_val(bin_vec, "person", 67, 70)
                    if m:
                        morph_dict["Mood"] = m.capitalize()
                    if t:
                        morph_dict["Tense"] = t.capitalize()
                    if n:
                        morph_dict["Number"] = n.capitalize()
                    if p:
                        morph_dict["Person"] = p

                # ADP Case
                elif pc == "D":
                    c = self._get_feat_val(bin_vec, "case", 37, 41)
                    if c:
                        morph_dict["Case"] = c.capitalize()

                # 5. Set the official spaCy MorphAnalysis
                token.set_morph(morph_dict)

            else:
                token.pos_, token.tag_ = "X", "UNK"

        return doc


if __name__ == "__main__":
    nlp = spacy.blank("fo")
    nlp.add_pipe("bragd_tagger")

    sentences = [
        "børnini eru á stovni frá kl. 8-17.",
    ]

    for sentence in sentences:
        doc = nlp(sentence)
        fmt = "{:<10} | {:<8} | {:<8} | {:<40}"
        print(fmt.format("TOKEN", "BRAGD", "POS", "MORPHOLOGY (spaCy Standard)"))
        print("-" * 80)
        for t in doc:
            print(fmt.format(t.text, t.tag_, t.pos_, str(t.morph)))
