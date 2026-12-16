from __future__ import annotations
import os
import re
import unicodedata
from functools import lru_cache

import spacy
from nltk.stem.snowball import FrenchStemmer
from spacy.lang.fr.stop_words import STOP_WORDS

STRIP_ACCENTS = False  
FOLD_ACCENTS = True     
USE_STEMMING = True
MIN_TOKEN_LEN = 2
PIPELINE_CONFIG = {
    "tokenizer": "spacy.blank('fr')",
    "lowercase": True,
    "strip_accents": STRIP_ACCENTS,
    "fold_accents": FOLD_ACCENTS,
    "stopwords": f"spacy.lang.fr.stop_words ({len(STOP_WORDS)} mots)",
    "stemmer": "nltk SnowballStemmer('french')" if USE_STEMMING else None,
    "min_token_len": MIN_TOKEN_LEN,
}

_nlp = spacy.blank("fr")
_tokenizer = _nlp.tokenizer
_stemmer = FrenchStemmer()
_STOPWORDS = {w.replace("’", "'").lower() for w in STOP_WORDS}
_STOPWORDS |= {"qu", "jusqu", "lorsqu", "puisqu", "quoiqu"}
_TOKEN_RE = re.compile(r"^\w+$", re.UNICODE)

# Mots vides anglais ajoutés (liste issue de nos tests)
_chemin_en = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stopwords_en_ajoutes.txt")
if os.path.exists(_chemin_en):
    with open(_chemin_en, encoding="utf-8") as _f:
        _STOPWORDS |= {l.strip() for l in _f if l.strip()}


@lru_cache(maxsize=500_000)
def _stem(token: str) -> str:
    return _stemmer.stem(token)


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'")
    text = text.lower()
    if STRIP_ACCENTS:
        text = "".join(
            c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
        )
        text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for tok in _tokenizer(text):
        raw = tok.text.strip()
        if not raw:
            continue
        for part in raw.replace("'", "").split("-"):
            if _TOKEN_RE.match(part):
                tokens.append(part)
    return tokens


def remove_stopwords(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in _STOPWORDS and len(t) >= MIN_TOKEN_LEN]


def fold_accents(token: str) -> str:
    """Enlève les accents : impôts -> impots, réseau -> reseau."""
    return "".join(c for c in unicodedata.normalize("NFD", token)
                   if unicodedata.category(c) != "Mn")


def stem_tokens(tokens: list[str]) -> list[str]:
    return [_stem(t) for t in tokens] if USE_STEMMING else tokens


def preprocess_text(text: str, stem: bool | None = None) -> list[str]:
    stem = USE_STEMMING if stem is None else stem
    tokens = remove_stopwords(tokenize(normalize_text(text)))
    if FOLD_ACCENTS:
        tokens = [fold_accents(t) for t in tokens]
    return stem_tokens(tokens) if stem else tokens


def preprocess_query(query: str) -> str:
    return " ".join(preprocess_text(query))


def parse_terms(generated: str | list[str]) -> list[str]:
    if isinstance(generated, str):
        generated = generated.split(",")
    return [t.strip() for t in generated if t and t.strip()]


def build_expanded_query(original: str, generated: str | list[str]) -> dict:
    terms = parse_terms(generated)
    expanded_raw = original if not terms else f"{original} {' '.join(terms)}"
    return {
        "original_query": original,
        "generated_terms": terms,
        "expanded_query_raw": expanded_raw,
        "expanded_query_processed": preprocess_query(expanded_raw),
    }