"""Text preprocessing used by training, evaluation and the web app.

Steps (Section IV-B of the proposal):
  1. lower-casing
  2. removal of URLs, mentions and extra whitespace; "!" and emoticons are kept as tokens
  3. contraction expansion so negations survive ("can't" -> "can not")
  4. tokenisation
  5. stop-word removal that KEEPS negation words (and a few intensifiers)
  6. lemmatisation ("crying" -> "cry")
"""
import re
from functools import lru_cache

import nltk
from pathlib import Path

# Use the NLTK word lists bundled in the project folder (no download needed).
nltk.data.path.insert(0, str(Path(__file__).resolve().parent / "nltk_data"))

_NLTK_PACKAGES = {
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4",
}


def ensure_nltk():
    """Download the small NLTK corpora on first use."""
    for pkg, path in _NLTK_PACKAGES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


ensure_nltk()
from nltk.corpus import stopwords  # noqa: E402
from nltk.stem import WordNetLemmatizer  # noqa: E402

# Words that must survive stop-word removal.
KEEP_WORDS = {
    "no", "not", "nor", "never", "none", "nobody", "nothing", "neither", "cannot",
    "very", "so", "too", "against", "but", "only",
}
STOP_WORDS = set(stopwords.words("english")) - KEEP_WORDS
# Leftovers created when apostrophes are stripped (e.g. "didn", "isn", "t").
STOP_WORDS |= {"s", "t", "d", "ll", "m", "o", "re", "ve", "y"}

_lemmatizer = WordNetLemmatizer()

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
MENTION_RE = re.compile(r"(?<!\w)(@\w+|u/\w+|r/\w+)")
PLACEHOLDER_RE = re.compile(r"\[(name|religion)\]")

CONTRACTIONS = [
    (re.compile(r"\bcan't\b"), "can not"),
    (re.compile(r"\bcannot\b"), "can not"),
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bshan't\b"), "shall not"),
    (re.compile(r"\bain't\b"), "is not"),
    (re.compile(r"n't\b"), " not"),
    (re.compile(r"'re\b"), " are"),
    (re.compile(r"'m\b"), " am"),
    (re.compile(r"'ve\b"), " have"),
    (re.compile(r"'ll\b"), " will"),
    (re.compile(r"'d\b"), " would"),
    (re.compile(r"'s\b"), ""),
]

EMOTICONS = [
    (re.compile(r"(?<!\w)(?::-?\)|=\)|;-?\)|:-?d|:-?p|<3|\^_\^)(?!\w)"), " emohappy "),
    (re.compile(r"(?<!\w)(?::-?\(|:'\(|=\(|;_;)(?!\w)"), " emosad "),
]


def clean_text(text: str) -> str:
    t = str(text).lower().replace("\u2019", "'").replace("`", "'")
    t = PLACEHOLDER_RE.sub(" ", t)
    t = URL_RE.sub(" ", t)
    t = MENTION_RE.sub(" ", t)
    for pattern, repl in CONTRACTIONS:
        t = pattern.sub(repl, t)
    for pattern, repl in EMOTICONS:
        t = pattern.sub(repl, t)
    t = re.sub(r"!+", " ! ", t)
    t = re.sub(r"[^a-z!\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


@lru_cache(maxsize=200_000)
def lemmatize(word: str) -> str:
    if word == "!" or word.startswith("emo"):
        return word
    verb = _lemmatizer.lemmatize(word, pos="v")
    if verb != word:
        return verb
    return _lemmatizer.lemmatize(word, pos="n")


def tokenize(text: str):
    return re.findall(r"[a-z]+|!", clean_text(text))


def preprocess_tokens(text: str, remove_stop: bool = True):
    tokens = tokenize(text)
    if remove_stop:
        tokens = [w for w in tokens if w not in STOP_WORDS]
    return [lemmatize(w) for w in tokens]


def preprocess_text(text: str) -> str:
    """Full pipeline; returns the tokens joined by spaces (used as the vectoriser preprocessor)."""
    return " ".join(preprocess_tokens(text))


def whitespace_tokenize(text: str):
    return text.split()
