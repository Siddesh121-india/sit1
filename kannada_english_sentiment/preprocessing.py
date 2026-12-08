"""
preprocessing.py
================

NLP text preprocessing for Kannada-English code-mixed sentiment analysis.

Implemented steps:
  - Unicode normalization (NFC)
  - URL removal
  - HTML tag removal
  - Whitespace normalization
  - English lowercase conversion
  - Tokenization
  - Repeated character normalization
  - Kannada Unicode character preservation
  - Emoji handling (kept as tokens, not stripped)
  - Romanized Kannada text support

Sentiment-bearing words and negations are preserved:
  not, illa, beda, chennagilla, no, never, none, neither, nor
"""

from __future__ import annotations

import re
import html as html_module
import unicodedata
import logging
from typing import List, Set, Tuple

# Optional emoji library; falls back to a regex-based approach if unavailable.
try:
    import emoji as emoji_lib  # type: ignore

    HAS_EMOJI_LIB = True
except Exception:  # pragma: no cover - optional dependency
    HAS_EMOJI_LIB = False

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Kannada Unicode block: U+0C80–U+0CFF
KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")

# URL pattern
URL_RE = re.compile(
    r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+"
    r"|www\.(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+"
)

# HTML tag pattern
HTML_TAG_RE = re.compile(r"<[^>]+>")

# Email pattern
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")

# Repeated character normalization: 3+ same chars -> 2 (e.g., "gooood" -> "good")
REPEATED_CHAR_RE = re.compile(r"(.)\1{2,}")

# Whitespace
WHITESPACE_RE = re.compile(r"\s+")

# Punctuation that should be separated from words (kept as separate tokens)
PUNCT_SEP_RE = re.compile(r"([!?.,;:])")

# Negation and sentiment-bearing words to PRESERVE (never remove as stopwords)
NEGATION_WORDS: Set[str] = {
    "not", "no", "never", "none", "neither", "nor", "cannot", "cant", "dont",
    "doesn't", "doesnt", "didn't", "didnt", "isn't", "isnt", "aren't", "arent",
    "wasn't", "wasnt", "weren't", "werent", "haven't", "havent", "hasn't",
    "hasn't", "hadn't", "hadn't", "won't", "wont", "wouldn't", "wouldn't",
    "shouldn't", "shouldn't", "couldn't", "couldn't", "mustn't", "mustn't",
    # Kannada romanized negations
    "illa", "illa", "beda", "beda", "chennagilla", "chennagilla",
    "illave", "bedave",
    # Kannada script negations (preserved as-is, Unicode block handled separately)
}

# Common English stopwords that ARE safe to remove (do not carry strong sentiment)
SAFE_STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
    "at", "by", "for", "from", "of", "on", "in", "to", "with", "without",
    "as", "is", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "shall", "should", "may",
    "might", "must", "can", "could", "i", "me", "my", "myself", "we", "our",
    "ours", "ourselves", "you", "your", "yours", "yourself", "yourselves",
    "he", "him", "his", "himself", "she", "her", "hers", "herself", "it",
    "its", "itself", "they", "them", "their", "theirs", "themselves",
    "what", "which", "who", "whom", "this", "that", "these", "those", "am",
    "here", "there", "when", "where", "why", "how", "all", "each", "few",
    "more", "most", "other", "some", "such", "own", "same", "so", "than",
    "too", "very", "s", "t", "just", "don", "now", "d", "ll", "m", "o",
    "re", "ve", "y", "ain", "aren", "couldn", "didn", "doesn", "hadn",
    "hasn", "haven", "isn", "ma", "mightn", "mustn", "needn", "shan",
    "shouldn", "wasn", "weren", "won", "wouldn",
}

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def is_kannada_char(ch: str) -> bool:
    """Return True if the character is in the Kannada Unicode block."""
    return bool(KANNADA_RE.match(ch))


def _emoji_list(text: str) -> List[str]:
    """Extract emojis from text using the emoji library or a regex fallback."""
    if HAS_EMOJI_LIB:
        try:
            return emoji_lib.distinct_emoji_list(text)
        except Exception:
            pass
    # Fallback: rough emoji regex (covers common emoji ranges)
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map symbols
        "\U0001F1E0-\U0001F1FF"  # flags
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "]+",
        flags=re.UNICODE,
    )
    return emoji_pattern.findall(text)


# ---------------------------------------------------------------------------
# Core preprocessing
# ---------------------------------------------------------------------------


def preprocess_text(
    text: str,
    lowercase: bool = True,
    remove_urls: bool = True,
    remove_html: bool = True,
    normalize_unicode: bool = True,
    normalize_whitespace: bool = True,
    normalize_repeated: bool = True,
    handle_emojis: bool = True,
    remove_stopwords: bool = False,
    preserve_negations: bool = True,
) -> str:
    """
    Preprocess a single text string for sentiment analysis.

    Parameters
    ----------
    text : str
        Raw input text (Kannada, English, or code-mixed).
    lowercase : bool
        Convert English characters to lowercase (Kannada is case-less).
    remove_urls : bool
        Remove http/https/www URLs.
    remove_html : bool
        Strip HTML tags and unescape HTML entities.
    normalize_unicode : bool
        Apply NFC Unicode normalization.
    normalize_whitespace : bool
        Collapse multiple whitespace characters into a single space.
    normalize_repeated : bool
        Collapse 3+ repeated characters to 2 (e.g., "gooood" -> "good").
    handle_emojis : bool
        Keep emojis as separate space-padded tokens instead of stripping them.
    remove_stopwords : bool
        Remove safe English stopwords (negations are always preserved).
    preserve_negations : bool
        Ensure negation/sentiment words are not removed.

    Returns
    -------
    str
        Preprocessed text.
    """
    if not isinstance(text, str):
        text = str(text)

    # 1. Unicode normalization (NFC) — preserves Kannada script characters
    if normalize_unicode:
        text = unicodedata.normalize("NFC", text)

    # 2. HTML tag removal and entity unescape
    if remove_html:
        text = html_module.unescape(text)
        text = HTML_TAG_RE.sub(" ", text)

    # 3. URL removal
    if remove_urls:
        text = URL_RE.sub(" ", text)

    # 4. Email removal (optional, keeps text clean)
    text = EMAIL_RE.sub(" ", text)

    # 5. Emoji handling — pad emojis with spaces so they become tokens
    if handle_emojis:
        emojis = _emoji_list(text)
        for e in emojis:
            text = text.replace(e, f" {e} ")

    # 6. Lowercase English only (Kannada has no case; islower/isupper are False)
    if lowercase:
        # Lowercase only ASCII letters; leave Kannada and emojis untouched
        text = "".join(
            ch.lower() if ("a" <= ch <= "z" or "A" <= ch <= "Z") else ch
            for ch in text
        )

    # 7. Separate punctuation from words (keeps sentiment signals like "!" "?")
    text = PUNCT_SEP_RE.sub(r" \1 ", text)

    # 8. Repeated character normalization (only on ASCII words, not Kannada/emoji)
    if normalize_repeated:
        def _collapse(match: re.Match) -> str:
            ch = match.group(1)
            # Only collapse ASCII letters, not Kannada or emoji
            if "a" <= ch <= "z" or "A" <= ch <= "Z":
                return ch * 2
            return match.group(0)

        text = REPEATED_CHAR_RE.sub(_collapse, text)

    # 9. Whitespace normalization
    if normalize_whitespace:
        text = WHITESPACE_RE.sub(" ", text).strip()

    # 10. Optional stopword removal (negations preserved)
    if remove_stopwords:
        tokens = text.split()
        if preserve_negations:
            tokens = [
                t for t in tokens
                if (t.lower() not in SAFE_STOPWORDS) or (t.lower() in NEGATION_WORDS)
            ]
        else:
            tokens = [t for t in tokens if t.lower() not in SAFE_STOPWORDS]
        text = " ".join(tokens)

    return text


def preprocess_dataframe(df, text_column: str = "text") -> None:
    """
    Apply preprocessing to a DataFrame column in place.

    Adds a new column ``preprocessed_text`` alongside the original.
    """
    import pandas as pd

    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' not found in DataFrame")

    df["preprocessed_text"] = df[text_column].astype(str).apply(preprocess_text)
    # Drop rows where preprocessing yielded empty text
    empty_mask = df["preprocessed_text"].str.strip() == ""
    if empty_mask.any():
        logger.info("Dropping %d rows with empty preprocessed text", int(empty_mask.sum()))
        df.drop(index=df.index[empty_mask], inplace=True)
        df.reset_index(drop=True, inplace=True)


# ---------------------------------------------------------------------------
# Tokenization helpers (used by TF-IDF vectorizers if custom tokenizers needed)
# ---------------------------------------------------------------------------


def tokenize(text: str) -> List[str]:
    """Simple whitespace tokenizer that keeps emojis and Kannada as tokens."""
    if not isinstance(text, str):
        text = str(text)
    return text.split()


def get_kannada_ratio(text: str) -> float:
    """Return the ratio of Kannada Unicode characters in the text."""
    if not text:
        return 0.0
    kannada_count = sum(1 for ch in text if is_kannada_char(ch))
    return kannada_count / len(text)


def contains_negation(text: str) -> bool:
    """Check if text contains any negation word."""
    tokens = set(text.lower().split())
    return bool(tokens & NEGATION_WORDS)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------


def _self_test() -> None:
    samples = [
        ("Movie tumba chennagide!", "movie tumba chennagide !"),
        ("Ee product tumba worst ide.", "ee product tumba worst ide ."),
        ("The movie was not good.", "the movie was not good ."),
        ("Service chennagilla, waste of money.", "service chennagilla , waste of money ."),
        ("ನನಗೆ ಈ movie ತುಂಬಾ ಇಷ್ಟ ಆಯ್ತು.", None),  # Kannada preserved
        ("Goood moorning!!!", "good moorning ! !"),
        ("Visit https://example.com today", "visit  today"),
        ("<b>Great</b> product!", "great product !"),
        ("I ❤️ this movie 😍", "i  ❤️  this movie  😍"),
        ("not ill a beda chennagilla", "not ill a beda chennagilla"),
    ]
    for raw, expected in samples:
        out = preprocess_text(raw)
        print(f"INPUT : {raw!r}")
        print(f"OUTPUT: {out!r}")
        if expected is not None:
            print(f"EXPECT: {expected!r}")
            print(f"MATCH : {out == expected}")
        print("-" * 50)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _self_test()