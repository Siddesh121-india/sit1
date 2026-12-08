"""
tests/test_preprocessing.py
===========================

Unit tests for the preprocessing module.
"""

import sys
from pathlib import Path

# Add project root to path so preprocessing can be imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing import preprocess_text, tokenize, get_kannada_ratio, contains_negation


def test_unicode_normalization():
    """Kannada Unicode characters are preserved."""
    text = "ನನಗೆ ಈ movie ತುಂಬಾ ಇಷ್ಟ ಆಯ್ತು."
    out = preprocess_text(text)
    assert "ನನಗೆ" in out, f"Kannada text lost: {out}"
    assert "movie" in out, f"English text lost: {out}"


def test_url_removal():
    """URLs are removed."""
    text = "Visit https://example.com today"
    out = preprocess_text(text)
    assert "http" not in out, f"URL not removed: {out}"
    assert "example.com" not in out, f"URL domain not removed: {out}"
    assert "today" in out, f"Non-URL text lost: {out}"


def test_html_removal():
    """HTML tags are removed."""
    text = "<b>Great</b> product!"
    out = preprocess_text(text)
    assert "<b>" not in out, f"HTML tag not removed: {out}"
    assert "great" in out, f"Text content lost: {out}"


def test_whitespace_normalization():
    """Multiple spaces are collapsed."""
    text = "Hello     world   !"
    out = preprocess_text(text)
    assert "     " not in out, f"Whitespace not normalized: {out!r}"
    assert "hello world !" == out, f"Unexpected output: {out!r}"


def test_english_lowercase():
    """English characters are lowercased, Kannada is unchanged."""
    text = "HELLO ನಮಸ್ಕಾರ WORLD"
    out = preprocess_text(text)
    assert "hello" in out, f"English not lowercased: {out}"
    assert "ನಮಸ್ಕಾರ" in out, f"Kannada altered: {out}"


def test_negation_preservation():
    """Negation words are preserved."""
    for neg in ["not", "illa", "beda", "chennagilla"]:
        text = f"This is {neg} good"
        out = preprocess_text(text)
        assert neg in out.lower(), f"Negation '{neg}' removed: {out}"


def test_repeated_character_normalization():
    """3+ repeated chars are collapsed to 2."""
    text = "gooood moorning"
    out = preprocess_text(text)
    assert "gooo" not in out, f"Repeated chars not normalized: {out}"
    assert "good" in out, f"Expected 'good' in: {out}"


def test_emoji_preservation():
    """Emojis are kept, not stripped."""
    text = "I love this movie 😍❤️"
    out = preprocess_text(text)
    assert "😍" in out or "❤️" in out, f"Emojis removed: {out}"


def test_romanized_kannada():
    """Romanized Kannada is handled."""
    text = "Movie tumba chennagide!"
    out = preprocess_text(text)
    assert "chennagide" in out, f"Romanized Kannada lost: {out}"


def test_tokenize():
    """Tokenizer splits on whitespace."""
    tokens = tokenize("hello world")
    assert tokens == ["hello", "world"]


def test_get_kannada_ratio():
    """Kannada ratio is computed correctly."""
    text = "hello ನಮಸ್ಕಾರ world"
    ratio = get_kannada_ratio(text)
    assert 0 < ratio < 1, f"Unexpected Kannada ratio: {ratio}"


def test_contains_negation():
    """Negation detection works."""
    assert contains_negation("this is not good") is True
    assert contains_negation("illa beda") is True
    assert contains_negation("this is good") is False


def test_empty_input():
    """Empty input returns empty string."""
    out = preprocess_text("")
    assert out == "", f"Empty input should return empty: {out!r}"


def test_code_mixed_sentence():
    """Typical code-mixed sentence is preprocessed correctly."""
    text = "Service chennagilla, waste of money."
    out = preprocess_text(text)
    assert "chennagilla" in out, f"Negation lost: {out}"
    assert "waste" in out, f"Content lost: {out}"
    assert "money" in out, f"Content lost: {out}"


if __name__ == "__main__":
    test_unicode_normalization()
    test_url_removal()
    test_html_removal()
    test_whitespace_normalization()
    test_english_lowercase()
    test_negation_preservation()
    test_repeated_character_normalization()
    test_emoji_preservation()
    test_romanized_kannada()
    test_tokenize()
    test_get_kannada_ratio()
    test_contains_negation()
    test_empty_input()
    test_code_mixed_sentence()
    print("All preprocessing tests passed!")