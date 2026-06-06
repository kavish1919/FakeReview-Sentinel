"""
text_cleaner.py
Handles all text preprocessing for the FakeReview Sentinel.
"""
import re
import string
import logging
from functools import lru_cache
from typing import Optional

import nltk

logger = logging.getLogger(__name__)

# Make sure we have the required NLTK data before we start
_NLTK_DOWNLOADS = ["punkt", "stopwords", "averaged_perceptron_tagger", "wordnet"]
for _pkg in _NLTK_DOWNLOADS:
    try:
        nltk.data.find(f"tokenizers/{_pkg}" if _pkg == "punkt" else _pkg)
    except LookupError:
        nltk.download(_pkg, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

_STOP_WORDS = set(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()


class TextCleaner:
    def __init__(
        self,
        remove_stopwords: bool = True,
        lemmatize: bool = True,
        lowercase: bool = True,
        max_len: Optional[int] = 5000,
    ):
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.lowercase = lowercase
        self.max_len = max_len

    def clean(self, text: str) -> str:
        """Runs the full cleaning pipeline and returns the processed string."""
        if not isinstance(text, str) or not text.strip():
            return ""

        # Cap the length to avoid blowouts on massive copy-paste spam
        if self.max_len:
            text = text[: self.max_len]

        text = self._remove_html(text)
        text = self._remove_urls(text)
        text = self._remove_special_chars(text)

        if self.lowercase:
            text = text.lower()

        tokens = word_tokenize(text)
        tokens = self._remove_punctuation_tokens(tokens)

        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in _STOP_WORDS]

        if self.lemmatize:
            tokens = [_LEMMATIZER.lemmatize(t) for t in tokens]

        # Drop single character tokens
        tokens = [t for t in tokens if len(t) > 1]
        return " ".join(tokens)

    def clean_series(self, series) -> list[str]:
        """Convenience method for pandas series"""
        return [self.clean(text) for text in series]

    def raw_clean(self, text: str) -> str:
        """
        Light cleaning that preserves stopwords and sentence structure.
        We need this intact for the sentiment and readability features.
        """
        if not isinstance(text, str) or not text.strip():
            return ""
        text = self._remove_html(text)
        text = self._remove_urls(text)
        text = self._remove_special_chars(text)
        return text.strip()

    @staticmethod
    def _remove_html(text: str) -> str:
        return re.sub(r"<[^>]+>", " ", text)

    @staticmethod
    def _remove_urls(text: str) -> str:
        return re.sub(r"https?://\S+|www\.\S+", " ", text)

    @staticmethod
    def _remove_special_chars(text: str) -> str:
        # Keep letters, digits, spaces, and apostrophes
        return re.sub(r"[^a-zA-Z0-9\s']", " ", text)

    @staticmethod
    def _remove_punctuation_tokens(tokens: list[str]) -> list[str]:
        punct = set(string.punctuation)
        return [t for t in tokens if t not in punct]

    def stats(self, original: str, cleaned: str) -> dict:
        return {
            "original_len": len(original),
            "cleaned_len": len(cleaned),
            "original_word_count": len(original.split()),
            "cleaned_word_count": len(cleaned.split()),
            "compression_ratio": round(
                len(cleaned) / max(len(original), 1), 4
            ),
        }


if __name__ == "__main__":
    # Quick test if run directly
    sample = (
        "AMAZING product!!! Best EVER! <b>Buy NOW</b> at https://spam.com "
        "It's absolutely fantastic — totally worth every $$$!"
    )
    cleaner = TextCleaner()
    result = cleaner.clean(sample)
    print(f"Original : {sample}")
    print(f"Cleaned  : {result}")
    print(f"Stats    : {cleaner.stats(sample, result)}")
