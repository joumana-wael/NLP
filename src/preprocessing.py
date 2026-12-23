"""Shared, stateless cleaning for training and inference."""
import html
import re
import unicodedata


def clean_text(text):
    if not isinstance(text, str):
        raise TypeError("Text must be a string")
    text = unicodedata.normalize("NFC", html.unescape(text))
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        raise ValueError("Text must not be empty")
    return text
