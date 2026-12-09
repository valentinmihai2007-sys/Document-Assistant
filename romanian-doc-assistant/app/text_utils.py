"""Text normalization helpers shared by retrieval components."""
import re
import unicodedata


def normalize(text: str) -> str:
    """Normalize Romanian diacritics and whitespace for tolerant matching."""
    text = unicodedata.normalize("NFD", text.casefold())
    text = "".join(char for char in text if unicodedata.category(char) != "Mn")
    return re.sub(r"\s+", " ", text).strip()
