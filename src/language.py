"""Language detection and translation helpers for the multilingual pipeline."""
import re

from langdetect import detect, DetectorFactory

from src import config
from src.llm_client import client

DetectorFactory.seed = 42

TAMIL_RANGE = r"[\u0B80-\u0BFF]"
HINDI_RANGE = r"[\u0900-\u097F]"

_translation_cache: dict[str, str] = {}


def detect_language(text: str) -> str:
    """Detect language of `text`, favoring script-based detection for
    Tamil/Hindi since langdetect is unreliable on short legal queries."""
    if re.search(TAMIL_RANGE, text):
        return "ta"
    if re.search(HINDI_RANGE, text):
        return "hi"
    try:
        return detect(text)
    except Exception:
        return "en"


def translate_to_english(query: str, lang: str) -> str:
    """Translate a non-English query to English, preserving legal terms,
    section numbers, and act names exactly. Cached to avoid repeat calls."""
    if lang == "en":
        return query

    cache_key = f"{lang}:{query}"
    if cache_key in _translation_cache:
        return _translation_cache[cache_key]

    response = client.chat.completions.create(
        model=config.TRANSLATE_MODEL,
        temperature=0,
        max_tokens=300,
        messages=[{
            "role": "user",
            "content": (
                "Translate to English. Keep legal terms, section numbers "
                f"and act names EXACTLY unchanged.\nText:\n{query}"
            ),
        }],
    )
    translated = response.choices[0].message.content.strip()
    _translation_cache[cache_key] = translated
    return translated
