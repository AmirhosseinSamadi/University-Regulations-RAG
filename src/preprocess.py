"""
preprocess.py

Cleans and normalizes raw Persian text extracted by pdf_loader.py.

Scope is intentionally narrow: this module only *normalizes* text.
It does not touch chunking, metadata structure, or document loading.
Input and output are both List[PageContent] — only the `text` field
changes.
"""

import re
from typing import List

from src.pdf_loader import PageContent
from src.utils import get_logger

logger = get_logger(__name__)

# --- Character unification ---
# PDFs of Persian documents often mix Arabic-style letterforms with
# proper Persian ones, depending on what font/keyboard produced the
# original text. These two are the most common offenders: Arabic "ي"
# (U+064A) vs Persian "ی" (U+06CC), and Arabic "ك" (U+0643) vs Persian
# "ک" (U+06A9). Without unifying them, the same word can appear as two
# different token sequences to the embedding model.
CHARACTER_MAP = {
    "\u064A": "\u06CC",  # Arabic Yeh -> Persian Yeh
    "\u0643": "\u06A9",  # Arabic Kaf -> Persian Kaf
    "\u0629": "\u0647",  # Arabic Teh Marbuta -> Heh (rare, but seen in copy-pasted text)
}

# --- Digit unification ---
# Regulation text can mix three digit systems depending on source:
# Arabic-Indic (٠-٩), Persian (۰-۹), and Latin (0-9). We standardize on
# Persian digits since that's the natural form for a Persian-language
# document (e.g. "ماده ۵" reads correctly), while leaving Latin digits
# alone since they usually indicate an intentional Latin context (e.g.
# a course code or a Gregorian year already written in Latin numerals).
ARABIC_INDIC_TO_PERSIAN = {
    "\u0660": "۰", "\u0661": "۱", "\u0662": "۲", "\u0663": "۳", "\u0664": "۴",
    "\u0665": "۵", "\u0666": "۶", "\u0667": "۷", "\u0668": "۸", "\u0669": "۹",
}

# Arabic diacritics (tashkeel/harakat) — fatha, kasra, damma, sukun, etc.
# These occasionally leak into extracted PDF text and add visual noise
# without changing meaning for standard Persian reading; embeddings and
# LLMs gain nothing from them, so we strip them.
DIACRITICS_PATTERN = re.compile(r"[\u064B-\u0652\u0670\u06D6-\u06ED]")

# Zero-width non-joiner (ZWNJ, U+200C) is legitimate and meaningful in
# Persian (e.g. "می‌شود" needs it to render/parse correctly), so we do
# NOT strip it. We only collapse cases where extraction produced
# multiple consecutive ZWNJs or a ZWNJ directly next to a regular space
# (which is almost always an extraction artifact, not intentional).
REDUNDANT_ZWNJ_PATTERN = re.compile(r"\u200c{2,}")
ZWNJ_NEXT_TO_SPACE_PATTERN = re.compile(r"\s*\u200c\s*")

# Collapse 3+ blank lines down to a single paragraph break, and
# collapse runs of horizontal whitespace to one space. We deliberately
# preserve single newlines rather than flattening everything to one
# line, since paragraph/article boundaries are useful signal for
# chunking.py in the next step.
MULTI_BLANK_LINE_PATTERN = re.compile(r"\n\s*\n+")
HORIZONTAL_WHITESPACE_PATTERN = re.compile(r"[ \t]+")


def normalize_persian_text(text: str) -> str:
    """
    Apply character unification, digit normalization, diacritic removal,
    and whitespace cleanup to a single string of Persian text.

    Args:
        text: Raw text, typically one page's worth from PageContent.

    Returns:
        Normalized text. Empty input returns empty output unchanged
        (no special-casing needed since every regex/replace here is a
        no-op on an empty string).
    """
    if not text:
        return text

    # Character unification (Arabic-style -> Persian-style letters)
    for arabic_char, persian_char in CHARACTER_MAP.items():
        text = text.replace(arabic_char, persian_char)

    # Digit unification (Arabic-Indic -> Persian)
    for arabic_digit, persian_digit in ARABIC_INDIC_TO_PERSIAN.items():
        text = text.replace(arabic_digit, persian_digit)

    # Strip diacritics
    text = DIACRITICS_PATTERN.sub("", text)

    # Fix ZWNJ artifacts (order matters: collapse duplicates first,
    # then remove ZWNJ that ended up touching whitespace)
    text = REDUNDANT_ZWNJ_PATTERN.sub("\u200c", text)
    text = ZWNJ_NEXT_TO_SPACE_PATTERN.sub(
        lambda m: "\u200c" if "\u200c" in m.group() and m.group().strip("\u200c") == "" else " ",
        text,
    )

    # Whitespace cleanup: collapse horizontal whitespace runs, then
    # collapse excessive blank lines into a single paragraph break.
    text = HORIZONTAL_WHITESPACE_PATTERN.sub(" ", text)
    text = MULTI_BLANK_LINE_PATTERN.sub("\n\n", text)

    return text.strip()


def preprocess_pages(pages: List[PageContent]) -> List[PageContent]:
    """
    Normalize the text of every page in a list, preserving all metadata.

    Args:
        pages: Pages as produced by pdf_loader.load_all_pdfs().

    Returns:
        New PageContent list with the same document_title, filename,
        and page_number, but normalized text. Original PageContent
        objects are not mutated, so callers holding a reference to the
        raw pages still see the original text if needed for debugging.
    """
    cleaned_pages = [
        PageContent(
            document_title=page.document_title,
            filename=page.filename,
            page_number=page.page_number,
            text=normalize_persian_text(page.text),
        )
        for page in pages
    ]
    logger.info("Preprocessed %d page(s)", len(cleaned_pages))
    return cleaned_pages


if __name__ == "__main__":
    # Small self-contained example — no PDF or config dependency needed,
    # so this module can be tested in complete isolation.
    sample_raw_text = (
        "ماده  ١:   دانشجويي   كه   واحدهاي   درسي   را    نگذرانده\u200c\u200c است\n\n\n\n"
        "بايد    مجدداً   ثبت\u200c نام   نمايد. "
    )

    print("--- BEFORE ---")
    print(repr(sample_raw_text))

    cleaned = normalize_persian_text(sample_raw_text)

    print("\n--- AFTER ---")
    print(repr(cleaned))
    print("\nHuman-readable result:")
    print(cleaned)
