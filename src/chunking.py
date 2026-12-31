"""
chunking.py

Splits preprocessed page text into retrievable chunks, each carrying
the metadata required for citation: document title, article number,
page number, and publication date (if found).

Splitting strategy, in order:
  1. Split on article boundaries ("ماده N") — the natural semantic
     unit in a regulation document.
  2. Any article too long for the token budget is split further,
     packing whole sentences (never mid-sentence) into windows sized
     between chunk_min_tokens and chunk_max_tokens, with sentence-level
     overlap between consecutive windows.
  3. Very small resulting chunks are merged with an adjacent chunk in
     the same document, as long as the merge doesn't exceed the max
     token budget — this avoids producing e.g. a 5-word chunk that
     carries almost no retrievable signal on its own.

Token counts use the actual embedding model's tokenizer (via
embeddings.count_tokens) so chunk sizes are exact, not approximated.
Every public function accepts an optional count_tokens_fn override so
this module can be tested with a lightweight stand-in counter, without
needing the real model downloaded — see the __main__ block.
"""

import re
from dataclasses import dataclass
from itertools import groupby
from typing import Callable, List, Optional, Tuple

from src.config import settings
from src.embeddings import count_tokens as embedding_count_tokens
from src.pdf_loader import PageContent
from src.utils import get_logger

logger = get_logger(__name__)

# Matches Persian article markers like "ماده ۱" or "ماده12" (digits in
# either Persian or Latin form, since not every document is guaranteed
# to have passed through preprocess.py's digit normalization first).
ARTICLE_PATTERN = re.compile(r"ماده\s*[۰-۹\d]+")

# Matches a Persian (Shamsi) date in the common "۱۳۹۹/۰۲/۱۰" or
# "۱۳۹۹-۰۲-۱۰" form. Best-effort: regulation PDFs don't have a
# guaranteed place a date appears, so we scan the whole document once
# and take the first match.
DATE_PATTERN = re.compile(r"۱[۳۴][۰-۹]{2}[/\-][۰-۹]{1,2}[/\-][۰-۹]{1,2}")

# Splits a paragraph into sentence-like units, keeping the terminating
# punctuation attached to the sentence it ends. The trailing
# alternative (no terminator) catches a final sentence with no
# closing punctuation, which is common in extracted PDF text.
SENTENCE_PATTERN = re.compile(r"[^.!؟]*[.!؟]+|[^.!؟]+$")

TokenCounter = Callable[[str], int]


@dataclass
class Chunk:
    """A single retrievable unit of text plus its citation metadata."""

    chunk_id: str
    document_title: str
    filename: str
    article_number: Optional[str]
    page_number: int
    publication_date: Optional[str]
    text: str


@dataclass
class _SentenceUnit:
    """A sentence within a document, with its absolute character offsets."""

    text: str
    starts_new_paragraph: bool
    start_offset: int
    end_offset: int


@dataclass
class _PendingChunk:
    """
    A chunk still being assembled, before merging small neighbors and
    before final chunk_id assignment. Same fields as Chunk minus the id.
    """

    document_title: str
    filename: str
    article_number: Optional[str]
    page_number: int
    publication_date: Optional[str]
    text: str


def _extract_publication_date(full_text: str) -> Optional[str]:
    """Find the first Persian-date-shaped substring in a document, if any."""
    match = DATE_PATTERN.search(full_text)
    return match.group() if match else None


def _build_page_offsets(pages: List[PageContent]) -> List[Tuple[int, int]]:
    """
    Build a lookup of (character_start_offset, page_number) for a
    document's concatenated text, so any character offset can be
    traced back to the page it falls on.
    """
    offsets = []
    cursor = 0
    for page in pages:
        offsets.append((cursor, page.page_number))
        cursor += len(page.text) + 2  # +2 accounts for the "\n\n" join separator
    return offsets


def _page_for_offset(offsets: List[Tuple[int, int]], char_offset: int) -> int:
    """Return the page number whose text range contains char_offset."""
    page_number = offsets[0][1]
    for start, pnum in offsets:
        if start <= char_offset:
            page_number = pnum
        else:
            break
    return page_number


def _split_into_sentence_units(segment_text: str, base_offset: int) -> List[_SentenceUnit]:
    """
    Break a segment of text into sentence units, tracking each unit's
    absolute character offset (relative to the full document text) so
    later we can map any chunk of sentences back to a page range.

    Paragraphs (separated by "\\n\\n") are split first and processed
    independently, so a sentence never accidentally spans across what
    was originally a paragraph break.
    """
    units: List[_SentenceUnit] = []
    cursor = 0  # offset within segment_text

    for p_idx, paragraph in enumerate(segment_text.split("\n\n")):
        paragraph_offset = cursor
        cursor += len(paragraph) + 2  # account for the "\n\n" separator we split on

        if not paragraph.strip():
            continue

        for m_idx, match in enumerate(SENTENCE_PATTERN.finditer(paragraph)):
            sentence = match.group().strip()
            if not sentence:
                continue
            units.append(
                _SentenceUnit(
                    text=sentence,
                    starts_new_paragraph=(m_idx == 0 and p_idx > 0),
                    start_offset=base_offset + paragraph_offset + match.start(),
                    end_offset=base_offset + paragraph_offset + match.end(),
                )
            )

    return units


def _render_units(units: List[_SentenceUnit]) -> str:
    """Re-join sentence units into chunk text, restoring paragraph breaks."""
    pieces = []
    for i, unit in enumerate(units):
        if i == 0:
            pieces.append(unit.text)
        elif unit.starts_new_paragraph:
            pieces.append("\n\n" + unit.text)
        else:
            pieces.append(" " + unit.text)
    return "".join(pieces)


def _pack_sentence_units(
    units: List[_SentenceUnit],
    max_tokens: int,
    overlap_tokens: int,
    count_tokens_fn: TokenCounter,
) -> List[Tuple[str, int, int]]:
    """
    Greedily pack whole sentences into windows of at most max_tokens,
    carrying trailing sentences forward as overlap context for the next
    window. Returns (text, start_offset, end_offset) per window.

    Packing by whole sentences (rather than fixed word counts) means a
    chunk boundary never lands mid-sentence — important both for
    retrieval quality and for not showing the user a citation that
    starts or ends on a fragment.
    """
    results: List[Tuple[str, int, int]] = []
    current: List[_SentenceUnit] = []
    current_tokens = 0

    def flush() -> None:
        if not current:
            return
        text = _render_units(current)
        results.append((text, current[0].start_offset, current[-1].end_offset))

    i = 0
    n = len(units)
    while i < n:
        unit = units[i]
        unit_tokens = count_tokens_fn(unit.text)

        if current and current_tokens + unit_tokens > max_tokens:
            flush()
            # Carry trailing sentences forward as overlap, up to overlap_tokens worth.
            overlap_units: List[_SentenceUnit] = []
            overlap_count = 0
            for u in reversed(current):
                u_tokens = count_tokens_fn(u.text)
                if overlap_count + u_tokens > overlap_tokens:
                    break
                overlap_units.insert(0, u)
                overlap_count += u_tokens
            current = overlap_units
            current_tokens = overlap_count
            continue  # retry adding this same sentence to the fresh window

        current.append(unit)
        current_tokens += unit_tokens
        i += 1

    flush()
    return results


def _merge_article_numbers(a: Optional[str], b: Optional[str]) -> Optional[str]:
    """Combine two chunks' article numbers when merging them together."""
    if a is None:
        return b
    if b is None:
        return a
    if a == b:
        return a
    return f"{a}، {b}"


def _combine_pending(a: _PendingChunk, b: _PendingChunk) -> _PendingChunk:
    """
    Merge two adjacent pending chunks (assumed same document) into one.

    page_number takes the earlier of the two chunks' pages. Note this
    means a merged chunk spanning multiple pages will only cite its
    starting page — a deliberate simplification in exchange for a
    single page_number field, at the cost of full-range precision for
    merged, multi-page chunks.
    """
    return _PendingChunk(
        document_title=a.document_title,
        filename=a.filename,
        article_number=_merge_article_numbers(a.article_number, b.article_number),
        page_number=min(a.page_number, b.page_number),
        publication_date=a.publication_date or b.publication_date,
        text=a.text + "\n\n" + b.text,
    )


def _merge_small_pending_chunks(
    pending: List[_PendingChunk],
    min_tokens: int,
    max_tokens: int,
    count_tokens_fn: TokenCounter,
) -> List[_PendingChunk]:
    """
    Merge chunks smaller than min_tokens into a neighboring chunk, as
    long as the combined size doesn't exceed max_tokens.

    A tiny standalone chunk (e.g. a two-sentence article) carries
    little retrievable signal on its own and can dilute the vector
    index with near-duplicate-looking short entries. Merging forward
    into the next chunk is tried first; if a small chunk is left over
    at the very end of the document (nothing after it to merge with),
    it's merged backward into the previous chunk instead.
    """
    if not pending:
        return pending

    merged: List[_PendingChunk] = []
    i = 0
    n = len(pending)

    while i < n:
        current = pending[i]
        while count_tokens_fn(current.text) < min_tokens and i + 1 < n:
            candidate = _combine_pending(current, pending[i + 1])
            if count_tokens_fn(candidate.text) > max_tokens:
                break
            current = candidate
            i += 1
        merged.append(current)
        i += 1

    # If the last chunk is still too small (nothing left to merge forward
    # into), fall back to merging it backward into the previous one.
    if len(merged) >= 2 and count_tokens_fn(merged[-1].text) < min_tokens:
        candidate = _combine_pending(merged[-2], merged[-1])
        if count_tokens_fn(candidate.text) <= max_tokens:
            merged[-2] = candidate
            merged.pop()

    return merged


def chunk_document(
    pages: List[PageContent],
    count_tokens_fn: Optional[TokenCounter] = None,
) -> List[Chunk]:
    """
    Chunk all pages belonging to a single document.

    Args:
        pages: Pages for one document (same filename), in page order.
        count_tokens_fn: Token-counting function to use. Defaults to
            the real embedding model's tokenizer (embeddings.count_tokens).
            Overridable so this module can be unit-tested without
            loading the actual model — see the __main__ block.

    Returns:
        List of Chunk objects covering the whole document.
    """
    if not pages:
        return []

    count_tokens_fn = count_tokens_fn or embedding_count_tokens

    document_title = pages[0].document_title
    filename = pages[0].filename

    full_text = "\n\n".join(page.text for page in pages)
    offsets = _build_page_offsets(pages)
    publication_date = _extract_publication_date(full_text)

    matches = list(ARTICLE_PATTERN.finditer(full_text))

    # (article_number, start_offset, segment_text) for each piece to process
    segments: List[Tuple[Optional[str], int, str]] = []

    if not matches:
        # No article markers at all — fall back to chunking the whole
        # document purely by token budget. Keeps the system working
        # (rather than crashing) on documents that don't follow the
        # "ماده N" convention, at the cost of article-level citation
        # for that document.
        logger.warning(
            "No article markers found in '%s'; falling back to token-based chunking only",
            filename,
        )
        segments.append((None, 0, full_text))
    else:
        if matches[0].start() > 0:
            preamble = full_text[: matches[0].start()].strip()
            if preamble:
                segments.append((None, 0, preamble))

        for i, match in enumerate(matches):
            start = match.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
            segments.append((match.group().strip(), start, full_text[start:end]))

    pending: List[_PendingChunk] = []

    for article_number, start_offset, segment_text in segments:
        segment_text = segment_text.strip()
        if not segment_text:
            continue

        segment_tokens = count_tokens_fn(segment_text)

        if segment_tokens <= settings.chunk_max_tokens:
            # Fits in one chunk as-is — no need to split sentences apart.
            windows = [(segment_text, start_offset, start_offset + len(segment_text))]
        else:
            sentence_units = _split_into_sentence_units(segment_text, start_offset)
            windows = _pack_sentence_units(
                sentence_units, settings.chunk_max_tokens, settings.chunk_overlap_tokens, count_tokens_fn
            )

        for window_text, window_start, window_end in windows:
            pending.append(
                _PendingChunk(
                    document_title=document_title,
                    filename=filename,
                    article_number=article_number,
                    page_number=_page_for_offset(offsets, window_start),
                    publication_date=publication_date,
                    text=window_text,
                )
            )

    pending = _merge_small_pending_chunks(
        pending, settings.chunk_min_tokens, settings.chunk_max_tokens, count_tokens_fn
    )

    chunks = [
        Chunk(
            chunk_id=f"{filename}::{i + 1}",
            document_title=p.document_title,
            filename=p.filename,
            article_number=p.article_number,
            page_number=p.page_number,
            publication_date=p.publication_date,
            text=p.text,
        )
        for i, p in enumerate(pending)
    ]

    logger.info("Chunked '%s' into %d chunk(s)", filename, len(chunks))
    return chunks


def chunk_pages(
    pages: List[PageContent],
    count_tokens_fn: Optional[TokenCounter] = None,
) -> List[Chunk]:
    """
    Chunk pages from one or more documents.

    Pages are grouped by filename first (so multi-document batches from
    pdf_loader.load_all_pdfs() are handled correctly), then each
    document is chunked independently via chunk_document().

    Args:
        pages: Preprocessed pages, possibly spanning multiple documents.
        count_tokens_fn: See chunk_document.

    Returns:
        Combined list of Chunk objects across all documents.
    """
    all_chunks: List[Chunk] = []
    pages_sorted = sorted(pages, key=lambda p: (p.filename, p.page_number))

    for filename, group in groupby(pages_sorted, key=lambda p: p.filename):
        doc_pages = list(group)
        all_chunks.extend(chunk_document(doc_pages, count_tokens_fn=count_tokens_fn))

    return all_chunks


if __name__ == "__main__":
    # Self-contained example. Uses a lightweight whitespace-word-count
    # stand-in for token counting (rather than the real embedding
    # tokenizer) so this file can be run offline, with no model
    # download required, purely to exercise the chunking LOGIC. In
    # production, chunk_pages()/chunk_document() default to the real
    # tokenizer via embeddings.count_tokens automatically.
    def fake_word_count_tokenizer(text: str) -> int:
        return len(text.split())

    long_article_sentences = " ".join(
        f"این جمله شماره {i} برای آزمایش طول ماده است." for i in range(1, 80)
    )

    sample_pages = [
        PageContent(
            document_title="Azmoon Regulations",
            filename="azmoon.pdf",
            page_number=1,
            text=(
                "این آیین نامه مصوب ۱۳۹۹/۰۲/۱۰ می باشد.\n\n"
                f"ماده ۱: {long_article_sentences}"
            ),
        ),
        PageContent(
            document_title="Azmoon Regulations",
            filename="azmoon.pdf",
            page_number=2,
            text="ماده ۲: غیبت بیش از سه شانزدهم جلسات به منزله حذف درس است.",
        ),
        PageContent(
            document_title="Azmoon Regulations",
            filename="azmoon.pdf",
            page_number=3,
            text="ماده ۳: نمره قبولی هر درس ۱۰ از ۲۰ است.",
        ),
    ]

    chunks = chunk_pages(sample_pages, count_tokens_fn=fake_word_count_tokenizer)

    print(f"Total chunks produced: {len(chunks)}\n")
    for c in chunks:
        approx_tokens = fake_word_count_tokenizer(c.text)
        print(
            f"[{c.chunk_id}] article={c.article_number} "
            f"page={c.page_number} date={c.publication_date} "
            f"approx_tokens={approx_tokens}"
        )
        print(c.text[:120] + ("..." if len(c.text) > 120 else ""))
        print()
