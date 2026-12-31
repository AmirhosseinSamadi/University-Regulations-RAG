"""
pdf_loader.py

Extracts raw text from university regulation PDFs, page by page.

Scope is intentionally narrow: this module only *reads* PDFs and
returns raw text plus citation metadata (document title, filename,
page number). It does NOT clean/normalize text (see preprocess.py)
and does NOT split text into chunks (see chunking.py). Keeping
extraction separate from cleaning means the original, untouched page
text is always available if something looks wrong further down the
pipeline.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import fitz  # PyMuPDF

from src.config import settings
from src.utils import get_logger

logger = get_logger(__name__)


@dataclass
class PageContent:
    """
    Raw text extracted from a single PDF page, plus the metadata needed
    to cite it later.

    page_number is 1-indexed (not 0-indexed like PyMuPDF internally
    uses) because that matches how a human would reference "page 3"
    of a document when citing a source.
    """

    document_title: str
    filename: str
    page_number: int
    text: str


def _derive_document_title(pdf_path: Path) -> str:
    """
    Turn a filename into a human-readable document title.

    Example: "azmoon_regulations.pdf" -> "Azmoon Regulations"

    This is a simple filename-based heuristic rather than an attempt to
    read a "real" title from PDF metadata or the first page — university
    regulation PDFs rarely have reliable embedded metadata, and parsing
    a title out of page content is fragile. Renaming files sensibly
    before adding them to data/pdfs/ is the practical solution here.
    """
    return pdf_path.stem.replace("_", " ").replace("-", " ").strip().title()


def load_pdf(pdf_path: Path) -> Optional[List[PageContent]]:
    """
    Extract text from every page of a single PDF file.

    Args:
        pdf_path: Path to a .pdf file.

    Returns:
        One PageContent entry per page, in page order, or None if the
        file could not be opened/read (e.g. corrupted, encrypted,
        or not a valid PDF). Pages with no extractable text (e.g. a
        blank or purely image-based page) are still included with an
        empty string, rather than skipped, to keep page numbering
        accurate for citation purposes.
    """
    if not pdf_path.exists():
        logger.error("PDF not found, skipping: %s", pdf_path)
        return None

    document_title = _derive_document_title(pdf_path)
    pages: List[PageContent] = []

    try:
        # Context manager ensures the file handle is released even if
        # extraction fails partway through a large/corrupted PDF.
        with fitz.open(pdf_path) as doc:
            for page_index, page in enumerate(doc):
                text = page.get_text("text")
                pages.append(
                    PageContent(
                        document_title=document_title,
                        filename=pdf_path.name,
                        page_number=page_index + 1,  # 0-indexed -> 1-indexed
                        text=text,
                    )
                )
    except fitz.FileDataError as e:
        # Covers corrupted files, unsupported encryption, and other
        # cases where PyMuPDF can't parse the PDF structure at all.
        logger.error("Could not read '%s' (corrupted or unsupported): %s", pdf_path.name, e)
        return None
    except Exception as e:
        # Broad catch is intentional here: this function is used in a
        # batch loop (load_all_pdfs) where one unexpected failure on a
        # single file should not crash the entire ingestion run.
        logger.error("Unexpected error reading '%s': %s", pdf_path.name, e)
        return None

    logger.info("Loaded '%s': %d page(s)", pdf_path.name, len(pages))
    return pages


def load_all_pdfs(pdf_dir: Optional[Path] = None) -> List[PageContent]:
    """
    Load every PDF found in a directory (non-recursive).

    Args:
        pdf_dir: Directory to scan for .pdf files. Defaults to
            settings.pdf_dir (data/pdfs/) if not provided.

    Returns:
        Combined list of PageContent across all successfully-read
        PDFs, in alphabetical filename order (for deterministic,
        repeatable index builds). Files that fail to load are logged
        and skipped rather than aborting the whole batch.
    """
    pdf_dir = pdf_dir or settings.pdf_dir
    pdf_files = sorted(pdf_dir.glob("*.pdf"))

    if not pdf_files:
        logger.warning("No PDF files found in '%s'", pdf_dir)
        return []

    all_pages: List[PageContent] = []
    failed_files: List[str] = []

    for pdf_path in pdf_files:
        pages = load_pdf(pdf_path)
        if pages is None:
            failed_files.append(pdf_path.name)
            continue
        all_pages.extend(pages)

    logger.info(
        "Loaded %d/%d PDF file(s), %d page(s) total",
        len(pdf_files) - len(failed_files),
        len(pdf_files),
        len(all_pages),
    )
    if failed_files:
        logger.warning("Skipped %d unreadable file(s): %s", len(failed_files), failed_files)

    return all_pages


if __name__ == "__main__":
    # Quick manual test: drop any PDF into data/pdfs/ and run this file
    # directly (`python -m src.pdf_loader`) to confirm extraction works
    # before wiring it into the rest of the pipeline.
    pages = load_all_pdfs()

    if not pages:
        print(f"No PDFs found in {settings.pdf_dir}. Add a .pdf file and re-run.")
    else:
        first_page = pages[0]
        print(f"Total pages extracted: {len(pages)}")
        print(f"Document title: {first_page.document_title}")
        print(f"--- Preview of {first_page.filename}, page {first_page.page_number} ---")
        print(first_page.text[:500])
