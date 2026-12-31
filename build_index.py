"""
build_index.py

Orchestrates the data ingestion pipeline:
Loads PDFs -> Normalizes Text -> Chunks -> Embeds -> Saves to FAISS.
"""
import sys
from src.config import settings
from src.pdf_loader import load_all_pdfs
from src.preprocess import preprocess_pages
from src.chunking import chunk_pages
from src.vector_store import VectorStore
from src.utils import get_logger

logger = get_logger("build_index")

def main():
    logger.info("Starting ingestion and index building pipeline...")

    # 1. Load PDFs
    logger.info("Loading PDFs from %s...", settings.pdf_dir)
    raw_pages = load_all_pdfs(settings.pdf_dir)
    if not raw_pages:
        logger.error("No PDFs found. Place files in '%s' and try again.", settings.pdf_dir)
        sys.exit(1)

    # 2. Preprocess text
    logger.info("Preprocessing and normalizing text...")
    normalized_pages = preprocess_pages(raw_pages)

    # 3. Chunk pages
    logger.info("Segmenting pages into chunks...")
    chunks = chunk_pages(normalized_pages)
    if not chunks:
        logger.error("No chunks generated. Check PDF contents.")
        sys.exit(1)

    # 4. Build Vector Store
    logger.info("Generating embeddings and building FAISS index...")
    try:
        vector_store = VectorStore.build(chunks)
    except Exception as e:
        logger.error("Failed to build vector store: %s", e)
        sys.exit(1)

    # 5. Save the Vector Store
    logger.info("Saving index to disk...")
    try:
        vector_store.save()
        logger.info("✅ Successfully built and saved the vector index!")
    except Exception as e:
        logger.error("Failed to save vector store: %s", e)
        sys.exit(1)

if __name__ == "__main__":
    main()