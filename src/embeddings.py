"""
embeddings.py

Wraps the sentence-transformers embedding model used to turn chunk
text (and later, user questions) into vectors for similarity search.

Scope is intentionally narrow: this module only encodes text into
vectors. It has no knowledge of chunks' metadata, FAISS, or retrieval
logic — those live in vector_store.py and retriever.py.
"""

import os

# این دو خط باید حتماً پیش از هرگونه ایمپورت از sentence_transformers یا transformers قرار گیرند
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import settings
from src.utils import get_logger

logger = get_logger(__name__)

# Loaded lazily and cached at module level. Loading a sentence-transformers
# model involves downloading/reading weights from disk, which is slow
# enough (seconds, not milliseconds) that we want to do it once per
# process, not once per encode() call.
_model: Optional[SentenceTransformer] = None


def get_embedding_model() -> SentenceTransformer:
    """
    Return the shared embedding model instance, loading it on first use.

    Returns:
        A SentenceTransformer instance for settings.embedding_model_name.
    """
    global _model
    if _model is None:
        logger.info("Loading embedding model '%s'...", settings.embedding_model_name)
        _model = SentenceTransformer(settings.embedding_model_name)
        logger.info("Embedding model loaded.")
    return _model


def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Encode a list of texts into L2-normalized embedding vectors.

    Args:
        texts: List of strings to encode (e.g. chunk texts).

    Returns:
        A (len(texts), embedding_dim) float32 array. Vectors are
        L2-normalized so that a plain dot product between two rows
        equals their cosine similarity — this lets vector_store.py use
        a simple inner-product FAISS index rather than a cosine-specific
        one.
    """
    if not texts:
        return np.empty((0, 0), dtype="float32")

    model = get_embedding_model()
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.astype("float32")


def embed_query(query: str) -> np.ndarray:
    """
    Encode a single query string the same way chunk text is encoded.
    """
    return embed_texts([query])[0]


def count_tokens(text: str) -> int:
    """
    Count tokens in `text` using the actual embedding model's tokenizer.
    """
    if not text:
        return 0
    model = get_embedding_model()
    return len(model.tokenizer.encode(text, add_special_tokens=False))