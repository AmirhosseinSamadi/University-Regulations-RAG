"""
retriever.py

Hybrid Retrieval:
- Dense semantic search using FAISS
- Sparse keyword search using TF-IDF
- Reciprocal Rank Fusion (RRF)
- Debug logging for retrieval analysis
"""

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.chunking import Chunk
from src.config import settings
from src.embeddings import embed_query
from src.utils import get_logger
from src.vector_store import VectorStore


logger = get_logger(__name__)


# ============================================================
# Type Definitions
# ============================================================

QueryEmbedFn = Callable[[str], np.ndarray]


# ============================================================
# Retrieval Result
# ============================================================

@dataclass
class RetrievalResult:
    """
    Represents one retrieved document chunk.

    similarity_score:
        Final score used by the retrieval pipeline.

    dense_score:
        Semantic similarity from FAISS.

    sparse_score:
        Keyword similarity from TF-IDF.

    rrf_score:
        Reciprocal Rank Fusion score.
    """

    chunk: Chunk
    similarity_score: float

    dense_score: float = 0.0
    sparse_score: float = 0.0
    rrf_score: float = 0.0


# ============================================================
# Reciprocal Rank Fusion
# ============================================================

def compute_rrf(
    dense_ranks: List[str],
    sparse_ranks: List[str],
    k: int = 60,
) -> List[Tuple[str, float]]:
    """
    Combine dense and sparse ranked lists using
    Reciprocal Rank Fusion.

    RRF formula:

        score = 1 / (k + rank)

    A document appearing in both retrieval systems
    receives a higher combined score.
    """

    rrf_scores = {}

    # --------------------------------------------------------
    # Dense Retrieval Rankings
    # --------------------------------------------------------

    for rank, chunk_id in enumerate(dense_ranks):

        score = 1.0 / (k + rank + 1)

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0.0)
            + score
        )

    # --------------------------------------------------------
    # Sparse Retrieval Rankings
    # --------------------------------------------------------

    for rank, chunk_id in enumerate(sparse_ranks):

        score = 1.0 / (k + rank + 1)

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0.0)
            + score
        )

    # --------------------------------------------------------
    # Sort by Highest RRF Score
    # --------------------------------------------------------

    return sorted(
        rrf_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )


# ============================================================
# Main Retrieval Function
# ============================================================

def retrieve(
    question: str,
    vector_store: VectorStore,
    top_k: Optional[int] = None,
    similarity_threshold: Optional[float] = None,
    embed_fn: Optional[QueryEmbedFn] = None,
) -> List[RetrievalResult]:

    """
    Retrieve relevant document chunks using hybrid retrieval.

    Pipeline:

        Question
            ↓
        Dense FAISS Search
            +
        Sparse TF-IDF Search
            ↓
        Reciprocal Rank Fusion
            ↓
        Final Retrieval Results
    """

    # ========================================================
    # Validate Input
    # ========================================================

    if not question or not question.strip():

        raise ValueError(
            "Question must not be empty."
        )

    # ========================================================
    # Configuration
    # ========================================================

    top_k = (
        top_k
        if top_k is not None
        else settings.retrieval_top_k
    )

    similarity_threshold = (
        similarity_threshold
        if similarity_threshold is not None
        else settings.similarity_threshold
    )

    embed_fn = embed_fn or embed_query

    # We retrieve more candidates than the final number
    # so RRF has enough documents to combine.

    candidate_k = max(
        top_k * 3,
        15,
    )

    # ========================================================
    # 1. Dense Retrieval Using FAISS
    # ========================================================

    logger.info(
        "Starting dense retrieval for question: %r",
        question,
    )

    query_vector = embed_fn(question)

    dense_candidates = vector_store.search(
        query_vector,
        top_k=candidate_k,
    )

    # Map:
    #
    # chunk_id →
    # {
    #     chunk: Chunk,
    #     score: float
    # }

    dense_map = {}

    for chunk, score in dense_candidates:

        dense_map[chunk.chunk_id] = {
            "chunk": chunk,
            "score": float(score),
        }

    dense_ranked_ids = [
        chunk.chunk_id
        for chunk, _ in dense_candidates
    ]

    logger.info(
        "Dense retrieval returned %d candidates.",
        len(dense_candidates),
    )

    # ========================================================
    # 2. Sparse Retrieval Using TF-IDF
    # ========================================================

    logger.info(
        "Starting sparse TF-IDF retrieval."
    )

    chunks = vector_store.chunks

    corpus = [
        chunk.text
        for chunk in chunks
    ]

    # Persian-friendly tokenization:
    #
    # \w+ matches Unicode word characters,
    # including Persian characters.

    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\b\w+\b",
        lowercase=True,
        sublinear_tf=True,
    )

    # Build TF-IDF matrix

    tfidf_matrix = vectorizer.fit_transform(
        corpus
    )

    # Convert question into TF-IDF vector

    query_tfidf = vectorizer.transform(
        [question]
    )

    # Calculate cosine similarity
    #
    # Because TF-IDF vectors are normalized,
    # dot product equals cosine similarity.

    sparse_similarities = (
        tfidf_matrix @ query_tfidf.T
    ).toarray().ravel()

    # Select highest-scoring sparse results

    sparse_indices = np.argsort(
        sparse_similarities
    )[::-1][:candidate_k]

    sparse_map = {}

    sparse_ranked_ids = []

    for index in sparse_indices:

        score = float(
            sparse_similarities[index]
        )

        # Ignore documents with zero
        # keyword overlap.

        if score <= 0.0:
            continue

        chunk = chunks[index]

        sparse_map[chunk.chunk_id] = {
            "chunk": chunk,
            "score": score,
        }

        sparse_ranked_ids.append(
            chunk.chunk_id
        )

    logger.info(
        "Sparse retrieval returned %d candidates.",
        len(sparse_ranked_ids),
    )

    # ========================================================
    # 3. Reciprocal Rank Fusion
    # ========================================================

    fused_ranks = compute_rrf(
        dense_ranks=dense_ranked_ids,
        sparse_ranks=sparse_ranked_ids,
    )

    logger.info(
        "RRF produced %d combined candidates.",
        len(fused_ranks),
    )

    # ========================================================
    # 4. Build Final Results
    # ========================================================

    results: List[RetrievalResult] = []

    for chunk_id, rrf_score in fused_ranks:

        # Stop when enough results have been collected.

        if len(results) >= top_k:
            break

        chunk = None

        dense_score = 0.0
        sparse_score = 0.0

        # ----------------------------------------------------
        # Get Dense Information
        # ----------------------------------------------------

        if chunk_id in dense_map:

            chunk = dense_map[chunk_id]["chunk"]

            dense_score = dense_map[chunk_id]["score"]

        # ----------------------------------------------------
        # Get Sparse Information
        # ----------------------------------------------------

        if chunk_id in sparse_map:

            chunk = sparse_map[chunk_id]["chunk"]

            sparse_score = sparse_map[chunk_id]["score"]

        # Safety check

        if chunk is None:
            continue

        # ----------------------------------------------------
        # Final Relevance Decision
        # ----------------------------------------------------

        #
        # A document can be relevant in two ways:
        #
        # 1. Strong semantic similarity
        #
        # 2. Strong keyword overlap
        #
        # Therefore, we do not reject a document merely
        # because its dense score is slightly below the
        # threshold if TF-IDF found meaningful overlap.
        #

        if dense_score >= similarity_threshold:

            final_score = dense_score

        elif sparse_score > 0.0:

            final_score = max(
                dense_score,
                sparse_score,
            )

        else:

            continue

        # ----------------------------------------------------
        # Store Result
        # ----------------------------------------------------

        results.append(
            RetrievalResult(
                chunk=chunk,
                similarity_score=final_score,
                dense_score=dense_score,
                sparse_score=sparse_score,
                rrf_score=rrf_score,
            )
        )

    # ========================================================
    # 5. Debug Logging
    # ========================================================

    logger.info("=" * 80)

    logger.info(
        "QUESTION: %s",
        question,
    )

    logger.info(
        "FINAL RETRIEVED DOCUMENTS:"
    )

    for i, result in enumerate(results):

        logger.info(
            "\n"
            "RESULT %d\n"
            "Chunk ID: %s\n"
            "Dense score: %.4f\n"
            "Sparse score: %.4f\n"
            "RRF score: %.4f\n"
            "Text: %s",

            i + 1,

            result.chunk.chunk_id,

            result.dense_score,

            result.sparse_score,

            result.rrf_score,

            result.chunk.text[
                :500
            ].replace(
                "\n",
                " ",
            ),
        )

    logger.info("=" * 80)

    # ========================================================
    # Return Results
    # ========================================================

    return results