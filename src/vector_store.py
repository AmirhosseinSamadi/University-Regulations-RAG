"""
vector_store.py

Manages the FAISS index and chunk metadata.
Provides functionality to embed chunks, build the index, search, and save/load from disk.
"""
import pickle
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import faiss
import numpy as np

from src.chunking import Chunk
from src.config import settings
from src.embeddings import embed_texts
from src.utils import get_logger

logger = get_logger(__name__)

EmbedFn = Callable[[List[str]], np.ndarray]

class VectorStore:
    def __init__(self, index: faiss.Index, chunks: List[Chunk]):
        self.index = index
        self.chunks = chunks

    @classmethod
    def build(cls, chunks: List[Chunk], embed_fn: Optional[EmbedFn] = None) -> "VectorStore":
        if not chunks:
            raise ValueError("Cannot build a vector store with an empty chunk list.")
        
        embed_fn = embed_fn or embed_texts
        logger.info("Generating embeddings for %d chunks...", len(chunks))
        vectors = embed_fn([c.text for c in chunks])
        
        dim = vectors.shape[1]
        # Using IndexFlatIP since embed_texts already L2-normalizes the vectors (cosine similarity)
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)
        
        logger.info("Built FAISS index with dimension %d.", dim)
        return cls(index, chunks)

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        if self.index.ntotal == 0:
            return []
            
        # FAISS requires a 2D array: shape (1, dim)
        query_vector_2d = np.expand_dims(query_vector, axis=0).astype("float32")
        actual_k = min(top_k, self.index.ntotal)
        
        scores, indices = self.index.search(query_vector_2d, actual_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
            
        return results

    def save(self, index_dir: Optional[Path] = None) -> None:
        index_dir = index_dir or settings.index_dir
        index_dir.mkdir(parents=True, exist_ok=True)
        
        faiss.write_index(self.index, str(index_dir / "index.faiss"))
        with open(index_dir / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)
            
        logger.info("Saved vector store to '%s'", index_dir)

    @classmethod
    def load(cls, index_dir: Optional[Path] = None) -> "VectorStore":
        index_dir = index_dir or settings.index_dir
        faiss_path = index_dir / "index.faiss"
        chunks_path = index_dir / "chunks.pkl"
        
        if not faiss_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(
                f"Index files not found in '{index_dir}'. Run build_index.py first."
            )
            
        index = faiss.read_index(str(faiss_path))
        with open(chunks_path, "rb") as f:
            chunks = pickle.load(f)
            
        logger.info("Loaded vector store with %d chunks.", len(chunks))
        return cls(index, chunks)