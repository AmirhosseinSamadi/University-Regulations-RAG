"""
config.py

Central configuration for the University Regulations RAG system.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from src.utils import get_logger

logger = get_logger(__name__)

load_dotenv()

class ConfigError(Exception):
    """Raised when required configuration is missing or invalid."""

@dataclass(frozen=True)
class Settings:
    # --- Paths ---
    project_root: Path = Path(__file__).resolve().parent.parent
    pdf_dir: Path = field(init=False)
    index_dir: Path = field(init=False)

    # --- Chunking ---
    chunk_min_tokens: int = 300
    chunk_max_tokens: int = 500
    chunk_overlap_tokens: int = 50

    # --- Embeddings ---
    embedding_model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"

    # --- Retrieval ---
    retrieval_top_k: int = 5
    similarity_threshold: float = 0.25

    # --- Generation ---
    openrouter_api_key: str = field(init=False, default="")
    together_api_key: str = field(init=False, default="")
    gemini_api_key: str = field(init=False, default="")

    llm_model_name: str = "gemini-flash-latest"
    llm_temperature: float = 0.1

    no_evidence_answer: str = "پاسخ این سؤال در اسناد موجود یافت نشد"

    def __post_init__(self):
        object.__setattr__(self, "pdf_dir", self.project_root / "data" / "pdfs")
        object.__setattr__(self, "index_dir", self.project_root / "data" / "index")
        object.__setattr__(self, "openrouter_api_key", os.getenv("OPENROUTER_API_KEY", ""))
        object.__setattr__(self, "together_api_key", os.getenv("TOGETHER_API_KEY", ""))
        object.__setattr__(self, "gemini_api_key", os.getenv("GEMINI_API_KEY", ""))

        if not self.gemini_api_key:
            logger.warning(
                "GEMINI_API_KEY is not set. Modules that call the LLM "
                "(generator.py) will fail until it's added to .env."
            )

        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.pdf_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Configuration loaded successfully.")

settings = Settings()