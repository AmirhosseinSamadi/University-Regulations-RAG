from typing import Dict, Any

from src.config import settings
from src.generator import GenerationError, generate_answer
from src.retriever import retrieve
from src.utils import get_logger
from src.vector_store import VectorStore


logger = get_logger(__name__)


def answer_question(
    question: str,
    vector_store: VectorStore,
) -> Dict[str, Any]:

    results = retrieve(
        question,
        vector_store,
    )

    if not results:

        logger.info(
            "No documents passed retrieval filtering."
        )

        return {
            "is_sufficient": False,
            "reasoning": (
                "هیچ سند مرتبطی با امتیاز کافی بازیابی نشد."
            ),
            "stream": None,
            "documents": [],
        }

    logger.info(
        "Retrieved %d documents for question: %s",
        len(results),
        question,
    )

    try:

        answer_stream = generate_answer(
            question,
            results,
        )

    except GenerationError as e:

        logger.error(
            "Answer generation failed: %s",
            e,
        )

        return {
            "is_sufficient": False,
            "reasoning": str(e),
            "stream": None,
            "documents": [
                result.chunk
                for result in results
            ],
        }

    return {
        "is_sufficient": True,
        "reasoning": (
            "پاسخ بر اساس اسناد بازیابی‌شده تولید شد."
        ),
        "stream": answer_stream,
        "documents": [
            result.chunk
            for result in results
        ],
    }