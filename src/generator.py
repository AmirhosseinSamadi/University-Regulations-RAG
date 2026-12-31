"""
generator.py

Gemini generation for the University Regulations RAG system.
"""

from typing import List

from google import genai
from google.genai import types as genai_types

from src.retriever import RetrievalResult
from src.config import settings
from src.utils import get_logger


logger = get_logger(__name__)


class GenerationError(Exception):
    pass


client = genai.Client(api_key=settings.gemini_api_key)

SYSTEM_INSTRUCTION = (
    "You answer university regulation questions "
    "strictly using the provided documents."
)


def generate_answer(
    question: str,
    retrieved_results: List[RetrievalResult],
):

    if not retrieved_results:
        raise GenerationError(
            "هیچ سندی برای تولید پاسخ بازیابی نشده است."
        )

    context_parts = []

    for i, result in enumerate(retrieved_results):

        chunk = result.chunk

        article_number = (
            chunk.article_number
            if chunk.article_number
            else "نامشخص"
        )

        context_parts.append(
            f"""
--- سند {i + 1} ---
شماره ماده: {article_number}
امتیاز شباهت: {result.similarity_score:.3f}

{chunk.text}
"""
        )

    context_text = "\n".join(context_parts)

    prompt = f"""
شما یک دستیار هوشمند برای پاسخ‌گویی به پرسش‌های دانشجویان درباره قوانین و آیین‌نامه‌های دانشگاه هستید.

قوانین بسیار مهم:

1. فقط بر اساس متن اسناد ارائه‌شده پاسخ بده.
2. هیچ اطلاعاتی را از خودت اضافه نکن.
3. اگر پاسخ کامل سؤال در اسناد وجود ندارد، صادقانه بگو که اطلاعات کافی در اسناد موجود نیست.
4. پاسخ را به زبان فارسی روان و طبیعی بنویس.
5. پاسخ را مستقیم و واضح ارائه کن.
6. اگر شماره ماده در سند موجود است، آن را دقیقاً ذکر کن.
7. اگر چند ماده مرتبط هستند، ارتباط آن‌ها را توضیح بده.
8. اگر سؤال چند بخش دارد، به هر بخش جداگانه پاسخ بده.
9. متن اسناد را بی‌دلیل کپی نکن. آن را برای دانشجو توضیح بده.
10. در صورت وجود ابهام، درباره همان ابهام صادقانه توضیح بده.

اسناد رسمی موجود:

{context_text}

سؤال دانشجو:

{question}

اکنون پاسخ دقیق و مستند خود را به زبان فارسی بنویس.
"""

    try:

        response_stream = client.models.generate_content_stream(
            model=settings.llm_model_name,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.2,
                top_p=0.9,
                max_output_tokens=4096,
            ),
        )

        got_any_text = False

        for chunk in response_stream:
            if chunk.text:
                got_any_text = True
                yield chunk.text

        if not got_any_text:
            raise GenerationError(
                "مدل پاسخی تولید نکرد (احتمالاً به دلیل محدودیت طول پاسخ یا فیلتر ایمنی)."
            )

    except GenerationError:
        raise

    except Exception as e:

        logger.exception(
            "Gemini streaming generation failed."
        )

        raise GenerationError(
            f"خطا در تولید پاسخ توسط مدل: {e}"
        )