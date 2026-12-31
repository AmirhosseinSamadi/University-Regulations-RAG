from src.config import settings
from google import genai
from google.genai import types as genai_types

client = genai.Client(api_key=settings.gemini_api_key)

response_stream = client.models.generate_content_stream(
    model=settings.llm_model_name,
    contents="شرایط حذف اضطراری چیه؟",
    config=genai_types.GenerateContentConfig(
        system_instruction="You answer university regulation questions strictly using the provided documents.",
        temperature=0.2,
        top_p=0.9,
        max_output_tokens=4096,
    ),
)

for chunk in response_stream:
    print("---chunk---")
    print("text:", repr(chunk.text))
    if chunk.candidates:
        print("finish_reason:", chunk.candidates[0].finish_reason)
        print("safety_ratings:", chunk.candidates[0].safety_ratings)
    if hasattr(chunk, "prompt_feedback"):
        print("prompt_feedback:", chunk.prompt_feedback)