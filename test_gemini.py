from src.config import settings
from google import genai

client = genai.Client(api_key=settings.gemini_api_key)

response = client.models.generate_content(
    model=settings.llm_model_name,
    contents="شرایط مشروطی چیه؟",
)
print(response.text)