"""
app.py

"""

import streamlit as st
import datetime
from src.config import settings
from src.vector_store import VectorStore
from src.rag_pipeline import answer_question
from src.utils import get_logger

logger = get_logger(__name__)

st.set_page_config(
    page_title="مشاور هوشمند دانشگاه باهنر کرمان",
    page_icon="assets/logo.png",
    layout="wide",
)


st.markdown("""
<style>
    @import url('https://cdn.jsdelivr.net/gh/rastikerdar/vazirmatn@v33.0.0/Vazirmatn-font-face.css');
    * { font-family: 'Vazirmatn', sans-serif !important; }
    .stApp { direction: rtl; }
    .main-header { text-align: center; color: #1E3A8A; font-weight: 800; margin-bottom: 5px; }
    .sub-header { text-align: center; color: #6B7280; font-size: 1.1rem; margin-bottom: 30px; padding-bottom: 20px; border-bottom: 2px solid #E5E7EB; }
    [data-testid="stChatMessage"] { direction: rtl; background-color: #F9FAFB; border-radius: 15px; padding: 1rem; margin-bottom: 1rem; box-shadow: 0 2px 5px rgba(0,0,0,0.05); }
    [data-testid="stChatMessage"]:nth-child(odd) { background-color: #EFF6FF; }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-header'> سامانه هوشمند مشاوره تحصیلی</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>پاسخگوی دقیق سوالات شما بر اساس آیین‌نامه‌های رسمی دانشگاه</p>", unsafe_allow_html=True)


if "vector_store" not in st.session_state:
    with st.spinner("در حال راه‌اندازی دیتابیس اسناد..."):
        st.session_state.vector_store = VectorStore.load()


if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "سلام! من مشاور هوشمند دانشگاه شهید باهنر کرمان هستم. چه سوالی درباره قوانین، آیین‌نامه‌ها یا شرایط تحصیلی دارید؟"}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


if user_query := st.chat_input("سوال خود را اینجا بنویسید "):
    
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        try:
            # فراخوانی پایپ‌لاین اصلی شما
            result = answer_question(user_query, st.session_state.vector_store)
            
            # بررسی ارزیابی اسناد
            if not result.get("is_sufficient", False):
                warn_msg = f"اسناد پیدا شده برای پاسخ قطعی کافی نیستند. دلیل: {result.get('reasoning', 'نامشخص')}"
                st.warning(warn_msg)
                st.session_state.messages.append({"role": "assistant", "content": warn_msg})
            else:
                # تایپ کلمه‌به‌کلمه خروجی مدل روی صفحه
                full_response = st.write_stream(result["stream"])
                st.session_state.messages.append({"role": "assistant", "content": full_response})
                
                # نمایش اسناد مرجع در باکس کشویی
                with st.expander("📚 مشاهده ماده‌ها و اسناد مرجع (کلیک کنید)"):
                    for i, doc in enumerate(result.get("documents", [])):
                        # استخراج متن بر اساس ساختار Chunk شما
                        doc_text = doc.text if hasattr(doc, 'text') else str(doc)
                        st.info(f"سند {i+1}:\n\n{doc_text}")
                        
        except Exception as e:
            st.error(f"خطایی در پردازش رخ داد: {e}")
            logger.error(f"Pipeline error: {e}")