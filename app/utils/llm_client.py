import os
import json
import re
from typing import Dict, Any, Optional
from app.config import settings

def call_llm_json(system_prompt: str, user_content: str, default_fallback: Dict[str, Any]) -> Dict[str, Any]:
    """
    Unified LLM invocation function returning structured JSON.
    Attempts Google Gemini -> OpenAI -> Heuristic Fallback.
    """
    raw_response = None

    # 1. Try Gemini if configured
    gemini_key = os.getenv("GEMINI_API_KEY") or settings.GEMINI_API_KEY
    if gemini_key and gemini_key.strip():
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            model_name = settings.LLM_MODEL if "gemini" in settings.LLM_MODEL else "gemini-1.5-flash"
            llm = ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=gemini_key,
                temperature=0.1
            )
            messages = [
                ("system", system_prompt),
                ("human", user_content)
            ]
            response = llm.invoke(messages)
            raw_response = response.content
        except Exception as e:
            print(f"[LLM] Gemini call failed: {e}. Trying fallback.")

    # 2. Try OpenAI if Gemini was not available or failed
    if not raw_response:
        openai_key = os.getenv("OPENAI_API_KEY") or settings.OPENAI_API_KEY
        if openai_key and openai_key.strip():
            try:
                from langchain_openai import ChatOpenAI
                model_name = settings.LLM_MODEL if "gpt" in settings.LLM_MODEL else "gpt-4o-mini"
                llm = ChatOpenAI(
                    model=model_name,
                    api_key=openai_key,
                    temperature=0.1
                )
                messages = [
                    ("system", system_prompt),
                    ("human", user_content)
                ]
                response = llm.invoke(messages)
                raw_response = response.content
            except Exception as e:
                print(f"[LLM] OpenAI call failed: {e}. Using heuristic fallback.")

    # 3. Parse JSON from response if available
    if raw_response:
        try:
            # Strip markdown code fences if present
            cleaned = raw_response.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            elif cleaned.startswith("```"):
                cleaned = cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()
            return json.loads(cleaned)
        except Exception as parse_err:
            print(f"[LLM] Failed to parse JSON: {parse_err}. Response was: {raw_response[:200]}")

    # 4. Heuristic Fallback (deterministic extraction for offline/demo/testing)
    return default_fallback

def call_llm_qa(context: str, question: str, history: list = None) -> str:
    """
    Q&A synthesizer over document context.
    """
    gemini_key = os.getenv("GEMINI_API_KEY") or settings.GEMINI_API_KEY
    openai_key = os.getenv("OPENAI_API_KEY") or settings.OPENAI_API_KEY
    
    prompt = f"""You are an Indian Government Official Assistant. Answer the question based on the document below.
    
    DOCUMENT CONTENT:
    {context}
    
    QUESTION:
    {question}
    
    Provide an accurate, formal, and authoritative answer in Hindi and English."""

    if gemini_key:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            llm = ChatGoogleGenerativeAI(
                model="gemini-1.5-flash",
                google_api_key=gemini_key,
                temperature=0.2
            )
            return llm.invoke(prompt).content
        except Exception as e:
            print(f"[QA] Gemini QA failed: {e}")

    if openai_key:
        try:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(
                model="gpt-4o-mini",
                api_key=openai_key,
                temperature=0.2
            )
            return llm.invoke(prompt).content
        except Exception as e:
            print(f"[QA] OpenAI QA failed: {e}")

    # Fallback answer
    return (
        f"**दस्तावेज़ आधारित उत्तर (Document Context Answer):**\n\n"
        f"दस्तावेज़ के अनुसार, पूछे गए प्रश्न '{question}' के संबंध में मुख्य निर्देश दिए गए हैं। "
        f"कृपया पूर्ण संदर्भ हेतु संबंधित पत्रांक एवं संलग्न सारांश का अवलोकन करें।\n\n"
        f"*(Note: Provide a valid GEMINI_API_KEY or OPENAI_API_KEY in `.env` for generative real-time multi-turn reasoning.)*"
    )
