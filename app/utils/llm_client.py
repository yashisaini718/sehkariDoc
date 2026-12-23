import os
import json
from contextvars import ContextVar
from typing import Dict, Any, List, Optional, Tuple
from dotenv import dotenv_values
from app.config import BASE_DIR, settings
from app.utils.logger import get_logger

logger = get_logger("app.llm")

_ENV_FILE = BASE_DIR / ".env"
DEFAULT_GEMINI_FALLBACK_MODEL = "gemini-2.5-flash"

def _get_llm_config() -> Tuple[str, str, Optional[str], Optional[str]]:
    """
    Reads LLM_PROVIDER, LLM_MODEL, and API keys from .env (with env/settings fallback)
    so changes in .env take effect immediately without stale cached values.
    """
    env_file_vals = dotenv_values(_ENV_FILE) if _ENV_FILE.exists() else {}

    def _get(key: str, default: Any = None) -> Optional[str]:
        val = env_file_vals.get(key)
        if val is None:
            val = os.getenv(key)
        if val is None:
            val = default
        return val.strip() if isinstance(val, str) else val

    provider = (_get("LLM_PROVIDER", settings.LLM_PROVIDER) or "").lower()
    model = _get("LLM_MODEL", settings.LLM_MODEL) or ""
    gemini_key = _get("GEMINI_API_KEY", settings.GEMINI_API_KEY)
    openai_key = _get("OPENAI_API_KEY", settings.OPENAI_API_KEY)
    return provider, model, gemini_key, openai_key

def _invoke_configured_llm(label: str, messages: Any, temperature: float) -> Optional[str]:
    """
    Invokes ONLY the provider and model configured in .env (LLM_PROVIDER / LLM_MODEL).
    Returns extracted plain text, or None to trigger deterministic fallback.
    """
    provider, model_name, gemini_key, openai_key = _get_llm_config()

    if provider == "mock":
        logger.info("[LLM][%s] LLM_PROVIDER=mock, skipping API call", label)
        return None

    if provider == "gemini":
        if not gemini_key:
            logger.warning("[LLM][%s] LLM_PROVIDER=gemini but GEMINI_API_KEY is missing", label)
            return None
        from langchain_google_genai import ChatGoogleGenerativeAI
        primary_model = model_name or DEFAULT_GEMINI_FALLBACK_MODEL
        models_to_try = [primary_model]
        if primary_model != DEFAULT_GEMINI_FALLBACK_MODEL:
            models_to_try.append(DEFAULT_GEMINI_FALLBACK_MODEL)

        for idx, candidate_model in enumerate(models_to_try):
            try:
                llm = ChatGoogleGenerativeAI(
                    model=candidate_model,
                    google_api_key=gemini_key,
                    temperature=temperature,
                    timeout=60,
                    max_retries=1,
                )
                role = "primary" if idx == 0 else "fallback"
                logger.info("[LLM][%s] Calling gemini/%s (%s)", label, candidate_model, role)
                response = llm.invoke(messages)
                _record_usage(label, "gemini", candidate_model, response)
                return _extract_text_content(response.content)
            except Exception as e:
                logger.warning("[LLM][%s] Gemini (%s) call failed: %s", label, candidate_model, e)
        return None

    if provider == "openai":
        if not openai_key:
            logger.warning("[LLM][%s] LLM_PROVIDER=openai but OPENAI_API_KEY is missing", label)
            return None
        if not model_name:
            logger.warning("[LLM][%s] LLM_PROVIDER=openai but LLM_MODEL is empty", label)
            return None
        try:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(
                model=model_name,
                api_key=openai_key,
                temperature=temperature,
                timeout=60,
                max_retries=1,
            )
            logger.info("[LLM][%s] Calling openai/%s", label, model_name)
            response = llm.invoke(messages)
            _record_usage(label, "openai", model_name, response)
            return _extract_text_content(response.content)
        except Exception as e:
            logger.warning("[LLM][%s] OpenAI (%s) call failed: %s", label, model_name, e)
            return None

    logger.warning("[LLM][%s] Unknown LLM_PROVIDER=%r (expected 'gemini', 'openai', or 'mock')", label, provider)
    return None

_token_tracker: ContextVar[Optional[List[Dict[str, Any]]]] = ContextVar("token_tracker", default=None)

def start_token_tracking() -> None:
    """Starts collecting per-call token usage for the current pipeline/request context."""
    _token_tracker.set([])

def finish_token_tracking() -> Dict[str, Any]:
    """Returns aggregated token usage for the current context and resets the tracker."""
    calls = _token_tracker.get() or []
    _token_tracker.set(None)
    return {
        "input_tokens": sum(c["input_tokens"] for c in calls),
        "output_tokens": sum(c["output_tokens"] for c in calls),
        "thinking_tokens": sum(c["thinking_tokens"] for c in calls),
        "total_tokens": sum(c["total_tokens"] for c in calls),
        "calls": calls,
    }

def _extract_token_usage(response: Any) -> Dict[str, int]:
    meta = getattr(response, "usage_metadata", None) or {}
    output_details = meta.get("output_token_details") or {}
    input_tokens = int(meta.get("input_tokens", 0) or 0)
    output_tokens = int(meta.get("output_tokens", 0) or 0)
    thinking_tokens = int(output_details.get("reasoning", 0) or 0)
    total_tokens = int(meta.get("total_tokens", input_tokens + output_tokens) or 0)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "thinking_tokens": thinking_tokens,
        "total_tokens": total_tokens,
    }

def _record_usage(label: str, provider: str, model: str, response: Any) -> None:
    usage = _extract_token_usage(response)
    entry = {"agent": label, "provider": provider, "model": model, **usage}
    thinking_str = f" (thinking={usage['thinking_tokens']})" if usage["thinking_tokens"] else ""
    logger.info(
        "[LLM][%s] (%s/%s) tokens: input=%d, output=%d%s, total=%d | usage_metadata=%s",
        label,
        provider,
        model,
        usage["input_tokens"],
        usage["output_tokens"],
        thinking_str,
        usage["total_tokens"],
        getattr(response, "usage_metadata", None),
    )
    tracker = _token_tracker.get()
    if tracker is not None:
        tracker.append(entry)

def _extract_text_content(content: Any) -> str:
    """
    Normalizes LLM message content to plain text.
    Newer Gemini / langchain-google-genai responses return a list of content
    blocks (e.g. [{'type': 'text', 'text': '...', 'extras': {...}}]) instead of str.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                item_type = item.get("type")
                if item_type == "text" or (item_type is None and "text" in item):
                    parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content)

def call_llm_json(
    system_prompt: str,
    user_content: str,
    default_fallback: Dict[str, Any],
    label: str = "llm_json",
) -> Dict[str, Any]:
    """
    Unified LLM invocation function returning structured JSON.
    Uses only the LLM_PROVIDER and LLM_MODEL configured in .env, falling back
    to deterministic heuristics if disabled or unavailable.
    """
    messages = [
        ("system", system_prompt),
        ("human", user_content),
    ]
    raw_response = _invoke_configured_llm(label, messages, temperature=0.1)

    if raw_response:
        logger.info("[LLM][%s] Raw output:\n%s", label, raw_response)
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
            logger.error("[LLM][%s] Failed to parse JSON: %s. Response was: %s", label, parse_err, raw_response[:500])

    # Heuristic Fallback (deterministic extraction for offline/demo/testing)
    logger.info("[LLM][%s] Using heuristic fallback output", label)
    return default_fallback

def call_llm_qa(context: str, question: str, history: list = None) -> str:
    """
    Q&A synthesizer over document context using the configured LLM_PROVIDER / LLM_MODEL.
    """
    prompt = f"""You are an Indian Government Official Assistant. Answer the question based on the document below.
    
    DOCUMENT CONTENT:
    {context}
    
    QUESTION:
    {question}
    
    Provide an accurate, formal, and authoritative answer in Hindi and English."""

    answer = _invoke_configured_llm("DocumentQA", prompt, temperature=0.2)
    if answer:
        logger.info("[QA] Output:\n%s", answer)
        return answer

    # Fallback answer
    logger.info("[QA] Using fallback answer for question=%r", question)
    return (
        f"**दस्तावेज़ आधारित उत्तर (Document Context Answer):**\n\n"
        f"दस्तावेज़ के अनुसार, पूछे गए प्रश्न '{question}' के संबंध में मुख्य निर्देश दिए गए हैं। "
        f"कृपया पूर्ण संदर्भ हेतु संबंधित पत्रांक एवं संलग्न सारांश का अवलोकन करें।\n\n"
        f"*(Note: Provide a valid GEMINI_API_KEY or OPENAI_API_KEY in `.env` for generative real-time multi-turn reasoning.)*"
    )
