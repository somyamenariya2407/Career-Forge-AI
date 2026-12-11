"""Central, request-scoped Groq configuration and usage telemetry.

The selected chat model is stored in a ContextVar, not a process-global
mutable variable. This keeps concurrent Streamlit script threads isolated.
"""
import logging
import os
from contextvars import ContextVar
from datetime import datetime
from functools import lru_cache
from threading import RLock

from dotenv import load_dotenv
from groq import Groq
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableLambda

load_dotenv()
logger = logging.getLogger(__name__)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")

AVAILABLE_MODELS = {
    "openai/gpt-oss-20b": {"label": "GPT-OSS 20B (Fast)", "provider": "OpenAI", "context_window": "131K"},
    "openai/gpt-oss-120b": {"label": "GPT-OSS 120B (Flagship)", "provider": "OpenAI", "context_window": "131K"},
    "qwen/qwen3.8-27b": {"label": "Qwen 3.8 27B (Alibaba)", "provider": "Alibaba Cloud", "context_window": "131K"},
}
DEFAULT_MODEL = "openai/gpt-oss-20b"
GENERAL_MODEL_NAME = DEFAULT_MODEL
INTERVIEW_MODEL_NAME = DEFAULT_MODEL
MODEL_NAME = DEFAULT_MODEL
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
_active_model: ContextVar[str] = ContextVar("careerforge_active_model", default=DEFAULT_MODEL)


def get_active_model() -> str:
    """Return the model selected in the current execution context."""
    return _active_model.get()


def set_active_model(model_id: str) -> str:
    """Set the selected model for this execution context only."""
    if model_id not in AVAILABLE_MODELS:
        raise ValueError("Unsupported AI model selection.")
    _active_model.set(model_id)
    return model_id


def _require_api_key() -> str:
    key = os.getenv("GROQ_API_KEY") or GROQ_API_KEY
    if not key:
        raise RuntimeError(
            "Groq is not configured. Add GROQ_API_KEY to your local .env file "
            "or deployment secrets, then restart the application."
        )
    return key


@lru_cache(maxsize=1)
def _get_raw_groq_client():
    """Create one reusable SDK client lazily; importing the app needs no key."""
    return Groq(api_key=_require_api_key(), timeout=30.0, max_retries=2)


@lru_cache(maxsize=len(AVAILABLE_MODELS))
def _get_langchain_model(model_id: str):
    if model_id not in AVAILABLE_MODELS:
        raise ValueError("Unsupported AI model selection.")
    return ChatGroq(
        model=model_id, api_key=_require_api_key(), temperature=0,
        timeout=30, max_retries=2,
    )


def _invoke_current_langchain_model(input_value):
    return _get_langchain_model(get_active_model()).invoke(input_value)


# Existing prompt | interview_llm chains remain compatible; model resolution
# occurs at invocation time using the current Streamlit execution context.
general_llm = RunnableLambda(_invoke_current_langchain_model)
interview_llm = general_llm
llm = general_llm


def _empty_usage_record():
    return {
        "remaining_requests": None, "limit_requests": None, "reset_requests": None,
        "remaining_tokens": None, "limit_tokens": None, "reset_tokens": None,
        "retry_after": None, "session_requests": 0, "session_prompt_tokens": 0,
        "session_completion_tokens": 0, "session_total_tokens": 0,
        "rate_limited": False, "last_error": "", "last_updated": None,
    }


# Process-wide provider telemetry only; never use it as user-specific history.
MODEL_USAGE_STATS = {model_id: _empty_usage_record() for model_id in AVAILABLE_MODELS}
_USAGE_LOCK = RLock()


def get_model_usage(model_id: str = None) -> dict:
    target = model_id or get_active_model()
    if target not in AVAILABLE_MODELS:
        raise ValueError("Unsupported AI model selection.")
    with _USAGE_LOCK:
        return dict(MODEL_USAGE_STATS[target])


def _record_headers_and_usage(model_id: str, headers: dict, parsed_response=None):
    if model_id not in AVAILABLE_MODELS:
        return
    headers = headers or {}

    def to_int(value):
        try:
            return int(value) if value is not None else None
        except (ValueError, TypeError):
            return None

    with _USAGE_LOCK:
        stats = MODEL_USAGE_STATS[model_id]
        for header, key in (
            ("x-ratelimit-remaining-requests", "remaining_requests"),
            ("x-ratelimit-limit-requests", "limit_requests"),
            ("x-ratelimit-remaining-tokens", "remaining_tokens"),
            ("x-ratelimit-limit-tokens", "limit_tokens"),
        ):
            value = to_int(headers.get(header))
            if value is not None:
                stats[key] = value
        for header, key in (
            ("x-ratelimit-reset-requests", "reset_requests"),
            ("x-ratelimit-reset-tokens", "reset_tokens"),
            ("retry-after", "retry_after"),
        ):
            if headers.get(header) is not None:
                stats[key] = headers.get(header)

        stats["session_requests"] += 1
        stats["rate_limited"] = False
        stats["retry_after"] = None
        stats["last_error"] = ""
        stats["last_updated"] = datetime.now().strftime("%H:%M:%S")
        usage = getattr(parsed_response, "usage", None)
        if usage:
            stats["session_prompt_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
            stats["session_completion_tokens"] += getattr(usage, "completion_tokens", 0) or 0
            stats["session_total_tokens"] += getattr(usage, "total_tokens", 0) or 0


def mark_model_rate_limited(model_id: str, error_message: str = ""):
    if model_id not in AVAILABLE_MODELS:
        return
    # Do not store raw provider exception text in shared telemetry.
    with _USAGE_LOCK:
        stats = MODEL_USAGE_STATS[model_id]
        stats["rate_limited"] = True
        stats["remaining_tokens"] = 0
        stats["last_error"] = "Provider rate limit reached."
        stats["last_updated"] = datetime.now().strftime("%H:%M:%S")


class _TrackedCompletions:
    def create(self, *args, **kwargs):
        # Context-local selection overrides stale imported default constants.
        used_model = get_active_model()
        kwargs["model"] = used_model
        try:
            raw = _get_raw_groq_client().chat.completions
            raw_response = raw.with_raw_response.create(*args, **kwargs)
            parsed = raw_response.parse()
            _record_headers_and_usage(used_model, raw_response.headers, parsed)
            return parsed
        except Exception as error:
            message = str(error).lower()
            if any(term in message for term in ("429", "rate_limit_exceeded", "rate limit", "tokens per day")):
                mark_model_rate_limited(used_model)
            logger.warning("Groq completion failed for model %s (%s)", used_model, type(error).__name__)
            raise


class _TrackedChat:
    def __init__(self):
        self.completions = _TrackedCompletions()


class TrackedGroqClient:
    """Lazy, tracked Groq client compatible with existing module call sites."""
    def __init__(self):
        self.chat = _TrackedChat()


groq_client = TrackedGroqClient()


def check_live_model_quota(model_id: str = None) -> dict:
    """Ping a specific model without mutating another session's selection."""
    target = model_id or get_active_model()
    if target not in AVAILABLE_MODELS:
        raise ValueError("Unsupported AI model selection.")
    raw = _get_raw_groq_client().chat.completions
    try:
        raw_response = raw.with_raw_response.create(
            model=target, messages=[{"role": "user", "content": "ok"}],
            max_tokens=1, temperature=0,
        )
        parsed = raw_response.parse()
        _record_headers_and_usage(target, raw_response.headers, parsed)
    except Exception as error:
        message = str(error).lower()
        if any(term in message for term in ("429", "rate_limit_exceeded", "rate limit", "tokens per day")):
            mark_model_rate_limited(target)
        logger.warning("Groq quota check failed for model %s (%s)", target, type(error).__name__)
        raise
    return get_model_usage(target)


def get_ai_config():
    active = get_active_model()
    return {
        "active_model": active, "general_model": active,
        "interview_model": active, "model": active,
        "groq_configured": bool(os.getenv("GROQ_API_KEY") or GROQ_API_KEY),
        "huggingface_configured": bool(HF_TOKEN),
    }
