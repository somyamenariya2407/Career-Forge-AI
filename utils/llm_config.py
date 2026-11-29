"""
Central AI configuration for the AI Resume Analyser.

Supports:
- Dynamic model switching between:
    * openai/gpt-oss-20b
    * openai/gpt-oss-120b
    * qwen/qwen3.8-27b
- Live capture of Groq rate-limit headers (x-ratelimit-*)
- Session token & request usage tracking
"""

import os
from datetime import datetime
from dotenv import load_dotenv
from groq import Groq
from langchain_groq import ChatGroq

load_dotenv()
def get_secret(name):
    # Local development: read from .env
    value = os.getenv(name)

    if value:
        return value

    # Streamlit Cloud: read from st.secrets
    try:
        return st.secrets[name]
    except (KeyError, FileNotFoundError):
        return None
    
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY not found. "
        "Please add GROQ_API_KEY to your .env file."
    )


# ============================================================
# SUPPORTED MODELS REGISTRY
# ============================================================

AVAILABLE_MODELS = {
    "openai/gpt-oss-20b": {
        "label": "GPT-OSS 20B (Fast • 1000 t/s)",
        "provider": "OpenAI",
        "context_window": "131K",
    },
    "openai/gpt-oss-120b": {
        "label": "GPT-OSS 120B (Flagship • 500 t/s)",
        "provider": "OpenAI",
        "context_window": "131K",
    },
    "qwen/qwen3.8-27b": {
        "label": "Qwen 3.8 27B (Alibaba • 450 t/s)",
        "provider": "Alibaba Cloud",
        "context_window": "131K",
    },
}

DEFAULT_MODEL = "openai/gpt-oss-20b"

GENERAL_MODEL_NAME = DEFAULT_MODEL
INTERVIEW_MODEL_NAME = DEFAULT_MODEL
MODEL_NAME = DEFAULT_MODEL
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


# ============================================================
# LIVE USAGE & RATE LIMIT STATE (PER MODEL)
# ============================================================

def _empty_usage_record():
    return {
        "remaining_requests": None,
        "limit_requests": None,
        "reset_requests": None,
        "remaining_tokens": None,
        "limit_tokens": None,
        "reset_tokens": None,
        "session_requests": 0,
        "session_prompt_tokens": 0,
        "session_completion_tokens": 0,
        "session_total_tokens": 0,
        "rate_limited": False,
        "last_error": "",
        "last_updated": None,
    }


MODEL_USAGE_STATS = {
    model_id: _empty_usage_record() for model_id in AVAILABLE_MODELS
}

_ACTIVE_MODEL = DEFAULT_MODEL


def get_active_model() -> str:
    return _ACTIVE_MODEL


def get_model_usage(model_id: str = None) -> dict:
    target = model_id or _ACTIVE_MODEL
    if target not in MODEL_USAGE_STATS:
        MODEL_USAGE_STATS[target] = _empty_usage_record()
    return dict(MODEL_USAGE_STATS[target])


def _record_headers_and_usage(model_id: str, headers: dict, parsed_response=None):
    if model_id not in MODEL_USAGE_STATS:
        MODEL_USAGE_STATS[model_id] = _empty_usage_record()

    stats = MODEL_USAGE_STATS[model_id]

    def _to_int(val):
        try:
            return int(val) if val is not None else None
        except (ValueError, TypeError):
            return None

    rem_req = _to_int(headers.get("x-ratelimit-remaining-requests"))
    lim_req = _to_int(headers.get("x-ratelimit-limit-requests"))
    rem_tok = _to_int(headers.get("x-ratelimit-remaining-tokens"))
    lim_tok = _to_int(headers.get("x-ratelimit-limit-tokens"))

    if rem_req is not None:
        stats["remaining_requests"] = rem_req
    if lim_req is not None:
        stats["limit_requests"] = lim_req
    if headers.get("x-ratelimit-reset-requests"):
        stats["reset_requests"] = headers.get("x-ratelimit-reset-requests")

    if rem_tok is not None:
        stats["remaining_tokens"] = rem_tok
    if lim_tok is not None:
        stats["limit_tokens"] = lim_tok
    if headers.get("x-ratelimit-reset-tokens"):
        stats["reset_tokens"] = headers.get("x-ratelimit-reset-tokens")

    stats["session_requests"] += 1
    stats["rate_limited"] = False
    stats["last_error"] = ""
    stats["last_updated"] = datetime.now().strftime("%H:%M:%S")

    usage = getattr(parsed_response, "usage", None)
    if usage:
        stats["session_prompt_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
        stats["session_completion_tokens"] += getattr(usage, "completion_tokens", 0) or 0
        stats["session_total_tokens"] += getattr(usage, "total_tokens", 0) or 0


def mark_model_rate_limited(model_id: str, error_message: str = ""):
    if model_id not in MODEL_USAGE_STATS:
        MODEL_USAGE_STATS[model_id] = _empty_usage_record()
    MODEL_USAGE_STATS[model_id]["rate_limited"] = True
    MODEL_USAGE_STATS[model_id]["remaining_tokens"] = 0
    MODEL_USAGE_STATS[model_id]["last_error"] = str(error_message)
    MODEL_USAGE_STATS[model_id]["last_updated"] = datetime.now().strftime("%H:%M:%S")


# ============================================================
# TRACKED GROQ CLIENT WRAPPER
# ============================================================

_raw_groq_client = Groq(api_key=GROQ_API_KEY)


class _TrackedCompletions:
    def __init__(self, raw_completions):
        self._raw = raw_completions

    def create(self, *args, **kwargs):
        # Always route through the active model selected in the UI
        kwargs["model"] = _ACTIVE_MODEL
        used_model = _ACTIVE_MODEL

        try:
            raw_resp = self._raw.with_raw_response.create(*args, **kwargs)
            parsed = raw_resp.parse()
            _record_headers_and_usage(used_model, raw_resp.headers, parsed)
            return parsed
        except Exception as err:
            err_str = str(err)
            if (
                "429" in err_str
                or "rate_limit_exceeded" in err_str.lower()
                or "rate limit" in err_str.lower()
                or "tokens per day" in err_str.lower()
            ):
                mark_model_rate_limited(used_model, err_str)
            raise


class _TrackedChat:
    def __init__(self, raw_chat):
        self.completions = _TrackedCompletions(raw_chat.completions)


class TrackedGroqClient:
    """Drop-in wrapper around Groq() that tracks rate-limit headers & switches models live."""

    def __init__(self, raw_client):
        self._raw = raw_client
        self.chat = _TrackedChat(raw_client.chat)

    def __getattr__(self, name):
        return getattr(self._raw, name)


groq_client = TrackedGroqClient(_raw_groq_client)


# ============================================================
# LANGCHAIN MODELS (DYNAMICALLY UPDATED ON SWITCH)
# ============================================================

general_llm = ChatGroq(
    model=_ACTIVE_MODEL,
    api_key=GROQ_API_KEY,
    temperature=0,
)

interview_llm = ChatGroq(
    model=_ACTIVE_MODEL,
    api_key=GROQ_API_KEY,
    temperature=0,
)

llm = general_llm


def set_active_model(model_id: str):
    """Switch the active Groq model across both Groq SDK and LangChain pipelines."""
    global _ACTIVE_MODEL, GENERAL_MODEL_NAME, INTERVIEW_MODEL_NAME, MODEL_NAME
    global general_llm, interview_llm, llm

    if model_id not in AVAILABLE_MODELS:
        raise ValueError(f"Unsupported model: {model_id}")

    _ACTIVE_MODEL = model_id
    GENERAL_MODEL_NAME = model_id
    INTERVIEW_MODEL_NAME = model_id
    MODEL_NAME = model_id

    # Update LangChain ChatGroq instances in-place so existing imports stay in sync
    general_llm.model_name = model_id
    interview_llm.model_name = model_id
    llm.model_name = model_id


def check_live_model_quota(model_id: str = None) -> dict:
    """Perform a tiny 1-token ping to refresh live rate-limit headers for the model."""
    target = model_id or _ACTIVE_MODEL
    prev_model = _ACTIVE_MODEL
    try:
        set_active_model(target)
        groq_client.chat.completions.create(
            model=target,
            messages=[{"role": "user", "content": "ok"}],
            max_tokens=1,
            temperature=0,
        )
    finally:
        set_active_model(prev_model)

    return get_model_usage(target)


def get_ai_config():
    return {
        "active_model": _ACTIVE_MODEL,
        "general_model": GENERAL_MODEL_NAME,
        "interview_model": INTERVIEW_MODEL_NAME,
        "model": GENERAL_MODEL_NAME,
        "groq_configured": bool(GROQ_API_KEY),
        "huggingface_configured": bool(HF_TOKEN),
    }