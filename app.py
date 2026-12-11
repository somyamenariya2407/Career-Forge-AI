# ============================================================
# AI RESUME & CAREER COACH — PREMIUM STREAMLIT APPLICATION
# ============================================================

import html
import hashlib
import logging
import streamlit as st

logger = logging.getLogger(__name__)

from utils.pdf_parser import extract_text_from_pdf
from utils.security import enforce_optional_access_gate
from utils.ai_analyzer import analyze_resume
from utils.groq_qa_analyzer import answer_resume_question
from utils.conversation_memory import empty_memory_state
from utils.jd_analyzer import analyze_job_description
from utils.matcher import match_resume_with_job
from utils.interview_prep import generate_interview_prep
from utils.career_coach import analyze_career_profile
from utils.llm_config import (
    AVAILABLE_MODELS,
    get_active_model,
    set_active_model,
    get_model_usage,
    check_live_model_quota,
    get_ai_config,
)

# ============================================================
# LANGGRAPH DYNAMIC INTERVIEW
# ============================================================

from utils.langgraph_interview import (
    start_dynamic_interview as start_langgraph_interview,
    submit_interview_answer as submit_langgraph_answer,
    process_interview_message,
    final_report_node,
)

# ============================================================
# RAG IMPORTS
# ============================================================

from utils.chunker import create_resume_chunks
from utils.retriever import (
    build_resume_retriever,
    retrieve_relevant_chunks,
    build_retrieved_context,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CareerForge AI • AI-Powered Career Workspace",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Optional shared-password barrier for privately hosted demos.
enforce_optional_access_gate()


# ============================================================
# PREMIUM MODERN AI DESIGN SYSTEM (CSS)
# ============================================================

def inject_premium_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 3.5rem;
            max-width: 1220px;
        }

        /* ====================================================
           COLLAPSIBLE SIDEBAR POLISH
           ==================================================== */
        section[data-testid="stSidebar"] {
            border-right: 1px solid rgba(99, 102, 241, 0.22);
        }
        .sidebar-header-card {
            background: linear-gradient(125deg, #0b1128 0%, #242178 100%);
            border-radius: 14px;
            padding: 16px 18px;
            color: #ffffff;
            margin-bottom: 14px;
        }
        .sidebar-header-card h3 {
            margin: 0 0 4px 0;
            font-size: 1.05rem;
            font-weight: 800;
            color: #ffffff !important;
        }
        .sidebar-header-card p {
            margin: 0;
            font-size: 0.78rem;
            color: rgba(226, 232, 240, 0.85) !important;
        }
        .sidebar-stat-box {
            background: rgba(99, 102, 241, 0.08);
            border: 1px solid rgba(99, 102, 241, 0.22);
            border-radius: 12px;
            padding: 12px 14px;
            margin-bottom: 10px;
        }
        .sidebar-stat-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            opacity: 0.72;
            font-weight: 700;
            margin-bottom: 4px;
        }
        .sidebar-stat-value {
            font-size: 1.15rem;
            font-weight: 800;
        }
        .sidebar-stat-sub {
            font-size: 0.75rem;
            opacity: 0.7;
            margin-top: 2px;
        }

        /* ====================================================
           HERO BANNER
           ==================================================== */
        .hero-wrapper {
            position: relative;
            overflow: hidden;
            background: linear-gradient(115deg, #0b1128 0%, #161d4a 45%, #2e249b 82%, #3b2fc9 100%);
            border-radius: 22px;
            padding: 34px 40px 32px 40px;
            margin-bottom: 18px;
            box-shadow: 0 20px 45px -15px rgba(22, 29, 74, 0.45);
            color: #ffffff;
        }

        .hero-ring-outer {
            position: absolute;
            right: -95px;
            top: -115px;
            width: 440px;
            height: 440px;
            border-radius: 50%;
            border: 42px solid rgba(255, 255, 255, 0.045);
            pointer-events: none;
        }
        .hero-ring-inner {
            position: absolute;
            right: -10px;
            top: -30px;
            width: 270px;
            height: 270px;
            border-radius: 50%;
            border: 28px solid rgba(255, 255, 255, 0.035);
            pointer-events: none;
        }

        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: rgba(255, 255, 255, 0.11);
            border: 1px solid rgba(255, 255, 255, 0.22);
            color: #e0e7ff;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding: 6px 14px;
            border-radius: 999px;
            margin-bottom: 16px;
            backdrop-filter: blur(8px);
        }

        .hero-title {
            font-size: 2.5rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            line-height: 1.15;
            margin: 0 0 10px 0;
            color: #ffffff !important;
        }

        .hero-subtitle {
            font-size: 1.0rem;
            font-weight: 400;
            color: rgba(226, 232, 240, 0.88) !important;
            max-width: 680px;
            line-height: 1.6;
            margin: 0 0 22px 0;
        }

        .hero-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            position: relative;
            z-index: 2;
        }

        .hero-chip {
            background: rgba(255, 255, 255, 0.10);
            border: 1px solid rgba(255, 255, 255, 0.18);
            color: #f1f5f9;
            font-size: 0.82rem;
            font-weight: 500;
            padding: 7px 15px;
            border-radius: 10px;
            backdrop-filter: blur(6px);
        }

        /* ====================================================
           FLOATING HORIZONTAL NAVIGATION BAR
           ==================================================== */
        div[data-testid="stRadio"] > div {
            background: rgba(248, 250, 252, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 16px;
            padding: 10px 18px;
            box-shadow: 0 6px 20px -6px rgba(15, 23, 42, 0.08);
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 12px;
        }

        @media (prefers-color-scheme: dark) {
            div[data-testid="stRadio"] > div {
                background: rgba(30, 41, 59, 0.72);
                border-color: rgba(148, 163, 184, 0.2);
            }
        }

        div[data-testid="stRadio"] label {
            font-weight: 600 !important;
            font-size: 0.92rem !important;
            padding: 4px 10px;
            border-radius: 10px;
            transition: all 0.15s ease;
        }

        /* ====================================================
           WORKSPACE TELEMETRY STRIP
           ==================================================== */
        .telemetry-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin: 4px 0 18px 0;
        }
        .telemetry-item {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 6px 13px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            background: rgba(99, 102, 241, 0.08);
            border: 1px solid rgba(99, 102, 241, 0.22);
        }
        .telemetry-dot-active {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #10b981;
            display: inline-block;
        }
        .telemetry-dot-idle {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #94a3b8;
            display: inline-block;
        }

        /* ====================================================
           SECTION HEADER & KPI CARDS
           ==================================================== */
        .section-header {
            background: linear-gradient(90deg, rgba(59, 47, 201, 0.07) 0%, rgba(99, 102, 241, 0.02) 100%);
            border: 1px solid rgba(99, 102, 241, 0.2);
            border-left: 4px solid #3b2fc9;
            border-radius: 14px;
            padding: 16px 22px;
            margin-bottom: 20px;
        }
        .section-header h2 {
            margin: 0 0 4px 0;
            font-size: 1.32rem;
            font-weight: 700;
            letter-spacing: -0.01em;
        }
        .section-header p {
            margin: 0;
            opacity: 0.78;
            font-size: 0.92rem;
        }

        .kpi-card {
            background: rgba(128, 128, 128, 0.04);
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 16px;
            padding: 18px 22px;
            box-shadow: 0 4px 14px -4px rgba(15, 23, 42, 0.05);
            transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            border-color: #4f46e5;
            box-shadow: 0 10px 24px -8px rgba(79, 70, 229, 0.2);
        }
        .kpi-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            opacity: 0.68;
            font-weight: 700;
            margin-bottom: 6px;
        }
        .kpi-value {
            font-size: 1.6rem;
            font-weight: 800;
            letter-spacing: -0.02em;
        }
        .kpi-sub {
            font-size: 0.8rem;
            opacity: 0.68;
            margin-top: 4px;
        }

        /* ====================================================
           SKILL & KEYWORD PILLS
           ==================================================== */
        .pill-container {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin: 8px 0 16px 0;
        }
        .pill {
            display: inline-flex;
            align-items: center;
            padding: 6px 13px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            border: 1px solid rgba(79, 70, 229, 0.28);
            background: rgba(79, 70, 229, 0.09);
        }
        .pill-success {
            border-color: rgba(16, 185, 129, 0.35);
            background: rgba(16, 185, 129, 0.12);
        }
        .pill-warning {
            border-color: rgba(245, 158, 11, 0.4);
            background: rgba(245, 158, 11, 0.12);
        }
        .pill-danger {
            border-color: rgba(239, 68, 68, 0.4);
            background: rgba(239, 68, 68, 0.12);
        }

        /* ====================================================
           INTERVIEW QUESTION CARD
           ==================================================== */
        .question-card {
            background: linear-gradient(135deg, rgba(22, 29, 74, 0.08) 0%, rgba(59, 47, 201, 0.08) 100%);
            border: 1px solid rgba(79, 70, 229, 0.32);
            border-left: 5px solid #3b2fc9;
            border-radius: 18px;
            padding: 22px 26px;
            margin: 14px 0 20px 0;
        }
        .question-meta {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #4f46e5;
            margin-bottom: 8px;
        }
        .question-text {
            font-size: 1.15rem;
            font-weight: 600;
            line-height: 1.55;
            margin: 0;
        }

        /* ====================================================
           BUTTON & EXPANDER POLISH
           ==================================================== */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(115deg, #1e2761 0%, #3b2fc9 100%) !important;
            border: none !important;
            color: #ffffff !important;
            border-radius: 12px !important;
            font-weight: 600 !important;
            padding: 0.6rem 1.2rem !important;
            box-shadow: 0 8px 20px -6px rgba(59, 47, 201, 0.45);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 12px 24px -6px rgba(59, 47, 201, 0.6);
        }
        div.stButton > button {
            border-radius: 12px;
            font-weight: 600;
        }
        div[data-testid="stExpander"] {
            border-radius: 14px;
            border: 1px solid rgba(148, 163, 184, 0.25);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_premium_css()


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================

DEFAULT_STATE = {
    "selected_ai_model": get_active_model(),
    "qa_history": [],
    "qa_memory": None,
    "qa_pending_question": "",
    "last_rag_results": [],
    "last_rag_context": "",
    "resume_text": "",
    "resume_file_id": "",
    "resume_analysis": None,
    "resume_chunks": [],
    "resume_retriever": None,
    "job_description": "",
    "jd_analysis": None,
    "match_result": None,
    "interview_result": None,
    "career_coach_result": None,
    "dynamic_interview_history": [],
    "dynamic_current_question": None,
    "dynamic_question_number": 0,
    "dynamic_answers": [],
    "dynamic_evaluations": [],
    "dynamic_interview_started": False,
    "dynamic_interview_completed": False,
    "dynamic_interview_mode": "full_mock",
    "dynamic_interview_difficulty": "medium",
    "dynamic_interview_source": "resume_jd",
    "dynamic_requested_topic": "",
    "dynamic_interview_state": None,
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        if isinstance(value, list):
            st.session_state[key] = []
        elif isinstance(value, dict):
            st.session_state[key] = {}
        else:
            st.session_state[key] = value

# Initialize compact conversational memory independently for each Streamlit session.
if not isinstance(st.session_state.get("qa_memory"), dict) or not st.session_state["qa_memory"]:
    st.session_state.qa_memory = empty_memory_state()

# Select a model in this Streamlit execution context only. ContextVar isolation
# prevents another user session from changing this request's model.
if st.session_state.selected_ai_model in AVAILABLE_MODELS:
    set_active_model(st.session_state.selected_ai_model)


# ============================================================
# UI COMPONENT HELPERS
# ============================================================

def render_section_header(title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="section-header">
            <h2>{html.escape(title)}</h2>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = ""):
    sub_html = f'<div class="kpi-sub">{html.escape(sub)}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pills(items: list, variant: str = "default"):
    if not items:
        return
    cls = {
        "default": "pill",
        "success": "pill pill-success",
        "warning": "pill pill-warning",
        "danger": "pill pill-danger",
    }.get(variant, "pill")

    pills_html = "".join(
        f'<span class="{cls}">{html.escape(str(item))}</span>'
        for item in items
        if str(item).strip()
    )
    st.markdown(
        f'<div class="pill-container">{pills_html}</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# STATE RESET & DATA HELPERS
# ============================================================

def reset_dynamic_interview():
    st.session_state.dynamic_interview_history = []
    st.session_state.dynamic_current_question = None
    st.session_state.dynamic_question_number = 0
    st.session_state.dynamic_answers = []
    st.session_state.dynamic_evaluations = []
    st.session_state.dynamic_interview_started = False
    st.session_state.dynamic_interview_completed = False
    st.session_state.dynamic_interview_mode = "full_mock"
    st.session_state.dynamic_interview_difficulty = "medium"
    st.session_state.dynamic_interview_source = "resume_jd"
    st.session_state.dynamic_requested_topic = ""
    st.session_state.dynamic_interview_state = None


def reset_interview():
    st.session_state.interview_result = None
    reset_dynamic_interview()
    st.session_state.career_coach_result = None


def reset_career_coach():
    st.session_state.career_coach_result = None


def get_dynamic_interview_count() -> int:
    return len(st.session_state.dynamic_evaluations)


def get_dynamic_average_score() -> float:
    evaluations = st.session_state.dynamic_evaluations
    if not evaluations:
        return 0.0
    scores = [e.get("score", 0) for e in evaluations]
    return round(sum(scores) / len(scores), 1)


def build_career_coach_interview_data() -> dict:
    state = st.session_state.dynamic_interview_state or {}
    return {
        "fixed_interview_preparation": st.session_state.interview_result or {},
        "dynamic_interview": {
            "source": state.get(
                "interview_source",
                st.session_state.dynamic_interview_source,
            ),
            "questions_answered": len(st.session_state.dynamic_answers),
            "evaluations": st.session_state.dynamic_evaluations or [],
            "average_score": get_dynamic_average_score(),
            "completed": st.session_state.dynamic_interview_completed,
        },
    }


def show_groq_error(error: Exception, context_key: str = "default"):
    """Display friendly error message + instant model switcher if rate limit is reached."""
    message = str(error).lower()
    error_name = type(error).__name__
    logger.warning("AI operation failed (%s)", error_name)
    current_model = get_active_model()

    is_rate_limit = (
        error_name == "RateLimitError"
        or "rate_limit_exceeded" in message.lower()
        or "rate limit" in message.lower()
        or "tokens per day" in message.lower()
        or "429" in message
    )

    if is_rate_limit:
        st.error(f"⏳ Rate / Token Limit Reached on `{current_model}`")
        st.info(
            "This model's quota is temporarily exhausted. Switch to one of the other available models "
            "below (or open the top-left sidebar) and retry your action:"
        )

        alt_models = [m for m in AVAILABLE_MODELS if m != current_model]
        c_sel, c_btn = st.columns([3, 1])
        with c_sel:
            chosen_alt = st.selectbox(
                "Switch to available model",
                alt_models,
                format_func=lambda m: f"{m} — {AVAILABLE_MODELS[m]['label']}",
                key=f"limit_fallback_select_{context_key}",
                label_visibility="collapsed",
            )
        with c_btn:
            if st.button(
                "⚡ Switch Model",
                key=f"limit_fallback_btn_{context_key}",
                type="primary",
                use_container_width=True,
            ):
                st.session_state.selected_ai_model = chosen_alt
                set_active_model(chosen_alt)
                st.rerun()
        return

    st.error("⚠️ The AI service could not complete this request.")
    st.info("Check your Groq configuration and network connection, then retry. Detailed provider errors are not shown in the browser.")


# ============================================================
# RAG PIPELINE FUNCTIONS
# ============================================================

def build_resume_rag(resume_text: str):
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is required to build the RAG knowledge base.")

    chunks = create_resume_chunks(resume_text)
    if not chunks:
        raise ValueError("No resume chunks could be created.")

    retriever = build_resume_retriever(chunks)
    if not retriever:
        raise ValueError("Unable to build the resume retriever.")

    st.session_state.resume_chunks = chunks
    st.session_state.resume_retriever = retriever
    return retriever


def ask_resume_with_rag(question: str) -> dict:
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    retriever = st.session_state.resume_retriever
    if not retriever:
        raise ValueError("Resume knowledge base is not available. Please upload your resume again.")

    results = retrieve_relevant_chunks(
        retriever=retriever,
        query=question.strip(),
    )

    context = build_retrieved_context(results) if results else ""

    response = answer_resume_question(
        resume_text=st.session_state.resume_text,
        question=question.strip(),
        chat_history=st.session_state.qa_history,
        retrieved_context=context,
        conversation_memory=st.session_state.qa_memory,
    )

    return {
        "answer": response["answer"],
        "results": results,
        "context": context,
        "memory": response.get("memory", {}),
        "estimated_prompt_tokens": response.get("estimated_prompt_tokens"),
    }


# ============================================================
# LANGGRAPH DYNAMIC INTERVIEW HELPERS
# ============================================================

def _sync_langgraph_interview_state():
    state = st.session_state.dynamic_interview_state
    if not state:
        return

    completed_turns = state.get("completed_turns", [])
    evaluations = state.get("evaluation_history", [])

    history = []
    for turn in completed_turns:
        q = turn.get("question", "")
        a = turn.get("answer", "")
        if q:
            history.append({"role": "interviewer", "content": q})
        if a:
            history.append({"role": "candidate", "content": a})

    current_question = state.get("current_question", "")
    if (
        current_question
        and state.get("waiting_for_answer", False)
        and (not history or history[-1].get("content") != current_question)
    ):
        history.append({"role": "interviewer", "content": current_question})

    st.session_state.dynamic_interview_history = history

    if current_question and not state.get("completed", False):
        st.session_state.dynamic_current_question = {
            "question": current_question,
            "category": state.get("category", "technical"),
            "difficulty": state.get("difficulty", "medium"),
        }
    else:
        st.session_state.dynamic_current_question = None

    st.session_state.dynamic_question_number = state.get("question_number", 0)
    st.session_state.dynamic_answers = [
        {
            "question": turn.get("question", ""),
            "answer": turn.get("answer", ""),
            "category": turn.get("category", state.get("category", "technical")),
            "difficulty": turn.get("difficulty", "medium"),
            "question_number": turn.get("question_number", idx + 1),
        }
        for idx, turn in enumerate(completed_turns)
    ]
    st.session_state.dynamic_evaluations = list(evaluations)
    st.session_state.dynamic_interview_started = True
    st.session_state.dynamic_interview_completed = state.get("completed", False)
    st.session_state.dynamic_interview_mode = state.get(
        "interview_mode",
        state.get("category", st.session_state.dynamic_interview_mode),
    )
    st.session_state.dynamic_interview_difficulty = state.get(
        "difficulty",
        st.session_state.dynamic_interview_difficulty,
    )
    st.session_state.dynamic_requested_topic = state.get(
        "requested_topic",
        st.session_state.dynamic_requested_topic,
    )
    st.session_state.dynamic_interview_source = state.get(
        "interview_source",
        st.session_state.dynamic_interview_source,
    )


def start_dynamic_interview(
    mode="full_mock",
    difficulty="medium",
    requested_topic="",
    interview_source="resume_jd",
):
    interview_source = "resume_jd" if interview_source == "both" else interview_source
    if interview_source not in {"resume", "jd", "resume_jd"}:
        raise ValueError("Invalid interview source selected.")

    resume_text = (st.session_state.resume_text or "").strip()
    job_description = (st.session_state.job_description or "").strip()

    if interview_source == "resume" and not resume_text:
        raise ValueError("Please upload a resume before starting a Resume-only interview.")
    if interview_source == "jd" and not job_description:
        raise ValueError("Please enter a job description before starting a JD-only interview.")
    if interview_source == "resume_jd":
        if not resume_text:
            raise ValueError("Resume + Job Description interview requires a resume.")
        if not job_description:
            raise ValueError("Resume + Job Description interview requires a job description.")

    graph_resume_context = (
        resume_text
        if interview_source != "jd"
        else (
            "No candidate resume was supplied. "
            "This is a Job Description-only interview. "
            "Do not invent candidate experience."
        )
    )

    state = start_langgraph_interview(
        resume_context=graph_resume_context,
        job_description=job_description if interview_source in {"jd", "resume_jd"} else "",
        category=mode,
        difficulty=difficulty,
        max_questions=8,
        interview_source=interview_source,
    )

    clean_topic = requested_topic.strip() if isinstance(requested_topic, str) else ""
    if clean_topic:
        state = {
            **state,
            "interview_mode": mode,
            "category": mode,
            "difficulty": difficulty,
            "requested_topic": clean_topic,
            "user_intent": "change_topic",
            "interview_source": interview_source,
        }
        state = process_interview_message(state, f"Ask me about {clean_topic}")

    st.session_state.dynamic_interview_mode = mode
    st.session_state.dynamic_interview_difficulty = difficulty
    st.session_state.dynamic_interview_source = interview_source
    st.session_state.dynamic_requested_topic = clean_topic
    st.session_state.dynamic_interview_state = state

    _sync_langgraph_interview_state()


def process_dynamic_interview_message(message: str):
    state = st.session_state.dynamic_interview_state
    if not state:
        raise ValueError("Dynamic interview has not been started.")
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Interview message cannot be empty.")

    updated_state = process_interview_message(state, message.strip())
    st.session_state.dynamic_interview_state = updated_state
    _sync_langgraph_interview_state()


def submit_dynamic_answer(answer: str):
    state = st.session_state.dynamic_interview_state
    if not state:
        raise ValueError("Dynamic interview has not been started.")
    if not state.get("current_question", ""):
        raise ValueError("There is no active interview question.")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Please enter an answer first.")

    updated_state = submit_langgraph_answer(state, answer.strip())
    st.session_state.dynamic_interview_state = updated_state
    _sync_langgraph_interview_state()


def render_dynamic_interview_history():
    history = st.session_state.dynamic_interview_history
    if not history:
        st.caption("No conversation turns recorded yet.")
        return

    for item in history:
        role = "assistant" if item["role"] == "interviewer" else "user"
        with st.chat_message(role):
            st.write(item["content"])


def render_dynamic_final_report():
    evaluations = st.session_state.dynamic_evaluations
    state = st.session_state.dynamic_interview_state or {}

    if not evaluations:
        return

    if not state.get("final_report"):
        state = final_report_node(state)
        st.session_state.dynamic_interview_state = state

    report = state.get("final_report", {})
    average_score = report.get("overall_score", get_dynamic_average_score())

    st.subheader("🏆 Final Interview Performance")

    report_source = report.get("interview_source", state.get("interview_source", "resume_jd"))
    report_source_label = {
        "resume": "Resume",
        "jd": "Job Description",
        "resume_jd": "Resume + Job Description",
        "both": "Resume + Job Description",
    }.get(report_source, "Resume + Job Description")

    st.caption(f"📌 Interview Context Source: **{report_source_label}**")

    if average_score >= 8:
        level = "Strong"
    elif average_score >= 6:
        level = "Good"
    elif average_score >= 4:
        level = "Needs Practice"
    else:
        level = "Needs Improvement"

    col1, col2, col3 = st.columns(3)
    with col1:
        render_kpi_card("Overall Score", f"{average_score}/10", "Weighted across answers")
    with col2:
        render_kpi_card("Questions Answered", str(len(evaluations)), "Completed turns")
    with col3:
        render_kpi_card("Readiness Rating", level, "Adaptive evaluation")

    st.markdown("")
    st.progress(max(0.0, min(average_score / 10, 1.0)))
    st.divider()

    st.subheader("📊 Question-by-Question Evaluation")
    question_results = report.get("question_results", [])

    for idx, result in enumerate(question_results, start=1):
        q_num = result.get("question_number", idx)
        cat_name = result.get("category", "technical").replace("_", " ").title()
        q_score = result.get("score", 0)

        with st.expander(f"Question {q_num} • {cat_name} — Score: {q_score}/10"):
            st.markdown(f"**Question:** {result.get('question', '')}")
            st.markdown(f"**Your Answer:** {result.get('answer', '')}")

            s_col, w_col = st.columns(2)
            with s_col:
                st.markdown("**✅ Strengths**")
                for s in result.get("strengths", []):
                    st.markdown(f"- {s}")
            with w_col:
                st.markdown("**⚠️ Weaknesses**")
                for w in result.get("weaknesses", []):
                    st.markdown(f"- {w}")

            st.markdown("**💡 Improvement Advice**")
            st.write(result.get("improvement", "No improvement feedback available."))

            if result.get("better_answer"):
                st.markdown("**✨ Sample Stronger Answer**")
                st.info(result["better_answer"])


# ============================================================
# COLLAPSIBLE SIDEBAR — AI MODEL SWITCHER & QUOTA MONITOR
# (Click the top-left '>' / '☰' toggle to open & collapse)
# ============================================================

with st.sidebar:
    if not get_ai_config().get("groq_configured"):
        st.warning("Groq is not configured. Add GROQ_API_KEY to .env or deployment secrets to enable AI features.")

    st.markdown(
        """
        <div class="sidebar-header-card">
            <h3>🤖 AI Model &amp; Limits</h3>
            <p>Switch Groq models &amp; monitor live quota</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model_ids = list(AVAILABLE_MODELS.keys())
    current_idx = (
        model_ids.index(st.session_state.selected_ai_model)
        if st.session_state.selected_ai_model in model_ids
        else 0
    )

    chosen_model = st.selectbox(
        "Active AI Model",
        model_ids,
        index=current_idx,
        format_func=lambda m: f"{m} ({AVAILABLE_MODELS[m]['provider']})",
        key="global_model_selector",
    )

    if chosen_model != st.session_state.selected_ai_model:
        st.session_state.selected_ai_model = chosen_model
        set_active_model(chosen_model)
        st.rerun()

    st.caption(f"⚡ {AVAILABLE_MODELS[chosen_model]['label']}")

    if st.button("🔄 Check Remaining Limit", use_container_width=True, type="primary", key="refresh_quota_btn"):
        try:
            with st.spinner("Checking live Groq headers..."):
                check_live_model_quota(chosen_model)
            st.rerun()
        except Exception as err:
            show_groq_error(err, context_key="sidebar_quota")

    usage = get_model_usage(chosen_model)

    if usage.get("rate_limited"):
        retry_hint = f" (Retry after ~{usage['retry_after']}s)" if usage.get("retry_after") else ""
        st.error(
            f"⚠️ **{chosen_model}** limit reached{retry_hint}. Switch models in the dropdown above."
        )

    rem_req = usage.get("remaining_requests")
    lim_req = usage.get("limit_requests")
    req_text = f"{rem_req:,} / {lim_req:,}" if rem_req is not None and lim_req else "Not checked yet"
    req_sub = f"Resets in: {usage['reset_requests']}" if usage.get("reset_requests") else "Click 'Check Remaining Limit'"

    rem_tok = usage.get("remaining_tokens")
    lim_tok = usage.get("limit_tokens")
    tok_text = f"{rem_tok:,} / {lim_tok:,}" if rem_tok is not None and lim_tok else "Not checked yet"
    tok_sub = f"Resets in: {usage['reset_tokens']}" if usage.get("reset_tokens") else "Tokens per minute (TPM)"

    sess_tok = f"{usage.get('session_total_tokens', 0):,} tokens"
    sess_sub = (
        f"{usage.get('session_requests', 0)} API calls • Prompt: {usage.get('session_prompt_tokens', 0):,} | Out: {usage.get('session_completion_tokens', 0):,}"
    )

    st.markdown(
        f"""
        <div class="sidebar-stat-box">
            <div class="sidebar-stat-label">Requests Remaining (Day)</div>
            <div class="sidebar-stat-value">{html.escape(req_text)}</div>
            <div class="sidebar-stat-sub">{html.escape(req_sub)}</div>
        </div>
        <div class="sidebar-stat-box">
            <div class="sidebar-stat-label">Tokens Remaining (Min)</div>
            <div class="sidebar-stat-value">{html.escape(tok_text)}</div>
            <div class="sidebar-stat-sub">{html.escape(tok_sub)}</div>
        </div>
        <div class="sidebar-stat-box">
            <div class="sidebar-stat-label">Process Usage (This App Instance)</div>
            <div class="sidebar-stat-value">{html.escape(sess_tok)}</div>
            <div class="sidebar-stat-sub">{html.escape(sess_sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if usage.get("last_updated"):
        st.caption(f"Last synced at {usage['last_updated']}")


# ============================================================
# HERO HEADER
# ============================================================

st.markdown(
    """
    <div class="hero-wrapper">
        <div class="hero-ring-outer"></div>
        <div class="hero-ring-inner"></div>
        <div class="hero-badge">✦ AI-POWERED CAREER WORKSPACE</div>
        <h1 class="hero-title">Build a stronger career story.</h1>
        <p class="hero-subtitle">
            Turn your resume into a career advantage with intelligent feedback, role matching,
            grounded resume Q&amp;A, interview practice, and a personalized career coach.
        </p>
        <div class="hero-chips">
            <span class="hero-chip">Resume intelligence</span>
            <span class="hero-chip">RAG-powered Q&amp;A</span>
            <span class="hero-chip">Job matching</span>
            <span class="hero-chip">Adaptive interviews</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# FLOATING HORIZONTAL NAVIGATION BAR
# ============================================================

navigation_options = [
    "📄 Resume Analysis",
    "💬 Resume Q&A",
    "💼 Job Description",
    "🎯 Job Matching",
    "🎤 Interview Prep",
    "🤖 AI Career Coach",
]

selected_section = st.radio(
    "Workspace Navigation",
    navigation_options,
    horizontal=True,
    label_visibility="collapsed",
)


# ============================================================
# COMPACT LIVE TELEMETRY STATUS BAR
# ============================================================

resume_ready = bool(st.session_state.resume_text)
analysis_ready = bool(st.session_state.resume_analysis)
jd_ready = bool(st.session_state.jd_analysis)
match_ready = bool(st.session_state.match_result)
interview_ready = bool(st.session_state.dynamic_evaluations or st.session_state.interview_result)
active_usage = get_model_usage(get_active_model())

telemetry_pills = [
    ("AI Model", not active_usage.get("rate_limited", False), get_active_model()),
    ("Resume Loaded", resume_ready, f"{len(st.session_state.resume_chunks)} RAG chunks" if resume_ready else "Upload PDF"),
    ("Resume Score", analysis_ready, f"{st.session_state.resume_analysis['resume_score']}/100" if analysis_ready else "Not scored"),
    ("Target JD", jd_ready, st.session_state.jd_analysis.get("job_title", "Analyzed") if jd_ready else "Optional"),
    ("Role Match", match_ready, f"{st.session_state.match_result['match_score']}%" if match_ready else "Optional"),
    ("Mock Interview", interview_ready, f"Avg {get_dynamic_average_score()}/10" if st.session_state.dynamic_evaluations else ("Ready" if interview_ready else "Optional")),
]

telemetry_html = "".join(
    f'<span class="telemetry-item">'
    f'<span class="{"telemetry-dot-active" if active else "telemetry-dot-idle"}"></span>'
    f'{html.escape(name)}: <strong>{html.escape(detail)}</strong>'
    f'</span>'
    for name, active, detail in telemetry_pills
)
st.markdown(f'<div class="telemetry-strip">{telemetry_html}</div>', unsafe_allow_html=True)


# ============================================================
# SECTION 1 — RESUME ANALYSIS
# ============================================================

if selected_section == "📄 Resume Analysis":
    render_section_header(
        "📄 Resume Intelligence & Scoring",
        "Upload your PDF resume to extract structured sections, build a hybrid RAG knowledge base, and compute a 100-point rubric score.",
    )

    uploaded_file = st.file_uploader(
        "Upload Resume (PDF, max 5 MB)",
        type=["pdf"],
        key="resume_uploader",
        help="PDF only; maximum 5 MB and 25 pages. Scanned PDFs are not supported yet.",
    )

    if uploaded_file is not None:
        uploaded_bytes = uploaded_file.getvalue()
        current_file_id = hashlib.sha256(uploaded_bytes).hexdigest()

        if st.session_state.resume_file_id != current_file_id:
            st.session_state.resume_file_id = current_file_id
            st.session_state.resume_text = ""
            st.session_state.resume_analysis = None
            st.session_state.qa_history = []
            st.session_state.qa_memory = empty_memory_state()
            st.session_state.last_qa_prompt_tokens = None
            st.session_state.qa_pending_question = ""
            st.session_state.last_rag_results = []
            st.session_state.last_rag_context = ""
            st.session_state.resume_chunks = []
            st.session_state.resume_retriever = None
            st.session_state.match_result = None
            reset_interview()
            reset_career_coach()

        if not st.session_state.resume_text:
            try:
                with st.spinner("📄 Extracting text from PDF..."):
                    extracted_text = extract_text_from_pdf(uploaded_bytes)
                if extracted_text:
                    st.session_state.resume_text = extracted_text
                else:
                    st.error("Could not extract text from this PDF.")
            except Exception as error:
                st.error("⚠️ Unable to extract text from the PDF.")
                st.caption("Detailed error information is hidden for security. Please retry or contact the administrator.")

        if st.session_state.resume_text and not st.session_state.resume_retriever:
            try:
                with st.spinner("🧠 Indexing resume into FAISS vector store..."):
                    build_resume_rag(st.session_state.resume_text)
            except Exception as error:
                st.error("⚠️ Unable to build the resume knowledge base.")
                st.caption("Detailed error information is hidden for security. Please retry or contact the administrator.")

    if st.session_state.resume_text:
        col_status, col_action = st.columns([3, 1])
        with col_status:
            st.success(
                f"✅ Resume ready • {len(st.session_state.resume_chunks)} semantic chunks indexed"
            )
        with col_action:
            analyze_clicked = st.button(
                "🤖 Analyze Resume",
                use_container_width=True,
                type="primary",
                key="analyze_resume_button",
            )

        with st.expander("📄 View Extracted Resume Text", expanded=False):
            st.text(st.session_state.resume_text)

        if analyze_clicked:
            try:
                with st.spinner("🤖 Evaluating resume structure, skills, projects, and impact..."):
                    analysis = analyze_resume(st.session_state.resume_text)
                st.session_state.resume_analysis = analysis
                st.rerun()
            except RuntimeError as error:
                show_groq_error(error, context_key="resume_analysis")
            except ValueError as error:
                st.error("⚠️ AI Response Error")
                st.caption("Detailed error information is hidden for security. Please retry or contact the administrator.")

        if st.session_state.resume_analysis:
            analysis = st.session_state.resume_analysis
            st.divider()

            score = analysis["resume_score"]
            skills_count = len(analysis.get("skills", []))
            projects_count = len(analysis.get("projects", []))

            m1, m2, m3 = st.columns(3)
            with m1:
                render_kpi_card("Overall Resume Score", f"{score}/100", "Deterministic 7-category rubric")
            with m2:
                render_kpi_card("Extracted Skills", str(skills_count), "Verified technologies & tools")
            with m3:
                render_kpi_card("Projects Detected", str(projects_count), "Explicitly documented builds")

            st.markdown("")
            st.subheader("📈 Rubric Score Breakdown")

            score_labels = {
                "content_structure": "Content & Structure",
                "technical_skills": "Technical Skills",
                "projects": "Projects",
                "experience": "Experience",
                "achievements": "Achievements",
                "readability": "Readability & Clarity",
                "links_contact": "Links & Contact",
            }
            score_maximums = {
                "content_structure": 20,
                "technical_skills": 20,
                "projects": 20,
                "experience": 15,
                "achievements": 10,
                "readability": 10,
                "links_contact": 5,
            }

            breakdown_items = list(analysis["score_breakdown"].items())
            left_col, right_col = st.columns(2)
            for idx, (category, score_value) in enumerate(breakdown_items):
                target_col = left_col if idx % 2 == 0 else right_col
                label = score_labels.get(category, category.replace("_", " ").title())
                maximum = score_maximums.get(category, 100)
                with target_col:
                    st.markdown(f"**{label}** — `{score_value}/{maximum}`")
                    st.progress(min(max(score_value / maximum, 0.0), 1.0))

            st.divider()
            st.subheader("📋 Executive Summary")
            st.info(analysis["summary"])

            st.subheader("🛠️ Verified Technical Skills")
            render_pills(analysis.get("skills", []), variant="default")

            col_str, col_weak = st.columns(2)
            with col_str:
                st.subheader("💪 Resume Strengths")
                for strength in analysis.get("strengths", []):
                    st.markdown(f"- {strength}")
            with col_weak:
                st.subheader("⚠️ Areas for Improvement")
                for weakness in analysis.get("weaknesses", []):
                    st.markdown(f"- {weakness}")

            st.divider()
            col_proj, col_exp = st.columns(2)
            with col_proj:
                st.subheader("📁 Projects")
                for project in analysis.get("projects", []):
                    if isinstance(project, dict):
                        st.markdown(f"- **{project.get('name', '')}**: {project.get('description', '')}")
                    else:
                        st.markdown(f"- {project}")
            with col_exp:
                st.subheader("💼 Experience & Training")
                st.write(analysis["experience"])

            st.subheader("💡 Actionable Recommendations")
            for suggestion in analysis.get("suggestions", []):
                st.markdown(f"- {suggestion}")
    else:
        st.info("👆 Upload a PDF resume above to unlock AI Resume Analysis, RAG Q&A, Job Matching, and Mock Interviews.")


# ============================================================
# SECTION 2 — RESUME Q&A / RAG
# ============================================================

elif selected_section == "💬 Resume Q&A":
    render_section_header(
        "💬 Hybrid RAG Resume Assistant",
        "Ask questions about your resume or general technical concepts. Relevant resume chunks are retrieved automatically and separated from general knowledge.",
    )

    if not st.session_state.resume_text:
        st.warning("⚠️ Please upload a resume first in **📄 Resume Analysis**.")
    elif not st.session_state.resume_retriever:
        st.warning("⚠️ Resume knowledge base is not initialized.")
        if st.button("🧠 Build Resume Knowledge Base", use_container_width=True, key="manual_build_rag"):
            try:
                with st.spinner("🧠 Building resume knowledge base..."):
                    build_resume_rag(st.session_state.resume_text)
                st.rerun()
            except Exception as error:
                st.error("⚠️ Unable to build RAG.")
                st.caption("Detailed error information is hidden for security. Please retry or contact the administrator.")
    else:
        st.caption(
            f"🧠 Hybrid FAISS + Section-Aware Retriever Active • {len(st.session_state.resume_chunks)} chunks indexed"
        )
        memory_state = st.session_state.qa_memory
        st.caption(
            "🗂️ Conversation memory: "
            f"{memory_state.get('last_memory_status', 'Ready')} • "
            f"{memory_state.get('summarized_exchange_count', 0)} exchanges summarized • "
            f"{memory_state.get('indexed_exchange_count', 0)} exchanges indexed • "
            f"{memory_state.get('last_retrieved_count', 0)} older exchanges retrieved on last query"
        )

        st.markdown("**💡 Quick Prompts**")
        suggestion_cols = st.columns(4)
        suggestions = [
            "What are the main technical skills in my resume?",
            "Which projects are mentioned in my resume?",
            "What certifications and training do I have?",
            "Give me a 60-second self introduction based on my resume.",
        ]

        for index, suggestion in enumerate(suggestions):
            with suggestion_cols[index]:
                if st.button(suggestion, key=f"qa_suggestion_{index}", use_container_width=True):
                    st.session_state.qa_pending_question = suggestion
                    st.rerun()

        if st.session_state.qa_history:
            st.divider()
            for message in st.session_state.qa_history:
                with st.chat_message(message["role"]):
                    st.write(message["content"])

        pending_question = st.session_state.get("qa_pending_question", "")
        chat_question = st.chat_input("Ask anything about your resume or technical concepts...")
        active_question = pending_question or chat_question

        if active_question:
            st.session_state.qa_pending_question = ""
            try:
                with st.spinner("🧠 Retrieving resume context and generating grounded answer..."):
                    rag_response = ask_resume_with_rag(active_question)

                st.session_state.qa_history.append({"role": "user", "content": active_question})
                st.session_state.qa_history.append({"role": "assistant", "content": rag_response["answer"]})
                st.session_state.last_qa_prompt_tokens = rag_response.get("estimated_prompt_tokens")
                st.session_state.last_rag_results = rag_response["results"]
                st.session_state.last_rag_context = rag_response["context"]
                st.rerun()
            except RuntimeError as error:
                show_groq_error(error, context_key="resume_qa")
            except ValueError as error:
                st.error("⚠️ Resume Q&A Error")
                st.caption("Detailed error information is hidden for security. Please retry or contact the administrator.")

        if st.session_state.get("last_qa_prompt_tokens"):
            st.caption(
                f"Approximate prompt size for last answer: "
                f"{st.session_state.last_qa_prompt_tokens:,} tokens (character-based estimate)"
            )

        last_results = st.session_state.get("last_rag_results", [])
        if last_results:
            with st.expander("🔎 View Retrieved Resume Evidence (RAG Transparency)", expanded=False):
                for index, result in enumerate(last_results, start=1):
                    sec = result.get("section", "Unknown")
                    sem = round(float(result.get("semantic_score", result.get("similarity", 0))), 4)
                    ret = round(float(result.get("retrieval_score", result.get("score", 0))), 4)
                    st.markdown(f"**Chunk {index}** • Section: `{sec}` • Semantic: `{sem}` • Hybrid Score: `{ret}`")
                    chunk = result.get("chunk")
                    text = chunk.get("text", "") if isinstance(chunk, dict) else result.get("text", "")
                    st.caption(text)
                    if index < len(last_results):
                        st.divider()

        if st.session_state.qa_history:
            if st.button("🗑️ Clear Conversation", key="clear_qa_history"):
                st.session_state.qa_history = []
                st.session_state.qa_memory = empty_memory_state()
                st.session_state.last_qa_prompt_tokens = None
                st.session_state.last_rag_results = []
                st.session_state.last_rag_context = ""
                st.rerun()


# ============================================================
# SECTION 3 — JOB DESCRIPTION ANALYZER
# ============================================================

elif selected_section == "💼 Job Description":
    render_section_header(
        "💼 Job Description Intelligence",
        "Paste a target job posting to extract required skills, preferred qualifications, core responsibilities, and ATS keywords.",
    )

    job_description = st.text_area(
        "Paste Target Job Description",
        value=st.session_state.job_description,
        height=280,
        placeholder="Paste the complete job description here...",
        key="job_description_input",
    )
    st.session_state.job_description = job_description

    if st.button("🔍 Analyze Job Description", use_container_width=True, type="primary", key="analyze_jd_button"):
        if not job_description.strip():
            st.warning("Please enter a job description first.")
        else:
            try:
                with st.spinner("🤖 Extracting role requirements and keywords..."):
                    jd_analysis = analyze_job_description(job_description)
                st.session_state.jd_analysis = jd_analysis
                st.session_state.match_result = None
                reset_interview()
                st.rerun()
            except RuntimeError as error:
                show_groq_error(error, context_key="jd_analyzer")
            except ValueError as error:
                st.error("⚠️ AI Response Error")
                st.caption("Detailed error information is hidden for security. Please retry or contact the administrator.")

    if st.session_state.jd_analysis:
        jd_analysis = st.session_state.jd_analysis
        st.divider()

        c1, c2, c3 = st.columns(3)
        with c1:
            render_kpi_card("Target Role", jd_analysis.get("job_title", "Not Set"))
        with c2:
            render_kpi_card("Company", jd_analysis.get("company", "Not Set"))
        with c3:
            render_kpi_card("Experience Required", jd_analysis.get("experience_required", "Not Specified"))

        st.markdown("")
        s1, s2 = st.columns(2)
        with s1:
            st.subheader("🛠️ Required Skills")
            if jd_analysis["required_skills"]:
                render_pills(jd_analysis["required_skills"], variant="default")
            else:
                st.info("No required skills explicitly listed.")
        with s2:
            st.subheader("⭐ Preferred Skills")
            if jd_analysis["preferred_skills"]:
                render_pills(jd_analysis["preferred_skills"], variant="success")
            else:
                st.info("No preferred skills explicitly listed.")

        r1, r2 = st.columns(2)
        with r1:
            st.subheader("📌 Key Responsibilities")
            for resp in jd_analysis.get("responsibilities", []):
                st.markdown(f"- {resp}")
        with r2:
            st.subheader("🎓 Qualifications")
            for qual in jd_analysis.get("qualifications", []):
                st.markdown(f"- {qual}")

        if jd_analysis.get("keywords"):
            st.subheader("🔑 ATS Keywords")
            render_pills(jd_analysis["keywords"], variant="warning")


# ============================================================
# SECTION 4 — JOB MATCHING
# ============================================================

elif selected_section == "🎯 Job Matching":
    render_section_header(
        "🎯 Deterministic Resume ↔ Job Matching",
        "Boundary-aware Python skill matching combined with AI qualitative project alignment and gap analysis.",
    )

    if not st.session_state.resume_text:
        st.warning("⚠️ Please upload a resume first in **📄 Resume Analysis**.")
    elif not st.session_state.jd_analysis:
        st.warning("⚠️ Please analyze a job description first in **💼 Job Description**.")
    else:
        jd_analysis = st.session_state.jd_analysis

        c1, c2, c3 = st.columns(3)
        with c1:
            render_kpi_card("Target Role", jd_analysis["job_title"])
        with c2:
            render_kpi_card("Company", jd_analysis["company"])
        with c3:
            render_kpi_card("Experience", jd_analysis["experience_required"])

        st.markdown("")
        if st.button("🎯 Run Resume ↔ JD Match Analysis", use_container_width=True, type="primary", key="match_resume_button"):
            try:
                with st.spinner("🤖 Comparing your resume against job requirements..."):
                    match_result = match_resume_with_job(
                        st.session_state.resume_text,
                        jd_analysis,
                    )
                st.session_state.match_result = match_result
                reset_interview()
                st.rerun()
            except RuntimeError as error:
                show_groq_error(error, context_key="job_matching")
            except ValueError as error:
                st.error("⚠️ Match Analysis Error")
                st.caption("Detailed error information is hidden for security. Please retry or contact the administrator.")

        if st.session_state.match_result:
            match_result = st.session_state.match_result
            st.divider()

            match_score = match_result["match_score"]
            score_col1, score_col2 = st.columns([1, 2])
            with score_col1:
                render_kpi_card("Compatibility Score", f"{match_score}%", "80% Required • 20% Preferred")
            with score_col2:
                st.markdown("**Alignment Meter**")
                st.progress(max(0.0, min(match_score / 100, 1.0)))
                if match_score >= 80:
                    st.success("Strong alignment with core job requirements.")
                elif match_score >= 60:
                    st.warning("Moderate alignment. Addressing key skill gaps will strengthen your candidacy.")
                else:
                    st.error("Low alignment. Significant required skills are missing from your resume.")

            st.markdown("")
            m1, m2 = st.columns(2)
            with m1:
                st.subheader("✅ Matched Required Skills")
                if match_result["matching_skills"]:
                    render_pills(match_result["matching_skills"], variant="success")
                else:
                    st.info("No required skills matched.")

                st.subheader("⭐ Matched Preferred Skills")
                if match_result["preferred_skills_matched"]:
                    render_pills(match_result["preferred_skills_matched"], variant="default")
                else:
                    st.info("No preferred skills matched.")

            with m2:
                st.subheader("⚠️ Missing Required Skills")
                if match_result["missing_required_skills"]:
                    render_pills(match_result["missing_required_skills"], variant="danger")
                else:
                    st.success("🎉 Zero missing required skills!")

                st.subheader("🧩 Identified Skill Gaps")
                for gap in match_result.get("skill_gaps", []):
                    st.markdown(f"- {gap}")

            st.subheader("📁 Relevant Resume Projects")
            if match_result["relevant_projects"]:
                for proj in match_result["relevant_projects"]:
                    st.markdown(f"- **{proj}**")
            else:
                st.info("No directly aligned projects identified.")

            st.subheader("💡 AI Match Assessment")
            st.info(match_result["match_explanation"])


# ============================================================
# SECTION 5 — INTERVIEW PREPARATION & LANGGRAPH MOCK INTERVIEW
# ============================================================

elif selected_section == "🎤 Interview Prep":
    render_section_header(
        "🎤 AI Interview Studio",
        "Generate targeted question banks or enter an adaptive LangGraph mock interview that adjusts difficulty and topic in real time.",
    )

    if not st.session_state.resume_text and not st.session_state.job_description.strip():
        st.warning("⚠️ Upload a resume or enter a job description first.")
        st.info("Dynamic Mock Interview works with Resume-only, Job Description-only, or Resume + JD.")
    else:
        jd_analysis = st.session_state.jd_analysis
        match_result = st.session_state.match_result

        safe_jd_context = jd_analysis or {
            "job_title": "Target Software / Technical Role",
            "company": "Not Specified",
            "required_skills": [],
            "preferred_skills": [],
            "responsibilities": [],
            "qualifications": [],
            "experience_required": "Not Specified",
            "keywords": [],
        }

        info_col1, info_col2, info_col3 = st.columns(3)
        with info_col1:
            render_kpi_card(
                "Target Role",
                jd_analysis["job_title"] if jd_analysis else "Resume-Based Prep",
            )
        with info_col2:
            render_kpi_card(
                "Company",
                jd_analysis["company"] if jd_analysis else "General / Open",
            )
        with info_col3:
            render_kpi_card(
                "Match Score",
                f"{match_result.get('match_score', 0)}%" if match_result else "Not Run",
            )

        st.markdown("")
        prep_tab, mock_tab = st.tabs(
            ["📋 Question Bank Generator", "🎤 LangGraph Adaptive Mock Interview"]
        )

        # ====================================================
        # TAB 1: QUESTION BANK
        # ====================================================
        with prep_tab:
            if not st.session_state.resume_text:
                st.info("📄 Upload a resume in **Resume Analysis** to generate a personalized question bank.")
            else:
                if st.button(
                    "🤖 Generate Interview Question Bank",
                    use_container_width=True,
                    type="primary",
                    key="generate_interview_button",
                ):
                    try:
                        with st.spinner("🤖 Generating tailored technical, project, HR, and skill-gap questions..."):
                            interview_result = generate_interview_prep(
                                resume_text=st.session_state.resume_text,
                                jd_analysis=safe_jd_context,
                                match_result=match_result or {},
                            )
                        st.session_state.interview_result = interview_result
                        st.rerun()
                    except RuntimeError as error:
                        show_groq_error(error, context_key="interview_prep")
                    except ValueError as error:
                        st.error("⚠️ Interview Preparation Error")
                        st.caption("Detailed error information is hidden for security. Please retry or contact the administrator.")

                if st.session_state.interview_result:
                    interview_result = st.session_state.interview_result
                    st.divider()
                    st.subheader(f"🎯 Preparation Set: {interview_result['role']}")

                    category_display = [
                        ("technical_questions", "💻 Technical Questions"),
                        ("project_questions", "📁 Project Deep-Dive Questions"),
                        ("hr_questions", "🧑‍💼 HR & Behavioral Questions"),
                        ("skill_gap_questions", "🧩 Skill Gap Questions"),
                    ]

                    for category, title in category_display:
                        questions = interview_result.get(category, [])
                        if questions:
                            with st.expander(f"{title} ({len(questions)})", expanded=True):
                                for number, question in enumerate(questions, start=1):
                                    st.markdown(f"**{number}.** {question}")

                    tips = interview_result.get("interview_tips", [])
                    if tips:
                        with st.expander("💡 Strategic Interview Tips", expanded=True):
                            for tip in tips:
                                st.markdown(f"- {tip}")

        # ====================================================
        # TAB 2: LANGGRAPH DYNAMIC MOCK INTERVIEW
        # ====================================================
        with mock_tab:
            if not st.session_state.dynamic_interview_started:
                mode_options = {
                    "🎯 Full Mock": "full_mock",
                    "💻 Technical": "technical",
                    "📁 Projects": "project",
                    "🧑‍💼 HR / Behavioral": "hr",
                    "🧩 Skill Gap": "skill_gap",
                    "👋 Self Introduction": "self_introduction",
                }

                st.markdown("#### 1. Select Interview Track")
                selected_mode_label = st.radio(
                    "Interview Type",
                    list(mode_options.keys()),
                    index=0,
                    horizontal=True,
                    label_visibility="collapsed",
                    key="dynamic_mode_selector",
                )
                selected_mode = mode_options[selected_mode_label]

                st.markdown("#### 2. Select Grounding Source")
                source_options = {
                    "📄 Resume Only": "resume",
                    "💼 Job Description Only": "jd",
                    "📄 + 💼 Resume & Job Description": "resume_jd",
                }

                available_sources = []
                if st.session_state.resume_text:
                    available_sources.append("📄 Resume Only")
                if st.session_state.job_description.strip():
                    available_sources.append("💼 Job Description Only")
                if st.session_state.resume_text and st.session_state.job_description.strip():
                    available_sources.append("📄 + 💼 Resume & Job Description")

                source_label_by_value = {v: k for k, v in source_options.items()}
                default_source_label = source_label_by_value.get(
                    st.session_state.dynamic_interview_source,
                    available_sources[0],
                )
                if default_source_label not in available_sources:
                    default_source_label = available_sources[0]

                selected_source_label = st.radio(
                    "Interview Source",
                    available_sources,
                    index=available_sources.index(default_source_label),
                    horizontal=True,
                    label_visibility="collapsed",
                    key="dynamic_source_selector",
                )
                selected_source = source_options[selected_source_label]

                col_diff, col_topic = st.columns([1, 1])
                with col_diff:
                    st.markdown("#### 3. Starting Difficulty")
                    difficulty_options = {
                        "🟢 Easy": "easy",
                        "🟡 Medium": "medium",
                        "🔴 Hard": "hard",
                    }
                    selected_difficulty_label = st.radio(
                        "Difficulty",
                        list(difficulty_options.keys()),
                        index=1,
                        horizontal=True,
                        label_visibility="collapsed",
                        key="dynamic_difficulty_selector",
                    )
                    selected_difficulty = difficulty_options[selected_difficulty_label]

                with col_topic:
                    st.markdown("#### 4. Focus Topic (Optional)")
                    requested_topic = st.text_input(
                        "Topic",
                        value=st.session_state.dynamic_requested_topic,
                        placeholder="e.g., Python, SQL, Computer Vision, System Design...",
                        label_visibility="collapsed",
                        key="dynamic_topic_input",
                    )

                st.caption(
                    "💬 Natural commands supported mid-interview: "
                    "`Switch to HR` • `Ask me about Python` • `Make it harder` • `Skip this` • `End interview`"
                )

                if st.button(
                    "🚀 Launch Adaptive Mock Interview",
                    use_container_width=True,
                    type="primary",
                    key="start_dynamic_interview",
                ):
                    try:
                        with st.spinner("🤖 Initializing LangGraph interviewer..."):
                            start_dynamic_interview(
                                mode=selected_mode,
                                difficulty=selected_difficulty,
                                requested_topic=requested_topic,
                                interview_source=selected_source,
                            )
                        st.rerun()
                    except Exception as error:
                        show_groq_error(error, context_key="mock_start")

            elif st.session_state.dynamic_interview_completed:
                st.success("🎉 Mock Interview Completed!")
                render_dynamic_final_report()
                st.divider()
                if st.button(
                    "🔄 Start New Mock Interview",
                    use_container_width=True,
                    type="primary",
                    key="restart_dynamic_interview",
                ):
                    reset_dynamic_interview()
                    st.rerun()

            else:
                state = st.session_state.dynamic_interview_state or {}
                answered = get_dynamic_interview_count()
                max_questions = state.get("max_questions", 8)
                mode_value = state.get("interview_mode", state.get("category", "full_mock"))
                difficulty_value = state.get("difficulty", "medium")
                topic_value = state.get("requested_topic", "")
                source_value = state.get("interview_source", "resume_jd")

                source_display = {
                    "resume": "Resume",
                    "jd": "Job Description",
                    "resume_jd": "Resume + JD",
                }.get(source_value, "Resume + JD")

                st.progress(min(answered / max_questions, 1.0))

                p1, p2, p3, p4 = st.columns(4)
                p1.caption(f"**Track:** {mode_value.replace('_', ' ').title()}")
                p2.caption(f"**Difficulty:** {difficulty_value.title()}")
                p3.caption(f"**Completed:** {answered}/{max_questions}")
                p4.caption(f"**Source:** {source_display}")

                if topic_value:
                    st.caption(f"🎯 Active Focus: **{topic_value}**")

                current_question = st.session_state.dynamic_current_question
                if current_question:
                    category = current_question.get("category", mode_value)
                    difficulty = current_question.get("difficulty", difficulty_value)
                    safe_q_text = html.escape(current_question["question"])
                    safe_meta = html.escape(
                        f"🤖 AI Interviewer • {category.replace('_', ' ').title()} • {difficulty.title()}"
                    )

                    st.markdown(
                        f"""
                        <div class="question-card">
                            <div class="question-meta">{safe_meta}</div>
                            <p class="question-text">{safe_q_text}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    answer_key = f"dynamic_answer_{st.session_state.dynamic_question_number}"
                    answer = st.text_area(
                        "Your Response",
                        height=160,
                        placeholder="Structure your answer clearly with concrete examples...",
                        key=answer_key,
                    )

                    btn_col1, btn_col2, btn_col3 = st.columns([3, 1, 1])
                    with btn_col1:
                        if st.button(
                            "📤 Submit Answer",
                            use_container_width=True,
                            type="primary",
                            key=f"submit_dynamic_{st.session_state.dynamic_question_number}",
                        ):
                            if not answer.strip():
                                st.warning("Please enter an answer first.")
                            else:
                                try:
                                    with st.spinner("🤖 Evaluating response & adapting next question..."):
                                        submit_dynamic_answer(answer)
                                    st.rerun()
                                except Exception as error:
                                    show_groq_error(error, context_key="mock_submit")

                    with btn_col2:
                        if st.button(
                            "⏭️ Skip",
                            use_container_width=True,
                            key=f"skip_dynamic_{st.session_state.dynamic_question_number}",
                        ):
                            try:
                                with st.spinner("⏭️ Generating another question..."):
                                    process_dynamic_interview_message("Skip this question")
                                st.rerun()
                            except Exception as error:
                                show_groq_error(error, context_key="mock_skip")

                    with btn_col3:
                        if st.button(
                            "⏹️ Finish",
                            use_container_width=True,
                            key="end_dynamic_interview",
                        ):
                            if not st.session_state.dynamic_evaluations:
                                st.warning("Answer at least 1 question first.")
                            else:
                                updated = final_report_node(state)
                                st.session_state.dynamic_interview_state = updated
                                _sync_langgraph_interview_state()
                                st.rerun()

                if st.session_state.dynamic_evaluations:
                    latest_eval = st.session_state.dynamic_evaluations[-1]
                    with st.expander(
                        f"📊 Latest Feedback (Score: {latest_eval.get('score', 0)}/10 • Avg: {get_dynamic_average_score()}/10)",
                        expanded=True,
                    ):
                        st.write(f"**Improvement Tip:** {latest_eval.get('improvement', '')}")
                        if latest_eval.get("better_answer"):
                            st.info(f"**Stronger Framing:** {latest_eval['better_answer']}")

                chat_message = st.chat_input(
                    "Steer the interview (e.g., 'Ask me about SQL', 'Switch to HR', 'Make it harder')...",
                    key="dynamic_interview_chat",
                )
                if chat_message:
                    try:
                        with st.spinner("🤖 Updating interview direction..."):
                            process_dynamic_interview_message(chat_message)
                        st.rerun()
                    except Exception as error:
                        show_groq_error(error, context_key="mock_chat")

                with st.expander("📝 Full Interview Transcript", expanded=False):
                    render_dynamic_interview_history()


# ============================================================
# SECTION 6 — AI CAREER COACH
# ============================================================

elif selected_section == "🤖 AI Career Coach":
    render_section_header(
        "🤖 Executive AI Career Coach",
        "Synthesizes your resume analysis, job alignment, and mock interview telemetry into a phased career roadmap.",
    )

    if not st.session_state.resume_text:
        st.warning("⚠️ Please upload a resume first in **📄 Resume Analysis**.")
    elif not st.session_state.resume_analysis:
        st.warning("⚠️ Please run **Analyze Resume** first in **📄 Resume Analysis**.")
    else:
        resume_analysis = st.session_state.resume_analysis
        jd_analysis = st.session_state.jd_analysis or {}
        match_result = st.session_state.match_result or {}

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Resume Score", f"{resume_analysis.get('resume_score', 0)}/100")
        with c2:
            render_kpi_card("Target Role", jd_analysis.get("job_title", "Not Set") if jd_analysis else "Not Set")
        with c3:
            render_kpi_card("Job Match", f"{match_result.get('match_score', 0)}%" if match_result else "Not Run")
        with c4:
            dyn_count = len(st.session_state.dynamic_evaluations)
            render_kpi_card("Mock Avg", f"{get_dynamic_average_score()}/10" if dyn_count else "Not Run")

        st.markdown("")
        if st.button(
            "🤖 Generate Career Coaching Strategy",
            use_container_width=True,
            type="primary",
            key="generate_career_coach_button",
        ):
            interview_context = build_career_coach_interview_data()
            try:
                with st.spinner("🤖 Synthesizing career readiness, skill gaps, and learning roadmap..."):
                    career_result = analyze_career_profile(
                        resume_text=st.session_state.resume_text,
                        resume_analysis=resume_analysis,
                        jd_analysis=jd_analysis,
                        match_result=match_result,
                        interview_result=interview_context,
                    )
                st.session_state.career_coach_result = career_result
                st.rerun()
            except RuntimeError as error:
                show_groq_error(error, context_key="career_coach")
            except ValueError as error:
                st.error("⚠️ Career Coach Error")
                st.caption("Detailed error information is hidden for security. Please retry or contact the administrator.")

        if st.session_state.career_coach_result:
            career = st.session_state.career_coach_result
            st.divider()

            readiness = career["career_readiness"]
            readiness_score = readiness["score"]

            r_col1, r_col2 = st.columns([1, 2])
            with r_col1:
                render_kpi_card("Career Readiness", f"{readiness_score}/100", "Holistic 5-pillar index")
            with r_col2:
                st.markdown("**Readiness Trajectory**")
                st.progress(max(0.0, min(readiness_score / 100, 1.0)))
                if readiness_score >= 80:
                    st.success("🟢 High readiness — strong alignment and technical proof.")
                elif readiness_score >= 60:
                    st.info("🔵 Solid foundation — targeted improvements will maximize interview conversion.")
                elif readiness_score >= 40:
                    st.warning("🟡 Developing — prioritize core skill gaps and portfolio projects.")
                else:
                    st.error("🔴 Early stage — follow the phased roadmap below.")

            st.write(readiness.get("summary", ""))

            st.subheader("📈 5-Pillar Readiness Breakdown")
            breakdown = [
                ("Technical Foundation", readiness.get("technical_foundation", 0), 25),
                ("Project Strength", readiness.get("project_strength", 0), 20),
                ("Job Alignment", readiness.get("job_alignment", 0), 25),
                ("Interview Readiness", readiness.get("interview_readiness", 0), 15),
                ("Experience Readiness", readiness.get("experience_readiness", 0), 15),
            ]
            b_left, b_right = st.columns(2)
            for idx, (label, value, maximum) in enumerate(breakdown):
                col = b_left if idx % 2 == 0 else b_right
                with col:
                    st.markdown(f"**{label}** — `{value}/{maximum}`")
                    st.progress(max(0.0, min(value / maximum, 1.0)))

            st.divider()
            st.subheader("💪 Current Strengths")
            for strength in career.get("current_strengths", []):
                st.markdown(f"- {strength}")

            st.subheader("🧩 Prioritized Skill Gaps")
            skill_gaps = career.get("skill_gaps", [])
            if skill_gaps:
                for gap in skill_gaps:
                    importance = gap.get("importance", "medium").upper()
                    badge = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}.get(importance, "⚪")
                    with st.expander(f"{badge} {gap.get('skill', 'Skill')} — {importance} PRIORITY"):
                        st.write(gap.get("reason", ""))
            else:
                st.success("🎉 No major skill gaps identified!")

            st.subheader("🗺️ Phased Learning Roadmap")
            for index, phase in enumerate(career.get("learning_roadmap", []), start=1):
                phase_name = phase.get("phase", f"Phase {index}")
                with st.expander(f"Phase {index}: {phase_name}", expanded=(index == 1)):
                    st.markdown(f"**Objective:** {phase.get('objective', '')}")
                    render_pills(phase.get("skills", []), variant="default")
                    st.info(f"**Hands-On Action:** {phase.get('practical_action', '')}")

            col_rp, col_rr = st.columns(2)
            with col_rp:
                st.subheader("🚀 Recommended Portfolio Projects")
                for project in career.get("recommended_projects", []):
                    with st.expander(project.get("project", "Recommended Project")):
                        st.write(project.get("reason", ""))
                        render_pills(project.get("skills_developed", []), variant="success")

            with col_rr:
                st.subheader("💼 Best-Fit Target Roles")
                for role in career.get("recommended_roles", []):
                    with st.expander(role.get("role", "Recommended Role")):
                        st.write(role.get("reason", ""))

            st.subheader("🎤 Interview Strategy & Guidance")
            guidance = career.get("interview_guidance", {})
            g1, g2 = st.columns(2)
            with g1:
                st.markdown("**Strengths to Leverage**")
                for item in guidance.get("strengths", []):
                    st.markdown(f"- {item}")
                st.markdown("**Areas to Sharpen**")
                for item in guidance.get("improvement_areas", []):
                    st.markdown(f"- {item}")
            with g2:
                st.markdown("**Actionable Preparation Steps**")
                for item in guidance.get("recommendations", []):
                    st.markdown(f"- {item}")

            st.divider()
            st.subheader("📝 Executive Career Summary")
            st.info(career.get("career_summary", ""))


# ============================================================
# FOOTER
# ============================================================

st.divider()
st.caption(
    f"CareerForge AI • Active Model: `{get_active_model()}` • Open top-left sidebar to switch models or check quota"
)