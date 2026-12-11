"""Resume Q&A assistant with token-efficient conversational memory."""

from utils.llm_config import groq_client, GENERAL_MODEL_NAME
from utils.security import UNTRUSTED_INPUT_RULES
from utils.conversation_memory import (
    build_conversation_context,
    enforce_prompt_char_budget,
    estimate_tokens,
)

MAX_RESUME_CONTEXT_CHARS = 10000
# Retained for compatibility with earlier imports/tests.
MAX_CONVERSATION_CHARS = 6000


def build_conversation_text(chat_history):
    """Legacy compact conversation formatter (kept for compatibility)."""
    if not chat_history:
        return ""
    if not isinstance(chat_history, list):
        raise ValueError("chat_history must be a list.")
    conversation = []
    for message in chat_history:
        if not isinstance(message, dict):
            continue
        role = message.get("role", "")
        content = message.get("content", "")
        if not isinstance(content, str) or not content.strip():
            continue
        if role in {"user", "assistant"}:
            conversation.append(f"{role.title()}: {content.strip()}")
    return "\n".join(conversation)[-MAX_CONVERSATION_CHARS:]


def classify_question(question):
    """Classify a request without an additional LLM call."""
    if not isinstance(question, str):
        raise ValueError("Question must be text.")
    q = question.strip().lower()
    if not q:
        raise ValueError("Question cannot be empty.")

    resume_signals = (
        "my resume", "my cv", "my profile", "my project", "my projects",
        "my skills", "my experience", "my education", "my certification",
        "my certifications", "my achievement", "my achievements",
        "my internship", "my training", "my cgpa", "my degree", "on my resume",
        "in my resume", "on my cv", "in my cv", "what did i", "where did i",
        "which project did i", "what projects did i", "what skills do i",
        "which skills do i",
    )
    general_signals = (
        "what is ", "what are ", "explain ", "define ", "difference between ",
        "how does ", "how do ", "why is ", "why are ", "why do ", "give me ",
        "tell me about ", "interview questions",
    )
    has_resume = any(x in q for x in resume_signals)
    has_general = any(x in q for x in general_signals)
    if has_resume and has_general:
        return "mixed"
    if has_resume:
        return "resume"
    return "general"


def _clean_resume_context(retrieved_context):
    if retrieved_context is None:
        return ""
    if not isinstance(retrieved_context, str):
        raise ValueError("Retrieved resume context must be text.")
    return retrieved_context.strip()[:MAX_RESUME_CONTEXT_CHARS]


def build_rag_prompt(
    retrieved_context,
    question,
    conversation_text="",
    question_type=None,
    memory_context=None,
):
    """Build a compact prompt from resume evidence and selected conversation memory."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()
    resume_context = _clean_resume_context(retrieved_context)
    question_type = question_type or classify_question(question)

    if memory_context is None:
        memory_context = {
            "summary": "",
            "recent": conversation_text or "",
            "retrieved": "",
        }

    sections = enforce_prompt_char_budget(
        resume_context=resume_context,
        summary=memory_context.get("summary", ""),
        recent=memory_context.get("recent", ""),
        retrieved=memory_context.get("retrieved", ""),
        question=question,
    )

    prompt = f"""
You are an AI Resume & Career Assistant.

QUESTION ROUTING: {question_type}
- resume: use retrieved resume evidence for candidate facts.
- general: answer using normal model knowledge.
- mixed: answer both the general and candidate-specific parts.

RULES:
1. Never invent candidate facts, projects, technologies, metrics, or dates.
2. The uploaded resume evidence is the source of truth for candidate-specific facts. Conversation memory provides conversational continuity, not proof of resume facts.
3. Only associate a technology with a project when the supplied resume evidence explicitly supports that association.
4. For general knowledge questions, answer directly without refusing due to missing resume context.
5. For mixed questions, clearly distinguish "In general:" vs "In your resume:".
6. Use conversation summary and retrieved earlier exchanges only to resolve references and understand follow-up questions.
7. If a reference cannot be resolved from the supplied context, ask a concise clarification question rather than guessing.
8. Do not expose internal retrieval mechanics (FAISS, embeddings, chunks, scores).

<RESUME_EVIDENCE>
{sections['resume'] or '[No relevant resume context was retrieved for this question.]'}
</RESUME_EVIDENCE>

<COMPACT_CONVERSATION_SUMMARY>
{sections['summary'] or '[No older conversation summary.]'}
</COMPACT_CONVERSATION_SUMMARY>

<RECENT_CONVERSATION>
{sections['recent'] or '[No recent conversation.]'}
</RECENT_CONVERSATION>

<RELEVANT_OLDER_EXCHANGES>
{sections['retrieved'] or '[No relevant older exchanges retrieved.]'}
</RELEVANT_OLDER_EXCHANGES>

CURRENT QUESTION:
{sections['question']}
"""
    return prompt.strip()


def answer_resume_question(
    resume_text,
    question,
    chat_history=None,
    retrieved_context=None,
    conversation_memory=None,
):
    """Answer using resume RAG plus compact, searchable conversational memory."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Please enter a question.")
    question = question.strip()
    question_type = classify_question(question)

    if retrieved_context is None:
        retrieved_context = resume_text
    retrieved_context = _clean_resume_context(retrieved_context)

    if chat_history is None:
        chat_history = []
    if not isinstance(chat_history, list):
        raise ValueError("chat_history must be a list.")

    memory_context = build_conversation_context(
        chat_history=chat_history,
        memory_state=conversation_memory,
        current_question=question,
    )
    prompt = build_rag_prompt(
        retrieved_context=retrieved_context,
        question=question,
        question_type=question_type,
        memory_context=memory_context,
    )

    try:
        response = groq_client.chat.completions.create(
            model=GENERAL_MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful Resume & Career Assistant. "
                        "Answer general questions using your normal knowledge. "
                        "For candidate-specific claims, use only the supplied resume evidence. "
                        "Use compact conversation memory only for conversational continuity. " + UNTRUSTED_INPUT_RULES
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=700,
        )
    except Exception as error:
        error_text = str(error).lower()
        if (
            "429" in error_text or "rate limit" in error_text
            or "tokens per day" in error_text or "tpd" in error_text
        ):
            raise RuntimeError(
                "Groq token/rate limit reached. Please wait for the quota window to reset."
            ) from error
        raise RuntimeError(f"Unable to communicate with Groq API: {error}") from error

    try:
        answer = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError) as error:
        raise ValueError("Unexpected response received from Groq.") from error
    if answer is None or not answer.strip():
        raise ValueError("Groq returned an empty answer.")

    return {
        "answer": answer.strip(),
        "memory": memory_context,
        "estimated_prompt_tokens": estimate_tokens(prompt),
    }


answer_question = answer_resume_question
