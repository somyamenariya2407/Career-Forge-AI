"""
LangGraph Adaptive Interview Engine.

Uses the centralized LangChain/Groq model configuration through
utils.langchain_interview. No Groq API key or model configuration
is duplicated in this module.
"""

from typing import TypedDict, List, Dict, Any

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from utils.langchain_interview import (
    generate_dynamic_question,
    evaluate_dynamic_answer,
    determine_next_difficulty,
)


# ============================================================
# INTERVIEW STATE
# ============================================================

class InterviewState(TypedDict, total=False):
    # Source Context
    resume_context: str
    job_description: str
    interview_source: str

    # Interview Configuration
    category: str
    difficulty: str

    # Current Question / Answer
    current_question: str
    current_answer: str

    # Current Evaluation
    evaluation: Dict[str, Any]

    # Interview History
    question_history: List[str]
    answer_history: List[str]
    evaluation_history: List[Dict[str, Any]]

    # Immutable records for questions that were actually answered
    completed_turns: List[Dict[str, Any]]

    # Questions intentionally skipped
    skipped_questions: List[Dict[str, Any]]

    # Progress
    question_number: int
    max_questions: int

    # Control
    next_action: str
    last_decision: str
    waiting_for_answer: bool
    completed: bool

    # Conversational Interview Control
    interview_mode: str
    requested_topic: str
    requested_difficulty: str
    user_intent: str
    user_message: str

    # Final Report
    final_report: Dict[str, Any]


# ============================================================
# CONSTANTS
# ============================================================

VALID_DIFFICULTIES = [
    "easy",
    "medium",
    "hard",
]

VALID_DECISIONS = [
    "easier",
    "same",
    "harder",
    "follow_up",
    "complete",
]

VALID_INTERVIEW_MODES = [
    "technical",
    "project",
    "hr",
    "skill_gap",
    "self_introduction",
    "full_mock",
]

VALID_INTERVIEW_SOURCES = [
    "resume",
    "jd",
    "resume_jd",
    "both",
]

TOPIC_ALIASES = {
    "python": "Python",
    "sql": "SQL",
    "database": "Databases / SQL",
    "databases": "Databases / SQL",
    "flask": "Flask / Backend",
    "fastapi": "FastAPI / Backend",
    "tensorflow": "TensorFlow / Deep Learning",
    "pytorch": "PyTorch / Deep Learning",
    "opencv": "OpenCV / Computer Vision",
    "computer vision": "Computer Vision",
    "yolo": "YOLO / Object Detection",
    "yolov8": "YOLOv8 / Object Detection",
    "mediapipe": "MediaPipe / Hand Gesture Recognition",
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",
    "ai": "Artificial Intelligence",
    "artificial intelligence": "Artificial Intelligence",
    "blood bank": "Blood Bank Emergency Application",
    "blood bank emergency application": "Blood Bank Emergency Application",
    "vehicle parking": "Vehicle Parking Management System",
    "parking": "Vehicle Parking Management System",
    "student management": "Student Management System",
    "computer vision project": "AI-Powered Computer Vision System",
    "computer vision system": "AI-Powered Computer Vision System",
    "industrial training": "Industrial Training",
    "training": "Industrial Training",
    "certification": "Certifications",
    "certifications": "Certifications",
}

MODE_ALIASES = {
    "technical": "technical",
    "technical interview": "technical",
    "tech": "technical",
    "project": "project",
    "project interview": "project",
    "hr": "hr",
    "hr interview": "hr",
    "behavioral": "hr",
    "behavioural": "hr",
    "skill gap": "skill_gap",
    "skill-gap": "skill_gap",
    "self introduction": "self_introduction",
    "self-introduction": "self_introduction",
    "introduction": "self_introduction",
    "full mock": "full_mock",
    "full mock interview": "full_mock",
    "mock interview": "full_mock",
}


def normalize_interview_source(interview_source):
    """Normalize and validate Resume/JD source selection."""
    if interview_source == "both":
        interview_source = "resume_jd"

    if interview_source not in VALID_INTERVIEW_SOURCES:
        raise ValueError(
            "interview_source must be one of: " + ", ".join(VALID_INTERVIEW_SOURCES)
        )

    return interview_source


# ============================================================
# INITIALIZE INTERVIEW STATE
# ============================================================

def initialize_graph_state(
    resume_context,
    job_description="",
    category="technical",
    difficulty="medium",
    max_questions=5,
    interview_source="resume_jd",
):
    """Create the initial LangGraph interview state."""
    if not isinstance(resume_context, str) or not resume_context.strip():
        raise ValueError("resume_context cannot be empty.")

    if not isinstance(job_description, str):
        job_description = ""

    if difficulty not in VALID_DIFFICULTIES:
        raise ValueError(
            "difficulty must be one of: " + ", ".join(VALID_DIFFICULTIES)
        )

    interview_source = normalize_interview_source(interview_source)

    if not isinstance(max_questions, int) or max_questions <= 0:
        raise ValueError("max_questions must be a positive integer.")

    resolved_category = category if category in VALID_INTERVIEW_MODES else "technical"

    return {
        "resume_context": resume_context.strip(),
        "job_description": job_description.strip(),
        "interview_source": interview_source,
        "category": resolved_category,
        "difficulty": difficulty,
        "current_question": "",
        "current_answer": "",
        "evaluation": {},
        "question_history": [],
        "answer_history": [],
        "evaluation_history": [],
        "completed_turns": [],
        "skipped_questions": [],
        "question_number": 0,
        "max_questions": max_questions,
        "next_action": "generate",
        "last_decision": "",
        "waiting_for_answer": False,
        "completed": False,
        "interview_mode": resolved_category,
        "requested_topic": "",
        "requested_difficulty": difficulty,
        "user_intent": "start",
        "user_message": "",
        "final_report": {},
    }


# ============================================================
# NODE 1 — GENERATE QUESTION
# ============================================================

def generate_question_node(state):
    """Generate the next adaptive interview question."""
    if state.get("completed", False):
        return state

    resume_context = state.get("resume_context", "")
    job_description = state.get("job_description", "")
    interview_source = normalize_interview_source(
        state.get("interview_source", "resume_jd")
    )
    category = state.get("category", "technical")
    difficulty = state.get("difficulty", "medium")
    previous_questions = state.get("question_history", [])
    interview_mode = state.get("interview_mode", category)
    requested_topic = state.get("requested_topic", "")
    user_intent = state.get("user_intent", "start")

    conversation_instruction = f"""
INTERVIEW SOURCE: {interview_source}

Use the selected source when generating questions.
- resume: ground candidate-specific facts in the resume.
- jd: focus on requirements and responsibilities without claiming
  the candidate already has those skills.
- resume_jd: use both sources and connect them only when supported.
"""

    if requested_topic:
        conversation_instruction = f"""
INTERVIEWER CONTROL:
The candidate explicitly requested this topic:
{requested_topic}

Generate the next interview question specifically about
this topic. Do not ignore the candidate's topic request.
"""

    if interview_mode == "technical":
        conversation_instruction += """
INTERVIEW MODE: TECHNICAL
Prefer different technical areas from the resume/JD.
Do not repeatedly ask about the same technology unless a
follow-up is genuinely necessary.
"""
    elif interview_mode == "project":
        conversation_instruction += """
INTERVIEW MODE: PROJECT
Focus on the candidate's actual projects, their purpose,
technology associations explicitly stated in the resume,
features, design decisions, challenges, and contributions.
Rotate between projects when possible.
"""
    elif interview_mode == "hr":
        conversation_instruction += """
INTERVIEW MODE: HR / BEHAVIORAL
Ask realistic recruiter/interviewer questions about
introduction, motivation, strengths, weaknesses, teamwork,
learning, challenges, goals, and communication.
Do not invent behavioral stories.
"""
    elif interview_mode == "skill_gap":
        conversation_instruction += """
INTERVIEW MODE: SKILL GAP
Use the job description and resume to ask about required
skills, missing skills, learning plans, and practical
readiness. Never claim a missing skill is already possessed.
"""
    elif interview_mode == "self_introduction":
        conversation_instruction += """
INTERVIEW MODE: SELF INTRODUCTION
Ask for a natural spoken introduction and related follow-up
questions based only on resume facts.
"""
    elif interview_mode == "full_mock":
        conversation_instruction += """
INTERVIEW MODE: FULL MOCK
Behave like a real interviewer. Rotate naturally across
self-introduction, resume/background, projects, technical
skills, JD requirements, behavioral questions, and follow-ups.
Avoid repeatedly focusing on one technology.
"""

    conversation_instruction += f"""

Previous questions:
{previous_questions}

The candidate's current conversational intent is:
{user_intent}

IMPORTANT:
- If previous questions already focused on one technology,
  prefer a different relevant topic unless the candidate
  explicitly requested that topic.
- The question should sound like something a real interviewer
  would ask, not a textbook definition unless appropriate.
- Do not invent candidate experience or implementation facts.
"""

    combined_resume_context = resume_context + "\n\n" + conversation_instruction

    question_result = generate_dynamic_question(
        resume_context=combined_resume_context,
        job_description=job_description,
        category=interview_mode,
        difficulty=difficulty,
        previous_questions=previous_questions,
        requested_topic=requested_topic,
        interview_source=interview_source,
    )

    question = question_result["question"]
    question_number = state.get("question_number", 0) + 1

    updated_question_history = list(previous_questions)
    updated_question_history.append(question)

    return {
        **state,
        "current_question": question,
        "question_history": updated_question_history,
        "question_number": question_number,
        "waiting_for_answer": True,
        "current_answer": "",
        "next_action": "answer",
    }


# ============================================================
# NODE 2 — EVALUATE ANSWER
# ============================================================

def evaluate_answer_node(state):
    """Evaluate the candidate's current answer."""
    current_question = state.get("current_question", "")
    current_answer = state.get("current_answer", "")
    resume_context = state.get("resume_context", "")
    job_description = state.get("job_description", "")
    interview_source = normalize_interview_source(
        state.get("interview_source", "resume_jd")
    )
    difficulty = state.get("difficulty", "medium")

    if not current_question:
        raise ValueError("No current interview question.")

    if not current_answer:
        raise ValueError("No candidate answer provided.")

    evaluation = evaluate_dynamic_answer(
        resume_context=resume_context,
        question=current_question,
        candidate_answer=current_answer,
        job_description=job_description,
        difficulty=difficulty,
        interview_source=interview_source,
    )

    answer_history = list(state.get("answer_history", []))
    answer_history.append(current_answer)

    evaluation_history = list(state.get("evaluation_history", []))
    evaluation_history.append(evaluation)

    completed_turns = list(state.get("completed_turns", []))
    completed_turns.append(
        {
            "question_number": state.get("question_number", len(answer_history)),
            "question": current_question,
            "answer": current_answer,
            "evaluation": evaluation,
            "category": state.get(
                "interview_mode", state.get("category", "technical")
            ),
            "difficulty": difficulty,
        }
    )

    next_action = evaluation.get("next_action", "same")
    if next_action not in VALID_DECISIONS:
        next_action = "same"

    score = evaluation.get("score", 0)
    next_difficulty = determine_next_difficulty(
        current_difficulty=difficulty,
        score=score,
    )

    return {
        **state,
        "answer_history": answer_history,
        "evaluation": evaluation,
        "evaluation_history": evaluation_history,
        "completed_turns": completed_turns,
        "next_action": "answer",
        "last_decision": next_action,
        "difficulty": next_difficulty,
        "waiting_for_answer": False,
        "current_answer": current_answer,
    }


# ============================================================
# NODE 3 — DECIDE NEXT STEP
# ============================================================

def decide_next_step(state):
    """Decide whether to continue, follow up, or complete the interview."""
    question_number = state.get("question_number", 0)
    max_questions = state.get("max_questions", 5)
    last_decision = state.get("last_decision", "same")

    if question_number >= max_questions or last_decision == "complete":
        return {
            **state,
            "completed": True,
            "next_action": "complete",
        }

    if last_decision == "follow_up":
        return {
            **state,
            "completed": False,
            "next_action": "follow_up",
        }

    return {
        **state,
        "completed": False,
        "next_action": "generate",
    }


# ============================================================
# ROUTER
# ============================================================

def route_after_evaluation(state):
    """LangGraph conditional router."""
    if state.get("completed", False):
        return "final_report"

    if state.get("next_action", "generate") == "follow_up":
        return "generate_follow_up"

    return "generate_question"


# ============================================================
# NODE 4 — GENERATE FOLLOW-UP
# ============================================================

def generate_follow_up_node(state):
    """Generate a targeted follow-up question."""
    resume_context = state.get("resume_context", "")
    job_description = state.get("job_description", "")
    interview_source = normalize_interview_source(
        state.get("interview_source", "resume_jd")
    )
    category = state.get("category", "technical")
    difficulty = state.get("difficulty", "easy")
    previous_questions = state.get("question_history", [])
    interview_mode = state.get("interview_mode", category)

    evaluation = state.get("evaluation", {})
    weaknesses = evaluation.get("weaknesses", [])
    improvement = evaluation.get("improvement", "")

    follow_up_context = f"""
INTERVIEW SOURCE: {interview_source}

The candidate struggled with the previous interview question.

Previous question:
{state.get("current_question", "")}

Candidate answer:
{state.get("current_answer", "")}

Evaluation weaknesses:
{weaknesses}

Improvement guidance:
{improvement}

Generate a simpler targeted follow-up question that checks
the candidate's understanding of the missing area.

Interview mode:
{interview_mode}

IMPORTANT:
Do not assume that missing implementation details are facts.
The question must remain grounded in the resume context.
"""

    combined_context = resume_context + "\n\n" + follow_up_context

    question_result = generate_dynamic_question(
        resume_context=combined_context,
        job_description=job_description,
        category=category,
        difficulty=difficulty,
        previous_questions=previous_questions,
        interview_source=interview_source,
    )

    question = question_result["question"]

    question_history = list(previous_questions)
    question_history.append(question)
    question_number = state.get("question_number", 0) + 1

    return {
        **state,
        "current_question": question,
        "question_history": question_history,
        "question_number": question_number,
        "current_answer": "",
        "next_action": "answer",
        "waiting_for_answer": True,
    }


# ============================================================
# NODE 5 — FINAL REPORT
# ============================================================

def final_report_node(state):
    """Build the final interview report from all evaluations."""
    evaluations = state.get("evaluation_history", [])
    questions = state.get("question_history", [])

    scores = [
        e.get("score")
        for e in evaluations
        if isinstance(e.get("score"), (int, float))
    ]
    overall_score = round(sum(scores) / len(scores), 1) if scores else 0

    strengths = []
    for evaluation in evaluations:
        for s in evaluation.get("strengths", []):
            if s not in strengths:
                strengths.append(s)

    weaknesses = []
    for evaluation in evaluations:
        for w in evaluation.get("weaknesses", []):
            if w not in weaknesses:
                weaknesses.append(w)

    improvements = []
    for evaluation in evaluations:
        imp = evaluation.get("improvement", "")
        if isinstance(imp, str) and imp.strip() and imp not in improvements:
            improvements.append(imp)

    completed_turns = list(state.get("completed_turns", []))
    skipped_questions = list(state.get("skipped_questions", []))

    question_results = []
    for index, turn in enumerate(completed_turns):
        evaluation = turn.get("evaluation", {})
        question_results.append(
            {
                "question_number": turn.get("question_number", index + 1),
                "question": turn.get("question", ""),
                "answer": turn.get("answer", ""),
                "score": evaluation.get("score", 0),
                "strengths": evaluation.get("strengths", []),
                "weaknesses": evaluation.get("weaknesses", []),
                "improvement": evaluation.get("improvement", ""),
                "better_answer": evaluation.get("better_answer", ""),
                "next_action": evaluation.get("next_action", ""),
                "category": turn.get(
                    "category", state.get("category", "technical")
                ),
                "difficulty": turn.get("difficulty", "medium"),
            }
        )

    report = {
        "interview_mode": state.get(
            "interview_mode", state.get("category", "technical")
        ),
        "interview_source": state.get("interview_source", "resume_jd"),
        "overall_score": overall_score,
        "total_questions": len(completed_turns),
        "generated_questions": len(questions),
        "skipped_questions": len(skipped_questions),
        "evaluated_questions": len(completed_turns),
        "strengths": strengths,
        "weaknesses": weaknesses,
        "improvements": improvements,
        "question_results": question_results,
    }

    return {
        **state,
        "completed": True,
        "next_action": "complete",
        "waiting_for_answer": False,
        "final_report": report,
    }


# ============================================================
# CONVERSATIONAL INTERVIEW COMMAND PARSER
# ============================================================

def _detect_requested_topic(message):
    message_lower = message.lower()
    for alias in sorted(TOPIC_ALIASES, key=len, reverse=True):
        if alias in message_lower:
            return TOPIC_ALIASES[alias]
    return ""


def _detect_requested_mode(message):
    message_lower = message.lower()
    for alias in sorted(MODE_ALIASES, key=len, reverse=True):
        if alias in message_lower:
            return MODE_ALIASES[alias]
    return ""


def _detect_requested_difficulty(message):
    message_lower = message.lower()
    if any(
        p in message_lower
        for p in [
            "make it harder",
            "harder question",
            "increase difficulty",
            "more difficult",
            "challenging question",
        ]
    ):
        return "hard"

    if any(
        p in message_lower
        for p in [
            "make it easier",
            "easier question",
            "simpler question",
            "easy question",
        ]
    ):
        return "easy"

    if any(
        p in message_lower
        for p in [
            "medium question",
            "normal difficulty",
            "same difficulty",
        ]
    ):
        return "medium"

    return ""


def _looks_like_interview_command(message):
    message_lower = message.lower().strip()
    command_phrases = [
        "ask me",
        "ask another",
        "ask a question",
        "let's talk about",
        "lets talk about",
        "talk about",
        "switch to",
        "move to",
        "go to",
        "change to",
        "make it harder",
        "make it easier",
        "increase difficulty",
        "decrease difficulty",
        "skip this",
        "skip the question",
        "repeat the question",
        "ask that again",
        "what should i have answered",
        "what should i answer",
        "explain the answer",
        "end interview",
        "stop interview",
    ]
    return any(phrase in message_lower for phrase in command_phrases)


def _mark_current_question_skipped(
    state,
    reason="candidate_redirected",
    message="",
):
    current_question = state.get("current_question", "")
    skipped_questions = list(state.get("skipped_questions", []))

    if current_question:
        current_number = state.get("question_number", 0)
        already_skipped = any(
            item.get("question_number") == current_number
            for item in skipped_questions
        )
        if not already_skipped:
            skipped_questions.append(
                {
                    "question_number": current_number,
                    "question": current_question,
                    "reason": reason,
                    "message": message,
                }
            )

    return {
        **state,
        "skipped_questions": skipped_questions,
        "current_answer": "",
        "waiting_for_answer": False,
        "user_intent": "skip",
        "user_message": message,
        "next_action": "generate",
    }


def process_interview_message(state, message):
    """Process either a normal interview answer or a conversational instruction."""
    if not isinstance(state, dict):
        raise ValueError("Interview state must be a dictionary.")

    if not isinstance(message, str) or not message.strip():
        raise ValueError("Interview message cannot be empty.")

    message = message.strip()
    topic = _detect_requested_topic(message)
    mode = _detect_requested_mode(message)
    difficulty = _detect_requested_difficulty(message)

    if any(
        p in message.lower()
        for p in ["end interview", "stop interview", "finish interview"]
    ):
        updated = {
            **state,
            "completed": True,
            "waiting_for_answer": False,
            "next_action": "complete",
            "user_intent": "end",
            "user_message": message,
        }
        return final_report_node(updated)

    if any(
        p in message.lower()
        for p in [
            "what should i have answered",
            "what should i answer",
            "explain the answer",
            "better answer",
            "show me the answer",
        ]
    ):
        evaluation = state.get("evaluation", {})
        return {
            **state,
            "user_intent": "explain",
            "user_message": message,
            "next_action": "explain",
            "explanation": {
                "better_answer": evaluation.get("better_answer", ""),
                "improvement": evaluation.get("improvement", ""),
            },
        }

    if any(
        p in message.lower()
        for p in ["skip this", "skip the question", "skip question"]
    ):
        updated = _mark_current_question_skipped(
            state,
            reason="candidate_skipped",
            message=message,
        )
        return generate_question_node(updated)

    if topic or mode or difficulty or _looks_like_interview_command(message):
        base_state = state
        if state.get("waiting_for_answer", False) and state.get("current_question", ""):
            base_state = _mark_current_question_skipped(
                state,
                reason="candidate_redirected",
                message=message,
            )

        updated = {
            **base_state,
            "user_intent": (
                "change_topic"
                if topic
                else (
                    "change_mode"
                    if mode
                    else ("change_difficulty" if difficulty else "new_question")
                )
            ),
            "user_message": message,
            "requested_topic": topic or state.get("requested_topic", ""),
            "interview_mode": mode
            or state.get("interview_mode", state.get("category", "technical")),
            "category": mode or state.get("category", "technical"),
            "difficulty": difficulty or state.get("difficulty", "medium"),
            "requested_difficulty": difficulty
            or state.get("requested_difficulty", state.get("difficulty", "medium")),
            "next_action": "generate",
            "waiting_for_answer": False,
        }
        return generate_question_node(updated)

    return submit_interview_answer(state, message)


# ============================================================
# BUILD LANGGRAPH
# ============================================================

def build_interview_graph():
    graph = StateGraph(InterviewState)

    graph.add_node("generate_question", generate_question_node)
    graph.add_node("evaluate_answer", evaluate_answer_node)
    graph.add_node("decide_next_step", decide_next_step)
    graph.add_node("generate_follow_up", generate_follow_up_node)
    graph.add_node("final_report", final_report_node)

    graph.add_edge(START, "generate_question")
    graph.add_edge("generate_question", END)
    graph.add_edge("evaluate_answer", "decide_next_step")

    graph.add_conditional_edges(
        "decide_next_step",
        route_after_evaluation,
        {
            "generate_question": "generate_question",
            "generate_follow_up": "generate_follow_up",
            "final_report": "final_report",
        },
    )

    graph.add_edge("generate_follow_up", END)
    graph.add_edge("final_report", END)

    return graph.compile()


def build_answer_continuation_graph():
    graph = StateGraph(InterviewState)

    graph.add_node("evaluate_answer", evaluate_answer_node)
    graph.add_node("decide_next_step", decide_next_step)
    graph.add_node("generate_question", generate_question_node)
    graph.add_node("generate_follow_up", generate_follow_up_node)
    graph.add_node("final_report", final_report_node)

    graph.add_edge(START, "evaluate_answer")
    graph.add_edge("evaluate_answer", "decide_next_step")

    graph.add_conditional_edges(
        "decide_next_step",
        route_after_evaluation,
        {
            "generate_question": "generate_question",
            "generate_follow_up": "generate_follow_up",
            "final_report": "final_report",
        },
    )

    graph.add_edge("generate_question", END)
    graph.add_edge("generate_follow_up", END)
    graph.add_edge("final_report", END)

    return graph.compile()


# ============================================================
# PUBLIC ENTRY POINTS
# ============================================================

def start_dynamic_interview(
    resume_context,
    job_description="",
    category="technical",
    difficulty="medium",
    max_questions=5,
    interview_source="resume_jd",
):
    state = initialize_graph_state(
        resume_context=resume_context,
        job_description=job_description,
        category=category,
        difficulty=difficulty,
        max_questions=max_questions,
        interview_source=interview_source,
    )
    graph = build_interview_graph()
    return graph.invoke(state)


def submit_interview_answer(state, answer):
    if not isinstance(state, dict):
        raise ValueError("Interview state must be a dictionary.")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Candidate answer cannot be empty.")
    if not state.get("current_question", ""):
        raise ValueError("There is no active interview question.")

    updated_state = {
        **state,
        "current_answer": answer.strip(),
        "waiting_for_answer": False,
    }
    continuation_graph = build_answer_continuation_graph()
    return continuation_graph.invoke(updated_state)


def send_interview_message(state, message):
    return process_interview_message(state=state, message=message)


def get_current_interview_question(state):
    if not isinstance(state, dict):
        raise ValueError("Interview state must be a dictionary.")
    return state.get("current_question", "")


def get_current_evaluation(state):
    if not isinstance(state, dict):
        raise ValueError("Interview state must be a dictionary.")
    return state.get("evaluation", {})


def get_interview_progress(state):
    question_number = state.get("question_number", 0)
    max_questions = state.get("max_questions", 0)

    if max_questions <= 0:
        percentage = 0
    else:
        percentage = round(min(question_number / max_questions * 100, 100), 1)

    return {
        "current": question_number,
        "total": max_questions,
        "percentage": percentage,
        "completed": state.get("completed", False),
    }