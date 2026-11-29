"""
Resume Retriever for the RAG pipeline.

Handles resume-section intent detection, vector-store construction,
hybrid semantic/section-aware retrieval, and context formatting.
"""

from utils.vector_store import build_vector_store, search_vector_store

DEFAULT_TOP_K = 4
DEFAULT_MIN_SCORE = 0.15
SEMANTIC_CANDIDATE_MULTIPLIER = 3
MIN_SEMANTIC_CANDIDATES = 10

SECTION_KEYWORDS = {
    "technical skills": [
        "skill", "skills", "technical skill", "technical skills",
        "technology", "technologies", "tech stack",
        "programming language", "programming languages",
        "framework", "frameworks", "database", "databases",
        "tools", "tool",
    ],
    "projects": [
        "project", "projects", "application", "applications",
        "system", "systems", "developed", "built",
    ],
    "education": [
        "education", "educational", "educational background",
        "degree", "degrees", "college", "university", "school",
        "cgpa", "percentage", "academic", "academics",
    ],
    "industrial training": [
        "training", "industrial training", "internship", "internships",
        "intern", "work experience", "training experience",
    ],
    "achievements": [
        "achievement", "achievements", "award", "awards",
        "recognition", "accomplishment", "accomplishments",
    ],
    "certifications": [
        "certification", "certifications", "certified",
        "certificate", "certificates", "workshop", "workshops",
    ],
    "soft skills": [
        "soft skill", "soft skills", "communication", "teamwork",
        "leadership", "problem solving", "problem-solving",
        "time management", "critical thinking",
    ],
    "interests": [
        "interest", "interests", "hobby", "hobbies", "passion",
    ],
    "languages": [
        "language", "languages", "english", "hindi",
    ],
    "summary": [
        "summary", "profile", "about me", "introduction", "background",
    ],
}

EXPLICIT_SECTION_PHRASES = {
    "technical skills": [
        "technical skills", "technical skill", "my skills",
        "my technical skills", "technologies do i know",
        "technologies i know", "what technologies",
        "programming languages", "what programming languages",
    ],
    "projects": [
        "my projects", "projects i worked on",
        "projects have i worked on", "what projects", "which projects",
    ],
    "education": [
        "educational background", "education background",
        "my education", "my educational background",
        "academic background", "academic qualifications",
    ],
    "industrial training": [
        "industrial training", "training experience",
        "my training", "during training", "what did i do during training",
    ],
    "achievements": [
        "my achievements", "what are my achievements",
        "what achievements", "achievements do i have",
        "awards do i have", "recognitions do i have",
    ],
    "certifications": [
        "my certifications", "what certifications",
        "what certifications do i have", "certifications do i have",
        "my certificates", "what certificates",
        "what certificates do i have", "certificates do i have",
        "certification", "certifications", "certificate", "certificates",
    ],
    "soft skills": [
        "my soft skills", "what are my soft skills", "soft skills do i have",
    ],
    "interests": [
        "my interests", "what are my interests", "interests do i have",
        "my hobbies", "what are my hobbies",
    ],
    "languages": [
        "my languages", "what languages do i know",
        "languages do i know", "what languages",
    ],
    "summary": [
        "my summary", "resume summary", "profile summary", "about me",
    ],
}


def detect_query_section(query):
    """Detect the resume section most relevant to the query."""
    if not isinstance(query, str):
        return None
    query_lower = query.strip().lower()
    if not query_lower:
        return None

    explicit_matches = []
    for section, phrases in EXPLICIT_SECTION_PHRASES.items():
        for phrase in phrases:
            if phrase in query_lower:
                explicit_matches.append((section, len(phrase)))

    if explicit_matches:
        explicit_matches.sort(key=lambda item: item[1], reverse=True)
        return explicit_matches[0][0]

    section_scores = {}
    for section, keywords in SECTION_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in query_lower)
        if score > 0:
            section_scores[section] = score

    if not section_scores:
        return None

    return max(section_scores, key=section_scores.get)


def is_resume_query(query):
    """Return True when the query appears to ask for information about the resume."""
    if not isinstance(query, str):
        return False
    query_lower = query.strip().lower()
    if not query_lower:
        return False

    resume_indicators = (
        "my resume", "my cv", "my profile", "my project", "my projects",
        "my skills", "my experience", "my education", "my certification",
        "my certifications", "my achievement", "my achievements",
        "my internship", "my training", "my cgpa", "my degree",
        "on my resume", "in my resume", "on my cv", "in my cv",
        "on my profile", "in my profile", "what did i", "where did i",
        "which project did i", "what projects did i",
    )

    if any(indicator in query_lower for indicator in resume_indicators):
        return True

    return detect_query_section(query) is not None


def build_resume_retriever(chunks):
    """Build a FAISS resume retriever from structured chunks."""
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("chunks must be a non-empty list.")
    return build_vector_store(chunks)


def retrieve_relevant_chunks(
    retriever,
    query,
    top_k=DEFAULT_TOP_K,
    min_score=DEFAULT_MIN_SCORE,
):
    """Retrieve resume chunks using hybrid semantic + section-aware retrieval."""
    if not isinstance(retriever, dict):
        raise ValueError("retriever must be a dictionary.")
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")
    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    query_section = detect_query_section(query)

    candidate_count = max(
        top_k * SEMANTIC_CANDIDATE_MULTIPLIER,
        MIN_SEMANTIC_CANDIDATES,
    )
    candidates = search_vector_store(
        vector_store=retriever,
        query=query,
        top_k=candidate_count,
    )

    candidate_map = {}
    for result in candidates:
        similarity = float(result.get("similarity", 0))
        if similarity < min_score:
            continue

        chunk = result.get("chunk")
        candidate_id = (
            chunk.get("chunk_id")
            if isinstance(chunk, dict)
            else result.get("chunk_id")
        )
        if candidate_id is None:
            candidate_id = id(chunk)

        candidate_map[candidate_id] = {
            **result,
            "semantic_score": similarity,
        }

    if query_section:
        for chunk_index, chunk in enumerate(retriever.get("chunks", [])):
            if not isinstance(chunk, dict):
                continue
            chunk_section = chunk.get("section")
            if not chunk_section:
                continue
            if str(chunk_section).strip().lower() != str(query_section).strip().lower():
                continue

            candidate_id = chunk.get("chunk_id")
            if candidate_id is None:
                candidate_id = f"section_{chunk_index}"

            if candidate_id in candidate_map:
                candidate_map[candidate_id]["section_candidate"] = True
            else:
                candidate_map[candidate_id] = {
                    "chunk": chunk,
                    "similarity": 0.0,
                    "semantic_score": 0.0,
                    "section": chunk_section,
                    "project": chunk.get("project"),
                    "section_candidate": True,
                }

    if not candidate_map:
        return []

    ranked_results = []
    for candidate in candidate_map.values():
        similarity = float(
            candidate.get("semantic_score", candidate.get("similarity", 0))
        )
        section = candidate.get("section")
        final_score = similarity

        if (
            query_section
            and section
            and section.strip().lower() == query_section.strip().lower()
        ):
            final_score += 0.50

        ranked_results.append(
            {
                **candidate,
                "semantic_score": similarity,
                "retrieval_score": final_score,
            }
        )

    ranked_results.sort(key=lambda r: r["retrieval_score"], reverse=True)
    return ranked_results[:top_k]


def build_retrieved_context(retrieved_chunks):
    """Convert retrieved chunks into formatted context for the LLM."""
    if not retrieved_chunks:
        return ""

    context_parts = []
    for index, result in enumerate(retrieved_chunks, start=1):
        section = result.get("section")
        project = result.get("project")
        text = result.get("text", "")

        if not text:
            chunk = result.get("chunk")
            if isinstance(chunk, dict):
                text = chunk.get("text", "")
            elif isinstance(chunk, str):
                text = chunk

        similarity = result.get("semantic_score", result.get("similarity", 0))
        if not text:
            continue

        metadata = f"Section: {section}"
        if project:
            metadata += f"\nProject: {project}"

        context_parts.append(
            f"--- RESUME CONTEXT {index} ---\n"
            f"{metadata}\n"
            f"Semantic Similarity: {float(similarity):.4f}\n\n"
            f"{text.strip()}"
        )

    return "\n\n".join(context_parts)