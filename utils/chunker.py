# ============================================================
# RESUME-AWARE TEXT CHUNKER
# ============================================================

import re

SECTION_HEADINGS = {
    "summary",
    "professional summary",
    "career objective",
    "objective",
    "education",
    "academic background",
    "educational qualifications",
    "skills",
    "technical skills",
    "technical skill",
    "core skills",
    "skills and technologies",
    "projects",
    "academic projects",
    "personal projects",
    "major projects",
    "experience",
    "work experience",
    "professional experience",
    "employment",
    "internship",
    "internships",
    "industrial training",
    "training",
    "achievements",
    "accomplishments",
    "certifications",
    "certificates",
    "soft skills",
    "interests",
    "hobbies",
    "languages",
    "language skills",
    "references",
}


def normalize_text(text):
    """Clean extracted PDF text while preserving useful line-based structure."""
    if not isinstance(text, str):
        raise ValueError("Resume text must be a string.")

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def detect_section_heading(line):
    """Detect common resume section headings."""
    if not line:
        return None

    cleaned = re.sub(r"[:\-]+$", "", line.strip())
    normalized = cleaned.lower().strip()

    if normalized in SECTION_HEADINGS:
        return normalized

    if cleaned.isupper() and len(cleaned.split()) <= 5:
        normalized = cleaned.lower()
        if normalized in SECTION_HEADINGS:
            return normalized

    return None


def detect_project_start(line):
    """Detect the beginning of an individual project entry."""
    if not line:
        return None

    cleaned = line.strip()

    match = re.match(r"^project\s*\d+\s*:\s*(.+)$", cleaned, flags=re.IGNORECASE)
    if match:
        return match.group(1).strip()

    match = re.match(r"^project\s*:\s*(.+)$", cleaned, flags=re.IGNORECASE)
    if match:
        return match.group(1).strip()

    return None


def split_into_sections(resume_text):
    """Split resume text into major sections."""
    resume_text = normalize_text(resume_text)
    if not resume_text:
        raise ValueError("Resume text cannot be empty.")

    lines = resume_text.split("\n")
    sections = []
    current_section = "header"
    current_lines = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        heading = detect_section_heading(stripped)
        if heading:
            if current_lines:
                section_text = "\n".join(current_lines).strip()
                if section_text:
                    sections.append({"section": current_section, "text": section_text})
            current_section = heading
            current_lines = []
        else:
            current_lines.append(stripped)

    if current_lines:
        section_text = "\n".join(current_lines).strip()
        if section_text:
            sections.append({"section": current_section, "text": section_text})

    return sections


def split_projects(project_text):
    """Split the Projects section into individual project units."""
    if not project_text:
        return []

    lines = project_text.split("\n")
    projects = []
    current_project = None
    current_lines = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        project_name = detect_project_start(stripped)
        if project_name:
            if current_project and current_lines:
                projects.append(
                    {
                        "project": current_project,
                        "text": "\n".join(current_lines).strip(),
                    }
                )
            current_project = project_name
            current_lines = []
        else:
            current_lines.append(stripped)

    if current_project and current_lines:
        projects.append(
            {
                "project": current_project,
                "text": "\n".join(current_lines).strip(),
            }
        )

    return projects


def split_long_text(text, max_characters=1800, overlap=200):
    """Split exceptionally long text into overlapping chunks."""
    if not text:
        return []
    if len(text) <= max_characters:
        return [text.strip()]

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + max_characters, text_length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_length:
            break
        next_start = end - overlap
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks


def create_resume_chunks(resume_text, max_characters=1800, overlap=200):
    """Create logical, section-aware resume chunks."""
    sections = split_into_sections(resume_text)
    chunks = []
    chunk_id = 0

    for section_data in sections:
        section = section_data["section"]
        section_text = section_data["text"]

        if section == "projects":
            projects = split_projects(section_text)
            if projects:
                for project in projects:
                    project_name = project["project"]
                    project_chunks = split_long_text(
                        project["text"],
                        max_characters=max_characters,
                        overlap=overlap,
                    )
                    for text_chunk in project_chunks:
                        full_text = f"Project: {project_name}\n\n{text_chunk}"
                        chunks.append(
                            {
                                "chunk_id": chunk_id,
                                "section": "projects",
                                "project": project_name,
                                "text": full_text,
                            }
                        )
                        chunk_id += 1
                continue

        section_chunks = split_long_text(
            section_text,
            max_characters=max_characters,
            overlap=overlap,
        )
        for text_chunk in section_chunks:
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "section": section,
                    "project": None,
                    "text": text_chunk,
                }
            )
            chunk_id += 1

    return chunks


def get_chunk_texts(chunks):
    """Extract only plain chunk text."""
    if not isinstance(chunks, list):
        raise ValueError("chunks must be a list.")
    return [
        chunk["text"]
        for chunk in chunks
        if isinstance(chunk, dict) and chunk.get("text")
    ]