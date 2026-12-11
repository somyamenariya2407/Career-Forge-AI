"""
Resume-JD Matcher.

Deterministic skill matching is performed in Python. Groq is used
only for qualitative project relevance, skill-gap context, and
match explanation.
"""

import json
import re

from utils.llm_config import groq_client, MODEL_NAME
from utils.security import UNTRUSTED_INPUT_RULES
from utils.prompts import RESUME_JOB_MATCH_PROMPT


def _normalize_skill(skill):
    """Normalize a skill for deterministic comparison."""
    if not isinstance(skill, str):
        return ""

    normalized = (
        skill.strip()
        .lower()
        .replace("-", " ")
        .replace("_", " ")
        .replace("/", " ")
    )
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def _get_skill_variants(skill):
    """Generate common equivalent forms of a technology/skill."""
    normalized = _normalize_skill(skill)
    variants = {normalized}

    aliases = {
        "javascript": {"javascript", "js"},
        "typescript": {"typescript", "ts"},
        "python": {"python", "python3", "py"},
        "c++": {"c++", "cpp"},
        "c#": {"c#", "csharp"},
        "react": {"react", "reactjs", "react js"},
        "react js": {"react", "reactjs", "react js"},
        "node js": {"node", "nodejs", "node js"},
        "nodejs": {"node", "nodejs", "node js"},
        "vue": {"vue", "vuejs", "vue js"},
        "vue js": {"vue", "vuejs", "vue js"},
        "sql": {"sql"},
        "rest api": {"rest api", "rest apis", "restful api", "restful apis"},
        "rest apis": {"rest api", "rest apis", "restful api", "restful apis"},
        "restful api": {"rest api", "rest apis", "restful api", "restful apis"},
        "machine learning": {"machine learning", "ml"},
        "artificial intelligence": {"artificial intelligence", "ai"},
        "ai": {"ai", "artificial intelligence"},
        "ml": {"ml", "machine learning"},
        "database": {"database", "databases"},
        "mysql": {"mysql"},
        "postgresql": {"postgresql", "postgres"},
        "postgres": {"postgresql", "postgres"},
        "mongodb": {"mongodb", "mongo db", "mongo"},
        "firebase": {"firebase"},
        "firebase firestore": {"firebase firestore", "firestore"},
        "github": {"github"},
        "git": {"git"},
        "docker": {"docker"},
        "aws": {"aws", "amazon web services"},
        "amazon web services": {"aws", "amazon web services"},
        "gcp": {"gcp", "google cloud", "google cloud platform"},
        "google cloud": {"gcp", "google cloud", "google cloud platform"},
        "azure": {"azure", "microsoft azure"},
    }

    if normalized in aliases:
        variants.update(aliases[normalized])

    return {_normalize_skill(value) for value in variants if value}


def _skill_exists_in_resume(resume_text, skill):
    """Determine whether a skill is explicitly present in the resume."""
    resume_normalized = _normalize_skill(resume_text)
    if not resume_normalized:
        return False

    variants = _get_skill_variants(skill)
    for variant in variants:
        if not variant:
            continue
        pattern = r"(?<![a-z0-9+#])" + re.escape(variant) + r"(?![a-z0-9+#])"
        if re.search(pattern, resume_normalized):
            return True

    return False


def _find_matching_items(resume_text, jd_skills):
    """Find JD skills explicitly supported by the resume."""
    if not isinstance(jd_skills, list):
        return []
    return [
        skill
        for skill in jd_skills
        if isinstance(skill, str) and _skill_exists_in_resume(resume_text, skill)
    ]


def _clean_json_response(raw_response):
    """Remove Markdown formatting and extract JSON object from Groq response."""
    if not raw_response:
        return ""

    raw_response = raw_response.strip()

    if raw_response.startswith("```"):
        first_newline = raw_response.find("\n")
        if first_newline != -1:
            raw_response = raw_response[first_newline + 1:]
        if raw_response.endswith("```"):
            raw_response = raw_response[:-3]
        raw_response = raw_response.strip()

    first_brace = raw_response.find("{")
    last_brace = raw_response.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        raw_response = raw_response[first_brace : last_brace + 1]

    return raw_response.strip()


def _repair_json_response(raw_response):
    """Repair missing commas between adjacent JSON strings."""
    if not raw_response:
        return ""
    return re.sub(r'(")\s*\n\s*(?=")', r'\1,\n', raw_response)


def _parse_json_response(raw_response):
    """Parse and validate the basic JSON type returned by Groq."""
    cleaned_response = _clean_json_response(raw_response)
    if not cleaned_response:
        raise ValueError("Groq returned an empty match response.")

    try:
        result = json.loads(cleaned_response)
    except json.JSONDecodeError:
        repaired_response = _repair_json_response(cleaned_response)
        try:
            result = json.loads(repaired_response)
        except json.JSONDecodeError as error:
            raise ValueError(f"Groq returned invalid match JSON: {error}") from error

    if not isinstance(result, dict):
        raise ValueError("Groq match response must be a JSON object.")

    return result


def _validate_ai_result(ai_result):
    """Validate the qualitative Groq match result."""
    required_fields = ["relevant_projects", "skill_gaps", "match_explanation"]

    missing_fields = [f for f in required_fields if f not in ai_result]
    if missing_fields:
        raise ValueError("Match response missing required fields: " + ", ".join(missing_fields))

    unexpected_fields = [f for f in ai_result if f not in required_fields]
    if unexpected_fields:
        raise ValueError("Match response contains unexpected fields: " + ", ".join(unexpected_fields))

    for field in ["relevant_projects", "skill_gaps"]:
        if not isinstance(ai_result[field], list):
            raise ValueError(f"{field} must be a list.")
        for item in ai_result[field]:
            if not isinstance(item, str):
                raise ValueError(f"Every item in {field} must be a string.")

    if not isinstance(ai_result["match_explanation"], str):
        raise ValueError("match_explanation must be a string.")

    return True


def _call_groq_match(prompt, use_json_mode=True):
    """Call Groq chat completions with optional JSON mode and sufficient token budget."""
    messages = [
        {
            "role": "system",
            "content": "You are a JSON API. Respond strictly with a valid JSON object matching the requested schema. " + UNTRUSTED_INPUT_RULES,
        },
        {
            "role": "user",
            "content": prompt,
        },
    ]

    kwargs = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": 0,
        "max_tokens": 4096,
    }

    if use_json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    return groq_client.chat.completions.create(**kwargs)


def match_resume_with_job(resume_text, jd_analysis):
    """Compare a resume with an analyzed job description."""
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text cannot be empty.")
    if not isinstance(jd_analysis, dict):
        raise ValueError("JD analysis must be a dictionary.")

    required_jd_fields = [
        "job_title",
        "company",
        "required_skills",
        "preferred_skills",
        "responsibilities",
        "qualifications",
        "experience_required",
        "keywords",
    ]
    missing_fields = [f for f in required_jd_fields if f not in jd_analysis]
    if missing_fields:
        raise ValueError("JD analysis is missing required fields: " + ", ".join(missing_fields))

    required_skills = jd_analysis["required_skills"]
    preferred_skills = jd_analysis["preferred_skills"]

    if not isinstance(required_skills, list):
        raise ValueError("required_skills must be a list.")
    if not isinstance(preferred_skills, list):
        raise ValueError("preferred_skills must be a list.")

    matching_required_skills = _find_matching_items(resume_text, required_skills)
    missing_required_skills = [
        s for s in required_skills if s not in matching_required_skills
    ]
    preferred_skills_matched = _find_matching_items(resume_text, preferred_skills)

    try:
        prompt = RESUME_JOB_MATCH_PROMPT.format(
            resume_text=resume_text,
            jd_analysis=json.dumps(jd_analysis, indent=4, ensure_ascii=False),
        )
    except KeyError as error:
        raise RuntimeError(
            f"Resume-job match prompt contains an unescaped formatting brace: {error}"
        ) from error
    except Exception as error:
        raise RuntimeError(f"Unable to build resume-job match prompt: {error}") from error

    try:
        response = _call_groq_match(prompt, use_json_mode=True)
    except Exception as error:
        error_text = str(error)
        if "json_validate_failed" in error_text:
            try:
                response = _call_groq_match(prompt, use_json_mode=False)
            except Exception as fallback_error:
                raise RuntimeError(
                    f"Unable to communicate with Groq: {fallback_error}"
                ) from fallback_error
        elif "429" in error_text or "rate limit" in error_text.lower():
            raise RuntimeError(
                "Resume-JD matching could not run because the Groq model rate/token limit was reached."
            ) from error
        else:
            raise RuntimeError(f"Unable to communicate with Groq: {error}") from error

    try:
        raw_response = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError) as error:
        raise RuntimeError("Groq returned an unexpected match response format.") from error

    if raw_response is None or not raw_response.strip():
        raise ValueError("Groq returned an empty match response.")

    ai_result = _parse_json_response(raw_response.strip())
    _validate_ai_result(ai_result)

    required_count = len(required_skills)
    preferred_count = len(preferred_skills)

    required_match_ratio = (
        len(matching_required_skills) / required_count if required_count > 0 else 0
    )
    preferred_match_ratio = (
        len(preferred_skills_matched) / preferred_count if preferred_count > 0 else 0
    )

    match_score = round(required_match_ratio * 80 + preferred_match_ratio * 20)

    skill_gaps = list(missing_required_skills)
    for skill in preferred_skills:
        if skill not in preferred_skills_matched and skill not in skill_gaps:
            skill_gaps.append(skill)

    for gap in ai_result["skill_gaps"]:
        if gap not in skill_gaps:
            skill_gaps.append(gap)

    return {
        "match_score": match_score,
        "matching_skills": matching_required_skills,
        "missing_required_skills": missing_required_skills,
        "preferred_skills_matched": preferred_skills_matched,
        "relevant_projects": ai_result["relevant_projects"],
        "skill_gaps": skill_gaps,
        "match_explanation": ai_result["match_explanation"],
    }
