"""
Interview Preparation.

Groq API and model configuration are centralized in utils.llm_config.
"""

import json
import re

from utils.llm_config import groq_client, MODEL_NAME
from utils.security import UNTRUSTED_INPUT_RULES
from utils.prompts import INTERVIEW_PREP_PROMPT


def clean_ai_response(raw_response):
    """Remove Markdown code fences and extract outermost JSON object."""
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


def repair_interview_json(raw_response):
    """Repair missing commas between adjacent JSON strings."""
    if not raw_response:
        return ""

    array_fields = [
        "technical_questions",
        "project_questions",
        "hr_questions",
        "skill_gap_questions",
        "interview_tips",
    ]
    repaired = raw_response
    for field in array_fields:
        pattern = rf'("{field}"\s*:\s*\[)(.*?)(\])'

        def repair_array(match):
            content = re.sub(r'(")\s*\n\s*(?=")', r'\1,\n', match.group(2))
            return match.group(1) + content + match.group(3)

        repaired = re.sub(pattern, repair_array, repaired, flags=re.DOTALL)

    return re.sub(r'(")\s*\n\s*(?=")', r'\1,\n', repaired)


def parse_interview_json(raw_response):
    """Parse the Groq interview preparation response with comma repair fallback."""
    cleaned_response = clean_ai_response(raw_response)
    if not cleaned_response:
        raise ValueError("Interview AI returned an empty response.")

    try:
        return json.loads(cleaned_response)
    except json.JSONDecodeError:
        repaired_response = repair_interview_json(cleaned_response)
        try:
            return json.loads(repaired_response)
        except json.JSONDecodeError as repair_error:
            raise ValueError(
                f"AI returned invalid interview JSON and repair failed: {repair_error}"
            ) from repair_error


def validate_interview_result(interview_result):
    """Validate the structure of the interview preparation result."""
    required_fields = [
        "role",
        "technical_questions",
        "project_questions",
        "hr_questions",
        "skill_gap_questions",
        "interview_tips",
    ]

    if not isinstance(interview_result, dict):
        raise ValueError("Interview AI response must be a JSON object.")

    missing = [f for f in required_fields if f not in interview_result]
    if missing:
        raise ValueError("Interview response missing required fields: " + ", ".join(missing))

    unexpected = [f for f in interview_result if f not in required_fields]
    if unexpected:
        raise ValueError("Interview response contains unexpected fields: " + ", ".join(unexpected))

    if not isinstance(interview_result["role"], str) or not interview_result["role"].strip():
        raise ValueError("role must be a non-empty string.")

    for field in [
        "technical_questions",
        "project_questions",
        "hr_questions",
        "skill_gap_questions",
        "interview_tips",
    ]:
        value = interview_result[field]
        if not isinstance(value, list):
            raise ValueError(f"{field} must be a list.")
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"Every item in {field} must be non-empty text.")

    return True


def normalize_interview_result(interview_result):
    """Normalize generated interview preparation fields."""
    interview_result["role"] = interview_result["role"].strip()
    for field in [
        "technical_questions",
        "project_questions",
        "hr_questions",
        "skill_gap_questions",
        "interview_tips",
    ]:
        interview_result[field] = [
            item.strip() for item in interview_result[field] if item.strip()
        ]
    return interview_result


def _call_groq_interview_prep(prompt, use_json_mode=True):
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


def generate_interview_prep(resume_text, jd_analysis, match_result):
    """Generate personalized interview preparation."""
    if not isinstance(resume_text, str) or not resume_text.strip():
        raise ValueError("Resume text cannot be empty.")
    if not isinstance(jd_analysis, dict):
        raise ValueError("JD analysis must be a dictionary.")
    if not isinstance(match_result, dict):
        raise ValueError("Match result must be a dictionary.")

    jd_analysis_json = json.dumps(jd_analysis, indent=4, ensure_ascii=False)
    match_result_json = json.dumps(match_result, indent=4, ensure_ascii=False)

    prompt = (
        INTERVIEW_PREP_PROMPT.replace("{resume_text}", resume_text)
        .replace("{jd_analysis}", jd_analysis_json)
        .replace("{match_result}", match_result_json)
    )

    try:
        response = _call_groq_interview_prep(prompt, use_json_mode=True)
    except Exception as error:
        error_text = str(error)
        if "json_validate_failed" in error_text:
            try:
                response = _call_groq_interview_prep(prompt, use_json_mode=False)
            except Exception as fallback_error:
                raise RuntimeError(
                    f"Unable to communicate with Groq: {fallback_error}"
                ) from fallback_error
        elif "429" in error_text or "rate limit" in error_text.lower():
            raise RuntimeError(
                "Interview preparation could not run because the Groq rate/token limit was reached."
            ) from error
        else:
            raise RuntimeError(f"Unable to communicate with Groq: {error}") from error

    try:
        raw_response = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError) as error:
        raise RuntimeError("Groq returned an unexpected interview response format.") from error

    if raw_response is None or not raw_response.strip():
        raise ValueError("Interview AI returned an empty response.")

    interview_result = parse_interview_json(raw_response.strip())
    validate_interview_result(interview_result)
    interview_result = normalize_interview_result(interview_result)
    validate_interview_result(interview_result)

    return interview_result
