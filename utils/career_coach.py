"""
AI Career Coach.

Groq API/model configuration is centralized in utils.llm_config.
"""

import json
import re

from utils.llm_config import groq_client, MODEL_NAME
from utils.security import UNTRUSTED_INPUT_RULES
from utils.prompts import CAREER_COACH_PROMPT
from utils.career_coach_validator import validate_career_coach_result


def _clean_json_response(raw_response):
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


def _repair_json_response(raw_response):
    """Repair missing commas between adjacent JSON strings."""
    if not raw_response:
        return ""
    return re.sub(r'(")\s*\n\s*(?=")', r'\1,\n', raw_response)


def _build_prompt(
    resume_text,
    resume_analysis,
    jd_analysis,
    match_result,
    interview_result,
):
    try:
        return CAREER_COACH_PROMPT.format(
            resume_text=resume_text,
            resume_analysis=json.dumps(resume_analysis, indent=2, ensure_ascii=False),
            jd_analysis=json.dumps(jd_analysis, indent=2, ensure_ascii=False),
            match_result=json.dumps(match_result, indent=2, ensure_ascii=False),
            interview_result=json.dumps(interview_result, indent=2, ensure_ascii=False),
        )
    except KeyError as error:
        raise RuntimeError(
            f"Career Coach prompt contains an unescaped formatting brace: {error}"
        ) from error


def _call_groq_career_coach(prompt, use_json_mode=True):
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


def analyze_career_profile(
    resume_text,
    resume_analysis=None,
    jd_analysis=None,
    match_result=None,
    interview_result=None,
):
    """Generate a personalized AI Career Coach analysis."""
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is required for Career Coach.")

    resume_analysis = resume_analysis or {}
    jd_analysis = jd_analysis or {}
    match_result = match_result or {}
    interview_result = interview_result or {}

    for name, val in [
        ("resume_analysis", resume_analysis),
        ("jd_analysis", jd_analysis),
        ("match_result", match_result),
        ("interview_result", interview_result),
    ]:
        if not isinstance(val, dict):
            raise ValueError(f"{name} must be a dictionary.")

    prompt = _build_prompt(
        resume_text=resume_text,
        resume_analysis=resume_analysis,
        jd_analysis=jd_analysis,
        match_result=match_result,
        interview_result=interview_result,
    )

    try:
        response = _call_groq_career_coach(prompt, use_json_mode=True)
    except Exception as error:
        error_text = str(error)
        if "json_validate_failed" in error_text:
            try:
                response = _call_groq_career_coach(prompt, use_json_mode=False)
            except Exception as fallback_error:
                raise RuntimeError(
                    f"Unable to communicate with Groq for Career Coach: {fallback_error}"
                ) from fallback_error
        elif "429" in error_text or "rate limit" in error_text.lower():
            raise RuntimeError(
                "Career Coach could not run because the Groq model rate/token limit was reached."
            ) from error
        else:
            raise RuntimeError(
                f"Unable to communicate with Groq for Career Coach: {error}"
            ) from error

    try:
        raw_response = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError) as error:
        raise RuntimeError("Groq returned an unexpected Career Coach response format.") from error

    if not raw_response or not raw_response.strip():
        raise ValueError("Groq returned an empty Career Coach response.")

    cleaned_response = _clean_json_response(raw_response)

    try:
        result = json.loads(cleaned_response)
    except json.JSONDecodeError:
        repaired_response = _repair_json_response(cleaned_response)
        try:
            result = json.loads(repaired_response)
        except json.JSONDecodeError as error:
            raise ValueError(f"Groq returned invalid Career Coach JSON: {error}") from error

    is_valid, errors = validate_career_coach_result(result)
    if not is_valid:
        raise ValueError("Career Coach response failed validation: " + "; ".join(errors))

    return result
