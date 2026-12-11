"""
Job Description Analyzer.

Groq API/model configuration is centralized in:
    utils/llm_config.py
"""

import json
import re

from utils.llm_config import groq_client, GENERAL_MODEL_NAME
from utils.security import UNTRUSTED_INPUT_RULES
from utils.prompts import JOB_DESCRIPTION_ANALYSIS_PROMPT


def _clean_json_response(raw_response):
    """Remove Markdown code fences and surrounding prose from the Groq response."""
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

    # Extract outermost JSON object if any extra text surrounds it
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
    """Parse the Groq response as a JSON object."""
    cleaned_response = _clean_json_response(raw_response)

    if not cleaned_response:
        raise ValueError("Groq returned an empty JSON response.")

    try:
        analysis = json.loads(cleaned_response)
    except json.JSONDecodeError:
        repaired_response = _repair_json_response(cleaned_response)
        try:
            analysis = json.loads(repaired_response)
        except json.JSONDecodeError as error:
            raise ValueError(f"Groq returned invalid JD JSON: {error}") from error

    if not isinstance(analysis, dict):
        raise ValueError("Groq JD response must be a JSON object.")

    return analysis


def _validate_job_analysis(analysis):
    """Validate the structure and data types of the JD analysis."""
    required_fields = [
        "job_title",
        "company",
        "required_skills",
        "preferred_skills",
        "responsibilities",
        "qualifications",
        "experience_required",
        "keywords",
    ]

    missing_fields = [field for field in required_fields if field not in analysis]
    if missing_fields:
        raise ValueError(
            "JD response missing required fields: " + ", ".join(missing_fields)
        )

    unexpected_fields = [field for field in analysis if field not in required_fields]
    if unexpected_fields:
        raise ValueError(
            "JD response contains unexpected fields: " + ", ".join(unexpected_fields)
        )

    for field in ["job_title", "company", "experience_required"]:
        if not isinstance(analysis[field], str):
            raise ValueError(f"{field} must be a string.")

    list_fields = [
        "required_skills",
        "preferred_skills",
        "responsibilities",
        "qualifications",
        "keywords",
    ]
    for field in list_fields:
        if not isinstance(analysis[field], list):
            raise ValueError(f"{field} must be a list.")
        for item in analysis[field]:
            if not isinstance(item, str):
                raise ValueError(f"Every item in {field} must be a string.")

    return True


def _call_groq_jd(prompt, use_json_mode=True):
    """Call Groq chat completions with optional JSON mode."""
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
        "model": GENERAL_MODEL_NAME,
        "messages": messages,
        "temperature": 0,
        "max_tokens": 4096,
    }

    if use_json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    return groq_client.chat.completions.create(**kwargs)


def analyze_job_description(job_description):
    """Analyze a job description using the configured general AI model."""
    if not job_description or not job_description.strip():
        raise ValueError("Job description cannot be empty.")

    try:
        prompt = JOB_DESCRIPTION_ANALYSIS_PROMPT.format(
            job_description=job_description
        )
    except KeyError as error:
        raise RuntimeError(
            f"Job description prompt contains an unescaped formatting brace: {error}"
        ) from error
    except Exception as error:
        raise RuntimeError(f"Unable to build job description prompt: {error}") from error

    try:
        response = _call_groq_jd(prompt, use_json_mode=True)
    except Exception as error:
        if "json_validate_failed" in str(error):
            try:
                response = _call_groq_jd(prompt, use_json_mode=False)
            except Exception as fallback_error:
                raise RuntimeError(
                    f"Unable to communicate with Groq: {fallback_error}"
                ) from fallback_error
        else:
            raise RuntimeError(f"Unable to communicate with Groq: {error}") from error

    try:
        raw_response = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError) as error:
        raise RuntimeError("Groq returned an unexpected response format.") from error

    if raw_response is None or not raw_response.strip():
        raise ValueError("Groq returned an empty JD response.")

    analysis = _parse_json_response(raw_response.strip())
    _validate_job_analysis(analysis)
    return analysis
