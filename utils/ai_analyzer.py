"""
Resume AI Analyzer.

Groq API/model configuration is centralized in:
    utils/llm_config.py

This module handles structured resume analysis, JSON parsing,
validation, and Python-side score calculation.
"""

import json
import re

from utils.llm_config import groq_client, GENERAL_MODEL_NAME
from utils.security import UNTRUSTED_INPUT_RULES
from utils.prompts import RESUME_ANALYSIS_PROMPT
from utils.validators import validate_analysis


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


def _parse_json_response(raw_response):
    """Parse Groq response as a JSON object with automatic comma repair fallback."""
    cleaned_response = _clean_json_response(raw_response)

    if not cleaned_response:
        raise ValueError("Groq returned an empty JSON response.")

    try:
        parsed_response = json.loads(cleaned_response)
    except json.JSONDecodeError:
        repaired_response = _repair_json_response(cleaned_response)
        try:
            parsed_response = json.loads(repaired_response)
        except json.JSONDecodeError as error:
            raise ValueError(f"Groq returned invalid JSON: {error}") from error

    if not isinstance(parsed_response, dict):
        raise ValueError("Groq JSON response must be an object.")

    return parsed_response


def _call_groq_resume(prompt, use_json_mode=True):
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
        "model": GENERAL_MODEL_NAME,
        "messages": messages,
        "temperature": 0,
        "max_tokens": 4096,
    }

    if use_json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    return groq_client.chat.completions.create(**kwargs)


def analyze_resume(resume_text):
    """
    Analyze a resume using Groq and return a validated analysis dict
    including Python-calculated resume_score.
    """
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is empty.")

    try:
        prompt = RESUME_ANALYSIS_PROMPT.format(resume_text=resume_text)
    except KeyError as error:
        raise RuntimeError(
            f"Resume analysis prompt contains an unescaped formatting brace: {error}"
        ) from error
    except Exception as error:
        raise RuntimeError(f"Unable to build resume analysis prompt: {error}") from error

    try:
        response = _call_groq_resume(prompt, use_json_mode=True)
    except Exception as error:
        if "json_validate_failed" in str(error):
            try:
                response = _call_groq_resume(prompt, use_json_mode=False)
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
        raise ValueError("Groq returned an empty response.")

    analysis = _parse_json_response(raw_response.strip())

    is_valid, errors = validate_analysis(analysis)
    if not is_valid:
        raise ValueError("AI response failed validation: " + "; ".join(errors))

    score_breakdown = analysis["score_breakdown"]
    total_score = sum(score_breakdown.values())

    if total_score < 0 or total_score > 100:
        raise ValueError("Calculated resume score is outside the valid 0-100 range.")

    analysis["resume_score"] = total_score
    return analysis
