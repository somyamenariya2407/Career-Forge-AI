# ============================================================
# CAREER COACH RESPONSE VALIDATOR
# ============================================================

CAREER_SCORE_LIMITS = {
    "technical_foundation": 25,
    "project_strength": 20,
    "job_alignment": 25,
    "interview_readiness": 15,
    "experience_readiness": 15,
}

REQUIRED_FIELDS = [
    "career_readiness",
    "current_strengths",
    "skill_gaps",
    "learning_roadmap",
    "recommended_projects",
    "recommended_roles",
    "interview_guidance",
    "career_summary",
]


def _validate_string(value, field_name, errors, allow_empty=False):
    if not isinstance(value, str):
        errors.append(f"{field_name} must be a string.")
        return
    if not allow_empty and not value.strip():
        errors.append(f"{field_name} cannot be empty.")


def _validate_string_list(value, field_name, errors):
    if not isinstance(value, list):
        errors.append(f"{field_name} must be a list.")
        return
    for index, item in enumerate(value):
        if not isinstance(item, str):
            errors.append(f"{field_name}[{index}] must be a string.")
        elif not item.strip():
            errors.append(f"{field_name}[{index}] cannot be empty.")


def _validate_career_readiness(career_readiness, errors):
    if not isinstance(career_readiness, dict):
        errors.append("career_readiness must be a dictionary.")
        return

    required_fields = [
        "score",
        "technical_foundation",
        "project_strength",
        "job_alignment",
        "interview_readiness",
        "experience_readiness",
        "summary",
    ]
    for field in required_fields:
        if field not in career_readiness:
            errors.append("career_readiness missing field: " + field)

    if errors:
        return

    component_scores = []
    for field, maximum in CAREER_SCORE_LIMITS.items():
        score = career_readiness[field]
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            errors.append(f"career_readiness.{field} must be numeric.")
            continue
        if score < 0:
            errors.append(f"career_readiness.{field} cannot be negative.")
        if score > maximum:
            errors.append(f"career_readiness.{field} cannot exceed {maximum}.")
        component_scores.append(score)

    overall_score = career_readiness["score"]
    if isinstance(overall_score, bool) or not isinstance(overall_score, (int, float)):
        errors.append("career_readiness.score must be numeric.")
    elif overall_score < 0:
        errors.append("career_readiness.score cannot be negative.")
    elif overall_score > 100:
        errors.append("career_readiness.score cannot exceed 100.")

    if len(component_scores) == len(CAREER_SCORE_LIMITS) and isinstance(overall_score, (int, float)):
        calculated_score = round(sum(component_scores), 2)
        if abs(round(overall_score, 2) - calculated_score) > 0.01:
            errors.append("career_readiness.score must equal the sum of all component scores.")

    _validate_string(career_readiness["summary"], "career_readiness.summary", errors)


def _validate_skill_gaps(skill_gaps, errors):
    if not isinstance(skill_gaps, list):
        errors.append("skill_gaps must be a list.")
        return
    valid_priorities = {"high", "medium", "low"}
    for index, item in enumerate(skill_gaps):
        prefix = f"skill_gaps[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{prefix} must be a dictionary.")
            continue
        required = ["skill", "importance", "reason"]
        for field in required:
            if field not in item:
                errors.append(f"{prefix} missing field: {field}")
        if not all(field in item for field in required):
            continue
        _validate_string(item["skill"], f"{prefix}.skill", errors)
        _validate_string(item["importance"], f"{prefix}.importance", errors)
        _validate_string(item["reason"], f"{prefix}.reason", errors)
        if isinstance(item["importance"], str) and item["importance"].lower() not in valid_priorities:
            errors.append(f"{prefix}.importance must be 'high', 'medium', or 'low'.")


def _validate_learning_roadmap(roadmap, errors):
    if not isinstance(roadmap, list):
        errors.append("learning_roadmap must be a list.")
        return
    for index, item in enumerate(roadmap):
        prefix = f"learning_roadmap[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{prefix} must be a dictionary.")
            continue
        required = ["phase", "objective", "skills", "practical_action"]
        for field in required:
            if field not in item:
                errors.append(f"{prefix} missing field: {field}")
        if not all(field in item for field in required):
            continue
        _validate_string(item["phase"], f"{prefix}.phase", errors)
        _validate_string(item["objective"], f"{prefix}.objective", errors)
        _validate_string_list(item["skills"], f"{prefix}.skills", errors)
        _validate_string(item["practical_action"], f"{prefix}.practical_action", errors)


def _validate_recommended_projects(projects, errors):
    if not isinstance(projects, list):
        errors.append("recommended_projects must be a list.")
        return
    for index, item in enumerate(projects):
        prefix = f"recommended_projects[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{prefix} must be a dictionary.")
            continue
        required = ["project", "reason", "skills_developed"]
        for field in required:
            if field not in item:
                errors.append(f"{prefix} missing field: {field}")
        if not all(field in item for field in required):
            continue
        _validate_string(item["project"], f"{prefix}.project", errors)
        _validate_string(item["reason"], f"{prefix}.reason", errors)
        _validate_string_list(item["skills_developed"], f"{prefix}.skills_developed", errors)


def _validate_recommended_roles(roles, errors):
    if not isinstance(roles, list):
        errors.append("recommended_roles must be a list.")
        return
    for index, item in enumerate(roles):
        prefix = f"recommended_roles[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{prefix} must be a dictionary.")
            continue
        required = ["role", "reason"]
        for field in required:
            if field not in item:
                errors.append(f"{prefix} missing field: {field}")
        if not all(field in item for field in required):
            continue
        _validate_string(item["role"], f"{prefix}.role", errors)
        _validate_string(item["reason"], f"{prefix}.reason", errors)


def _validate_interview_guidance(guidance, errors):
    if not isinstance(guidance, dict):
        errors.append("interview_guidance must be a dictionary.")
        return
    for field in ["strengths", "improvement_areas", "recommendations"]:
        if field not in guidance:
            errors.append("interview_guidance missing field: " + field)
        else:
            _validate_string_list(guidance[field], f"interview_guidance.{field}", errors)


def validate_career_coach_result(result):
    errors = []
    if not isinstance(result, dict):
        return False, ["Career Coach response must be a dictionary."]

    for field in REQUIRED_FIELDS:
        if field not in result:
            errors.append("Missing required field: " + field)
    if errors:
        return False, errors

    _validate_career_readiness(result["career_readiness"], errors)
    _validate_string_list(result["current_strengths"], "current_strengths", errors)
    _validate_skill_gaps(result["skill_gaps"], errors)
    _validate_learning_roadmap(result["learning_roadmap"], errors)
    _validate_recommended_projects(result["recommended_projects"], errors)
    _validate_recommended_roles(result["recommended_roles"], errors)
    _validate_interview_guidance(result["interview_guidance"], errors)
    _validate_string(result["career_summary"], "career_summary", errors)

    return (len(errors) == 0), errors