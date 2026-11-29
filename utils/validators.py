# ============================================================
# RESUME ANALYSIS VALIDATOR
# ============================================================

REQUIRED_FIELDS = [
    "score_breakdown",
    "summary",
    "skills",
    "strengths",
    "weaknesses",
    "projects",
    "experience",
    "suggestions",
]

SCORE_LIMITS = {
    "content_structure": 20,
    "technical_skills": 20,
    "projects": 20,
    "experience": 15,
    "achievements": 10,
    "readability": 10,
    "links_contact": 5,
}

TOTAL_SCORE = sum(SCORE_LIMITS.values())


def validate_analysis(analysis):
    """
    Validate the structure and basic content of an AI-generated resume analysis.
    """
    errors = []

    if not isinstance(analysis, dict):
        return False, ["AI response is not a dictionary."]

    for field in REQUIRED_FIELDS:
        if field not in analysis:
            errors.append(f"Missing required field: {field}")

    if errors:
        return False, errors

    unexpected_fields = [
        field for field in analysis if field not in REQUIRED_FIELDS
    ]
    if unexpected_fields:
        errors.append("Unexpected top-level fields: " + ", ".join(unexpected_fields))

    # Validate score breakdown
    score_breakdown = analysis["score_breakdown"]
    if not isinstance(score_breakdown, dict):
        errors.append("score_breakdown must be a dictionary.")
    else:
        for category, maximum in SCORE_LIMITS.items():
            if category not in score_breakdown:
                errors.append(f"Missing score category: {category}")
                continue

            score = score_breakdown[category]
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                errors.append(f"{category} score must be a number.")
                continue

            if score < 0:
                errors.append(f"{category} score cannot be negative.")
            if score > maximum:
                errors.append(f"{category} score cannot exceed {maximum}.")

        unexpected_categories = [
            category for category in score_breakdown if category not in SCORE_LIMITS
        ]
        if unexpected_categories:
            errors.append(
                "Unexpected score categories: " + ", ".join(unexpected_categories)
            )

        if all(
            category in score_breakdown
            and isinstance(score_breakdown[category], (int, float))
            and not isinstance(score_breakdown[category], bool)
            for category in SCORE_LIMITS
        ):
            calculated_total = sum(
                score_breakdown[category] for category in SCORE_LIMITS
            )
            if calculated_total < 0:
                errors.append("Total resume score cannot be negative.")
            if calculated_total > TOTAL_SCORE:
                errors.append(f"Total resume score cannot exceed {TOTAL_SCORE}.")

    # Validate text fields
    for field in ["summary", "experience"]:
        if not isinstance(analysis[field], str):
            errors.append(f"{field} must be a string.")
        elif not analysis[field].strip() and field != "experience":
            errors.append(f"{field} cannot be empty.")

    # Validate strict string-only list fields (projects validated separately below)
    string_list_fields = [
        "skills",
        "strengths",
        "weaknesses",
        "suggestions",
    ]
    for field in string_list_fields:
        if not isinstance(analysis[field], list):
            errors.append(f"{field} must be a list.")
            continue

        for item in analysis[field]:
            if not isinstance(item, str):
                errors.append(f"Every item in {field} must be text.")
                break
            if not item.strip():
                errors.append(f"{field} contains an empty item.")
                break

    # Validate projects (accepts strings or structured dicts)
    projects = analysis["projects"]
    if not isinstance(projects, list):
        errors.append("projects must be a list.")
    else:
        for index, project in enumerate(projects):
            if isinstance(project, dict):
                for req in ["name", "description"]:
                    if req not in project:
                        errors.append(f"Project {index + 1} is missing field: {req}")
                    elif not isinstance(project[req], str):
                        errors.append(f"Project {index + 1} {req} must be a string.")
            elif isinstance(project, str):
                if not project.strip():
                    errors.append(f"Project {index + 1} cannot be empty.")
            else:
                errors.append(f"Project {index + 1} must be a string or object.")

    if errors:
        return False, errors

    return True, []