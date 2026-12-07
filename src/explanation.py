"""Human-readable prediction explanations for the help desk priority classifier.

This module intentionally stays separate from model loading and prediction.
It formats transparent summaries from a predicted priority label and the raw
ticket inputs without inventing missing fields or claiming exact internal
model feature attributions.
"""

from __future__ import annotations

from typing import Any

try:
    from src.preprocessing import (
        _KEYWORD_PATTERN,
        clean_text,
        count_urgency_keywords,
    )
except ImportError:  # pragma: no cover - fallback when src/ is on sys.path directly
    from preprocessing import (
        _KEYWORD_PATTERN,
        clean_text,
        count_urgency_keywords,
    )


VALID_PRIORITIES = {
    "urgent": "Urgent",
    "high": "High",
    "normal": "Normal",
}

ATTRIBUTION_DISCLAIMER = (
    "Note: This explanation summarizes the observed ticket inputs alongside the "
    "predicted priority and is not an exact internal model feature attribution."
)


def _clean_optional_label(value: Any) -> str | None:
    """Return a trimmed string for non-empty values, or None when missing."""
    if value is None:
        return None
    try:
        # Handle pandas/numpy NaN without requiring pandas as a hard runtime dependency.
        if value != value:  # noqa: PLR0124
            return None
    except Exception:
        pass
    text = str(value).strip()
    return text if text else None


def normalize_priority(predicted_priority: Any) -> str:
    """Normalize a predicted priority string to Urgent, High, or Normal."""
    cleaned = _clean_optional_label(predicted_priority)
    if cleaned is None:
        raise ValueError("predicted_priority must not be empty or null.")
    normalized = VALID_PRIORITIES.get(cleaned.lower())
    if normalized is None:
        raise ValueError(
            f"Unsupported predicted_priority {predicted_priority!r}. "
            "Expected one of: Urgent, High, Normal."
        )
    return normalized


def extract_matched_urgency_keywords(ticket_description: Any) -> list[str]:
    """Return unique urgency keywords/phrases found in ``ticket_description``."""
    cleaned = clean_text(ticket_description)
    if not cleaned:
        return []

    seen: set[str] = set()
    ordered_matches: list[str] = []
    for match in _KEYWORD_PATTERN.finditer(cleaned):
        # Collapse any extra internal spaces so multi-word phrases stay consistent.
        term = " ".join(match.group(0).lower().split())
        if term not in seen:
            seen.add(term)
            ordered_matches.append(term)
    return ordered_matches


def is_urgent_prediction(predicted_priority: Any) -> bool:
    """Return True when the normalized predicted priority is Urgent."""
    return normalize_priority(predicted_priority) == "Urgent"


def get_urgent_warning(
    predicted_priority: Any,
    ticket_type: Any = None,
    support_queue: Any = None,
    urgency_keyword_count: int | None = None,
    ticket_description: Any = None,
) -> str | None:
    """Return a warning banner message for Urgent predictions, or None otherwise."""
    if not is_urgent_prediction(predicted_priority):
        return None

    clean_type = _clean_optional_label(ticket_type)
    clean_queue = _clean_optional_label(support_queue)
    matched_keywords = extract_matched_urgency_keywords(ticket_description)
    resolved_count = _resolve_keyword_count(urgency_keyword_count, ticket_description)

    parts = [
        "Urgent Priority Alert: This ticket was classified as Urgent and should be prioritized for immediate triage."
    ]
    if clean_queue is not None:
        parts.append(f"Target support queue: {clean_queue}.")
    if clean_type is not None:
        parts.append(f"Ticket type: {clean_type}.")
    if matched_keywords:
        quoted = ", ".join(f"'{kw}'" for kw in matched_keywords)
        parts.append(
            f"Urgency indicators detected ({resolved_count} occurrence(s)): {quoted}."
        )
    elif resolved_count > 0:
        parts.append(f"Urgency keyword count provided: {resolved_count}.")

    return " ".join(parts)


def _resolve_keyword_count(
    urgency_keyword_count: int | None,
    ticket_description: Any,
) -> int:
    """Resolve a non-negative keyword count from explicit input or ticket text."""
    if urgency_keyword_count is not None:
        try:
            if urgency_keyword_count != urgency_keyword_count:  # noqa: PLR0124
                return count_urgency_keywords(clean_text(ticket_description))
        except Exception:
            pass
        count = int(urgency_keyword_count)
        if count < 0:
            raise ValueError("urgency_keyword_count cannot be negative.")
        return count
    return count_urgency_keywords(clean_text(ticket_description))


def generate_prediction_explanation(
    predicted_priority: Any,
    urgency_keyword_count: int | None = None,
    ticket_description: Any = None,
    ticket_type: Any = None,
    support_queue: Any = None,
) -> str:
    """Build a human-readable explanation tailored to the actual ticket inputs."""
    priority = normalize_priority(predicted_priority)
    clean_type = _clean_optional_label(ticket_type)
    clean_queue = _clean_optional_label(support_queue)
    cleaned_desc = clean_text(ticket_description)
    desc_word_count = len(cleaned_desc.split()) if cleaned_desc else 0

    matched_keywords = extract_matched_urgency_keywords(ticket_description)
    keyword_count = _resolve_keyword_count(urgency_keyword_count, ticket_description)

    sentences: list[str] = []

    if priority == "Urgent":
        if matched_keywords:
            quoted = ", ".join(f"'{kw}'" for kw in matched_keywords)
            sentences.append(
                f"The model classified this ticket as Urgent. "
                f"The description contains {keyword_count} urgency-related indicator(s) "
                f"({quoted}), suggesting that immediate attention may be required."
            )
        elif keyword_count > 0:
            sentences.append(
                f"The model classified this ticket as Urgent. "
                f"An urgency keyword count of {keyword_count} was recorded, "
                "suggesting that immediate attention may be required."
            )
        else:
            sentences.append(
                "The model classified this ticket as Urgent. "
                "No configured urgency keywords were matched in the description, so this "
                "classification reflects the overall ticket wording and metadata provided; "
                "immediate review may still be required."
            )
    elif priority == "High":
        team_phrase = (
            f"the {clean_queue} support team"
            if clean_queue is not None
            else "the relevant support team"
        )
        sentences.append(
            f"The model classified this ticket as High. "
            f"The issue should be reviewed soon by {team_phrase}."
        )
        if matched_keywords:
            quoted = ", ".join(f"'{kw}'" for kw in matched_keywords)
            sentences.append(
                f"The description includes {keyword_count} urgency-related keyword "
                f"occurrence(s) ({quoted})."
            )
        elif keyword_count > 0:
            sentences.append(
                f"The ticket input includes an urgency keyword count of {keyword_count}."
            )
    else:  # Normal
        queue_phrase = (
            f"the regular {clean_queue} queue"
            if clean_queue is not None
            else "the regular support queue"
        )
        sentences.append(
            f"The model classified this ticket as Normal. "
            f"It can be handled through {queue_phrase}."
        )
        if matched_keywords:
            quoted = ", ".join(f"'{kw}'" for kw in matched_keywords)
            sentences.append(
                f"Although {keyword_count} urgency-related keyword occurrence(s) "
                f"({quoted}) appear in the text, the overall pattern matches Normal priority."
            )

    # Summarize only the input metadata actually supplied, without fabricating gaps.
    observed_details: list[str] = []
    if clean_type is not None:
        observed_details.append(f"Ticket type: {clean_type}")
    else:
        observed_details.append("Ticket type: not provided")

    if clean_queue is not None:
        observed_details.append(f"Support queue: {clean_queue}")
    else:
        observed_details.append("Support queue: not provided")

    if desc_word_count > 0:
        observed_details.append(f"Description provided ({desc_word_count} cleaned words)")
    else:
        observed_details.append("Ticket description: not provided")

    observed_details.append(f"Urgency keyword count: {keyword_count}")

    sentences.append("Observed inputs — " + "; ".join(observed_details) + ".")
    sentences.append(ATTRIBUTION_DISCLAIMER)
    return " ".join(sentences)


def build_explanation_bundle(
    predicted_priority: Any,
    urgency_keyword_count: int | None = None,
    ticket_description: Any = None,
    ticket_type: Any = None,
    support_queue: Any = None,
) -> dict[str, Any]:
    """Return structured explanation data for Streamlit UI rendering."""
    priority = normalize_priority(predicted_priority)
    clean_type = _clean_optional_label(ticket_type)
    clean_queue = _clean_optional_label(support_queue)
    cleaned_desc = clean_text(ticket_description)
    matched_keywords = extract_matched_urgency_keywords(ticket_description)
    keyword_count = _resolve_keyword_count(urgency_keyword_count, ticket_description)
    urgent = priority == "Urgent"

    explanation_text = generate_prediction_explanation(
        predicted_priority=priority,
        urgency_keyword_count=keyword_count,
        ticket_description=ticket_description,
        ticket_type=clean_type,
        support_queue=clean_queue,
    )
    urgent_warning = get_urgent_warning(
        predicted_priority=priority,
        ticket_type=clean_type,
        support_queue=clean_queue,
        urgency_keyword_count=keyword_count,
        ticket_description=ticket_description,
    )

    return {
        "predicted_priority": priority,
        "explanation": explanation_text,
        "is_urgent": urgent,
        "urgent_warning": urgent_warning,
        "matched_urgency_keywords": matched_keywords,
        "urgency_keyword_count": keyword_count,
        "ticket_type": clean_type,
        "support_queue": clean_queue,
        "description_word_count": len(cleaned_desc.split()) if cleaned_desc else 0,
        "attribution_disclaimer": ATTRIBUTION_DISCLAIMER,
    }
