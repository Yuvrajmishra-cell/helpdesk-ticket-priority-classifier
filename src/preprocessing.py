"""Clean support tickets and build reusable, leakage-safe model features.

Training usage from the project directory:
    python src/preprocessing.py

For a Streamlit prediction, call ``prepare_prediction_features`` with one
ticket's subject, body, type, and queue. It returns the same input columns as
the training data, without a target label.
"""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

import pandas as pd


# Paths are relative to the project, so this file can be run from any directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "dataset" / "processed" / "english_tickets.csv"
OUTPUT_PATH = PROJECT_ROOT / "dataset" / "processed" / "cleaned_tickets.csv"

# These are the only columns that should be passed to the initial model.
# ``priority`` is kept separately as the target label, not as a feature.
MODEL_FEATURE_COLUMNS = [
    "ticket_text",
    "type",
    "queue",
    "urgency_keyword_count",
]
TARGET_COLUMN = "priority"

# Match whole words and phrases. Longer phrases are checked first so each
# occurrence is counted once; matching is case-insensitive.
URGENCY_KEYWORDS = (
    "security breach",
    "data breach",
    "urgent",
    "critical",
    "emergency",
    "outage",
    "down",
    "failure",
    "blocked",
    "unavailable",
    "crash",
)
_KEYWORD_PATTERN = re.compile(
    r"\b(?:"
    + "|".join(
        r"\s+".join(re.escape(word) for word in term.split())
        for term in URGENCY_KEYWORDS
    )
    + r")\b",
    flags=re.IGNORECASE,
)
_HTML_TAG_PATTERN = re.compile(r"<[^>]*>")
_URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
_ESCAPED_WHITESPACE_PATTERN = re.compile(r"\\[nrt]", flags=re.IGNORECASE)
_NON_WORD_PATTERN = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(value: Any) -> str:
    """Return normalized text; null, NaN, and non-string values are safe."""
    if value is None or pd.isna(value):
        return ""

    # Decode common HTML entities before stripping markup and links.
    text = html.unescape(str(value))
    # Some CSV text stores newline/tab characters as the two characters "\\n".
    # Replace those escape sequences before punctuation cleanup so stray "n"s
    # do not remain in the ticket text.
    text = _ESCAPED_WHITESPACE_PATTERN.sub(" ", text)
    text = _HTML_TAG_PATTERN.sub(" ", text)
    text = _URL_PATTERN.sub(" ", text)
    text = text.lower()

    # Keep letters, digits, and whitespace; turn punctuation into word breaks.
    text = _NON_WORD_PATTERN.sub(" ", text)
    return _WHITESPACE_PATTERN.sub(" ", text).strip()


def combine_ticket_text(subject: Any, body: Any) -> str:
    """Clean and combine a ticket's subject and body into ``ticket_text``."""
    subject_text = clean_text(subject)
    body_text = clean_text(body)
    # Joining with a space keeps the end of the subject separate from the body.
    return " ".join(part for part in (subject_text, body_text) if part)


def count_urgency_keywords(ticket_text: Any) -> int:
    """Count occurrences of the configured urgency words and phrases."""
    if ticket_text is None or pd.isna(ticket_text):
        return 0
    return sum(1 for _ in _KEYWORD_PATTERN.finditer(str(ticket_text)))


def prepare_prediction_features(
    subject: Any,
    body: Any,
    ticket_type: Any,
    queue: Any,
) -> pd.DataFrame:
    """Build one prediction row with the same feature columns used for training.

    ``answer``, priority, tags, language, and version are deliberately not
    accepted here, which helps prevent target leakage in Streamlit inference.
    Missing subject/body values become empty text; missing categories stay null.
    """
    ticket_text = combine_ticket_text(subject, body)
    return pd.DataFrame(
        [
            {
                "ticket_text": ticket_text,
                "type": ticket_type,
                "queue": queue,
                "urgency_keyword_count": count_urgency_keywords(ticket_text),
            }
        ],
        columns=MODEL_FEATURE_COLUMNS,
    )


def preprocess_tickets(tickets: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Return model features plus mapped target, and the removed duplicate count.

    Exact duplicate rows are removed before selecting features. Text fields are
    safely filled and cleaned. Only the specified feature columns and the
    remapped target are returned, so answers, tags, version, and raw priority
    labels cannot accidentally enter the initial model.
    """
    required_columns = {"subject", "body", "type", "queue", "priority"}
    missing_columns = sorted(required_columns.difference(tickets.columns))
    if missing_columns:
        raise ValueError(f"Input dataset is missing required columns: {missing_columns}")

    # Remove exact copies only; no records are fabricated or deduplicated by text.
    duplicate_count = int(tickets.duplicated().sum())
    unique_tickets = tickets.drop_duplicates().copy()

    # Fill missing text with an empty string before cleaning; preserve category nulls.
    subject_values = unique_tickets["subject"].where(unique_tickets["subject"].notna(), "")
    body_values = unique_tickets["body"].where(unique_tickets["body"].notna(), "")
    ticket_text = [
        combine_ticket_text(subject, body)
        for subject, body in zip(subject_values, body_values)
    ]

    # Map source labels to the requested model target classes.
    source_priority = unique_tickets["priority"].astype("string").str.strip().str.lower()
    priority_mapping = {"high": "Urgent", "medium": "High", "low": "Normal"}
    unknown_labels = sorted(
        str(label)
        for label in source_priority.dropna().unique()
        if label not in priority_mapping
    )
    if unknown_labels:
        raise ValueError(
            "Unexpected priority labels found: "
            f"{unknown_labels}. Expected only high, medium, and low."
        )
    mapped_priority = source_priority.map(priority_mapping)

    # Construct the output explicitly. Answers, original labels, tags, language,
    # and version are omitted to prevent leakage or use of out-of-scope features.
    processed = pd.DataFrame(index=unique_tickets.index)
    processed["ticket_text"] = ticket_text
    processed["type"] = unique_tickets["type"]
    processed["queue"] = unique_tickets["queue"]
    processed["urgency_keyword_count"] = [
        count_urgency_keywords(text) for text in ticket_text
    ]
    processed[TARGET_COLUMN] = mapped_priority

    # Stable output order makes training and prediction code straightforward.
    processed = processed[MODEL_FEATURE_COLUMNS + [TARGET_COLUMN]].reset_index(drop=True)
    return processed, duplicate_count


def run_preprocessing(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
) -> pd.DataFrame:
    """Load the English subset, preprocess it, save it, and print requested views."""
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input dataset not found: {input_path}\n"
            "Provide dataset/processed/english_tickets.csv before preprocessing."
        )

    # Read only the requested intermediate dataset. The raw Kaggle CSV is untouched.
    english_tickets = pd.read_csv(input_path)
    cleaned_tickets, duplicate_count = preprocess_tickets(english_tickets)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_tickets.to_csv(output_path, index=False)

    print(f"Exact duplicate rows removed: {duplicate_count}")
    print("\nFirst five cleaned records:")
    print(cleaned_tickets.head(5).to_string(index=False))
    print("\nMissing value report:")
    print(cleaned_tickets.isna().sum().to_string())
    print("\nPriority distribution (mapped target):")
    print(cleaned_tickets[TARGET_COLUMN].value_counts(dropna=False).to_string())
    print("\nUrgency keyword count distribution:")
    print(cleaned_tickets["urgency_keyword_count"].value_counts().sort_index().to_string())
    print("\nFinal model feature columns:")
    print(MODEL_FEATURE_COLUMNS)
    print(f"\nSaved cleaned data to: {output_path}")
    return cleaned_tickets


if __name__ == "__main__":
    run_preprocessing()
