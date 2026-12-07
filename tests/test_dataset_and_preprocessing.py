"""Dataset and preprocessing tests using pytest."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    MODEL_FEATURE_COLUMNS,
    clean_text,
    combine_ticket_text,
    count_urgency_keywords,
    prepare_prediction_features,
    preprocess_tickets,
)
from src.train import build_preprocessor


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV_PATH = PROJECT_ROOT / "dataset" / "raw" / "aa_dataset-tickets-multi-lang-5-2-50-version.csv"
ENGLISH_CSV_PATH = PROJECT_ROOT / "dataset" / "processed" / "english_tickets.csv"
CLEANED_CSV_PATH = PROJECT_ROOT / "dataset" / "processed" / "cleaned_tickets.csv"


def test_raw_kaggle_csv_loads() -> None:
    assert RAW_CSV_PATH.is_file(), f"Missing raw dataset: {RAW_CSV_PATH}"
    raw_df = pd.read_csv(RAW_CSV_PATH)
    assert raw_df.shape == (28587, 16)
    for col in ("subject", "body", "answer", "type", "queue", "priority", "language"):
        assert col in raw_df.columns


def test_english_filtering_matches_processed_subset() -> None:
    raw_df = pd.read_csv(RAW_CSV_PATH)
    english_filtered = raw_df.loc[raw_df["language"] == "en"].copy()
    assert len(english_filtered) == 16338
    assert set(english_filtered["language"].unique()) == {"en"}

    assert ENGLISH_CSV_PATH.is_file()
    saved_english = pd.read_csv(ENGLISH_CSV_PATH)
    assert len(saved_english) == len(english_filtered)
    assert set(saved_english["language"].unique()) == {"en"}


def test_priority_mapping_and_invalid_label_rejection() -> None:
    sample = pd.DataFrame(
        {
            "subject": ["S1", "S2", "S3"],
            "body": ["B1", "B2", "B3"],
            "type": ["Incident", "Request", "Problem"],
            "queue": ["IT Support", "Billing and Payments", "Technical Support"],
            "priority": ["high", "medium", "low"],
            "answer": ["secret1", "secret2", "secret3"],
        }
    )
    cleaned, dup_count = preprocess_tickets(sample)
    assert dup_count == 0
    assert cleaned["priority"].tolist() == ["Urgent", "High", "Normal"]
    assert "answer" not in cleaned.columns

    bad_sample = sample.copy()
    bad_sample.loc[0, "priority"] = "blocker"
    with pytest.raises(ValueError, match="Unexpected priority labels"):
        preprocess_tickets(bad_sample)


def test_missing_values_handled_and_no_synthetic_records() -> None:
    english_df = pd.read_csv(ENGLISH_CSV_PATH)
    cleaned_df = pd.read_csv(CLEANED_CSV_PATH)

    expected_unique_rows = len(english_df.drop_duplicates())
    assert len(cleaned_df) == expected_unique_rows == 16338
    assert cleaned_df.isna().sum().sum() == 0
    assert list(cleaned_df.columns) == MODEL_FEATURE_COLUMNS + ["priority"]
    for forbidden in ("answer", "language", "version", "tag_1"):
        assert forbidden not in cleaned_df.columns

    # Missing subject/body in preprocess_tickets must become empty text safely.
    null_df = pd.DataFrame(
        {
            "subject": [None, "Server issue"],
            "body": [np.nan, None],
            "type": ["Incident", None],
            "queue": [None, "IT Support"],
            "priority": ["high", "low"],
        }
    )
    processed, _ = preprocess_tickets(null_df)
    assert len(processed) == 2
    assert processed.loc[0, "ticket_text"] == ""
    assert processed.loc[1, "ticket_text"] == "server issue"


def test_text_cleaning_and_subject_body_combination() -> None:
    raw = "<b>URGENT</b>\\nSee https://status.example.com/123 &amp; fix NOW!!!"
    assert clean_text(raw) == "urgent see fix now"
    assert clean_text(None) == ""
    assert clean_text(np.nan) == ""

    combined = combine_ticket_text("VPN Down!", "<p>Cannot connect\\nplease help</p>")
    assert combined == "vpn down cannot connect please help"


def test_urgency_keyword_count_accuracy_and_boundaries() -> None:
    text = (
        "Security breach and data breach detected! "
        "Urgent outage: server down after crash; downtime is not a match for down."
    )
    # Matches: security breach (1), data breach (1), urgent (1), outage (1),
    # down (2: 'server down' and standalone 'down'), crash (1) => 7 total.
    assert count_urgency_keywords(clean_text(text)) == 7
    assert count_urgency_keywords("Routine password reset inquiry") == 0
    assert count_urgency_keywords(None) == 0


def test_prepare_prediction_features_schema() -> None:
    row = prepare_prediction_features(
        subject="URGENT: Database outage",
        body="Server crash reported.",
        ticket_type="Incident",
        queue="IT Support",
    )
    assert list(row.columns) == MODEL_FEATURE_COLUMNS
    assert row.loc[0, "ticket_text"] == "urgent database outage server crash reported"
    assert row.loc[0, "urgency_keyword_count"] == 3
    assert row.loc[0, "type"] == "Incident"
    assert row.loc[0, "queue"] == "IT Support"


def test_column_transformer_tfidf_encoding_and_unseen_categories() -> None:
    train_df = pd.DataFrame(
        {
            "ticket_text": [
                "server outage urgent failure",
                "billing invoice inquiry",
                "database crash critical error",
                "password reset request",
                "network outage system down",
                "account question general help",
            ],
            "urgency_keyword_count": [3, 0, 2, 0, 2, 0],
            "type": ["Incident", "Request", "Incident", "Request", "Problem", "Request"],
            "queue": [
                "IT Support",
                "Billing and Payments",
                "Technical Support",
                "Customer Service",
                "IT Support",
                "General Inquiry",
            ],
        }
    )

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(train_df)
    assert X_train_t.shape[0] == len(train_df)

    tfidf = preprocessor.named_transformers_["text"].named_steps["tfidf"]
    assert tfidf.stop_words == "english"
    assert tfidf.max_features == 5000
    assert len(tfidf.vocabulary_) > 0

    # Unseen category and missing values must transform cleanly without error.
    unseen_df = pd.DataFrame(
        {
            "ticket_text": [None, "brand new unseen ticket words outage"],
            "urgency_keyword_count": [np.nan, 1],
            "type": ["BrandNewType", None],
            "queue": [None, "BrandNewQueue"],
        }
    )
    X_unseen_t = preprocessor.transform(unseen_df)
    assert X_unseen_t.shape == (2, X_train_t.shape[1])
