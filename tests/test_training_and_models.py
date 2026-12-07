"""Training pipeline, evaluation metric, and saved-model tests using pytest."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import prepare_prediction_features
from src.train import (
    INPUT_FEATURES,
    build_preprocessor,
    evaluate_model,
    load_training_data,
    resolve_target_column,
    train_and_evaluate,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEANED_CSV_PATH = PROJECT_ROOT / "dataset" / "processed" / "cleaned_tickets.csv"
BEST_MODEL_PATH = PROJECT_ROOT / "models" / "best_priority_model.pkl"
EVAL_JSON_PATH = PROJECT_ROOT / "models" / "model_evaluation.json"
COMPARISON_CSV_PATH = PROJECT_ROOT / "models" / "model_comparison.csv"


def test_load_training_data_excludes_leakage_columns() -> None:
    X, y, target_col = load_training_data(CLEANED_CSV_PATH)
    assert list(X.columns) == INPUT_FEATURES
    assert target_col in ("priority_target", "priority")
    assert "answer" not in X.columns
    assert "priority" not in X.columns
    assert "priority_target" not in X.columns
    assert len(X) == len(y) == 16338


def test_resolve_target_column_and_missing_file_errors(tmp_path: Path) -> None:
    assert resolve_target_column(pd.Index(["ticket_text", "priority_target"])) == "priority_target"
    assert resolve_target_column(pd.Index(["ticket_text", "priority"])) == "priority"
    with pytest.raises(ValueError, match="missing a target column"):
        resolve_target_column(pd.Index(["ticket_text", "type"]))

    with pytest.raises(FileNotFoundError):
        load_training_data(tmp_path / "does_not_exist.csv")


def test_stratified_split_preserves_class_proportions() -> None:
    X, y, _ = load_training_data(CLEANED_CSV_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    assert len(X_train) == 13070
    assert len(X_test) == 3268

    full_props = y.value_counts(normalize=True)
    train_props = y_train.value_counts(normalize=True)
    test_props = y_test.value_counts(normalize=True)
    for label in full_props.index:
        assert abs(train_props[label] - full_props[label]) < 0.002
        assert abs(test_props[label] - full_props[label]) < 0.002


def test_decision_tree_and_random_forest_train_and_macro_f1(tmp_path: Path) -> None:
    # Build a stratified subset of real cleaned tickets to test full training end-to-end.
    df = pd.read_csv(CLEANED_CSV_PATH)
    sampled_parts = [
        grp.sample(n=40, random_state=42) for _, grp in df.groupby("priority")
    ]
    subset = pd.concat(sampled_parts, ignore_index=True)
    temp_csv = tmp_path / "sample_cleaned.csv"
    subset.to_csv(temp_csv, index=False)

    models_dir = tmp_path / "models"
    payload = train_and_evaluate(data_path=temp_csv, models_dir=models_dir)

    assert (models_dir / "best_priority_model.pkl").is_file()
    assert (models_dir / "model_comparison.csv").is_file()
    assert (models_dir / "model_evaluation.json").is_file()

    assert set(payload["models"].keys()) == {
        "DecisionTreeClassifier",
        "RandomForestClassifier",
    }

    # Verify Macro F1 equals unweighted mean of per-class F1 scores.
    labels = payload["class_labels"]
    for model_name, metrics in payload["models"].items():
        report = metrics["classification_report"]
        per_class_f1 = [report[lbl]["f1-score"] for lbl in labels]
        assert metrics["macro_f1"] == pytest.approx(float(np.mean(per_class_f1)), rel=1e-6)

    comp_df = pd.read_csv(models_dir / "model_comparison.csv")
    assert comp_df["macro_f1"].is_monotonic_decreasing
    assert payload["best_model"]["name"] == comp_df.loc[0, "model"]


def test_saved_production_artifacts_and_raw_inference() -> None:
    assert BEST_MODEL_PATH.is_file()
    assert EVAL_JSON_PATH.is_file()
    assert COMPARISON_CSV_PATH.is_file()

    eval_data = json.loads(EVAL_JSON_PATH.read_text(encoding="utf-8"))
    comp_df = pd.read_csv(COMPARISON_CSV_PATH)

    assert eval_data["split"]["stratify"] is True
    assert eval_data["split"]["train_rows"] == 13070
    assert eval_data["split"]["test_rows"] == 3268
    assert eval_data["selection_metric"] == "macro_f1"
    assert eval_data["best_model"]["name"] == comp_df.loc[0, "model"]
    assert eval_data["best_model"]["macro_f1"] == pytest.approx(
        eval_data["models"][eval_data["best_model"]["name"]]["macro_f1"], rel=1e-9
    )

    pipeline = joblib.load(BEST_MODEL_PATH)
    assert isinstance(pipeline, Pipeline)
    assert "preprocessor" in pipeline.named_steps
    assert "classifier" in pipeline.named_steps
    assert isinstance(
        pipeline.named_steps["classifier"],
        (DecisionTreeClassifier, RandomForestClassifier),
    )

    sample = prepare_prediction_features(
        subject="URGENT: Server outage",
        body="System failure and crash blocking access.",
        ticket_type="Incident",
        queue="UnseenQueueForTest",
    )
    pred = pipeline.predict(sample)[0]
    assert pred in {"Normal", "High", "Urgent"}
