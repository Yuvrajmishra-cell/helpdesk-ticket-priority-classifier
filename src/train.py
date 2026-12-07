"""Train, evaluate, and save the helpdesk ticket priority classification pipeline.

Usage from the project directory:
    python src/train.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "dataset" / "processed" / "cleaned_tickets.csv"
MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_priority_model.pkl"
EVALUATION_PATH = MODELS_DIR / "model_evaluation.json"
COMPARISON_PATH = MODELS_DIR / "model_comparison.csv"

TEXT_FEATURE = "ticket_text"
NUMERIC_FEATURES = ["urgency_keyword_count"]
CATEGORICAL_FEATURES = ["type", "queue"]
INPUT_FEATURES = [TEXT_FEATURE, *NUMERIC_FEATURES, *CATEGORICAL_FEATURES]

# Target column in cleaned_tickets.csv may be named priority_target or priority
# (the remapped target saved by src/preprocessing.py). Excluded from X either way.
TARGET_COLUMN_CANDIDATES = ("priority_target", "priority")
PREFERRED_LABEL_ORDER = ("Normal", "High", "Urgent")
TEST_SIZE = 0.2
RANDOM_STATE = 42


def resolve_target_column(columns: pd.Index) -> str:
    """Return the target column name present in the dataset."""
    for candidate in TARGET_COLUMN_CANDIDATES:
        if candidate in columns:
            return candidate
    raise ValueError(
        "Dataset is missing a target column. "
        f"Expected one of {TARGET_COLUMN_CANDIDATES}, found {list(columns)}."
    )


def load_training_data(
    data_path: Path = DATA_PATH,
) -> tuple[pd.DataFrame, pd.Series, str]:
    """Load cleaned tickets and return leakage-safe features X and target y."""
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {data_path}\n"
            "Run `python src/preprocessing.py` first."
        )

    df = pd.read_csv(data_path)
    missing_features = [col for col in INPUT_FEATURES if col not in df.columns]
    if missing_features:
        raise ValueError(f"Dataset is missing required input features: {missing_features}")

    target_column = resolve_target_column(df.columns)
    valid_mask = df[target_column].notna()
    if not valid_mask.all():
        df = df.loc[valid_mask].copy()

    # Explicitly select only the four approved raw input features so neither
    # ``answer`` nor any priority column can ever enter the feature matrix.
    X = df[INPUT_FEATURES].copy()
    y = df[target_column].astype(str).copy()
    return X, y, target_column


def build_preprocessor() -> ColumnTransformer:
    """Create the ColumnTransformer for text, categorical, and numeric features."""
    # Chain np.nan and None imputers so missing raw values of either kind become
    # empty strings before np.ravel flattens the 2D imputer output for TF-IDF.
    text_pipeline = Pipeline(
        steps=[
            (
                "nan_imputer",
                SimpleImputer(missing_values=np.nan, strategy="constant", fill_value=""),
            ),
            (
                "none_imputer",
                SimpleImputer(missing_values=None, strategy="constant", fill_value=""),
            ),
            ("flatten", FunctionTransformer(np.ravel, validate=False)),
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    stop_words="english",
                    max_features=5000,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "nan_imputer",
                SimpleImputer(
                    missing_values=np.nan, strategy="constant", fill_value="Unknown"
                ),
            ),
            (
                "none_imputer",
                SimpleImputer(
                    missing_values=None, strategy="constant", fill_value="Unknown"
                ),
            ),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("text", text_pipeline, [TEXT_FEATURE]),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def build_candidate_models(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Return candidate classifiers to train and compare."""
    return {
        "DecisionTreeClassifier": DecisionTreeClassifier(random_state=random_state),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def get_ordered_labels(y: pd.Series) -> list[str]:
    """Return consistent class label order for metrics and confusion matrices."""
    observed = set(y.astype(str).unique())
    ordered = [label for label in PREFERRED_LABEL_ORDER if label in observed]
    remaining = sorted(observed.difference(ordered))
    return ordered + remaining


def evaluate_model(
    model_name: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    labels: list[str],
) -> dict[str, Any]:
    """Evaluate a fitted pipeline on the held-out test set."""
    y_pred = pipeline.predict(X_test)
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=labels,
        zero_division=0,
        output_dict=True,
    )
    report_text = classification_report(
        y_test,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    return {
        "model": model_name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_precision": float(
            precision_score(y_test, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_test, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }


def train_and_evaluate(
    data_path: Path = DATA_PATH,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Run the full leakage-safe training, evaluation, and saving workflow."""
    X, y, target_column = load_training_data(data_path)
    class_labels = get_ordered_labels(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    fitted_pipelines: dict[str, Pipeline] = {}
    evaluations: dict[str, dict[str, Any]] = {}
    comparison_rows: list[dict[str, Any]] = []

    for model_name, classifier in build_candidate_models(RANDOM_STATE).items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", classifier),
            ]
        )
        # Fit preprocessing and classifier strictly on training data.
        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(model_name, pipeline, X_test, y_test, class_labels)

        fitted_pipelines[model_name] = pipeline
        evaluations[model_name] = metrics
        comparison_rows.append(
            {
                "model": model_name,
                "accuracy": round(metrics["accuracy"], 4),
                "macro_precision": round(metrics["macro_precision"], 4),
                "macro_recall": round(metrics["macro_recall"], 4),
                "macro_f1": round(metrics["macro_f1"], 4),
            }
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        by="macro_f1", ascending=False
    ).reset_index(drop=True)

    best_model_name = str(comparison_df.loc[0, "model"])
    best_pipeline = fitted_pipelines[best_model_name]
    best_macro_f1 = evaluations[best_model_name]["macro_f1"]

    models_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = models_dir / BEST_MODEL_PATH.name
    evaluation_path = models_dir / EVALUATION_PATH.name
    comparison_path = models_dir / COMPARISON_PATH.name

    joblib.dump(best_pipeline, best_model_path)
    comparison_df.to_csv(comparison_path, index=False)

    evaluation_payload = {
        "dataset_path": str(data_path.relative_to(PROJECT_ROOT))
        if data_path.is_relative_to(PROJECT_ROOT)
        else str(data_path),
        "target_column": target_column,
        "input_features": INPUT_FEATURES,
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size": TEST_SIZE,
            "stratify": True,
            "random_state": RANDOM_STATE,
        },
        "class_labels": class_labels,
        "selection_metric": "macro_f1",
        "best_model": {
            "name": best_model_name,
            "macro_f1": float(best_macro_f1),
        },
        "models": {
            name: {
                "accuracy": metrics["accuracy"],
                "macro_precision": metrics["macro_precision"],
                "macro_recall": metrics["macro_recall"],
                "macro_f1": metrics["macro_f1"],
                "confusion_matrix": metrics["confusion_matrix"],
                "classification_report": metrics["classification_report"],
            }
            for name, metrics in evaluations.items()
        },
    }
    evaluation_path.write_text(
        json.dumps(evaluation_payload, indent=2),
        encoding="utf-8",
    )

    print("=== Training & Split Summary ===")
    print(f"Dataset: {data_path} ({len(X)} rows)")
    print(f"Target column: {target_column}")
    print(f"Input features: {INPUT_FEATURES}")
    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)} (80:20 stratified)")
    print("\n=== Model Comparison (Test Set) ===")
    print(comparison_df.to_string(index=False))
    print(
        f"\nSelected Best Model (highest test Macro F1): "
        f"{best_model_name} (Macro F1 = {best_macro_f1:.4f})"
    )

    for model_name, metrics in evaluations.items():
        print(f"\n--- {model_name} ---")
        print(f"Accuracy       : {metrics['accuracy']:.4f}")
        print(f"Macro Precision: {metrics['macro_precision']:.4f}")
        print(f"Macro Recall   : {metrics['macro_recall']:.4f}")
        print(f"Macro F1 Score : {metrics['macro_f1']:.4f}")
        cm_df = pd.DataFrame(
            metrics["confusion_matrix"],
            index=[f"actual_{lbl}" for lbl in class_labels],
            columns=[f"pred_{lbl}" for lbl in class_labels],
        )
        print("Confusion Matrix:")
        print(cm_df.to_string())
        print("\nClassification Report:")
        print(metrics["classification_report_text"])

    print(f"Saved best pipeline to: {best_model_path}")
    print(f"Saved evaluation JSON to: {evaluation_path}")
    print(f"Saved model comparison CSV to: {comparison_path}")

    return evaluation_payload


if __name__ == "__main__":
    train_and_evaluate()
