"""Streamlit web application for IT Help Desk Ticket Priority Classification.

Launch from the project root:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import html
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import pandas as pd
import streamlit as st

# Ensure project root is importable when launched via `streamlit run app/streamlit_app.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explanation import build_explanation_bundle
from src.preprocessing import prepare_prediction_features


MODEL_PATH = PROJECT_ROOT / "models" / "best_priority_model.pkl"
EVALUATION_PATH = PROJECT_ROOT / "models" / "model_evaluation.json"
CLEANED_DATA_PATH = PROJECT_ROOT / "dataset" / "processed" / "cleaned_tickets.csv"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"
DIAGRAMS_DIR = SCREENSHOTS_DIR / "diagrams"
CHARTS_DIR = SCREENSHOTS_DIR / "charts"
APP_SCREENSHOTS_DIR = SCREENSHOTS_DIR / "app"

PRIORITY_THEME = {
    "Urgent": {
        "bg": "rgba(220, 38, 38, 0.14)",
        "border": "#DC2626",
        "badge_bg": "#DC2626",
        "status_headline": "Immediate attention required — prioritize this ticket for urgent triage.",
    },
    "High": {
        "bg": "rgba(217, 119, 6, 0.14)",
        "border": "#D97706",
        "badge_bg": "#D97706",
        "status_headline": "Prompt attention recommended — review soon by the assigned support team.",
    },
    "Normal": {
        "bg": "rgba(5, 150, 105, 0.14)",
        "border": "#059669",
        "badge_bg": "#059669",
        "status_headline": "Regular support queue — standard handling is appropriate.",
    },
}

QUICK_DEMO_SAMPLES = (
    {
        "key": "urgent",
        "button_label": "Load Urgent Sample",
        "indicator_color": "#DC2626",
        "tag": "Urgent Sample (Kaggle High)",
        "subject": "Critical production server outage",
        "description": (
            "URGENT: Our main production server is completely down. All employees "
            "are unable to access the company application. The system is unavailable "
            "and business operations are blocked. This is a critical emergency "
            "requiring immediate investigation."
        ),
        "ticket_type": "Incident",
        "support_queue": "Technical Support",
    },
    {
        "key": "medium",
        "button_label": "Load Medium Priority Sample",
        "indicator_color": "#D97706",
        "tag": "Medium Sample (Kaggle Medium)",
        "subject": "Intermittent VPN connectivity issue",
        "description": (
            "Several employees are experiencing intermittent VPN connection failures. "
            "The connection frequently drops while working remotely. Please "
            "investigate this issue and provide a resolution soon."
        ),
        "ticket_type": "Problem",
        "support_queue": "Technical Support",
    },
    {
        "key": "low",
        "button_label": "Load Low Priority Sample",
        "indicator_color": "#059669",
        "tag": "Low Sample (Kaggle Low)",
        "subject": "Request for email signature update information",
        "description": (
            "I would like information about how to update my email signature. "
            "Please share the instructions and steps required to change the "
            "signature in my company email account."
        ),
        "ticket_type": "Request",
        "support_queue": "General Enquiries",
    },
)


@st.cache_resource(show_spinner=False)
def load_trained_pipeline(model_path: Path = MODEL_PATH) -> Any:
    """Load the saved Scikit-learn preprocessing + classification pipeline."""
    model_path = Path(model_path)
    # Resolve caller-supplied relative paths from the project root as well, so
    # loading never changes behavior based on Streamlit's working directory.
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. "
            "The deployment must include `models/best_priority_model.pkl`. "
            "Add the model artifact to the repository and redeploy."
        )
    return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def load_evaluation_metrics(eval_path: Path = EVALUATION_PATH) -> dict[str, Any]:
    """Load saved test-set evaluation metrics from models/model_evaluation.json."""
    if not eval_path.is_file():
        raise FileNotFoundError(
            f"Evaluation file not found at '{eval_path}'. "
            "Run `python src/train.py` from the project root first."
        )
    return json.loads(eval_path.read_text(encoding="utf-8"))


def get_training_categories(pipeline: Any) -> tuple[list[str], list[str]]:
    """Extract Ticket Type and Support Queue options from the trained OneHotEncoder."""
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        categorical_pipe = preprocessor.named_transformers_["categorical"]
        ohe = categorical_pipe.named_steps["ohe"]
        ticket_types = [str(val) for val in ohe.categories_[0]]
        support_queues = [str(val) for val in ohe.categories_[1]]
        if ticket_types and support_queues:
            return ticket_types, support_queues
    except Exception:
        pass

    if CLEANED_DATA_PATH.is_file():
        df = pd.read_csv(CLEANED_DATA_PATH, usecols=["type", "queue"])
        ticket_types = sorted(df["type"].dropna().astype(str).unique().tolist())
        support_queues = sorted(df["queue"].dropna().astype(str).unique().tolist())
        return ticket_types, support_queues

    raise RuntimeError(
        "Unable to load Ticket Type and Support Queue categories from the saved model "
        "or cleaned training dataset."
    )


def validate_ticket_inputs(
    subject: str,
    description: str,
    ticket_type: str | None,
    support_queue: str | None,
) -> list[str]:
    """Validate user inputs before preparing model features."""
    errors: list[str] = []
    if not subject.strip() and not description.strip():
        errors.append(
            "Please enter a Ticket Subject or Ticket Description before predicting."
        )
    if not ticket_type or not ticket_type.strip():
        errors.append("Please select a valid Ticket Type.")
    if not support_queue or not support_queue.strip():
        errors.append("Please select a valid Support Queue.")
    return errors


def inject_dashboard_styles() -> None:
    """Apply clean, minimal IT helpdesk dashboard styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1120px;
        }
        .dashboard-header {
            padding: 1.25rem 1.5rem;
            border-radius: 10px;
            border: 1px solid #E2E8F0;
            background-color: #F8FAFC;
            margin-bottom: 1.5rem;
        }
        .dashboard-header h1 {
            margin: 0 0 0.25rem 0;
            font-size: 1.9rem;
            color: #0F172A;
        }
        .dashboard-header p {
            margin: 0;
            font-size: 1rem;
            color: #475569;
        }
        .priority-card {
            padding: 0.85rem 1.1rem;
            border-radius: 10px;
            border-left: 5px solid;
            margin-bottom: 0.75rem;
        }
        .priority-badge {
            display: inline-block;
            padding: 0.18rem 0.65rem;
            border-radius: 999px;
            color: #FFFFFF;
            font-weight: 700;
            font-size: 0.78rem;
            letter-spacing: 0.04em;
            margin-bottom: 0.3rem;
        }
        .priority-headline {
            font-size: 0.95rem;
            line-height: 1.4;
            margin: 0;
        }
        .result-subcard {
            padding: 0.9rem 1.05rem;
            border-radius: 10px;
            background-color: rgba(148, 163, 184, 0.08);
            margin-bottom: 0.75rem;
        }
        .result-subcard h4 {
            margin: 0 0 0.45rem 0;
            font-size: 0.98rem;
            font-weight: 600;
        }
        .result-subcard p {
            margin: 0;
            font-size: 0.92rem;
            line-height: 1.5;
        }
        .ticket-detail-row {
            margin-bottom: 0.45rem;
            font-size: 0.9rem;
            line-height: 1.45;
        }
        .ticket-detail-row:last-child {
            margin-bottom: 0;
        }
        .ticket-detail-label {
            font-weight: 600;
            opacity: 0.85;
        }
        .section-heading {
            margin-top: 0.5rem;
            margin-bottom: 0.75rem;
            color: #0F172A;
        }
        .demo-sample-pill {
            display: flex;
            align-items: center;
            gap: 0.45rem;
            font-size: 0.85rem;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }
        .demo-sample-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            display: inline-block;
            flex-shrink: 0;
        }
        .gallery-placeholder {
            padding: 1.1rem 1rem;
            border-radius: 10px;
            border: 1px dashed rgba(148, 163, 184, 0.45);
            background-color: rgba(148, 163, 184, 0.06);
            margin-bottom: 0.75rem;
        }
        .gallery-placeholder h5 {
            margin: 0 0 0.35rem 0;
            font-size: 0.95rem;
        }
        .gallery-placeholder p {
            margin: 0;
            font-size: 0.85rem;
            opacity: 0.85;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _resolve_option(
    preferred_value: str,
    available_options: list[str],
    aliases: dict[str, str] | None = None,
) -> str:
    """Resolve a preferred dropdown value against trained model categories."""
    if preferred_value in available_options:
        return preferred_value
    if aliases and preferred_value in aliases:
        mapped = aliases[preferred_value]
        if mapped in available_options:
            return mapped
    lowered = {opt.lower(): opt for opt in available_options}
    if preferred_value.lower() in lowered:
        return lowered[preferred_value.lower()]
    return available_options[0]


def _init_ticket_form_state(
    ticket_types: list[str],
    support_queues: list[str],
) -> None:
    """Ensure widget keys exist in session_state with valid defaults."""
    if "ticket_subject" not in st.session_state:
        st.session_state["ticket_subject"] = ""
    if "ticket_description" not in st.session_state:
        st.session_state["ticket_description"] = ""
    if (
        "ticket_type" not in st.session_state
        or st.session_state["ticket_type"] not in ticket_types
    ):
        st.session_state["ticket_type"] = ticket_types[0]
    if (
        "support_queue" not in st.session_state
        or st.session_state["support_queue"] not in support_queues
    ):
        st.session_state["support_queue"] = support_queues[0]


def _load_demo_sample(
    sample: dict[str, str],
    ticket_types: list[str],
    support_queues: list[str],
) -> None:
    """Populate ticket input widgets from a Quick Demo Sample."""
    st.session_state["ticket_subject"] = sample["subject"]
    st.session_state["ticket_description"] = sample["description"]
    st.session_state["ticket_type"] = _resolve_option(
        sample["ticket_type"], ticket_types
    )
    st.session_state["support_queue"] = _resolve_option(
        sample["support_queue"],
        support_queues,
        aliases={"General Enquiries": "General Inquiry"},
    )


def render_quick_demo_samples(
    ticket_types: list[str],
    support_queues: list[str],
) -> None:
    """Render compact horizontal Quick Demo Sample buttons above the ticket form."""
    st.subheader("Quick Demo Samples")
    st.caption(
        "Load a sample ticket into the form below, edit any fields if needed, "
        "then click **Predict Ticket Priority** to run the trained model."
    )
    cols = st.columns(len(QUICK_DEMO_SAMPLES))
    for col, sample in zip(cols, QUICK_DEMO_SAMPLES):
        with col:
            st.markdown(
                f"""
                <div class="demo-sample-pill">
                    <span class="demo-sample-dot" style="background-color: {sample['indicator_color']};"></span>
                    <span>{html.escape(sample['tag'])}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                sample["button_label"],
                key=f"demo_btn_{sample['key']}",
                width="stretch",
                on_click=_load_demo_sample,
                args=(sample, ticket_types, support_queues),
            )


def render_result_section(
    subject: str,
    description: str,
    features_df: pd.DataFrame,
    predicted_priority: str,
    selected_model_name: str,
    class_probabilities: dict[str, float] | None,
    explanation_bundle: dict[str, Any],
) -> None:
    """Render compact priority card, metrics, explanation, probabilities, and ticket info."""
    st.subheader("Prediction Result")

    theme = PRIORITY_THEME.get(predicted_priority, PRIORITY_THEME["Normal"])
    safe_priority = html.escape(predicted_priority)
    safe_headline = html.escape(theme["status_headline"])

    # 1. Compact Priority Result Card
    st.markdown(
        f"""
        <div class="priority-card" style="background-color: {theme['bg']}; border-left-color: {theme['border']};">
            <span class="priority-badge" style="background-color: {theme['badge_bg']};">
                {safe_priority.upper()} PRIORITY
            </span>
            <p class="priority-headline">
                <strong>Predicted Priority: {safe_priority}</strong> — {safe_headline}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Quick Metrics
    urgency_count = int(features_df.loc[0, "urgency_keyword_count"])
    m_col1, m_col2 = st.columns(2)
    m_col1.metric("Urgency Keyword Count", urgency_count)
    m_col2.metric("Selected ML Model", selected_model_name)

    # 3. Compact Prediction Explanation Card
    matched_kw = explanation_bundle.get("matched_urgency_keywords", [])
    if matched_kw:
        kw_summary = "Matched urgency keywords: " + ", ".join(
            f"<code>{html.escape(kw)}</code>" for kw in matched_kw
        )
    else:
        kw_summary = "Matched urgency keywords: None detected"

    safe_explanation = html.escape(str(explanation_bundle["explanation"]))
    st.markdown(
        f"""
        <div class="result-subcard">
            <h4>Why did the model predict this?</h4>
            <p>{safe_explanation}</p>
            <p style="margin-top: 0.45rem; font-size: 0.85rem; opacity: 0.9;">
                {kw_summary}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4. Probabilities (left) & Ticket Information (right)
    prob_col, info_col = st.columns([1, 1.15])

    with prob_col:
        st.markdown("**Model Prediction Probabilities**")
        if class_probabilities:
            ordered_labels = [
                lbl for lbl in ("Urgent", "High", "Normal") if lbl in class_probabilities
            ] + [
                lbl for lbl in class_probabilities if lbl not in ("Urgent", "High", "Normal")
            ]
            for label in ordered_labels:
                prob = float(class_probabilities[label])
                clamped = min(max(prob, 0.0), 1.0)
                lbl_col, bar_col, pct_col = st.columns([1.2, 3.0, 1.0])
                lbl_col.markdown(f"**{label}**")
                bar_col.progress(clamped)
                pct_col.markdown(f"`{prob * 100:.1f}%`")
        else:
            st.info("Prediction probabilities are unavailable for the loaded model.")

    with info_col:
        st.markdown("**Ticket Information**")
        clean_subject = subject.strip() or "(not provided)"
        clean_description = description.strip() or "(not provided)"
        clean_type = str(features_df.loc[0, "type"] or "(not provided)")
        clean_queue = str(features_df.loc[0, "queue"] or "(not provided)")

        st.markdown(
            f"""
            <div class="result-subcard">
                <div class="ticket-detail-row">
                    <span class="ticket-detail-label">Ticket Subject:</span>
                    {html.escape(clean_subject)}
                </div>
                <div class="ticket-detail-row">
                    <span class="ticket-detail-label">Ticket Type:</span>
                    {html.escape(clean_type)}
                    &nbsp;&middot;&nbsp;
                    <span class="ticket-detail-label">Support Queue:</span>
                    {html.escape(clean_queue)}
                </div>
                <div class="ticket-detail-row">
                    <span class="ticket-detail-label">Ticket Description:</span>
                    {html.escape(clean_description)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_image_card(
    title: str,
    image_path: Path,
    description: str,
    show_full_size_expander: bool = True,
) -> None:
    """Display an image with descriptive title, caption, and optional full-size view."""
    st.markdown(f"**{title}**")
    if image_path.is_file():
        st.image(str(image_path), width="stretch")
        st.caption(description)
        if show_full_size_expander:
            with st.expander(f"View Full Size — {title}"):
                st.image(str(image_path))
    else:
        st.info(
            f"Visualization `{image_path.name}` has not been generated yet. "
            "Run `python -m src.generate_visualizations` from the project root."
        )


def _render_app_screenshot_slot(
    title: str,
    filename: str,
    description: str,
) -> None:
    """Display an actual captured app screenshot or a clear capture placeholder."""
    image_path = APP_SCREENSHOTS_DIR / filename
    st.markdown(f"**{title}**")
    if image_path.is_file():
        st.image(str(image_path), width="stretch")
        st.caption(description)
        with st.expander(f"View Full Size — {title}"):
            st.image(str(image_path))
    else:
        st.markdown(
            f"""
            <div class="gallery-placeholder">
                <h5>Screenshot Pending Capture</h5>
                <p>{html.escape(description)}</p>
                <p style="margin-top: 0.4rem;">
                    Save real screenshot as: <code>screenshots/app/{html.escape(filename)}</code>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_image_grid(items: list[tuple[str, Path, str]]) -> None:
    """Render visualization cards in a responsive two-column grid."""
    for idx in range(0, len(items), 2):
        cols = st.columns(2)
        for col, (title, path, desc) in zip(cols, items[idx : idx + 2]):
            with col:
                _render_image_card(title, path, desc)


def render_visualizations_and_screenshots_section() -> None:
    """Render the Project Visualizations & Screenshots gallery across 6 subsections."""
    st.subheader("Project Visualizations & Screenshots")
    st.caption(
        "All charts and diagrams below are generated directly from the real Kaggle "
        "English ticket subset (16,338 rows), saved evaluation metrics, and fitted pipeline."
    )

    tabs = st.tabs(
        [
            "A. Project Architecture",
            "B. Workflow Diagrams",
            "C. Dataset Analysis",
            "D. Model Evaluation",
            "E. Machine Learning Pipeline",
            "F. Application Screenshots",
        ]
    )

    with tabs[0]:
        _render_image_card(
            "System Architecture Diagram",
            DIAGRAMS_DIR / "system_architecture.png",
            (
                "Shows end-to-end interaction from the raw Kaggle CSV through Pandas "
                "preprocessing, feature engineering, TF-IDF vectorization, Scikit-learn "
                "models, Joblib saved pipeline, Streamlit frontend, and explanation module "
                "to the final priority output."
            ),
        )

    with tabs[1]:
        _render_image_card(
            "Project Workflow Diagram",
            DIAGRAMS_DIR / "project_workflow.png",
            (
                "Step-by-step project lifecycle from raw Kaggle dataset ingestion and "
                "English filtering through stratified training, Macro F1 selection, and "
                "real-time Streamlit ticket prediction."
            ),
        )

    with tabs[2]:
        dataset_items = [
            (
                "Priority Distribution",
                CHARTS_DIR / "01_priority_distribution.png",
                "Class counts across Normal (3,374), High (6,618), and Urgent (6,346) tickets.",
            ),
            (
                "Ticket Type Distribution",
                CHARTS_DIR / "02_ticket_type_distribution.png",
                "Volume across Incident, Request, Problem, and Change categories.",
            ),
            (
                "Support Queue Distribution",
                CHARTS_DIR / "03_support_queue_distribution.png",
                "Ticket distribution across all 10 help desk support queues.",
            ),
            (
                "Urgency Keyword Count Distribution",
                CHARTS_DIR / "04_urgency_keyword_distribution.png",
                "Frequency of matched urgency indicator counts (0 to 7) per ticket.",
            ),
            (
                "Ticket Text Length Distribution",
                CHARTS_DIR / "05_ticket_text_length_distribution.png",
                "Histogram of cleaned subject-and-body word counts across English tickets.",
            ),
            (
                "Priority vs. Ticket Type",
                CHARTS_DIR / "06_priority_vs_ticket_type.png",
                "Grouped comparison showing priority breakdown within each ticket type.",
            ),
            (
                "Priority vs. Support Queue",
                CHARTS_DIR / "07_priority_vs_support_queue.png",
                "Heatmap of ticket counts across every support queue and priority class.",
            ),
            (
                "Most Frequent Words in Ticket Descriptions",
                CHARTS_DIR / "08_most_frequent_words.png",
                "Top 20 non-stopword terms appearing in cleaned support ticket descriptions.",
            ),
        ]
        _render_image_grid(dataset_items)

    with tabs[3]:
        eval_items = [
            (
                "Decision Tree Confusion Matrix",
                CHARTS_DIR / "09_decision_tree_confusion_matrix.png",
                "Held-out test set (n = 3,268) confusion matrix for DecisionTreeClassifier (Macro F1 = 0.6110).",
            ),
            (
                "Random Forest Confusion Matrix",
                CHARTS_DIR / "10_random_forest_confusion_matrix.png",
                "Held-out test set (n = 3,268) confusion matrix for RandomForestClassifier (Macro F1 = 0.7817).",
            ),
            (
                "Model Comparison Chart",
                CHARTS_DIR / "11_model_comparison.png",
                "Side-by-side comparison of Accuracy, Macro Precision, Macro Recall, and Macro F1 Score.",
            ),
            (
                "Detailed Metric Comparisons",
                CHARTS_DIR / "12_metrics_comparison_breakdown.png",
                "Individual metric-by-metric comparisons on the held-out test split.",
            ),
            (
                "Global Feature Importance (Random Forest)",
                CHARTS_DIR / "13_feature_importance.png",
                (
                    "Top 20 global features mapped from TF-IDF, OneHotEncoder, and numeric "
                    "steps. Reflects overall training-set tree splits, not an individual ticket explanation."
                ),
            ),
        ]
        _render_image_grid(eval_items)

    with tabs[4]:
        _render_image_card(
            "Model Processing Diagram",
            DIAGRAMS_DIR / "model_processing_pipeline.png",
            (
                "Visualizes how raw ticket text is cleaned and vectorized via TF-IDF, "
                "combined with numerical and categorical features into a 5,015-dimension "
                "matrix, and passed to the classifier to predict priority."
            ),
        )

    with tabs[5]:
        st.caption(
            "Real screenshots captured from the running Streamlit app are displayed below. "
            "If an image has not been captured yet, a placeholder shows the expected path."
        )
        screenshot_slots = [
            (
                "Main Dashboard",
                "01_main_dashboard.png",
                "Full helpdesk dashboard view showing header, sidebar navigation, and Quick Demo Samples.",
            ),
            (
                "Ticket Classifier Form",
                "02_ticket_classifier_form.png",
                "Submit Support Ticket form with Subject, Description, Ticket Type, and Support Queue.",
            ),
            (
                "Quick Demo Samples",
                "03_quick_demo_samples.png",
                "Three compact Urgent, Medium, and Low demo sample buttons populating the ticket form.",
            ),
            (
                "Urgent Ticket Prediction",
                "04_urgent_ticket_prediction.png",
                "Red Urgent Priority card, metrics, probabilities, and matched urgency keywords.",
            ),
            (
                "High Priority Prediction",
                "05_high_priority_prediction.png",
                "Orange High Priority card, metrics, probabilities, and ticket information.",
            ),
            (
                "Normal Priority Prediction",
                "06_normal_priority_prediction.png",
                "Green Normal Priority card, metrics, probabilities, and queue guidance.",
            ),
            (
                "Prediction Explanation",
                "07_prediction_explanation.png",
                "'Why did the model predict this?' card showing grounded input summary.",
            ),
            (
                "Model Performance Dashboard",
                "08_model_performance.png",
                "Held-out test evaluation metrics, comparison table, and confusion matrix.",
            ),
        ]
        for idx in range(0, len(screenshot_slots), 2):
            cols = st.columns(2)
            for col, (title, fname, desc) in zip(cols, screenshot_slots[idx : idx + 2]):
                with col:
                    _render_app_screenshot_slot(title, fname, desc)


def render_model_performance_section(eval_data: dict[str, Any]) -> None:
    """Render actual test-set metrics loaded from models/model_evaluation.json."""
    st.subheader("Model Performance (Held-Out Test Set)")

    best_info = eval_data.get("best_model", {})
    best_name = str(best_info.get("name", "Unknown"))
    models_metrics = eval_data.get("models", {})
    best_metrics = models_metrics.get(best_name, {})

    split_info = eval_data.get("split", {})
    st.caption(
        f"Selected Model: **{best_name}** | "
        f"Selection Metric: **Macro F1 Score** | "
        f"Test Split: {split_info.get('test_rows', 'N/A'):,} tickets "
        f"(Train: {split_info.get('train_rows', 'N/A'):,} tickets)"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{best_metrics.get('accuracy', 0.0):.4f}")
    m2.metric("Macro Precision", f"{best_metrics.get('macro_precision', 0.0):.4f}")
    m3.metric("Macro Recall", f"{best_metrics.get('macro_recall', 0.0):.4f}")
    m4.metric("Macro F1 Score", f"{best_metrics.get('macro_f1', 0.0):.4f}")

    if models_metrics:
        comparison_rows = [
            {
                "Model": model_name,
                "Accuracy": round(float(m.get("accuracy", 0.0)), 4),
                "Macro Precision": round(float(m.get("macro_precision", 0.0)), 4),
                "Macro Recall": round(float(m.get("macro_recall", 0.0)), 4),
                "Macro F1 Score": round(float(m.get("macro_f1", 0.0)), 4),
            }
            for model_name, m in models_metrics.items()
        ]
        comparison_df = pd.DataFrame(comparison_rows).sort_values(
            by="Macro F1 Score", ascending=False
        )
        st.markdown("**Model Comparison Table**")
        st.dataframe(comparison_df, hide_index=True, width="stretch")

    class_labels = eval_data.get("class_labels", ["Normal", "High", "Urgent"])
    cm = best_metrics.get("confusion_matrix")
    if cm:
        with st.expander(f"Confusion Matrix & Per-Class Scores ({best_name})"):
            cm_df = pd.DataFrame(
                cm,
                index=[f"Actual: {lbl}" for lbl in class_labels],
                columns=[f"Predicted: {lbl}" for lbl in class_labels],
            )
            st.dataframe(cm_df, width="stretch")

            report = best_metrics.get("classification_report", {})
            per_class_rows = [
                {
                    "Class": lbl,
                    "Precision": round(float(report[lbl]["precision"]), 4),
                    "Recall": round(float(report[lbl]["recall"]), 4),
                    "F1 Score": round(float(report[lbl]["f1-score"]), 4),
                    "Support": int(report[lbl]["support"]),
                }
                for lbl in class_labels
                if lbl in report
            ]
            if per_class_rows:
                st.dataframe(
                    pd.DataFrame(per_class_rows),
                    hide_index=True,
                    width="stretch",
                )


def main() -> None:
    st.set_page_config(
        page_title="Help Desk Ticket Priority Classifier",
        page_icon="🎫",
        layout="wide",
    )
    inject_dashboard_styles()

    st.markdown(
        """
        <div class="dashboard-header">
            <h1>Help Desk Ticket Priority Classifier</h1>
            <p>Machine Learning Based IT Support Ticket Prioritization</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        pipeline = load_trained_pipeline()
    except Exception as exc:
        st.error(f"Failed to load trained model pipeline: {exc}")
        st.stop()

    try:
        eval_data = load_evaluation_metrics()
    except Exception as exc:
        eval_data = None
        eval_load_error = str(exc)
    else:
        eval_load_error = None

    try:
        ticket_types, support_queues = get_training_categories(pipeline)
    except Exception as exc:
        st.error(f"Failed to load training categories: {exc}")
        st.stop()

    with st.sidebar:
        st.header("Navigation")
        view_mode = st.radio(
            "Dashboard View",
            options=[
                "Full Dashboard",
                "Ticket Classifier",
                "Model Performance",
                "Project Visualizations & Screenshots",
            ],
            index=0,
        )
        st.divider()
        st.subheader("Pipeline Details")
        if eval_data:
            best_name = eval_data.get("best_model", {}).get("name", "Unknown")
            best_f1 = eval_data.get("best_model", {}).get("macro_f1", 0.0)
            st.write(f"**Active Model:** {best_name}")
            st.write(f"**Test Macro F1:** {best_f1:.4f}")
        st.write("**Features Used:**")
        st.caption("`ticket_text`, `urgency_keyword_count`, `type`, `queue`")
        st.caption(
            "Predictions use the exact preprocessing pipeline fitted during training."
        )

    if view_mode in ("Full Dashboard", "Ticket Classifier"):
        _init_ticket_form_state(ticket_types, support_queues)
        render_quick_demo_samples(ticket_types, support_queues)

        st.subheader("Submit Support Ticket")
        with st.form("ticket_prediction_form", clear_on_submit=False):
            subject = st.text_input(
                "Ticket Subject",
                key="ticket_subject",
                placeholder="e.g., Unable to access company VPN after password reset",
            )
            description = st.text_area(
                "Ticket Description",
                key="ticket_description",
                height=160,
                placeholder=(
                    "Describe the IT issue, symptoms, and any error messages..."
                ),
            )
            col_type, col_queue = st.columns(2)
            with col_type:
                ticket_type = st.selectbox(
                    "Ticket Type",
                    options=ticket_types,
                    key="ticket_type",
                )
            with col_queue:
                support_queue = st.selectbox(
                    "Support Queue",
                    options=support_queues,
                    key="support_queue",
                )

            submitted = st.form_submit_button(
                "Predict Ticket Priority",
                type="primary",
                width="content",
            )

        if submitted:
            submitted_subject = str(subject or "")
            submitted_description = str(description or "")
            submitted_type = str(ticket_type or "")
            submitted_queue = str(support_queue or "")

            validation_errors = validate_ticket_inputs(
                subject=submitted_subject,
                description=submitted_description,
                ticket_type=submitted_type,
                support_queue=submitted_queue,
            )
            if validation_errors:
                for err in validation_errors:
                    st.error(err)
            else:
                features_df = prepare_prediction_features(
                    subject=submitted_subject,
                    body=submitted_description,
                    ticket_type=submitted_type,
                    queue=submitted_queue,
                )
                predicted_priority = str(pipeline.predict(features_df)[0])

                class_probabilities: dict[str, float] | None = None
                if hasattr(pipeline, "predict_proba"):
                    probs = pipeline.predict_proba(features_df)[0]
                    class_probabilities = {
                        str(cls): float(prob)
                        for cls, prob in zip(pipeline.classes_, probs)
                    }

                explanation_bundle = build_explanation_bundle(
                    predicted_priority=predicted_priority,
                    urgency_keyword_count=int(
                        features_df.loc[0, "urgency_keyword_count"]
                    ),
                    ticket_description=features_df.loc[0, "ticket_text"],
                    ticket_type=submitted_type,
                    support_queue=submitted_queue,
                )

                selected_model_name = (
                    str(eval_data.get("best_model", {}).get("name"))
                    if eval_data
                    else type(pipeline.named_steps["classifier"]).__name__
                )

                render_result_section(
                    subject=submitted_subject,
                    description=submitted_description,
                    features_df=features_df,
                    predicted_priority=predicted_priority,
                    selected_model_name=selected_model_name,
                    class_probabilities=class_probabilities,
                    explanation_bundle=explanation_bundle,
                )

    if view_mode == "Full Dashboard":
        st.divider()

    if view_mode in ("Full Dashboard", "Model Performance"):
        if eval_data is not None:
            render_model_performance_section(eval_data)
        else:
            st.error(f"Could not load model evaluation metrics: {eval_load_error}")

    if view_mode == "Full Dashboard":
        st.divider()

    if view_mode in ("Full Dashboard", "Project Visualizations & Screenshots"):
        render_visualizations_and_screenshots_section()


if __name__ == "__main__":
    main()
