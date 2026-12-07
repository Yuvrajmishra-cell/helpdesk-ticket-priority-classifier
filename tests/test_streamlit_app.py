"""Automated Streamlit application, prediction, demo sample, and validation tests."""

from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

from app.streamlit_app import (
    get_training_categories,
    load_evaluation_metrics,
    load_trained_pipeline,
    validate_ticket_inputs,
)
from src.preprocessing import prepare_prediction_features


PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(PROJECT_ROOT / "app" / "streamlit_app.py")


def _click_button_by_label(at: AppTest, label: str) -> AppTest:
    button = next(btn for btn in at.button if btn.label == label)
    return button.click().run()


def _all_markdown_text(at: AppTest) -> str:
    return "\n".join(md.value for md in at.markdown)


def test_app_loads_model_categories_and_metrics() -> None:
    pipeline = load_trained_pipeline()
    eval_data = load_evaluation_metrics()
    ticket_types, support_queues = get_training_categories(pipeline)

    assert set(ticket_types) == {"Change", "Incident", "Problem", "Request"}
    assert len(support_queues) == 10
    assert eval_data["best_model"]["name"] == "RandomForestClassifier"


def test_initial_render_and_model_performance_metrics() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception
    metric_map = {m.label: m.value for m in at.metric}
    assert metric_map["Accuracy"] == "0.7876"
    assert metric_map["Macro Precision"] == "0.7865"
    assert metric_map["Macro Recall"] == "0.7777"
    assert metric_map["Macro F1 Score"] == "0.7817"


@pytest.mark.parametrize(
    "subject,description,expected_priority,expected_badge,expected_color",
    [
        (
            "Assistance with Unstable Integrations",
            "Several integrations are experiencing intermittent failures, potentially due to recent modifications in the API. I attempted to resolve the issue by restarting services and reviewing logs, which led to some insights.",
            "Urgent",
            "URGENT PRIORITY",
            "#DC2626",
        ),
        (
            "Security Concern with Medical Data Access",
            "requiring guidance on security protocols",
            "High",
            "HIGH PRIORITY",
            "#D97706",
        ),
        (
            "Support for New Users in Project Management SaaS",
            "Is there detailed information or resources available for the onboarding process of new users for the project management SaaS tool that assist teams in starting projects? Could you kindly offer any support or provide tutorials and guides to help new users become familiar with the platform?",
            "Normal",
            "NORMAL PRIORITY",
            "#059669",
        ),
    ],
)
def test_all_three_priority_outputs_render_when_predicted(
    subject: str,
    description: str,
    expected_priority: str,
    expected_badge: str,
    expected_color: str,
) -> None:
    ticket_meta = {
        "Urgent": ("Incident", "Technical Support"),
        "High": ("Problem", "Billing and Payments"),
        "Normal": ("Request", "Human Resources"),
    }
    ticket_type, support_queue = ticket_meta[expected_priority]

    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    at.text_input[0].set_value(subject)
    at.text_area[0].set_value(description)
    at.selectbox[0].set_value(ticket_type)
    at.selectbox[1].set_value(support_queue)
    _click_button_by_label(at, "Predict Ticket Priority")

    assert not at.exception
    assert len(at.error) == 0

    metric_map = {m.label: m.value for m in at.metric}
    assert metric_map["Selected ML Model"] == "RandomForestClassifier"
    assert "Urgency Keyword Count" in metric_map

    rendered_md = _all_markdown_text(at)
    assert expected_badge in rendered_md
    assert f"Predicted Priority: {expected_priority}" in rendered_md
    assert expected_color in rendered_md
    assert "Why did the model predict this?" in rendered_md
    assert description in rendered_md
    assert "Ticket Description:</span>\n                    (not provided)" not in rendered_md

    # Verify probabilities match actual pipeline.predict_proba mapped by pipeline.classes_.
    pipeline = load_trained_pipeline()
    feats = prepare_prediction_features(subject, description, ticket_type, support_queue)
    probs = pipeline.predict_proba(feats)[0]
    for cls, prob in zip(pipeline.classes_, probs):
        assert f"`{prob * 100:.1f}%`" in rendered_md
        assert f"**{cls}**" in rendered_md


@pytest.mark.parametrize(
    "button_label,expected_subject,expected_type,expected_queue",
    [
        (
            "Load Urgent Sample",
            "Critical production server outage",
            "Incident",
            "Technical Support",
        ),
        (
            "Load Medium Priority Sample",
            "Intermittent VPN connectivity issue",
            "Problem",
            "Technical Support",
        ),
        (
            "Load Low Priority Sample",
            "Request for email signature update information",
            "Request",
            "General Inquiry",
        ),
    ],
)
def test_quick_demo_samples_populate_editable_fields_and_predict(
    button_label: str,
    expected_subject: str,
    expected_type: str,
    expected_queue: str,
) -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()

    _click_button_by_label(at, button_label)
    assert not at.exception

    assert at.text_input[0].value == expected_subject
    expected_desc = at.text_area[0].value
    assert len(expected_desc) > 20
    assert at.selectbox[0].value == expected_type
    assert at.selectbox[1].value == expected_queue
    assert "Urgency Keyword Count" not in {m.label for m in at.metric}

    edited_subject = f"{expected_subject} (verified)"
    at.text_input[0].set_value(edited_subject)
    _click_button_by_label(at, "Predict Ticket Priority")
    assert not at.exception
    assert at.text_input[0].value == edited_subject

    metric_map = {m.label: m.value for m in at.metric}
    assert metric_map["Selected ML Model"] == "RandomForestClassifier"
    rendered_md = _all_markdown_text(at)
    assert "Why did the model predict this?" in rendered_md
    assert expected_desc in rendered_md


def test_empty_and_whitespace_inputs_are_rejected() -> None:
    for subj, desc in [("", ""), ("   \t  ", "\n   ")]:
        at = AppTest.from_file(APP_PATH, default_timeout=20)
        at.run()
        at.text_input[0].set_value(subj)
        at.text_area[0].set_value(desc)
        _click_button_by_label(at, "Predict Ticket Priority")
        assert not at.exception
        assert len(at.error) >= 1
        assert "Ticket Subject or Ticket Description" in at.error[0].value


def test_invalid_inputs_and_missing_files_handled(tmp_path: Path) -> None:
    errors = validate_ticket_inputs("", "  ", None, "")
    assert len(errors) == 3

    with pytest.raises(FileNotFoundError):
        load_trained_pipeline.__wrapped__(tmp_path / "missing.pkl")

    with pytest.raises(FileNotFoundError):
        load_evaluation_metrics.__wrapped__(tmp_path / "missing.json")


def test_visualizations_and_screenshots_gallery_renders() -> None:
    diagrams_dir = PROJECT_ROOT / "screenshots" / "diagrams"
    charts_dir = PROJECT_ROOT / "screenshots" / "charts"
    for fname in (
        "project_workflow.png",
        "system_architecture.png",
        "model_processing_pipeline.png",
    ):
        assert (diagrams_dir / fname).is_file(), f"Missing diagram: {fname}"

    chart_files = list(charts_dir.glob("*.png"))
    assert len(chart_files) == 13

    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    at.radio[0].set_value("Project Visualizations & Screenshots").run()
    assert not at.exception
    assert len(at.tabs) == 6
    rendered_md = _all_markdown_text(at)
    assert "System Architecture Diagram" in rendered_md
    assert "Project Workflow Diagram" in rendered_md
    assert "Global Feature Importance (Random Forest)" in rendered_md
    assert "Screenshot Pending Capture" in rendered_md
