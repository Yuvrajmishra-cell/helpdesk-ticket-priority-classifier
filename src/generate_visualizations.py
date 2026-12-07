"""Generate real project diagrams, dataset charts, and model evaluation plots.

Usage from project root:
    python -m src.generate_visualizations
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEANED_DATA_PATH = PROJECT_ROOT / "dataset" / "processed" / "cleaned_tickets.csv"
EVALUATION_PATH = PROJECT_ROOT / "models" / "model_evaluation.json"
MODEL_PATH = PROJECT_ROOT / "models" / "best_priority_model.pkl"

DIAGRAMS_DIR = PROJECT_ROOT / "screenshots" / "diagrams"
CHARTS_DIR = PROJECT_ROOT / "screenshots" / "charts"
APP_SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots" / "app"

PRIORITY_ORDER = ["Normal", "High", "Urgent"]
PRIORITY_COLORS = ["#4C72B0", "#D97706", "#DC2626"]


def _configure_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    plt.rcParams["figure.dpi"] = 140


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    facecolor: str = "#EFF6FF",
    edgecolor: str = "#2563EB",
    fontsize: float = 10,
    bold: bool = True,
) -> None:
    box = FancyBboxPatch(
        (x - width / 2, y - height / 2),
        width,
        height,
        boxstyle="round,pad=0.004,rounding_size=0.015",
        linewidth=1.8,
        facecolor=facecolor,
        edgecolor=edgecolor,
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color="#0F172A",
        zorder=3,
    )


def _draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#334155",
) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=7,head_width=4.5",
        linewidth=2.0,
        color=color,
        zorder=4,
    )
    ax.add_patch(arrow)


def generate_project_workflow_diagram(output_path: Path) -> None:
    """Create the 12-step vertical project workflow flowchart."""
    steps = [
        ("Kaggle Dataset", "#F1F5F9", "#475569"),
        ("English Language Filtering", "#EFF6FF", "#2563EB"),
        ("Data Cleaning", "#EFF6FF", "#2563EB"),
        ("Feature Engineering", "#EFF6FF", "#2563EB"),
        ("TF-IDF Vectorization", "#EEF2FF", "#4F46E5"),
        ("Train-Test Split (80:20 Stratified)", "#EEF2FF", "#4F46E5"),
        ("Decision Tree & Random Forest", "#FEF3C7", "#D97706"),
        ("Model Evaluation (Macro F1)", "#FEF3C7", "#D97706"),
        ("Best Model Selection", "#ECFDF5", "#059669"),
        ("Saved ML Pipeline (.pkl)", "#ECFDF5", "#059669"),
        ("Streamlit Application", "#F0FDF4", "#16A34A"),
        ("Ticket Priority Prediction", "#FEE2E2", "#DC2626"),
    ]

    fig, ax = plt.subplots(figsize=(7.5, 13.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(
        "Project Workflow Diagram",
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )

    n = len(steps)
    ys = np.linspace(0.95, 0.05, n)
    box_w, box_h = 0.64, 0.042
    pad = 0.004

    for idx, ((label, fc, ec), y) in enumerate(zip(steps, ys)):
        _draw_box(ax, 0.5, float(y), box_w, box_h, label, facecolor=fc, edgecolor=ec, fontsize=10.5)
        if idx < n - 1:
            _draw_arrow(
                ax,
                (0.5, float(y) - box_h / 2 - pad - 0.002),
                (0.5, float(ys[idx + 1]) + box_h / 2 + pad + 0.002),
            )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_system_architecture_diagram(output_path: Path) -> None:
    """Create the end-to-end system architecture diagram with clear data flow."""
    fig, ax = plt.subplots(figsize=(14, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(
        "System Architecture Diagram — Help Desk Ticket Priority Classifier",
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )

    ax.text(
        0.5,
        0.92,
        "Offline Data Preparation & Training Pipeline",
        ha="center",
        fontsize=11,
        fontweight="bold",
        color="#1E3A8A",
    )
    top_nodes = [
        (0.09, 0.77, "Kaggle CSV\nDataset", "#F1F5F9", "#475569"),
        (0.295, 0.77, "Pandas\nPreprocessing", "#EFF6FF", "#2563EB"),
        (0.50, 0.77, "Feature\nEngineering", "#EFF6FF", "#2563EB"),
        (0.705, 0.77, "TF-IDF\nVectorization", "#EEF2FF", "#4F46E5"),
        (0.91, 0.77, "Scikit-learn\nModels", "#FEF3C7", "#D97706"),
    ]
    box_w, box_h, pad = 0.14, 0.13, 0.004
    for x, y, text, fc, ec in top_nodes:
        _draw_box(ax, x, y, box_w, box_h, text, facecolor=fc, edgecolor=ec, fontsize=9.6)

    for i in range(len(top_nodes) - 1):
        _draw_arrow(
            ax,
            (top_nodes[i][0] + box_w / 2 + pad + 0.002, 0.77),
            (top_nodes[i + 1][0] - box_w / 2 - pad - 0.002, 0.77),
        )

    # Middle bridge: Joblib Saved Pipeline
    _draw_box(
        ax,
        0.91,
        0.48,
        0.15,
        0.13,
        "Joblib Saved\nPipeline (.pkl)",
        facecolor="#ECFDF5",
        edgecolor="#059669",
        fontsize=9.8,
    )
    _draw_arrow(ax, (0.91, 0.77 - box_h / 2 - pad - 0.003), (0.91, 0.48 + 0.065 + pad + 0.003))

    # Bottom row: Online Inference & Explanation Flow
    ax.text(
        0.44,
        0.31,
        "Online Streamlit Inference & Explanation Flow",
        ha="center",
        fontsize=11,
        fontweight="bold",
        color="#065F46",
    )
    _draw_box(
        ax,
        0.15,
        0.16,
        0.21,
        0.14,
        "Streamlit Frontend\n(Ticket Form & Samples)",
        facecolor="#F0FDF4",
        edgecolor="#16A34A",
        fontsize=9.6,
    )
    _draw_box(
        ax,
        0.47,
        0.16,
        0.24,
        0.14,
        "Prediction Explanation\nModule (src/explanation.py)",
        facecolor="#EEF2FF",
        edgecolor="#4F46E5",
        fontsize=9.6,
    )
    _draw_box(
        ax,
        0.82,
        0.16,
        0.23,
        0.14,
        "Final Priority Output\n(Urgent / High / Normal)",
        facecolor="#FEE2E2",
        edgecolor="#DC2626",
        fontsize=9.6,
    )

    # Arrows: Saved Pipeline -> Streamlit Frontend (clean curve above label) & -> Final Output
    ax.annotate(
        "",
        xy=(0.15, 0.16 + 0.07 + pad + 0.004),
        xytext=(0.83, 0.48),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.5,head_width=0.3",
            lw=2.0,
            color="#059669",
            connectionstyle="arc3,rad=0.14",
        ),
        zorder=4,
    )
    _draw_arrow(ax, (0.15 + 0.105 + pad + 0.002, 0.16), (0.47 - 0.12 - pad - 0.002, 0.16))
    _draw_arrow(ax, (0.47 + 0.12 + pad + 0.002, 0.16), (0.82 - 0.115 - pad - 0.002, 0.16))
    _draw_arrow(ax, (0.89, 0.48 - 0.065 - pad - 0.003), (0.84, 0.16 + 0.07 + pad + 0.003))

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_model_processing_diagram(output_path: Path) -> None:
    """Create the ML feature & model processing diagram."""
    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(
        "Model Processing Pipeline Diagram",
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )

    pad = 0.004
    # Upper branch: Raw Ticket Text -> Text Cleaning -> TF-IDF
    _draw_box(ax, 0.09, 0.72, 0.14, 0.16, "Raw Ticket Text", "#F1F5F9", "#475569", 9.6)
    _draw_box(ax, 0.28, 0.72, 0.14, 0.16, "Text Cleaning", "#EFF6FF", "#2563EB", 9.6)
    _draw_box(ax, 0.47, 0.72, 0.15, 0.16, "TF-IDF\n(max_features=5000)", "#EEF2FF", "#4F46E5", 9.4)

    # Lower branch: Numerical and Categorical Features
    _draw_box(
        ax,
        0.28,
        0.26,
        0.34,
        0.18,
        "Numerical and Categorical Features\n(urgency_keyword_count, type, queue)",
        "#ECFDF5",
        "#059669",
        9.4,
    )

    # Merge -> Combined Feature Matrix -> Classifier -> Predicted Priority
    _draw_box(ax, 0.67, 0.49, 0.15, 0.24, "Combined\nFeature Matrix\n(5,015 dims)", "#FEF3C7", "#D97706", 9.3)
    _draw_box(ax, 0.67, 0.15, 0.19, 0.15, "Random Forest /\nDecision Tree", "#FEF3C7", "#D97706", 9.4)
    _draw_box(ax, 0.90, 0.49, 0.14, 0.20, "Predicted\nPriority", "#FEE2E2", "#DC2626", 9.8)

    _draw_arrow(ax, (0.09 + 0.07 + pad + 0.002, 0.72), (0.28 - 0.07 - pad - 0.002, 0.72))
    _draw_arrow(ax, (0.28 + 0.07 + pad + 0.002, 0.72), (0.47 - 0.075 - pad - 0.002, 0.72))
    _draw_arrow(ax, (0.47 + 0.075 + pad + 0.002, 0.72), (0.67 - 0.075 - pad - 0.002, 0.55))
    _draw_arrow(ax, (0.28 + 0.17 + pad + 0.002, 0.26), (0.67 - 0.075 - pad - 0.002, 0.43))
    _draw_arrow(ax, (0.67, 0.49 - 0.12 - pad - 0.002), (0.67, 0.15 + 0.075 + pad + 0.002))
    _draw_arrow(ax, (0.67 + 0.095 + pad + 0.002, 0.15), (0.90 - 0.02, 0.49 - 0.10 - pad - 0.003))

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_dataset_charts(df: pd.DataFrame) -> list[Path]:
    """Generate the 8 real dataset visualization charts."""
    saved: list[Path] = []

    # 1. Priority distribution
    fig, ax = plt.subplots(figsize=(7, 4.3))
    p_counts = df["priority"].value_counts().reindex(PRIORITY_ORDER)
    sns.barplot(x=p_counts.index, y=p_counts.values, hue=p_counts.index, palette=PRIORITY_COLORS, legend=False, ax=ax)
    ax.set_title("Priority Distribution (n = 16,338 English Tickets)")
    ax.set_xlabel("Priority Class")
    ax.set_ylabel("Number of Tickets")
    for c in ax.containers:
        ax.bar_label(c, fmt="%d")
    p1 = CHARTS_DIR / "01_priority_distribution.png"
    fig.tight_layout(); fig.savefig(p1); plt.close(fig); saved.append(p1)

    # 2. Ticket type distribution
    fig, ax = plt.subplots(figsize=(7, 4.3))
    t_counts = df["type"].value_counts()
    sns.barplot(x=t_counts.values, y=t_counts.index, color="#0D9488", ax=ax)
    ax.set_title("Ticket Type Distribution")
    ax.set_xlabel("Number of Tickets")
    ax.set_ylabel("Ticket Type")
    for c in ax.containers:
        ax.bar_label(c, fmt="%d", padding=3)
    p2 = CHARTS_DIR / "02_ticket_type_distribution.png"
    fig.tight_layout(); fig.savefig(p2); plt.close(fig); saved.append(p2)

    # 3. Support queue distribution
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    q_counts = df["queue"].value_counts()
    sns.barplot(x=q_counts.values, y=q_counts.index, color="#4F46E5", ax=ax)
    ax.set_title("Support Queue Distribution")
    ax.set_xlabel("Number of Tickets")
    ax.set_ylabel("Support Queue")
    for c in ax.containers:
        ax.bar_label(c, fmt="%d", padding=3)
    p3 = CHARTS_DIR / "03_support_queue_distribution.png"
    fig.tight_layout(); fig.savefig(p3); plt.close(fig); saved.append(p3)

    # 4. Urgency keyword count distribution
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    u_counts = df["urgency_keyword_count"].value_counts().sort_index()
    sns.barplot(x=u_counts.index.astype(str), y=u_counts.values, color="#D97706", ax=ax)
    ax.set_title("Urgency Keyword Count Distribution")
    ax.set_xlabel("Urgency Keyword Count per Ticket")
    ax.set_ylabel("Number of Tickets")
    for c in ax.containers:
        ax.bar_label(c, fmt="%d")
    p4 = CHARTS_DIR / "04_urgency_keyword_distribution.png"
    fig.tight_layout(); fig.savefig(p4); plt.close(fig); saved.append(p4)

    # 5. Ticket text length distribution
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    word_counts = df["ticket_text"].fillna("").str.split().str.len()
    sns.histplot(word_counts, bins=35, color="#EA580C", ax=ax)
    ax.set_title("Ticket Text Length Distribution (Word Count)")
    ax.set_xlabel("Word Count")
    ax.set_ylabel("Number of Tickets")
    p5 = CHARTS_DIR / "05_ticket_text_length_distribution.png"
    fig.tight_layout(); fig.savefig(p5); plt.close(fig); saved.append(p5)

    # 6. Priority vs Ticket Type
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ct_type = pd.crosstab(df["type"], df["priority"])[PRIORITY_ORDER]
    ct_type.plot(kind="bar", color=PRIORITY_COLORS, ax=ax)
    ax.set_title("Priority vs. Ticket Type")
    ax.set_xlabel("Ticket Type")
    ax.set_ylabel("Number of Tickets")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Priority")
    p6 = CHARTS_DIR / "06_priority_vs_ticket_type.png"
    fig.tight_layout(); fig.savefig(p6); plt.close(fig); saved.append(p6)

    # 7. Priority vs Support Queue
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ct_queue = pd.crosstab(df["queue"], df["priority"])[PRIORITY_ORDER]
    sns.heatmap(ct_queue, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("Priority vs. Support Queue Heatmap")
    ax.set_xlabel("Priority")
    ax.set_ylabel("Support Queue")
    p7 = CHARTS_DIR / "07_priority_vs_support_queue.png"
    fig.tight_layout(); fig.savefig(p7); plt.close(fig); saved.append(p7)

    # 8. Most frequent words in ticket descriptions
    stop_words_eda = {
        "the", "and", "to", "a", "of", "in", "is", "it", "for", "i", "you", "my",
        "we", "our", "on", "with", "that", "this", "are", "be", "have", "as", "your",
        "please", "team", "support", "customer", "dear", "thank", "am", "can", "could",
        "would", "not", "an", "or", "if", "at", "from", "by", "has", "was", "been",
    }
    counter: Counter[str] = Counter()
    for text in df["ticket_text"].dropna():
        for token in str(text).split():
            if len(token) > 2 and token not in stop_words_eda:
                counter[token] += 1
    top_words = pd.DataFrame(counter.most_common(20), columns=["word", "count"])
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    sns.barplot(data=top_words, x="count", y="word", color="#2563EB", ax=ax)
    ax.set_title("Top 20 Most Frequent Words in Ticket Descriptions")
    ax.set_xlabel("Word Frequency")
    ax.set_ylabel("Word")
    p8 = CHARTS_DIR / "08_most_frequent_words.png"
    fig.tight_layout(); fig.savefig(p8); plt.close(fig); saved.append(p8)

    return saved


def generate_model_charts(eval_data: dict[str, Any], pipeline: Any) -> list[Path]:
    """Generate actual model evaluation & feature importance charts."""
    saved: list[Path] = []
    labels = eval_data["class_labels"]
    models_data = eval_data["models"]

    # 9 & 10. Confusion Matrices
    cm_specs = [
        ("DecisionTreeClassifier", "09_decision_tree_confusion_matrix.png", "Oranges"),
        ("RandomForestClassifier", "10_random_forest_confusion_matrix.png", "Blues"),
    ]
    for model_name, fname, cmap in cm_specs:
        cm = np.array(models_data[model_name]["confusion_matrix"])
        f1 = models_data[model_name]["macro_f1"]
        fig, ax = plt.subplots(figsize=(6.2, 5.0))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmap,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
        )
        ax.set_title(f"{model_name} Confusion Matrix\n(Test Macro F1 = {f1:.4f})")
        ax.set_xlabel("Predicted Priority")
        ax.set_ylabel("Actual Priority")
        out_path = CHARTS_DIR / fname
        fig.tight_layout(); fig.savefig(out_path); plt.close(fig); saved.append(out_path)

    # 11. Overall Model Comparison Chart
    metric_keys = [
        ("accuracy", "Accuracy"),
        ("macro_precision", "Macro Precision"),
        ("macro_recall", "Macro Recall"),
        ("macro_f1", "Macro F1 Score"),
    ]
    rows = []
    for model_name in ("DecisionTreeClassifier", "RandomForestClassifier"):
        for key, display in metric_keys:
            rows.append(
                {
                    "Model": model_name,
                    "Metric": display,
                    "Score": float(models_data[model_name][key]),
                }
            )
    comp_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    sns.barplot(
        data=comp_df,
        x="Metric",
        y="Score",
        hue="Model",
        palette=["#94A3B8", "#2563EB"],
        ax=ax,
    )
    ax.set_title("Model Comparison on Held-Out Test Set (n = 3,268)", pad=26)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=2,
        frameon=True,
    )
    for c in ax.containers:
        ax.bar_label(c, fmt="%.4f", padding=3, fontsize=8.5)
    p11 = CHARTS_DIR / "11_model_comparison.png"
    fig.tight_layout(); fig.savefig(p11); plt.close(fig); saved.append(p11)

    # 12. 2x2 Metric-by-Metric Comparison Breakdown
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for ax, (key, title) in zip(axes.ravel(), metric_keys):
        vals = [
            float(models_data["DecisionTreeClassifier"][key]),
            float(models_data["RandomForestClassifier"][key]),
        ]
        bars = ax.bar(
            ["Decision Tree", "Random Forest"],
            vals,
            color=["#94A3B8", "#2563EB"],
            width=0.52,
        )
        ax.set_title(f"{title} Comparison")
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Score")
        ax.bar_label(bars, fmt="%.4f", padding=3)
    fig.suptitle("Detailed Metric Comparisons (Test Set)", fontsize=13, fontweight="bold")
    p12 = CHARTS_DIR / "12_metrics_comparison_breakdown.png"
    fig.tight_layout(); fig.savefig(p12); plt.close(fig); saved.append(p12)

    # 13. Global Feature Importance (RandomForestClassifier)
    clf = pipeline.named_steps["classifier"]
    pre = pipeline.named_steps["preprocessor"]
    if hasattr(clf, "feature_importances_"):
        tfidf = pre.named_transformers_["text"].named_steps["tfidf"]
        ohe = pre.named_transformers_["categorical"].named_steps["ohe"]
        text_names = [f"tfidf: {term}" for term in tfidf.get_feature_names_out()]
        cat_names = [
            f"cat: {feat.replace('_', ': ', 1)}"
            for feat in ohe.get_feature_names_out(["type", "queue"])
        ]
        num_names = ["num: urgency_keyword_count"]
        feature_names = text_names + cat_names + num_names
        importances = clf.feature_importances_

        top_idx = np.argsort(importances)[::-1][:20]
        top_df = pd.DataFrame(
            {
                "Feature": [feature_names[i] for i in top_idx],
                "Importance": [float(importances[i]) for i in top_idx],
            }
        )
        fig, ax = plt.subplots(figsize=(9.5, 6.2))
        sns.barplot(data=top_df, x="Importance", y="Feature", color="#059669", ax=ax)
        ax.set_title(
            "Top 20 Global Feature Importances (RandomForestClassifier)\n"
            "Global tree-split importance across training data (not an individual ticket explanation)",
            fontsize=10.5,
        )
        ax.set_xlabel("Mean Decrease in Impurity")
        ax.set_ylabel("Transformed Feature")
        p13 = CHARTS_DIR / "13_feature_importance.png"
        fig.tight_layout(); fig.savefig(p13); plt.close(fig); saved.append(p13)

    return saved


def generate_all_visualizations() -> dict[str, list[Path]]:
    """Generate all diagrams and charts from real project artifacts."""
    _configure_plot_style()
    DIAGRAMS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    APP_SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    gitkeep = APP_SCREENSHOTS_DIR / ".gitkeep"
    if not gitkeep.exists():
        gitkeep.write_text("", encoding="utf-8")

    df = pd.read_csv(CLEANED_DATA_PATH)
    eval_data = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    pipeline = joblib.load(MODEL_PATH)

    workflow_path = DIAGRAMS_DIR / "project_workflow.png"
    arch_path = DIAGRAMS_DIR / "system_architecture.png"
    model_proc_path = DIAGRAMS_DIR / "model_processing_pipeline.png"

    generate_project_workflow_diagram(workflow_path)
    generate_system_architecture_diagram(arch_path)
    generate_model_processing_diagram(model_proc_path)

    dataset_charts = generate_dataset_charts(df)
    model_charts = generate_model_charts(eval_data, pipeline)

    return {
        "diagrams": [workflow_path, arch_path, model_proc_path],
        "charts": dataset_charts + model_charts,
    }


if __name__ == "__main__":
    generated = generate_all_visualizations()
    print(f"Generated {len(generated['diagrams'])} diagrams in {DIAGRAMS_DIR}")
    print(f"Generated {len(generated['charts'])} charts in {CHARTS_DIR}")
