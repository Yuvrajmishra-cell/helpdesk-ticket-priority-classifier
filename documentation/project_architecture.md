# Project Architecture

## 1. System Overview

The **Help Desk Ticket Priority Classifier** is organized into two decoupled workflows:

1. **Offline Data Preparation, Training & Evaluation** (`src/preprocessing.py`, `src/train.py`, `notebooks/helpdesk_priority_classification.ipynb`)
2. **Online Interactive Inference & Explanation** (`app/streamlit_app.py`, `src/explanation.py`)

Both workflows share the exact same text-cleaning and feature-building functions (`prepare_prediction_features`, `clean_text`, `count_urgency_keywords`) and the exact same serialized Scikit-learn `Pipeline` (`models/best_priority_model.pkl`), ensuring zero training-serving skew.

---

## 2. Architecture Flow

```mermaid
flowchart LR
    A["Raw Kaggle CSV (28,587 rows)"] --> B["English Filtering (language == 'en' -> 16,338 rows)"]
    B --> C["Data Cleaning & Feature Engineering (src/preprocessing.py)"]
    C --> D["cleaned_tickets.csv (4 features + mapped priority)"]
    D --> E["80:20 Stratified Split (src/train.py)"]
    E --> F["ColumnTransformer + Classifiers (DecisionTree & RandomForest)"]
    F --> G["Test Evaluation (Macro F1 Selection)"]
    G --> H["models/best_priority_model.pkl & model_evaluation.json"]

    U["User Input in Streamlit (Subject, Body, Type, Queue)"] --> P["prepare_prediction_features (src/preprocessing.py)"]
    P --> H
    H --> Y["Predicted Priority & Probabilities"]
    Y --> X["build_explanation_bundle (src/explanation.py)"]
    U --> X
    X --> UI["Streamlit Result Cards & Urgent Alerts (app/streamlit_app.py)"]
```

---

## 3. Component Responsibilities

| Component | File | Responsibility |
| :--- | :--- | :--- |
| **Dataset Inspection** | [src/inspect_dataset.py](file:///Users/yuvrajmishra/ML-PROJECT/helpdesk-ticket-priority-classifier/src/inspect_dataset.py) | Inspects raw CSV schema, missing counts, and language distribution; writes English-only subset. |
| **Preprocessing & Feature Engineering** | [src/preprocessing.py](file:///Users/yuvrajmishra/ML-PROJECT/helpdesk-ticket-priority-classifier/src/preprocessing.py) | Cleans text, combines `subject` + `body` into `ticket_text`, counts `urgency_keyword_count`, maps `high/medium/low` to `Urgent/High/Normal`, and provides `prepare_prediction_features` for raw inference. |
| **Training & Selection** | [src/train.py](file:///Users/yuvrajmishra/ML-PROJECT/helpdesk-ticket-priority-classifier/src/train.py) | Builds leakage-safe `ColumnTransformer` (`TfidfVectorizer`, `OneHotEncoder`, `StandardScaler`), performs 80:20 stratified split, trains `DecisionTreeClassifier` and `RandomForestClassifier`, evaluates on test data, selects highest Macro F1 (`RandomForestClassifier`, `0.7817`), and saves `.pkl`, `.json`, `.csv`. |
| **Explanation Engine** | [src/explanation.py](file:///Users/yuvrajmishra/ML-PROJECT/helpdesk-ticket-priority-classifier/src/explanation.py) | Kept separate from model inference; creates grounded human-readable summaries from actual inputs, detects matched urgency keywords, and builds `Urgent` warning alerts without fabricating missing fields or claiming exact feature attributions. |
| **Web Dashboard** | [app/streamlit_app.py](file:///Users/yuvrajmishra/ML-PROJECT/helpdesk-ticket-priority-classifier/app/streamlit_app.py) | Loads `models/best_priority_model.pkl` and `models/model_evaluation.json`, populates dropdowns from the fitted `OneHotEncoder`, validates inputs, runs prediction, and renders color-coded result cards and test metrics. |
| **Automated Tests** | [tests/](file:///Users/yuvrajmishra/ML-PROJECT/helpdesk-ticket-priority-classifier/tests/) | `31` `pytest` tests verifying dataset integrity, preprocessing, leakage-free training, Macro F1 calculation, explanation safety, demo samples, visualization rendering, and Streamlit behavior. |

---

## 4. Data Leakage & Safety Safeguards

1. **Post-Resolution Columns Excluded:** `answer`, `tag_1`–`tag_8`, `version`, and raw `priority` are never placed in `X`.
2. **Absent Domain Fields Excluded:** `affected_users`, `critical_system`, and `report_hour` do not exist in the Kaggle dataset and are never synthesized.
3. **Training-Only Fitting:** `TfidfVectorizer`, `OneHotEncoder`, `SimpleImputer`, and `StandardScaler` live inside the Scikit-learn `Pipeline` and are fit exclusively on `X_train` after the 80:20 stratified split.
4. **Training-Serving Parity:** `app/streamlit_app.py` calls `prepare_prediction_features` from `src/preprocessing.py` and passes the DataFrame directly into the saved `Pipeline`.
5. **Explanation Separation:** `src/explanation.py` never imports or invokes the ML model and clearly states that explanations summarize observed ticket inputs rather than exact internal tree attributions.
