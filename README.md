# Help Desk Ticket Priority Classifier for an IT Team

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-31%20Passed-059669?logo=pytest&logoColor=white)
![Best Macro F1](https://img.shields.io/badge/Test%20Macro%20F1-0.7817-2563EB)

A complete Machine Learning and Natural Language Processing (NLP) major project that automatically classifies IT support tickets into **Normal**, **High**, or **Urgent** priority using historical Kaggle customer support tickets, a leakage-safe Scikit-learn pipeline, human-readable explanations, and an interactive dark-theme Streamlit web dashboard.

---

## Live Application Preview

| Main Dashboard & Quick Demo Samples | Urgent Ticket Prediction (`Urgent`) |
| :---: | :---: |
| ![Main Dashboard](screenshots/app/01_main_dashboard.png) | ![Urgent Ticket Prediction](screenshots/app/04_urgent_ticket_prediction.png) |

| High Priority Prediction (`High`) | Normal Priority Prediction (`Normal`) |
| :---: | :---: |
| ![High Priority Prediction](screenshots/app/05_high_priority_prediction.png) | ![Normal Priority Prediction](screenshots/app/06_normal_priority_prediction.png) |

---

## 1. Introduction

IT support teams handle a constant flow of incoming tickets every day—ranging from routine password or billing questions to major system outages. Sorting these tickets manually takes time and can delay urgent fixes when critical requests sit in a long queue. This project applies supervised Machine Learning to read a ticket's text and metadata and automatically recommend its priority level (`Normal`, `High`, or `Urgent`).

---

## 2. Problem Statement

When support tickets arrive at an IT help desk, human agents have to read each subject and description, decide how urgent it is, and route it to the right queue. During busy hours, manual triage becomes slow and inconsistent: two agents may label similar issues differently, and urgent incidents can get buried under routine requests. The goal of this project is to build a reliable, explainable ML classifier that predicts ticket priority directly from information available at ticket submission time, without leaking post-resolution data.

---

## 3. Objectives

- Load and inspect the raw multi-language Kaggle support ticket dataset (`28,587` records).
- Filter the dataset to English-only tickets (`16,338` records) for consistent NLP modeling.
- Clean ticket text, engineer domain features, and map priority labels (`high -> Urgent`, `medium -> High`, `low -> Normal`).
- Prevent data leakage by excluding post-resolution fields (such as `answer`) and raw labels from model inputs.
- Train and compare **Decision Tree** and **Random Forest** classifiers using an 80:20 stratified split.
- Evaluate models using Accuracy, Macro Precision, Macro Recall, Confusion Matrices, Classification Reports, and **Macro F1 Score** as the primary selection metric.
- Build a reusable, honest explanation module (`src/explanation.py`) separate from model inference.
- Deploy an interactive **Streamlit** dashboard (`app/streamlit_app.py`) with Quick Demo Samples, real-time predictions, explanations, and a visualizations gallery.

---

## 4. Kaggle Dataset Source

This project uses the real Kaggle Customer Support Tickets dataset stored at:

- `dataset/raw/aa_dataset-tickets-multi-lang-5-2-50-version.csv`

No synthetic records were generated at any stage of data preparation, training, or testing.

---

## 5. Dataset Description

- **Raw Dataset Shape:** `28,587` rows × `16` columns (`subject`, `body`, `answer`, `type`, `queue`, `priority`, `language`, `version`, `tag_1` through `tag_8`).
- **Languages in Raw Dataset:** English (`en`: `16,338` rows) and German (`de`: `12,249` rows).
- **English-Only Cleaned Dataset (`dataset/processed/cleaned_tickets.csv`):** `16,338` rows × `5` columns (`ticket_text`, `type`, `queue`, `urgency_keyword_count`, `priority`).
- **Priority Label Mapping:**
  - `high` → **`Urgent`** (`6,346` tickets, `38.84%`)
  - `medium` → **`High`** (`6,618` tickets, `40.51%`)
  - `low` → **`Normal`** (`3,374` tickets, `20.65%`)
- **Excluded / Unavailable Features:** Fields such as `affected_users`, `critical_system`, and `report_hour` are **not present** in the Kaggle dataset and were therefore excluded rather than fabricated. Post-resolution columns (`answer`, `tags`, `version`) are also excluded to prevent data leakage.

For a full column-by-column breakdown, see [documentation/dataset_description.md](documentation/dataset_description.md).

---

## 6. Data Preprocessing

Data preprocessing is implemented in [src/preprocessing.py](src/preprocessing.py) (`preprocess_tickets` and `prepare_prediction_features`):

1. **English-Only Filtering:** Keeps only rows where `language == 'en'` (`16,338` rows).
2. **Duplicate Removal:** Checks and removes exact duplicate rows (`0` exact duplicates found in the English subset).
3. **Missing Value Handling:** Missing `subject` values (`2,607` rows in the English subset) and any missing `body` values are safely replaced with empty strings before text cleaning. Inside the Scikit-learn pipeline, `SimpleImputer` handles missing text, categories, and numbers at inference time.
4. **Text Cleaning (`clean_text`):** Unescapes HTML entities, removes literal `\n`/`\r`/`\t` escape sequences, strips HTML tags and URLs, converts text to lowercase, turns punctuation into spaces, and collapses extra whitespace.
5. **Target Mapping & Leakage Guard:** Maps `high/medium/low` to `Urgent/High/Normal` and drops `answer`, `tags`, `version`, `language`, and raw `priority`.

---

## 7. Exploratory Data Analysis

Exploratory Data Analysis (EDA) is performed in [notebooks/helpdesk_priority_classification.ipynb](notebooks/helpdesk_priority_classification.ipynb) across the `16,338` cleaned English tickets:

- **Class Balance:** `High` (`6,618`) and `Urgent` (`6,346`) are nearly double `Normal` (`3,374`), highlighting mild class imbalance.
- **Ticket Types:** `Incident` (`6,571`), `Request` (`4,665`), `Problem` (`3,397`), and `Change` (`1,705`).
- **Support Queues (10 total):** Led by `Technical Support` (`4,737`), `Product Support` (`3,073`), `Customer Service` (`2,410`), and `IT Support` (`1,942`), down to `General Inquiry` (`236`).
- **Urgency Keyword Counts:** `13,794` tickets have `0` matched keywords, `1,512` have `1`, `791` have `2`, `193` have `3`, `43` have `4`, `4` have `5`, and `1` has `7`.

| Priority Class Distribution | Priority vs. Support Queue |
| :---: | :---: |
| ![Priority Distribution](screenshots/charts/01_priority_distribution.png) | ![Priority vs Support Queue](screenshots/charts/07_priority_vs_support_queue.png) |

<details>
<summary>View all remaining Dataset & EDA charts (6 additional figures)</summary>

| Ticket Type Distribution | Support Queue Distribution |
| :---: | :---: |
| ![Ticket Type Distribution](screenshots/charts/02_ticket_type_distribution.png) | ![Support Queue Distribution](screenshots/charts/03_support_queue_distribution.png) |

| Urgency Keyword Distribution | Ticket Text Length Distribution |
| :---: | :---: |
| ![Urgency Keyword Distribution](screenshots/charts/04_urgency_keyword_distribution.png) | ![Ticket Text Length Distribution](screenshots/charts/05_ticket_text_length_distribution.png) |

| Priority vs. Ticket Type | Top 20 Frequent Words |
| :---: | :---: |
| ![Priority vs Ticket Type](screenshots/charts/06_priority_vs_ticket_type.png) | ![Most Frequent Words](screenshots/charts/08_most_frequent_words.png) |

</details>

---

## 8. Feature Engineering

To give our classifier clear, leakage-free signals available at ticket submission time, we construct four input features:

1. **`ticket_text`**: Cleanly combines `subject` and `body` into a single normalized text field.
2. **`urgency_keyword_count`**: Counts case-insensitive whole-word/phrase matches of 11 urgency indicators (`security breach`, `data breach`, `urgent`, `critical`, `emergency`, `outage`, `down`, `failure`, `blocked`, `unavailable`, `crash`).
3. **`type`**: Categorical ticket type (`Incident`, `Request`, `Problem`, `Change`), encoded using `OneHotEncoder(handle_unknown="ignore")`.
4. **`queue`**: Categorical support queue (10 categories), encoded using `OneHotEncoder(handle_unknown="ignore")`.

---

## 9. TF-IDF & Model Processing Pipeline

**TF-IDF (Term Frequency – Inverse Document Frequency)** converts `ticket_text` into numerical features for machine learning:

- **Term Frequency (TF)** measures how often a word or 2-word phrase appears in a ticket (using `sublinear_tf=True` so repeated boilerplate words do not dominate).
- **Inverse Document Frequency (IDF)** reduces the weight of words that appear across almost all tickets and boosts distinctive words (such as `outage`, `breach`, or `invoice`).

In [src/train.py](src/train.py), `TfidfVectorizer` (`stop_words="english"`, `max_features=5000`, `ngram_range=(1, 2)`, `min_df=2`) is combined with one-hot categorical features and scaled numerical features inside a `ColumnTransformer`, producing a `5,015`-dimension feature matrix.

![Model Processing Pipeline Diagram](screenshots/diagrams/model_processing_pipeline.png)

---

## 10. Decision Tree Classifier

A **Decision Tree Classifier** learns a flowchart of yes/no rules from training tickets (for example, checking whether a ticket belongs to the `Incident` type or has a high TF-IDF score for words like `"outage"`). It splits the data step by step to separate `Normal`, `High`, and `Urgent` tickets. While simple and fast to train, a single deep tree can memorize noise in a 5,000-feature TF-IDF space, which limits generalization on unseen test tickets.

---

## 11. Random Forest Classifier

A **Random Forest Classifier** improves upon a single Decision Tree by building an ensemble of **200 Decision Trees** (`n_estimators=200`). Each tree is trained on a bootstrap sample of the training data and considers a random subset of features at each split. At prediction time, all 200 trees combine their class probability votes. We also use `class_weight="balanced"` so the smaller `Normal` class is weighted fairly during splits, substantially reducing overfitting and boosting test Macro F1.

---

## 12. Model Training

Training is handled by [src/train.py](src/train.py):

- **Split:** `80:20` stratified train-test split (`13,070` training rows, `3,268` test rows, `random_state=42`, `stratify=y`).
- **No Data Leakage:** Each model is wrapped in a Scikit-learn `Pipeline([("preprocessor", ColumnTransformer), ("classifier", estimator)])` and `.fit()` is called strictly on `(X_train, y_train)`.
- **Saved Outputs:**
  - `models/best_priority_model.pkl` (full preprocessing + classification pipeline saved via Joblib)
  - `models/model_evaluation.json` (metrics, split metadata, confusion matrices, and classification reports)
  - `models/model_comparison.csv` (sorted test-set comparison table)

---

## 13. Model Evaluation

Both fitted pipelines are evaluated strictly on the `3,268` held-out test tickets using **Accuracy**, **Macro Precision**, **Macro Recall**, **Macro F1 Score**, **Confusion Matrices**, and **Per-Class Classification Reports**.

| Decision Tree Confusion Matrix | Random Forest Confusion Matrix |
| :---: | :---: |
| ![Decision Tree Confusion Matrix](screenshots/charts/09_decision_tree_confusion_matrix.png) | ![Random Forest Confusion Matrix](screenshots/charts/10_random_forest_confusion_matrix.png) |

---

## 14. Macro F1 Score

**Macro F1 Score** calculates the F1 score (the harmonic mean of Precision and Recall) separately for `Normal`, `High`, and `Urgent`, and then takes their **unweighted average**. Because `Normal` tickets (`20.65%`) appear roughly half as often as `High` (`40.51%`) or `Urgent` (`38.84%`), plain Accuracy can hide weak performance on the minority class. Macro F1 treats all three priority levels equally and is therefore our primary model selection metric.

---

## 15. Model Comparison

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 Score |
| :--- | :---: | :---: | :---: | :---: |
| **RandomForestClassifier** | **0.7876** | **0.7865** | **0.7777** | **0.7817** |
| DecisionTreeClassifier | 0.6248 | 0.6111 | 0.6111 | 0.6110 |

`RandomForestClassifier` outperforms `DecisionTreeClassifier` by **+0.1707 Macro F1** and was automatically selected and saved to `models/best_priority_model.pkl`. Full per-class numbers are documented in [documentation/model_comparison.md](documentation/model_comparison.md).

| Overall Model Comparison | Top 20 Global Feature Importances |
| :---: | :---: |
| ![Model Comparison](screenshots/charts/11_model_comparison.png) | ![Global Feature Importance](screenshots/charts/13_feature_importance.png) |

<details>
<summary>View Metric-by-Metric Breakdown Chart</summary>

![Detailed Metrics Comparison](screenshots/charts/12_metrics_comparison_breakdown.png)

</details>

---

## 16. Streamlit Application

The interactive web app in [app/streamlit_app.py](app/streamlit_app.py) provides an IT helpdesk triage dashboard:

- **Quick Demo Samples:** Three one-click buttons (`Load Urgent Sample`, `Load Medium Priority Sample`, `Load Low Priority Sample`) that populate editable inputs (`Ticket Subject`, `Ticket Description`, `Ticket Type`, `Support Queue`).
- **Prediction Result UI:** Compact priority result card (**Red** for `Urgent`, **Orange** for `High`, **Green** for `Normal`), quick metrics (`Urgency Keyword Count`, `Selected ML Model`), explanation card (`Why did the model predict this?`), horizontal probability progress bars (`predict_proba`), and submitted ticket details.
- **Model Performance Panel:** Reads `models/model_evaluation.json` to display Accuracy, Macro Precision, Macro Recall, Macro F1 Score, comparison table, and confusion matrix.
- **Project Visualizations & Screenshots Gallery:** Six-tab gallery displaying architecture diagrams (`screenshots/diagrams/`), actual dataset & model evaluation charts (`screenshots/charts/`), and live application screenshots (`screenshots/app/`).

---

## 17. Prediction Explanation

Prediction explanations are generated by [src/explanation.py](src/explanation.py), kept completely separate from model prediction logic:

- Mentions the predicted priority, exact matched urgency keywords (when present), urgency keyword count, ticket type, support queue, and description word count.
- Triggers an **Urgent Priority Alert** warning for `Urgent` predictions.
- Never invents missing fields or claims affected user counts, critical system involvement, or report-hour effects.
- Includes a clear disclaimer noting that the text summary reflects observed ticket inputs and is not an exact internal model feature attribution.

---

## 18. Project Architecture & Workflow

The system follows a clean two-stage architecture:
1. **Offline Pipeline:** Raw Kaggle CSV → English filtering & cleaning (`src/preprocessing.py`) → Stratified split + `ColumnTransformer` + Model comparison & selection (`src/train.py`) → Saved `.pkl`, `.json`, and `.csv` artifacts in `models/`.
2. **Online Inference UI:** User submits raw ticket in Streamlit (`app/streamlit_app.py`) → `prepare_prediction_features` → `best_priority_model.pkl` predicts priority → `build_explanation_bundle` (`src/explanation.py`) generates grounded explanation & alerts.

![System Architecture Diagram](screenshots/diagrams/system_architecture.png)

<details>
<summary>View 12-Step Project Workflow Diagram</summary>

<p align="center">
  <img src="screenshots/diagrams/project_workflow.png" alt="Project Workflow Diagram" width="460" />
</p>

</details>

See [documentation/project_architecture.md](documentation/project_architecture.md) for full component details.

---

## 19. Folder Structure

```text
helpdesk-ticket-priority-classifier/
├── app/
│   └── streamlit_app.py                     # Streamlit IT helpdesk dashboard
├── dataset/
│   ├── raw/
│   │   └── aa_dataset-tickets-multi-lang-5-2-50-version.csv
│   └── processed/
│       ├── english_tickets.csv              # Filtered English subset (16,338 rows)
│       └── cleaned_tickets.csv              # Cleaned model-ready dataset (16,338 rows)
├── documentation/
│   ├── dataset_description.md               # Dataset schema, counts, and exclusions
│   ├── dataset_inspection_report.md         # Observed inspection report
│   ├── demo_evidence.md                     # Recorded demo predictions & checklist
│   ├── model_comparison.md                  # Detailed model evaluation & comparison
│   ├── presentation_speaker_notes.md        # Presentation speaker notes
│   ├── presentation_structure.md            # Slide deck outline
│   ├── project_architecture.md              # End-to-end architecture & data flow
│   ├── quarterly_priority_review.md         # Operational review & retraining guide
│   ├── report_structure.md                  # Major project report outline
│   └── testing_report.md                    # Pytest execution results
├── models/
│   ├── best_priority_model.pkl              # Saved preprocessing + RandomForest pipeline
│   ├── model_comparison.csv                 # Test-set model comparison table
│   └── model_evaluation.json                # Complete test evaluation metrics
├── notebooks/
│   └── helpdesk_priority_classification.ipynb # End-to-end 21-section ML notebook
├── presentation/
│   ├── ML_Major_Project_Presentation.pdf    # Final presentation deck (PDF)
│   └── ML_Major_Project_Presentation.pptx   # Final presentation deck (PowerPoint)
├── report/
│   ├── ML_Major_Project_Report.pdf          # Final project report (PDF)
│   └── ML_Major_Project_Report.docx         # Final project report (Word)
├── screenshots/
│   ├── app/                                 # Real captured Streamlit UI screenshots
│   ├── charts/                              # Dataset & model evaluation charts (13 PNGs)
│   └── diagrams/                            # Workflow, architecture & pipeline diagrams (3 PNGs)
├── src/
│   ├── __init__.py
│   ├── explanation.py                       # Grounded prediction explanations & alerts
│   ├── generate_visualizations.py           # Generates diagrams and charts from real artifacts
│   ├── inspect_dataset.py                   # Initial raw dataset inspection script
│   ├── preprocessing.py                     # Text cleaning & feature preparation
│   └── train.py                             # Training, evaluation, and model saving
├── tests/
│   ├── test_dataset_and_preprocessing.py    # Dataset & preprocessing pytest suite
│   ├── test_explanation.py                  # Explanation & warning tests
│   ├── test_streamlit_app.py                # Streamlit AppTest UI & prediction tests
│   └── test_training_and_models.py          # Training, split, Macro F1 & artifact tests
├── pytest.ini                               # Pytest configuration (pythonpath = .)
├── QUICKSTART.md                            # Beginner-friendly setup guide
├── README.md
└── requirements.txt
```

---

## 20. Installation

1. **Clone or open the repository** and navigate to the project root:
   ```bash
   cd helpdesk-ticket-priority-classifier
   ```
2. **Create and activate a Python virtual environment** (recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 21. Execution Instructions

Run all commands from the **project root** (see [QUICKSTART.md](QUICKSTART.md) for a concise walkthrough):

1. **Preprocess English tickets into cleaned model features:**
   ```bash
   python -m src.preprocessing
   ```
2. **Train and evaluate models, and save the best pipeline:**
   ```bash
   python -m src.train
   ```
3. **Generate project diagrams and dataset/model charts:**
   ```bash
   python -m src.generate_visualizations
   ```
4. **Run the automated test suite:**
   ```bash
   pytest -v
   ```
5. **Launch the Streamlit web application:**
   ```bash
   streamlit run app/streamlit_app.py
   ```
6. **(Optional) Explore or re-run the complete ML notebook:**
   Open [notebooks/helpdesk_priority_classification.ipynb](notebooks/helpdesk_priority_classification.ipynb) in Jupyter or VS Code and run all cells sequentially.

---

## 22. Results

On the `3,268`-ticket stratified test split:

- **`RandomForestClassifier` (Selected Model):**
  - Accuracy: `0.7876`
  - Macro Precision: `0.7865`
  - Macro Recall: `0.7777`
  - Macro F1 Score: `0.7817`
  - Per-class F1: `Normal` = `0.7512`, `High` = `0.7839`, `Urgent` = `0.8102`
- **`DecisionTreeClassifier` (Baseline):**
  - Accuracy: `0.6248`
  - Macro Precision: `0.6111`
  - Macro Recall: `0.6111`
  - Macro F1 Score: `0.6110`
  - Per-class F1: `Normal` = `0.5334`, `High` = `0.6269`, `Urgent` = `0.6726`
- **Automated Testing:** `31 / 31` `pytest` tests passed (`0` failures). See [documentation/testing_report.md](documentation/testing_report.md).

---

## 23. Limitations

- **English-Only Scope:** Only `16,338` English tickets are modeled; the `12,249` German tickets in the raw CSV are excluded.
- **Missing Contextual Metadata:** Operational fields like `affected_users`, `critical_system`, and `report_hour` are absent from the Kaggle dataset, so predictions rely solely on ticket text, urgency keyword count, type, and queue.
- **Keyword List Dependence:** `urgency_keyword_count` checks a fixed list of 11 terms; newly emerging jargon or abbreviations are only captured via TF-IDF if present in training data.
- **Explanation Scope:** `src/explanation.py` provides an honest, input-based summary rather than tree-level SHAP or LIME feature attributions.

---

## 24. Future Scope

- Extend support to German or multilingual tickets using multilingual embeddings or language-specific models.
- Periodically retrain the model and update urgency keywords through a structured [Quarterly Priority Review](documentation/quarterly_priority_review.md).
- Experiment with linear/margin classifiers (such as Logistic Regression or LinearSVC) and hyperparameter tuning via cross-validation on `X_train`.
- Integrate SHAP or permutation-based feature importance into the Streamlit UI for token-level explanations.
- Connect the Streamlit triage flow to a live ticketing webhook or database (JIRA, ServiceNow, or Zendesk).

---

## 25. Conclusion

This project demonstrates a complete, practical Machine Learning workflow—from raw multilingual Kaggle ticket inspection and leakage-safe preprocessing to model training, Macro F1 selection, grounded explanation generation, automated `pytest` verification, and an interactive Streamlit interface. Comparing a single `DecisionTreeClassifier` (`0.6110` Macro F1) against an ensemble `RandomForestClassifier` (`0.7817` Macro F1) confirms that combining TF-IDF text features with structured metadata in a balanced tree ensemble substantially improves multi-class IT ticket prioritization.
