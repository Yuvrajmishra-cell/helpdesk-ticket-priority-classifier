# Quickstart Guide

Follow these steps from the **project root directory** (`helpdesk-ticket-priority-classifier/`) to set up and run the Help Desk Ticket Priority Classifier.

---

## 1. Set Up the Python Environment

Create and activate a virtual environment (skip if already active):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install all required dependencies:

```bash
pip install -r requirements.txt
```

---

## 2. Verify the Raw Dataset Is in Place

Make sure the Kaggle dataset CSV is saved in `dataset/raw/`:

- `dataset/raw/aa_dataset-tickets-multi-lang-5-2-50-version.csv`

*(Optional)* Inspect the raw dataset and regenerate the English subset (`dataset/processed/english_tickets.csv`):

```bash
python -m src.inspect_dataset
```

---

## 3. Prepare the Cleaned Dataset

Clean ticket text, count urgency keywords, map priority labels (`high -> Urgent`, `medium -> High`, `low -> Normal`), and save `dataset/processed/cleaned_tickets.csv`:

```bash
python -m src.preprocessing
```

---

## 4. Train and Evaluate the ML Models

Run the training pipeline (`DecisionTreeClassifier` and `RandomForestClassifier` on an 80:20 stratified split) and save the best pipeline (`RandomForestClassifier`) to `models/`:

```bash
python -m src.train
```

Generated files:
- `models/best_priority_model.pkl`
- `models/model_comparison.csv`
- `models/model_evaluation.json`

---

## 5. Run the Automated Tests

Verify dataset integrity, preprocessing, model training, explanations, and Streamlit UI logic:

```bash
pytest -v
```

---

## 6. Launch the Streamlit Web App

Start the interactive IT helpdesk dashboard:

```bash
streamlit run app/streamlit_app.py
```

Open the local URL printed in your terminal (typically `http://localhost:8501`), enter a **Ticket Subject**, **Ticket Description**, **Ticket Type**, and **Support Queue**, and click **Predict Ticket Priority**.
