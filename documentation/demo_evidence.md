# Demonstration Evidence — Streamlit Ticket Priority Predictions

This document records three realistic support-ticket demonstrations executed directly through [app/streamlit_app.py](file:///Users/yuvrajmishra/ML-PROJECT/helpdesk-ticket-priority-classifier/app/streamlit_app.py) using the trained pipeline ([models/best_priority_model.pkl](file:///Users/yuvrajmishra/ML-PROJECT/helpdesk-ticket-priority-classifier/models/best_priority_model.pkl), `RandomForestClassifier`, test Macro F1 = `0.7817`). All predictions, probabilities, alert banners, and explanations below are the exact unedited outputs produced by the application.

---

## Example 1: Urgent Server Outage / Security Incident

### Input Details
- **Ticket Subject:** `URGENT: Production Authentication Server Outage`
- **Ticket Description:** `Our primary authentication portal is completely down after an unexpected system crash. Users are blocked from logging in and we suspect a critical service failure.`
- **Ticket Type:** `Incident`
- **Support Queue:** `Service Outages and Maintenance`

### Actual Model Output (Streamlit Application)
- **Predicted Priority:** **`Urgent`**
- **Urgency Keyword Count:** `7` (`'urgent'`, `'outage'`, `'down'`, `'crash'`, `'blocked'`, `'critical'`, `'failure'`)
- **Model Class Probabilities:** `Urgent`: `0.865` | `High`: `0.095` | `Normal`: `0.040`
- **Alert Banner Displayed (`st.error` — Red):**
  > Urgent Priority Alert: This ticket was classified as Urgent and should be prioritized for immediate triage. Target support queue: Service Outages and Maintenance. Ticket type: Incident. Urgency indicators detected (7 occurrence(s)): 'urgent', 'outage', 'down', 'crash', 'blocked', 'critical', 'failure'.

### Actual Prediction Explanation
> The model classified this ticket as Urgent. The description contains 7 urgency-related indicator(s) ('urgent', 'outage', 'down', 'crash', 'blocked', 'critical', 'failure'), suggesting that immediate attention may be required. Observed inputs — Ticket type: Incident; Support queue: Service Outages and Maintenance; Description provided (30 cleaned words); Urgency keyword count: 7. Note: This explanation summarizes the observed ticket inputs alongside the predicted priority and is not an exact internal model feature attribution.

### Screenshot Placeholder
```text
[Insert browser screenshot here after capturing from `streamlit run app/streamlit_app.py`]
Recommended path: screenshots/demo_01_urgent_prediction.png
```

---

## Example 2: High-Priority Software or Network Problem

### Input Details
- **Ticket Subject:** `Intermittent VPN Disconnects and Slow Network Synchronization`
- **Ticket Description:** `Multiple office workstations are experiencing repeated VPN drops and delayed file synchronization with the internal server since yesterday morning. Reconnecting temporarily helps but the network error keeps returning.`
- **Ticket Type:** `Problem`
- **Support Queue:** `Technical Support`

### Actual Model Output (Streamlit Application)
- **Predicted Priority:** **`High`**
- **Urgency Keyword Count:** `0`
- **Model Class Probabilities:** `High`: `0.425` | `Urgent`: `0.375` | `Normal`: `0.200`
- **Alert Banner Displayed (`st.warning` — Orange/Amber):**
  > High Priority Notice: This ticket should be reviewed promptly by the assigned support team.

### Actual Prediction Explanation
> The model classified this ticket as High. The issue should be reviewed soon by the Technical Support support team. Observed inputs — Ticket type: Problem; Support queue: Technical Support; Description provided (35 cleaned words); Urgency keyword count: 0. Note: This explanation summarizes the observed ticket inputs alongside the predicted priority and is not an exact internal model feature attribution.

### Screenshot Placeholder
```text
[Insert browser screenshot here after capturing from `streamlit run app/streamlit_app.py`]
Recommended path: screenshots/demo_02_high_prediction.png
```

---

## Example 3: Normal Information Request / Minor Issue

### Input Details
- **Ticket Subject:** `Request for Software User Guide and Onboarding Documentation`
- **Ticket Description:** `Hello support team, could you please share the PDF user manual and onboarding guide for new team members who are learning how to use the project portal? Thank you.`
- **Ticket Type:** `Request`
- **Support Queue:** `Customer Service`

### Actual Model Output (Streamlit Application)
- **Predicted Priority:** **`Normal`**
- **Urgency Keyword Count:** `0`
- **Model Class Probabilities:** `Normal`: `0.495` | `High`: `0.380` | `Urgent`: `0.125`
- **Alert Banner Displayed (`st.success` — Green):**
  > Normal Priority Notice: This ticket can be processed through the regular support queue.

### Actual Prediction Explanation
> The model classified this ticket as Normal. It can be handled through the regular Customer Service queue. Observed inputs — Ticket type: Request; Support queue: Customer Service; Description provided (37 cleaned words); Urgency keyword count: 0. Note: This explanation summarizes the observed ticket inputs alongside the predicted priority and is not an exact internal model feature attribution.

### Screenshot Placeholder
```text
[Insert browser screenshot here after capturing from `streamlit run app/streamlit_app.py`]
Recommended path: screenshots/demo_03_normal_prediction.png
```

---

## How to Capture Real Browser Screenshots

1. Launch the app from the project root:
   ```bash
   streamlit run app/streamlit_app.py
   ```
2. Open the local URL shown in the terminal (default `http://localhost:8501`).
3. Enter each example's exact Subject, Description, Ticket Type, and Support Queue above, click **Predict Ticket Priority**, and save screenshots into `screenshots/`.

---

## College Submission Screenshot Checklist

- [ ] **1. Dashboard Home & Input Form** (`screenshots/01_app_home_form.png`): Full view showing project title, subtitle, sidebar navigation, and empty ticket submission form.
- [ ] **2. Urgent Prediction Result** (`screenshots/demo_01_urgent_prediction.png`): Example 1 showing red Urgent card, `Urgent Priority Alert` banner, urgency keyword count (`7`), probabilities, and explanation.
- [ ] **3. High Prediction Result** (`screenshots/demo_02_high_prediction.png`): Example 2 showing amber/orange High card, `High Priority Notice` banner, probabilities, and explanation.
- [ ] **4. Normal Prediction Result** (`screenshots/demo_03_normal_prediction.png`): Example 3 showing green Normal card, `Normal Priority Notice` banner, probabilities, and explanation.
- [ ] **5. Input Validation Error** (`screenshots/05_validation_error.png`): Clicking **Predict Ticket Priority** with blank Subject and Description showing the validation error message.
- [ ] **6. Model Performance Dashboard** (`screenshots/06_model_performance.png`): Showing selected model (`RandomForestClassifier`), Accuracy (`0.7876`), Macro Precision (`0.7865`), Macro Recall (`0.7777`), Macro F1 (`0.7817`), model comparison table, and expanded confusion matrix.
- [ ] **7. Notebook Visualizations** (`screenshots/07_notebook_eda_and_cm.png`): Screenshots from `notebooks/helpdesk_priority_classification.ipynb` showing priority distribution, confusion matrices, and Macro F1 comparison bar chart.
- [ ] **8. Terminal Execution & Pytest Output** (`screenshots/08_terminal_train_and_tests.png`): Terminal output of `python -m src.train` and the latest `.venv/bin/pytest -v` run (`31 passed`).
