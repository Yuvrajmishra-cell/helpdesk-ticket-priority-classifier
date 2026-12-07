# Quarterly Priority Review Guide

A Machine Learning priority classifier is not a "train once and forget" system. Real IT environments evolve over time—causing **data drift** (changes in ticket wording and metadata) and **concept drift** (changes in which issues count as `Urgent`, `High`, or `Normal`). Conducting a **Quarterly Priority Review** keeps the classifier accurate, safe, and aligned with IT team needs.

---

## 1. Key Areas Reviewed Every Quarter

### 1.1 Changes in IT Infrastructure
- **Why it matters:** Organizations regularly migrate servers to the cloud, adopt new SaaS platforms, retire legacy tools, or deploy new VPN and authentication systems.
- **Impact on the model:** New service names, error codes, and system terms appear in ticket descriptions (`ticket_text`) that were absent from the original TF-IDF vocabulary (`max_features=5000`). Likewise, newly created support queues or ticket types may not be in the existing `OneHotEncoder` categories and would be ignored until retrained.
- **Action:** Review recent tickets mentioning newly deployed services and verify whether the TF-IDF vocabulary and `queue`/`type` categories in `src/train.py` need updating through retraining.

### 1.2 New Security Threats
- **Why it matters:** Attack techniques, phishing campaigns, zero-day vulnerabilities, and ransomware indicators evolve rapidly.
- **Impact on the model:** Currently, `src/preprocessing.py` tracks 11 urgency keywords/phrases (`security breach`, `data breach`, `urgent`, `critical`, `emergency`, `outage`, `down`, `failure`, `blocked`, `unavailable`, `crash`). Emerging security phrases (such as new MFA bypass alerts, token compromise, or newly named threat types) might receive `urgency_keyword_count = 0` and be under-prioritized if not added.
- **Action:** Audit security-related misclassifications with the IT security team each quarter, expand `URGENCY_KEYWORDS` in `src/preprocessing.py` where warranted, and retrain the pipeline.

### 1.3 Changing Business Requirements
- **Why it matters:** Service Level Agreements (SLAs), compliance rules, and organizational priorities shift across quarters (for example, peak tax/billing periods making `Billing and Payments` issues higher priority, or a product launch raising urgency for `Product Support`).
- **Impact on the model:** Historical labels (`high -> Urgent`, `medium -> High`, `low -> Normal`) reflect past business rules. If management reclassifies certain request types as higher or lower priority, the model will keep following old rules until retrained on newly labeled tickets.
- **Action:** Re-verify the priority mapping and SLA definitions with IT team leads and retrain using recent, agent-verified ticket labels.

### 1.4 Changes in Support Workload
- **Why it matters:** Staffing levels, team reorganizations, and seasonal ticket spikes change how much load each support queue (`Technical Support`, `IT Support`, `Customer Service`, etc.) can handle.
- **Impact on the model:** If the classifier over-predicts `Urgent` (false positives), urgent queues become flooded and real emergencies wait longer. Conversely, missing `Urgent` tickets (false negatives) violates response targets.
- **Action:** Inspect the quarterly confusion matrix and per-class Recall/Precision on newly resolved tickets—especially checking `Urgent` recall (`0.8156` in initial evaluation) and `Normal` precision (`0.7799`)—to verify workload balance across queues.

### 1.5 Changes in Ticket Patterns
- **Why it matters:** Users change how they write tickets over time (for instance, using automated templates, chatbot summaries, or new shorthand), and class proportions (`Normal`: `20.65%`, `High`: `40.51%`, `Urgent`: `38.84%`) can shift.
- **Impact on the model:** Macro F1 Score (`0.7817` on initial test split) can degrade silently if ticket phrasing shifts or one priority class grows/shrinks significantly.
- **Action:** Sample recently resolved tickets, compare human-assigned priority against model predictions, track Macro F1 over time, and run `python src/train.py` whenever Macro F1 drops below an acceptable threshold.

---

## 2. Practical Quarterly Review Checklist

1. **Collect New Ground-Truth Tickets:** Export the past quarter's resolved tickets along with agent-confirmed priority labels (excluding `answer` and post-resolution fields to prevent leakage).
2. **Audit Misclassifications:** Review cases where `Urgent` was predicted as `Normal` or `Normal` was predicted as `Urgent`.
3. **Update Preprocessing & Keywords:** Review `URGENCY_KEYWORDS` in `src/preprocessing.py` for new infrastructure/security terms.
4. **Retrain & Compare:** Run `python src/train.py` and compare the new `models/model_evaluation.json` Macro F1 against the previous quarter's baseline (`0.7817`).
5. **Run Automated Tests:** Execute `pytest -v` before deploying updated `models/best_priority_model.pkl` to the Streamlit app (`app/streamlit_app.py`).
