# Model Comparison Report

## 1. Evaluation Setup

- **Dataset:** `dataset/processed/cleaned_tickets.csv` (`16,338` English tickets)
- **Train-Test Split:** `80:20` stratified split (`random_state=42`)
  - Training set: `13,070` rows
  - Held-out test set: `3,268` rows
- **Preprocessing Fit:** `ColumnTransformer` (`TfidfVectorizer` with `max_features=5000` + `OneHotEncoder(handle_unknown='ignore')` + `SimpleImputer`/`StandardScaler`) fit **strictly on training data** inside each model pipeline.
- **Primary Selection Metric:** **Macro F1 Score** on the held-out test set, because `Normal` (`20.65%`) has roughly half as many tickets as `High` (`40.51%`) and `Urgent` (`38.84%`), and Macro F1 weights all three classes equally.

---

## 2. Overall Test-Set Comparison

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 Score |
| :--- | :---: | :---: | :---: | :---: |
| **RandomForestClassifier** (`n_estimators=200`, `class_weight="balanced"`) | **0.7876** | **0.7865** | **0.7777** | **0.7817** |
| DecisionTreeClassifier (`random_state=42`) | 0.6248 | 0.6111 | 0.6111 | 0.6110 |

- **Selected Model:** **`RandomForestClassifier`** (higher test Macro F1 by **`+0.1707`**).
- **Artifacts Saved:** `models/best_priority_model.pkl`, `models/model_comparison.csv`, `models/model_evaluation.json`.

---

## 3. Per-Class Performance Breakdown

### DecisionTreeClassifier
| Priority Class | Precision | Recall | F1 Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Normal` | `0.5292` | `0.5378` | `0.5334` | `675` |
| `High` | `0.6188` | `0.6352` | `0.6269` | `1,324` |
| `Urgent` | `0.6852` | `0.6604` | `0.6726` | `1,269` |

**Confusion Matrix** (rows = actual `Normal`, `High`, `Urgent`; columns = predicted `Normal`, `High`, `Urgent`):

| Actual \ Predicted | `Normal` | `High` | `Urgent` |
| :--- | :---: | :---: | :---: |
| **`Normal`** | `363` | `205` | `107` |
| **`High`** | `205` | `841` | `278` |
| **`Urgent`** | `118` | `313` | `838` |

### RandomForestClassifier
| Priority Class | Precision | Recall | F1 Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Normal` | `0.7799` | `0.7244` | `0.7512` | `675` |
| `High` | `0.7749` | `0.7931` | `0.7839` | `1,324` |
| `Urgent` | `0.8048` | `0.8156` | `0.8102` | `1,269` |

**Confusion Matrix** (rows = actual `Normal`, `High`, `Urgent`; columns = predicted `Normal`, `High`, `Urgent`):

| Actual \ Predicted | `Normal` | `High` | `Urgent` |
| :--- | :---: | :---: | :---: |
| **`Normal`** | `489` | `121` | `65` |
| **`High`** | `88` | `1,050` | `186` |
| **`Urgent`** | `50` | `184` | `1,035` |

---

## 4. Key Takeaways

1. **Ensemble Advantage:** A single Decision Tree overfits high-dimensional TF-IDF features (`5,000` text dimensions), yielding `0.6110` Macro F1. Averaging 200 randomized trees with `class_weight="balanced"` substantially reduces variance and improves every class's F1 score by `0.13` to `0.22`.
2. **Error Pattern:** Most remaining errors in `RandomForestClassifier` occur between adjacent severity tiers (`High` vs `Urgent`: `186` and `184` tickets) rather than extreme flips (`Normal` misclassified as `Urgent`: only `65` out of `675`; `Urgent` misclassified as `Normal`: only `50` out of `1,269`).
