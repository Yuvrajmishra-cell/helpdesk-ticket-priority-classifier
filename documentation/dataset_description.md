# Dataset Description

## 1. Raw Kaggle Dataset Overview

- **Source File:** `dataset/raw/aa_dataset-tickets-multi-lang-5-2-50-version.csv`
- **Total Records:** `28,587` rows × `16` columns
- **Columns:** `subject`, `body`, `answer`, `type`, `queue`, `priority`, `language`, `version`, `tag_1`, `tag_2`, `tag_3`, `tag_4`, `tag_5`, `tag_6`, `tag_7`, `tag_8`

### Raw Language Distribution
| Language | Record Count | Share |
| :--- | :---: | :---: |
| `en` (English) | `16,338` | `57.15%` |
| `de` (German) | `12,249` | `42.85%` |

### Raw Priority Distribution (All Languages)
| Raw Label | Record Count |
| :--- | :---: |
| `medium` | `11,515` |
| `high` | `11,178` |
| `low` | `5,894` |

---

## 2. English-Only Filtering & Cleaning

After filtering to `language == 'en'`, the intermediate dataset (`dataset/processed/english_tickets.csv`) contains **`16,338` rows × `16` columns** with **`0` exact duplicate rows**.

Missing values observed in the English subset before cleaning:
- `subject`: `2,607` missing
- `answer`: `3` missing (column excluded from modeling)
- `tag_2` to `tag_8`: `6` to `16,057` missing (columns excluded from modeling)
- `body`, `type`, `queue`, `priority`, `language`, `version`, `tag_1`: `0` missing

In `src/preprocessing.py`, missing `subject` or `body` values are safely converted to empty strings before text normalization and combined into `ticket_text`. No synthetic rows are ever created.

---

## 3. Priority Label Mapping

The original priority column is remapped to clear IT helpdesk operational labels:

| Original Kaggle Label | Mapped Target Label | English Ticket Count | Percentage |
| :--- | :--- | :---: | :---: |
| `high` | **`Urgent`** | `6,346` | `38.84%` |
| `medium` | **`High`** | `6,618` | `40.51%` |
| `low` | **`Normal`** | `3,374` | `20.65%` |
| **Total** | | **`16,338`** | **`100.00%`** |

---

## 4. Cleaned Dataset Schema (`dataset/processed/cleaned_tickets.csv`)

- **Shape:** `16,338` rows × `5` columns (`0` missing values)

| Column | Role | Data Type | Description |
| :--- | :--- | :--- | :--- |
| `ticket_text` | Input Feature | Text (`object`) | Cleaned combination of `subject` and `body` |
| `type` | Input Feature | Categorical (`object`) | Ticket category (`Incident`, `Request`, `Problem`, `Change`) |
| `queue` | Input Feature | Categorical (`object`) | Assigned support queue (`10` unique queues) |
| `urgency_keyword_count` | Input Feature | Numerical (`int64`) | Count of matched urgency keywords/phrases (`0` to `7`) |
| `priority` | Target | Categorical (`object`) | Mapped target label (`Normal`, `High`, `Urgent`) |

### Observed Distributions in `cleaned_tickets.csv`

- **Ticket Types (`type`):** `Incident` (`6,571`), `Request` (`4,665`), `Problem` (`3,397`), `Change` (`1,705`).
- **Support Queues (`queue`):** `Technical Support` (`4,737`), `Product Support` (`3,073`), `Customer Service` (`2,410`), `IT Support` (`1,942`), `Billing and Payments` (`1,595`), `Returns and Exchanges` (`820`), `Service Outages and Maintenance` (`664`), `Sales and Pre-Sales` (`513`), `Human Resources` (`348`), `General Inquiry` (`236`).
- **Urgency Keyword Count (`urgency_keyword_count`):** `0` (`13,794`), `1` (`1,512`), `2` (`791`), `3` (`193`), `4` (`43`), `5` (`4`), `7` (`1`).

---

## 5. Excluded Columns & Missing Domain Fields

1. **Leakage Prevention Exclusions:** `answer` (agent response written after triage), `tag_1`–`tag_8`, `version`, `language`, and the unmapped raw `priority` are excluded from the feature matrix `X`.
2. **Fields Absent from the Kaggle Dataset:** `affected_users`, `critical_system`, and `report_hour` are **not present** in the Kaggle dataset and were therefore excluded rather than invented or simulated.
