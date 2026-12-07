# Dataset Inspection Report

## Dataset source

Kaggle customer support tickets CSV supplied at `dataset/raw/kaggle_support_tickets.csv`.
The source CSV was read as-is and was not modified.

## Number of records

- Original dataset: **28,587 records** across **16 columns** (shape `(28587, 16)`).
- English-only subset: **16,338 records** (shape `(16338, 16)`), saved to `dataset/processed/english_tickets.csv`.

## Column descriptions

The file's column names are preserved as supplied. The table below describes each field using its Pandas data type and count of non-missing values; semantic descriptions should be confirmed against the Kaggle dataset documentation.

| Column | Pandas dtype | Non-missing values |
| --- | --- | --- |
| subject | object | 24749 |
| body | object | 28587 |
| answer | object | 28580 |
| type | object | 28587 |
| queue | object | 28587 |
| priority | object | 28587 |
| language | object | 28587 |
| version | int64 | 28587 |
| tag_1 | object | 28587 |
| tag_2 | object | 28574 |
| tag_3 | object | 28451 |
| tag_4 | object | 25529 |
| tag_5 | object | 14545 |
| tag_6 | object | 5874 |
| tag_7 | object | 2040 |
| tag_8 | object | 565 |

## Missing values

Total missing cells: **98,376**.

| Column | Missing values |
| --- | --- |
| subject | 3838 |
| body | 0 |
| answer | 7 |
| type | 0 |
| queue | 0 |
| priority | 0 |
| language | 0 |
| version | 0 |
| tag_1 | 0 |
| tag_2 | 13 |
| tag_3 | 136 |
| tag_4 | 3058 |
| tag_5 | 14042 |
| tag_6 | 22713 |
| tag_7 | 26547 |
| tag_8 | 28022 |

## Duplicate records

Exact duplicate rows in the original dataset: **0**.

## Priority distribution

Priority column used: `priority`. Unique non-missing priority labels: `['high', 'medium', 'low']`.

Original dataset distribution:

| Priority | Records |
| --- | --- |
| medium | 11515 |
| high | 11178 |
| low | 5894 |

English-only subset distribution:

| Priority | Records |
| --- | --- |
| medium | 6618 |
| high | 6346 |
| low | 3374 |

## Language distribution

Language column used: `language`.

| Language | Records |
| --- | --- |
| en | 16338 |
| de | 12249 |

## Numerical and categorical columns

- Numerical columns (Pandas numeric types): `['version']`
- Categorical/non-numerical columns: `['subject', 'body', 'answer', 'type', 'queue', 'priority', 'language', 'tag_1', 'tag_2', 'tag_3', 'tag_4', 'tag_5', 'tag_6', 'tag_7', 'tag_8']`

## Reason for English-only filtering

Only rows where `language` is exactly `en` were retained so the initial project dataset uses one language consistently. This avoids mixing language-specific text in later text processing and keeps the first analysis scope focused. No records were created and no missing values were filled.
