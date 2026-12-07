"""Inspect the original support-ticket CSV and save its English-only subset.

This beginner-friendly script does not train a model or change the raw CSV.
Run it from the project directory with: python src/inspect_dataset.py
"""

from pathlib import Path

import pandas as pd


# Find paths relative to this script, so the command works from any directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CANDIDATES = (
    PROJECT_ROOT / "dataset" / "raw" / "kaggle_support_tickets.csv",
    PROJECT_ROOT / "dataset" / "raw" / "aa_dataset-tickets-multi-lang-5-2-50-version.csv",
)
SOURCE_PATH = next((path for path in RAW_CANDIDATES if path.is_file()), RAW_CANDIDATES[0])
ENGLISH_PATH = PROJECT_ROOT / "dataset" / "processed" / "english_tickets.csv"
REPORT_PATH = PROJECT_ROOT / "documentation" / "dataset_inspection_report.md"


def find_column(dataframe: pd.DataFrame, expected_name: str) -> str:
    """Find a column by case-insensitive exact name, then by partial name."""
    normalized_names = {str(name).strip().lower(): name for name in dataframe.columns}
    if expected_name in normalized_names:
        return normalized_names[expected_name]

    # Some dataset versions use names such as "Ticket Language".
    matches = [
        name for name in dataframe.columns
        if expected_name in str(name).strip().lower()
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise KeyError(
            f"Could not find a column for '{expected_name}'. "
            f"Available columns: {list(dataframe.columns)}"
        )
    raise KeyError(
        f"More than one column matches '{expected_name}': {matches}. "
        "Please resolve the column name in this script."
    )


def markdown_table(dataframe: pd.DataFrame) -> str:
    """Format a small DataFrame as a Markdown table without extra packages."""
    if dataframe.empty:
        return "_(No rows to display.)_"

    headers = [str(column).replace("|", "\\|") for column in dataframe.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in dataframe.itertuples(index=False, name=None):
        cells = [str(value).replace("|", "\\|").replace("\n", " ") for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    """Load, inspect, filter, and document the real dataset."""
    if not SOURCE_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {SOURCE_PATH}\n"
            "Place the original Kaggle CSV at dataset/raw/kaggle_support_tickets.csv."
        )

    # Load the supplied source without writing to or otherwise changing it.
    tickets = pd.read_csv(SOURCE_PATH)
    language_column = find_column(tickets, "language")
    priority_column = find_column(tickets, "priority")

    print("Dataset shape:", tickets.shape)
    print("\nColumn names:")
    print(list(tickets.columns))
    print("\nFirst 10 records:")
    print(tickets.head(10).to_string(index=False))

    missing_counts = tickets.isna().sum()
    duplicate_count = int(tickets.duplicated().sum())
    priority_labels = tickets[priority_column].dropna().unique().tolist()
    priority_distribution = tickets[priority_column].value_counts(dropna=False)
    language_distribution = tickets[language_column].value_counts(dropna=False)

    print("\nMissing values by column:")
    print(missing_counts.to_string())
    print("\nDuplicate records:", duplicate_count)
    print("\nUnique priority labels:")
    print(priority_labels)
    print("\nPriority distribution (including missing labels):")
    print(priority_distribution.to_string())
    print("\nLanguage distribution (including missing values):")
    print(language_distribution.to_string())

    # Pandas classifies numeric dtypes separately from other (categorical/text) dtypes.
    numerical_columns = tickets.select_dtypes(include="number").columns.tolist()
    categorical_columns = tickets.select_dtypes(exclude="number").columns.tolist()
    print("\nNumerical columns:")
    print(numerical_columns)
    print("\nCategorical/non-numerical columns:")
    print(categorical_columns)

    # Keep only rows whose language cell is exactly the requested value 'en'.
    english_tickets = tickets.loc[tickets[language_column] == "en"].copy()
    if english_tickets.empty:
        raise ValueError(
            f"No rows have {language_column!r} equal to 'en'; "
            "no processed CSV or inspection report was written."
        )

    ENGLISH_PATH.parent.mkdir(parents=True, exist_ok=True)
    english_tickets.to_csv(ENGLISH_PATH, index=False)

    english_priority_distribution = english_tickets[priority_column].value_counts(dropna=False)
    print("\nEnglish-only dataset shape:", english_tickets.shape)
    print("\nEnglish-only priority distribution (including missing labels):")
    print(english_priority_distribution.to_string())

    # Describe observed fields using their names, Pandas dtypes, and non-missing counts.
    column_details = pd.DataFrame(
        {
            "Column": tickets.columns,
            "Pandas dtype": [str(tickets[column].dtype) for column in tickets.columns],
            "Non-missing values": [int(tickets[column].notna().sum()) for column in tickets.columns],
        }
    )
    missing_table = pd.DataFrame(
        {"Column": tickets.columns, "Missing values": missing_counts.values}
    )
    priority_table = priority_distribution.rename("Records").rename_axis("Priority").reset_index()
    language_table = language_distribution.rename("Records").rename_axis("Language").reset_index()
    english_priority_table = (
        english_priority_distribution.rename("Records")
        .rename_axis("Priority")
        .reset_index()
    )

    report = f"""# Dataset Inspection Report

## Dataset source

Kaggle customer support tickets CSV supplied at `dataset/raw/kaggle_support_tickets.csv`.
The source CSV was read as-is and was not modified.

## Number of records

- Original dataset: **{len(tickets):,} records** across **{tickets.shape[1]} columns** (shape `{tickets.shape}`).
- English-only subset: **{len(english_tickets):,} records** (shape `{english_tickets.shape}`), saved to `dataset/processed/english_tickets.csv`.

## Column descriptions

The file's column names are preserved as supplied. The table below describes each field using its Pandas data type and count of non-missing values; semantic descriptions should be confirmed against the Kaggle dataset documentation.

{markdown_table(column_details)}

## Missing values

Total missing cells: **{int(missing_counts.sum()):,}**.

{markdown_table(missing_table)}

## Duplicate records

Exact duplicate rows in the original dataset: **{duplicate_count:,}**.

## Priority distribution

Priority column used: `{priority_column}`. Unique non-missing priority labels: `{priority_labels}`.

Original dataset distribution:

{markdown_table(priority_table)}

English-only subset distribution:

{markdown_table(english_priority_table)}

## Language distribution

Language column used: `{language_column}`.

{markdown_table(language_table)}

## Numerical and categorical columns

- Numerical columns (Pandas numeric types): `{numerical_columns}`
- Categorical/non-numerical columns: `{categorical_columns}`

## Reason for English-only filtering

Only rows where `{language_column}` is exactly `en` were retained so the initial project dataset uses one language consistently. This avoids mixing language-specific text in later text processing and keeps the first analysis scope focused. No records were created and no missing values were filled.
"""

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"\nSaved English subset to: {ENGLISH_PATH}")
    print(f"Saved inspection report to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
