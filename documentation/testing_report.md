# Project Testing Report

## Test Execution Summary

- **Test Runner:** `pytest` (`9.2.0` on Python `3.14.0`)
- **Configuration:** [pytest.ini](file:///Users/yuvrajmishra/ML-PROJECT/helpdesk-ticket-priority-classifier/pytest.ini) (`pythonpath = .`, `testpaths = tests`)
- **Command Executed:** `.venv/bin/pytest -v`
- **Total Collected:** `31` test cases
- **Passed:** `31`
- **Failed:** `0`
- **Execution Time:** `8.22s`
- **Verified during:** Final submission quality check, 8 Dec. 2026

---

## Tests Performed

### 1. Dataset Testing (`tests/test_dataset_and_preprocessing.py`)
- `test_raw_kaggle_csv_loads`: Verified `dataset/raw/aa_dataset-tickets-multi-lang-5-2-50-version.csv` loads with shape `(28587, 16)` and required source columns (`subject`, `body`, `answer`, `type`, `queue`, `priority`, `language`).
- `test_english_filtering_matches_processed_subset`: Verified `language == 'en'` filters to `16,338` rows and matches `dataset/processed/english_tickets.csv`.
- `test_priority_mapping_and_invalid_label_rejection`: Verified `high -> Urgent`, `medium -> High`, `low -> Normal`, exclusion of `answer`, and `ValueError` on unexpected priority labels.
- `test_missing_values_handled_and_no_synthetic_records`: Verified `dataset/processed/cleaned_tickets.csv` contains exactly `16,338` rows (`0` missing cells, `0` duplicates removed, no synthetic records) and omits `answer`, `language`, `version`, and `tag_1`; verified `preprocess_tickets` handles `None`/`NaN` `subject`, `body`, `type`, and `queue`.

### 2. Preprocessing Testing (`tests/test_dataset_and_preprocessing.py`)
- `test_text_cleaning_and_subject_body_combination`: Verified `clean_text` and `combine_ticket_text` decode HTML entities, strip HTML tags/URLs/escaped whitespace, lowercase, remove punctuation, and safely handle `None`/`NaN`.
- `test_urgency_keyword_count_accuracy_and_boundaries`: Verified multi-word phrase matching (`security breach`, `data breach`), single-word matching, case-insensitivity, and word boundaries (`downtime` does not match `down`).
- `test_prepare_prediction_features_schema`: Verified output DataFrame columns match `['ticket_text', 'type', 'queue', 'urgency_keyword_count']`.
- `test_column_transformer_tfidf_encoding_and_unseen_categories`: Verified `ColumnTransformer` configures `TfidfVectorizer(stop_words='english', max_features=5000)`, `OneHotEncoder(handle_unknown='ignore')`, and numerical `SimpleImputer` + `StandardScaler`, and transforms unseen categories (`BrandNewType`, `BrandNewQueue`) and missing values without errors.

### 3. Model & Training Pipeline Testing (`tests/test_training_and_models.py`)
- `test_load_training_data_excludes_leakage_columns`: Verified `X` contains only `['ticket_text', 'urgency_keyword_count', 'type', 'queue']` and excludes `answer`, `priority`, and `priority_target`.
- `test_resolve_target_column_and_missing_file_errors`: Verified `priority_target` / `priority` resolution and explicit errors on missing files or missing target columns.
- `test_stratified_split_preserves_class_proportions`: Verified 80:20 split (`13,070` train / `3,268` test) preserves class proportions within `< 0.002`.
- `test_decision_tree_and_random_forest_train_and_macro_f1`: Ran `train_and_evaluate` end-to-end on a temporary stratified sample (`120` rows), verifying both `DecisionTreeClassifier` and `RandomForestClassifier` train, Macro F1 equals the unweighted mean of per-class F1 scores, `model_comparison.csv` sorts descending by `macro_f1`, and all three artifacts are saved.
- `test_saved_production_artifacts_and_raw_inference`: Verified `models/best_priority_model.pkl`, `models/model_evaluation.json`, and `models/model_comparison.csv` exist, match (`RandomForestClassifier`, test Macro F1 = `0.7817`), and predict on raw ticket inputs with unseen queues.

### 4. Explanation & Streamlit Application Testing (`tests/test_explanation.py`, `tests/test_streamlit_app.py`)
- **Explanation suite (`7` tests)**: Verified matched urgency keyword extraction and deduplication, accurate `Urgent` wording with and without keywords, `Urgent` warning generation (and `None` for `High`/`Normal`), non-fabrication of missing fields, absence of forbidden claims (user counts, critical systems, report hours), and `ValueError` on invalid priorities.
- **Application suite (`11` tests via `streamlit.testing.v1.AppTest`)**:
  - `test_app_loads_model_categories_and_metrics`: Verified trained model, categories (`4` types, `10` queues), and `RandomForestClassifier` metrics load cleanly.
  - `test_initial_render_and_model_performance_metrics`: Verified displayed test metrics (`Accuracy = 0.7876`, `Macro Precision = 0.7865`, `Macro Recall = 0.7777`, `Macro F1 Score = 0.7817`).
  - `test_all_three_priority_outputs_render_when_predicted` (`3` parameterized cases): Verified real held-out test tickets actually predicted as `Urgent`, `High`, and `Normal` render their respective `st.error` (`Urgent Priority Alert`), `st.warning` (`High Priority Notice`), and `st.success` (`Normal Priority Notice`) banners along with `st.info` explanations.
  - `test_empty_and_whitespace_inputs_are_rejected`: Verified blank and whitespace-only inputs trigger validation errors without crashing.
  - `test_invalid_inputs_and_missing_files_handled`: Verified `validate_ticket_inputs` flags missing fields and missing artifact paths raise `FileNotFoundError`.
  - `test_quick_demo_samples_populate_editable_fields_and_predict` (`3` parameterized cases): verified the Urgent, High, and Normal demo samples populate the form and produce predictions.
  - `test_visualizations_and_screenshots_gallery_renders`: verified the project visualization and screenshot gallery renders.

---

## Tests Passed & Failed

- **Passed:** `31 / 31` tests across `tests/test_dataset_and_preprocessing.py` (`8`), `tests/test_explanation.py` (`7`), `tests/test_streamlit_app.py` (`11`), and `tests/test_training_and_models.py` (`5`).
- **Failed:** `0` in the final quality-check run. The earlier collection issue was resolved by the `pytest.ini` setting `pythonpath = .`.

---

## Remaining Issues & Notes

1. **Raw Dataset Detection (`src/inspect_dataset.py`):** Resolved during final integration — `src/inspect_dataset.py` now supports both `kaggle_support_tickets.csv` and `aa_dataset-tickets-multi-lang-5-2-50-version.csv`, and `documentation/dataset_inspection_report.md` has been generated from the real dataset.
2. **Target Column Naming:** `src/preprocessing.py` saves the remapped target in `dataset/processed/cleaned_tickets.csv` under `priority` rather than `priority_target`; `src/train.py` supports both names while keeping `X` restricted to the four input features.
3. **Interactive Browser Check:** `app/streamlit_app.py` was tested through `streamlit.testing.v1.AppTest` plus a live HTTP `/_stcore/health` startup check rather than manual browser clicks.
