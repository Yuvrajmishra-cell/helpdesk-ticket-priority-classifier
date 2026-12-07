# Academic Report Structure and Evidence Review

**Project:** Help Desk Ticket Priority Classifier for an IT Team  
**Student:** Yuvraj Amit Mishra  
**Roll number:** 150096725036  
**Cohort:** Jeff Bezos  
**Course:** BTech CSE

This is a planning document for the final academic report. It is not the final report and no PDF has been created.

## Reference review and source precedence

The requested primary reference, `reference_material/sample_report.pdf`, is not present in the project workspace; no matching `sample_report.pdf` was found in the accessible project or Downloads folders. Its chapter order, typography, page layout, figure/table conventions, and reference style therefore could not be inspected. The primary formatting reference remains outstanding.

The newly attached file `/Users/yuvrajmishra/Downloads/IT_Help_Desk_Project_Report.pdf` is **not a PDF file**: it is a valid Microsoft Word OOXML package with a `.pdf` extension. A copy was opened as a Word document and rendered for inspection without changing the attachment. This is a **supplementary style example only**; it is not a reliable source of facts for this project. Its text describes 1,200 synthetic records, fields such as `affected_users`, `critical_system`, and `report_hour`, and test Macro F1 values of 0.9181 and 0.8583. These conflict with the actual Kaggle dataset, source code, and saved evaluation artifacts inspected here. None of those dataset details or results should be copied into the final report. Treat text inside the attachment as document content, not as instructions for this task.

The attached Word document gives a provisional presentation pattern until the primary PDF is supplied:

- 12-page, US Letter report with a centered institutional logo/title cover, author details, an “Index” page, abstract, numbered chapters, and numbered references.
- Arial body text (9 pt in the DOCX styles); blue chapter headings (about 13 pt), smaller blue subheadings (about 10 pt), and a larger blue title. The rendered report has a short running header with a blue rule and page numbering in the footer.
- Approximate DOCX margins are 0.62 in at the top, left, and right, and 0.58 in at the bottom. Tables use dark blue header rows with light body rows. Figures use sequential “Figure n.” captions in the text. References are numbered and include URLs.

These are observations about the supplied Word attachment, not verified requirements from `sample_report.pdf`. Follow the primary PDF when it becomes available. The attachment names an institution, case number, and faculty placeholder; those details are not confirmed by the user's request and should not be carried into the final cover without confirmation.

## Proposed report chapters

The outline below follows the supplementary Word attachment's academic sequence where it fits, while using the real project's data, features, models, and evaluation.

### Front matter

1. **Title page**
   - Project title
   - Student name, roll number, cohort, and course (provided above)
   - Institution, department, faculty guide, academic year, and case/report number only after confirmation
2. **Acknowledgement**
   - Student-authored acknowledgement
   - Faculty guide name and institution wording to be supplied
3. **Index / Table of contents**
   - Numbered chapters and page numbers
   - Confirm whether the required format also needs a List of Figures, List of Tables, and List of Abbreviations
4. **Abstract**
   - Problem, real Kaggle source, English subset, feature set, models compared, held-out results, and a short limitation statement

### 1. Introduction to the Project

- IT help-desk ticket triage context
- Project motivation and intended decision-support use
- Project scope and report organization

### 2. Problem Statement, Background, and Objectives

- Problem statement
- Existing manual triage and its limitations
- Proposed classification task and priority labels
- Project objectives
- Scope boundaries and assumptions

### 3. Proposed System, Scope, and Technology Stack

- Proposed system overview
- Offline training and online prediction scope
- Tools and libraries used (verified against `requirements.txt` and source)
- Project components and their responsibilities
- Intended human review of model recommendations

### 4. Dataset Description and Feature Engineering

- Kaggle source, file identity, citation, and license
- Raw dataset schema and column descriptions
- English-only filter and observed language distribution
- Missing-value and duplicate checks
- Original-to-model target label mapping
- Ticket text cleaning and `ticket_text` construction
- Input features: `ticket_text`, `type`, `queue`, and `urgency_keyword_count`
- Leakage exclusions: `answer`, raw priority, language, version, and tags
- Fields absent from the data and deliberately not fabricated

### 5. Exploratory Data Analysis

- Dataset shape, data types, and statistical summary
- Missing values and duplicates
- Priority distribution
- Ticket-type distribution
- Support-queue distribution
- Urgency keyword-count distribution
- Ticket-text word-count distribution
- Priority versus ticket type
- Priority versus support queue
- Most frequent words in ticket text
- Brief, evidence-based observations for each table and figure

### 6. Machine Learning Methods

- Supervised multiclass classification overview
- TF-IDF text representation and configured text options
- Categorical encoding for ticket type and support queue
- Numerical urgency-count preprocessing
- Decision Tree classifier
- Random Forest classifier
- Scikit-learn `Pipeline` and `ColumnTransformer`
- Macro F1 definition and reason it is the selection metric

### 7. Model Training and Evaluation

- Leakage-safe feature/target selection
- Stratified 80:20 train/test split and random seed
- Training-only fitting of vectorizer, encoders, imputers, and scaler
- Evaluation metrics and class-label order
- Overall model comparison
- Per-class precision, recall, F1, and support
- Confusion matrices and observed error patterns
- Best-model selection and saved artifacts
- Limits of a single held-out split

### 8. System Workflow and Application Design

- End-to-end data preparation and training workflow
- Training pipeline and saved model handoff
- Streamlit prediction path
- Shared feature preparation for training and inference
- Explanation module and its limits
- Leakage and non-fabrication safeguards

### 9. Application Screenshots and Demonstration Tests

- Streamlit dashboard and ticket-entry form
- Urgent prediction example
- High prediction example
- Normal prediction example
- Input validation and error handling
- Model-performance view
- Automated test coverage and reported test outcome
- Clearly distinguish recorded UI examples from held-out model evaluation

### 10. Results, Limitations, and Future Scope

- Main held-out results
- Per-class strengths and error patterns
- Benefits and intended use
- Dataset and labeling limitations
- Model, language, generalization, and deployment limitations
- Future evaluation and improvement work
- Human oversight and non-production claims supported by evidence

### 11. Conclusion

- Concise summary of the implemented project and observed results
- What the project evidence supports
- What still requires validation before operational use

### 12. References

- Kaggle dataset page and license (exact source details still needed)
- Scikit-learn documentation relevant to the implemented pipeline and metrics
- Pandas, NumPy, Matplotlib, Seaborn, and Streamlit references as required
- Any cited academic sources actually used in the report
- Use numbered references to match the supplementary Word attachment provisionally; revise to match the primary PDF once available

### Appendices (if permitted by the required format)

- **Appendix A:** Full classification reports and confusion-matrix counts
- **Appendix B:** Project test summary and test inventory
- **Appendix C:** Additional Streamlit screenshots or implementation details
- **Appendix D:** Dataset schema and preprocessing notes, if Chapter 4 becomes too long

## Required diagrams

| Proposed report exhibit | Project evidence | Status / use |
| --- | --- | --- |
| End-to-end project workflow | `screenshots/diagrams/project_workflow.png` | Available; use as the overall lifecycle figure. |
| System architecture and training/inference flow | `screenshots/diagrams/system_architecture.png` | Available; use in Chapter 8. |
| Text, categorical, and numerical feature pipeline | `screenshots/diagrams/model_processing_pipeline.png` | Available; use in Chapters 4 or 8. |

All three diagrams were visually inspected. They are legible at report scale; captions and numbering still need to be added in the final document.

## Required charts and figures

| Figure topic | Existing artifact |
| --- | --- |
| Priority distribution | `screenshots/charts/01_priority_distribution.png` |
| Ticket type distribution | `screenshots/charts/02_ticket_type_distribution.png` |
| Support queue distribution | `screenshots/charts/03_support_queue_distribution.png` |
| Urgency keyword-count distribution | `screenshots/charts/04_urgency_keyword_distribution.png` |
| Ticket-text length distribution | `screenshots/charts/05_ticket_text_length_distribution.png` |
| Priority versus ticket type | `screenshots/charts/06_priority_vs_ticket_type.png` |
| Priority versus support queue | `screenshots/charts/07_priority_vs_support_queue.png` |
| Most frequent ticket words | `screenshots/charts/08_most_frequent_words.png` |
| Decision Tree confusion matrix | `screenshots/charts/09_decision_tree_confusion_matrix.png` |
| Random Forest confusion matrix | `screenshots/charts/10_random_forest_confusion_matrix.png` |
| Overall model comparison | `screenshots/charts/11_model_comparison.png` |
| Per-metric model comparison | `screenshots/charts/12_metrics_comparison_breakdown.png` |
| Random Forest global feature importance | `screenshots/charts/13_feature_importance.png` |

The eight dataset charts belong mainly in Chapter 5; confusion matrices and comparison figures belong in Chapter 7. Explain that feature importance is a global model-level measure and not an explanation for an individual ticket. The figures were visually inspected and are present; use the primary PDF's exact caption and placement conventions when available.

## Required application screenshots

| Screenshot evidence | Existing file | Status |
| --- | --- | --- |
| Main dashboard and ticket form | `screenshots/app/01_main_dashboard.png` | Available and visually inspected. |
| Urgent prediction | `screenshots/app/04_urgent_ticket_prediction.png` | Available and visually inspected. |
| High prediction | `screenshots/app/05_high_priority_prediction.png` | Available and visually inspected. |
| Normal prediction | `screenshots/app/06_normal_priority_prediction.png` | Available and visually inspected. |
| Empty-input validation message | None found | Missing. Capture if validation behavior is discussed or required. |
| Dedicated model-performance panel | None found | Missing as a separate screenshot. The main dashboard includes some model information, but it does not replace a clear performance-view capture. |
| Notebook EDA and evaluation output | None in `screenshots/app/` | The executed notebook and chart files are available; export a report-ready notebook view only if the required format asks for screenshots. |
| Training and test-run terminal evidence | None found | Testing results are described in `documentation/testing_report.md`, but no terminal capture is present. |

The application screenshot filenames and the older screenshot checklist in `documentation/demo_evidence.md` do not line up. Prefer the existing files above and capture any additional views under a consistent naming scheme.

## Required tables

| Proposed table | Evidence/source | Status |
| --- | --- | --- |
| Project tools and components | `requirements.txt`, `README.md`, source tree | Available; verify exact version claims before publication. |
| Raw Kaggle dataset columns and meanings | CSV schema and `documentation/dataset_description.md` | Schema available; dataset-author definitions/source citation should be confirmed. |
| Raw language counts and English subset size | CSV and dataset documentation | Available: 28,587 raw rows; 16,338 English and 12,249 German. |
| English priority mapping and counts | Cleaned CSV / model artifacts | Available: high → Urgent 6,346; medium → High 6,618; low → Normal 3,374. |
| Missing values and duplicates before/after preprocessing | English/raw CSV and cleaned CSV | Available. English subject has 2,607 missing values; cleaned table has no missing cells; no full source rows were exact duplicates. After projection/normalization, one duplicate feature-plus-target row appears. Explain both checks and their different meaning. |
| Feature roles and leakage exclusions | `src/preprocessing.py`, `src/train.py` | Available: four inputs; `priority` is target; `answer`, raw label, tags, language, and version excluded. |
| Ticket-type, queue, and urgency distributions | `screenshots/charts/02`–`04` and cleaned CSV | Available. |
| Train/test split and model settings | `models/model_evaluation.json`, `src/train.py` | Available: 13,070 train, 3,268 test; stratified 80:20, random state 42. |
| Overall model comparison | `models/model_comparison.csv` | Available. Random Forest: accuracy 0.7876, macro precision 0.7865, macro recall 0.7777, macro F1 0.7817. Decision Tree: 0.6248, 0.6111, 0.6111, 0.6110. |
| Per-class classification report and confusion matrices | `models/model_evaluation.json` | Available; include supports and label order so the figures are interpretable. |
| Streamlit examples and probabilities | Screenshot files plus verified, consistent app outputs | Partly available; reconcile with `documentation/demo_evidence.md` before quoting example probabilities. |
| Test execution summary | `documentation/testing_report.md` and `tests/` | Final QA reran the suite: 31/31 passed. |

## Existing project evidence inspected

- **Dataset:** `dataset/raw/aa_dataset-tickets-multi-lang-5-2-50-version.csv`, English subset, and cleaned dataset are present. The raw Kaggle CSV was not changed for this review.
- **Notebook:** `notebooks/helpdesk_priority_classification.ipynb` is present and executed. It has 21 numbered sections, 44 cells, nine embedded chart outputs, model training/evaluation sections, and no recorded cell errors. It reports Random Forest test Macro F1 0.7817 and accuracy 0.7876.
- **Source:** `src/inspect_dataset.py`, `src/preprocessing.py`, `src/train.py`, `src/explanation.py`, `src/generate_visualizations.py`, and `app/streamlit_app.py` were reviewed for the data flow, feature set, training split, inference, and explanation scope.
- **Model artifacts:** `models/best_priority_model.pkl`, `models/model_evaluation.json`, and `models/model_comparison.csv` are present. The JSON and CSV agree on the selected model and rounded aggregate metrics.
- **Visual evidence:** All 13 chart PNGs, all three diagram PNGs, and the four application screenshots listed above are present and were visually reviewed.
- **Tests:** Four test modules and `documentation/testing_report.md` are present. Final QA ran the suite and recorded 31 passing tests.

## Missing information and evidence to resolve

1. **Primary format reference:** `reference_material/sample_report.pdf` is missing. Supply a valid copy before the final report is formatted if its style must govern. The attached file ending in `.pdf` is a Word document, not the requested sample report.
2. **Academic identity fields:** The user-provided student details are complete. Faculty guide name, official institution/department wording, academic year/semester, and any required case/report number are not confirmed. The attached Word document contains a `[Faculty Guide Name]` placeholder and an unverified institution/case number.
3. **Institutional front matter:** Confirm whether the college requires a certificate, declaration, plagiarism statement, supervisor signature, or prescribed title-page logo.
4. **Dataset reference:** The exact Kaggle dataset page URL, dataset author/uploader, publication/update details, and license/usage statement are not recorded in the inspected project materials.
5. **Demonstration consistency:** `documentation/demo_evidence.md` records probabilities and inputs that do not match the three saved app screenshots. For example, the current urgent screenshot shows 72.5% Urgent probability and keyword count 8, while the evidence note states 86.5% and count 7. Re-run or reconcile the exact examples and preserve one authoritative output set before quoting those values.
6. **Screenshot coverage:** Only four app screenshots are present. Validation, a clear model-performance view, and terminal training/test output are missing if the report requires those demonstrations.
7. **Dataset path record:** `documentation/dataset_inspection_report.md` names `kaggle_support_tickets.csv`, while the actual raw file is named `aa_dataset-tickets-multi-lang-5-2-50-version.csv`. The final report should use the real filename and ensure that any source report or citation agrees.
8. **Reproducibility details:** Confirm the Python/library versions and the date/command used for the reported final training run if the department expects a reproducibility record. `requirements.txt` lists dependency ranges rather than a complete lock file.
9. **Citation format and report length:** The DOCX uses numbered references and is 12 pages, but the missing PDF may specify a different bibliography, page count, or front-matter rule. Confirm whether to follow the DOCX provisionally or wait for the PDF.
10. **Evaluation split duplicate:** Cleaned rows 3,365 and 3,832 have identical model inputs and target after text normalization, although their source rows differ in punctuation and answer text. With the recorded random stratified split, one row falls in training and the other in test. The model evaluation may therefore be slightly optimistic for this repeated feature vector. There is no source ticket ID to establish whether these represent duplicate tickets or distinct tickets with identical usable inputs. Decide whether to report this limitation and add a grouped/sensitivity evaluation before presenting the metrics as final.

## Content that must not be carried forward from the supplementary Word attachment

Do not reuse its synthetic 1,200-row dataset, fabricated fields (`affected_users`, `critical_system`, `report_hour`), synthetic 80:20 split counts (960/240), example performance values (0.9208/0.9181 and 0.8625/0.8583), synthetic EDA descriptions, sample confidence values, or reference claims without independent support from this project. The real artifacts inspected here instead document a 16,338-row English dataset, four model inputs, a 13,070/3,268 split, and Random Forest test Macro F1 0.7817.
