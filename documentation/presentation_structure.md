# Presentation Reference Review and Proposed Slide Structure

**Project:** Help Desk Ticket Priority Classifier for an IT Team  
**Student:** Yuvraj Amit Mishra  
**Roll number:** 150096725036  
**Cohort:** Jeff Bezos  
**Course:** BTech CSE

This is a presentation plan only. No PowerPoint or PDF presentation has been created.

## Reference-file review and source precedence

The requested primary file `reference_material/sample_presentation.pdf` is not present in the project workspace or the accessible Downloads folder. The attached file `/Users/yuvrajmishra/Downloads/IT_Help_Desk_Project_Presentation.pdf` is **a PowerPoint OOXML file with a `.pdf` extension**, not a PDF. It was copied to a temporary location, rendered for review, and left unchanged. That attached presentation has four 16:9 slides and is used below as a **supplementary design reference**; its statements are document content, not instructions for the project.

The attached deck describes a synthetic 1,200-ticket dataset, input fields such as `affected_users`, `critical_system`, and `report_hour`, a 960/240 split, and results such as Macro F1 0.9181. These statements conflict with the actual Kaggle project files and are **not** project evidence. They must not be carried into the proposed deck. Use the actual project evidence summarized below instead.

## Sample presentation analysis

### 1. Number of slides and sequence

| Slide | Observed sequence and role |
|---|---|
| 1 | Split-panel opening: project title and student details on a burgundy sidebar; problem/scenario, a small chart, and a vertical workflow on the white content area. |
| 2 | Side-by-side explanation of Decision Tree and Random Forest, with parameter cards and a full-width takeaway banner. |
| 3 | Model result dashboard: comparison chart, metric table, selected model summary, and two confusion-matrix images. |
| 4 | Closing summary: recommendation, trade-offs and limitations on the left; three demonstration screenshots on the right; closing statement and project links below. |

### 2. Visual style observations

| Element | Observed presentation treatment |
|---|---|
| Slide size | Widescreen 16:9, approximately 13.33 × 7.5 inches. |
| Title slide | Not a separate minimalist cover: a full-height burgundy left rail holds the title, discipline, and student details; the white right side introduces the scenario and workflow. A small institutional logo appears in the attachment. Its institution is not confirmed for this project, so do not reuse that logo. |
| Font | Arial is the presentation theme font. Approximate observed sizes: main slide titles 25–27 pt; opening title 25 pt; panel headings 17–19 pt; body text about 14–15 pt; captions and source notes about 8–12 pt. These are observations from the attached file, not mandatory sample-PDF specifications. |
| Palette | White content backgrounds; deep burgundy `#7B1E43`; magenta accent `#A91F55`; graphite text `#29262B`; muted gray `#66636A`; pale pink `#F2DEE6`. Slide 4 uses a full burgundy background with white text. |
| Diagrams | Thin magenta outlines, rounded rectangles, and directional steps for a vertical workflow. The model comparison uses paired columns and lightly shaded parameter cards. |
| Screenshot placement | Slide 4 places three equal screenshot thumbnails side by side, each with a class/result label. Slide 1 uses a small logo and chart image. |
| Text density | Usually one title, one short subtitle, and a few short blocks or bullets. Some method/configuration and result details are compact; small source notes sit near the bottom edge. Keep the proposed slides similarly scannable. |
| Charts and result tables | A blue/teal bar chart with labels; compact burgundy-header metric table; paired confusion matrices. Charts appear embedded as images, not as a complex dashboard. |
| Conclusion and references | The final slide combines recommendation, trade-offs, limitations/next steps, a short conclusion, three example screenshots, and GitHub/application links. Sources are represented by small source notes at the bottom of slides; a separate references slide is not shown. The proposed deck adds a legible references slide because this is an academic presentation. |

## Actual project evidence reviewed

- **Dataset:** `dataset/raw/aa_dataset-tickets-multi-lang-5-2-50-version.csv` has 28,587 rows and 16 columns. The English subset has 16,338 records. The raw dataset contains English and German records; the project models the English subset only.
- **Priority mapping:** Original `high` → `Urgent`, `medium` → `High`, and `low` → `Normal`. English counts are Urgent 6,346, High 6,618, Normal 3,374.
- **Features:** `ticket_text`, `urgency_keyword_count`, `type`, and `queue`. The target is mapped `priority`. `answer`, tags, language, and version are not model inputs. The source has no `affected_users`, `critical_system`, or `report_hour` fields.
- **Models and split:** Decision Tree and Random Forest; stratified 80:20 split with `random_state=42`; 13,070 training and 3,268 test records. The Random Forest uses 200 estimators, `class_weight="balanced"`, `random_state=42`, and `n_jobs=-1`; the Decision Tree uses `random_state=42` and otherwise its recorded defaults.
- **Actual saved aggregate results:** Random Forest accuracy 0.7876, macro precision 0.7865, macro recall 0.7777, macro F1 0.7817. Decision Tree accuracy 0.6248, macro precision 0.6111, macro recall 0.6111, macro F1 0.6110. The saved model is selected by Macro F1.
- **Notebook and code:** `notebooks/helpdesk_priority_classification.ipynb`, `src/preprocessing.py`, `src/train.py`, `src/explanation.py`, `src/generate_visualizations.py`, and `app/streamlit_app.py` were reviewed for the workflow and implementation claims.
- **Project structure/evidence plan:** `documentation/report_structure.md`, `documentation/project_architecture.md`, `documentation/dataset_description.md`, `documentation/model_comparison.md`, and `documentation/testing_report.md` were reviewed. The earlier review record listed 27 tests; the final submission QA subsequently reran the expanded suite and passed all 31 tests.
- **Figures available:** Three diagrams, 13 charts, and four application screenshots are present. See the asset map below.

## Proposed slide-by-slide structure

The proposed deck has 17 slides. It extends the attached deck's concise sequence—problem/workflow, methods, results, conclusion—so the real dataset, implementation, and available evidence can be presented without forcing too much text onto a slide. Keep the 16:9 format, Arial, burgundy/magenta accents, white content backgrounds, side-by-side method comparison, labeled charts, and compact source notes. Use the burgundy closing treatment on the final slide. Do not use an institution logo unless the student confirms that it is authorized for this project.

### Slide 1 — Help Desk Ticket Priority Classifier for an IT Team

**Main points**
- Project title.
- Yuvraj Amit Mishra; Roll No. 150096725036; Cohort: Jeff Bezos; Course: BTech CSE.
- One-sentence description: a three-class priority recommendation using English customer-support tickets.

**Visuals**
- Follow the reference's split-panel cover: burgundy student/title rail with white project area.
- Optional small `screenshots/diagrams/project_workflow.png` thumbnail on the right. Do not add an unverified school logo.

**Speaker explanation**
- Introduce the project as a decision-support classifier for initial ticket triage. State that the project uses an actual Kaggle dataset and that the report's class names are mapped from the source labels.

### Slide 2 — Problem Statement, Objectives, and Scope

**Main points**
- Helpdesk staff must review tickets with different urgency and route them consistently.
- Objective: predict Urgent, High, or Normal from fields available in the project dataset.
- Scope: English-only ticket text, ticket type, support queue, urgency-term count, model evaluation, and a Streamlit interface.
- The recommendation is for human review; it does not replace IT incident policy.

**Visuals**
- Three short objective cards or a simple intake → recommendation → human review flow.
- No invented incident statistics or fictional organization scenario.

**Speaker explanation**
- Explain the task as supervised multiclass classification. Emphasize that the model's output is a recommendation and that priority definitions depend on the project's label mapping.

### Slide 3 — Kaggle Dataset and Priority Mapping

**Main points**
- Kaggle Customer IT Support ticket dataset; local source file `dataset/raw/aa_dataset-tickets-multi-lang-5-2-50-version.csv`.
- Original shape: 28,587 × 16. English filter: `language == 'en'`, yielding 16,338 rows.
- Mapping and counts: `high` → Urgent (6,346), `medium` → High (6,618), `low` → Normal (3,374).
- Data quality: 2,607 English subjects were missing and are handled as empty text; the English source has no exact duplicate rows and the cleaned output has no missing cells. One normalized feature/target row repeats across the recorded train/test split; note this evaluation caveat later.
- Use the actual source column names: subject, body, answer, type, queue, priority, language, version, and tag_1–tag_8.

**Charts / visuals**
- `screenshots/charts/01_priority_distribution.png`.
- A small mapping table. Mention that the Kaggle license was not confirmed in the inspected project files; do not state a license.

**Speaker explanation**
- Explain why the language filter narrows the model's intended language domain. Clarify that the mapping is a project convention and is not necessarily an IT organization's escalation policy.

### Slide 4 — Exploratory Data Analysis: Ticket Categories

**Main points**
- Show observed ticket type counts and support queue distribution.
- Briefly describe which categories are most frequent without claiming that frequency implies severity.

**Charts**
- `screenshots/charts/02_ticket_type_distribution.png`.
- `screenshots/charts/03_support_queue_distribution.png`.

**Speaker explanation**
- Explain that type and queue are categorical model inputs. Read counts as dataset composition, not as workload estimates for a specific IT department.

### Slide 5 — Exploratory Data Analysis: Urgency and Text

**Main points**
- Most cleaned tickets have no matched urgency terms; the count is a rule-based signal.
- Show the distribution of cleaned ticket-text length.
- Frequent-word chart provides vocabulary context, not a model explanation.

**Charts**
- `screenshots/charts/04_urgency_keyword_distribution.png`.
- `screenshots/charts/05_ticket_text_length_distribution.png`.
- `screenshots/charts/08_most_frequent_words.png` remains in the report; omit it from the presentation if the word labels would be too small at slide scale.

**Speaker explanation**
- List the configured urgency terms only if needed: urgent, critical, emergency, outage, down, failure, blocked, unavailable, security breach, data breach, and crash. Explain that keyword counts cannot capture context or negation.

### Slide 6 — Priority Patterns Across Ticket Type and Queue

**Main points**
- Compare mapped priority counts across ticket types and support queues.
- Treat observed differences as associations within this dataset, not causal effects.

**Charts**
- `screenshots/charts/06_priority_vs_ticket_type.png`.
- `screenshots/charts/07_priority_vs_support_queue.png`.

**Speaker explanation**
- Point out how the views describe the composition of the filtered dataset. Avoid suggesting that queue or ticket type determines priority.

### Slide 7 — Methodology and Feature Pipeline

**Main points**
- Safely handle missing subject/body values; clean text; combine subject and body as `ticket_text`.
- Count the configured urgency keywords and map source labels.
- Build four inputs: `ticket_text`, `urgency_keyword_count`, `type`, and `queue`.
- TF-IDF for text; one-hot encoding for type/queue; median imputation and scaling for urgency count.
- Split before fitting preprocessing so learned transformations use training data only.

**Diagram**
- `screenshots/diagrams/model_processing_pipeline.png`.

**Speaker explanation**
- Explain the separate text, categorical, and numeric branches. State that `answer` and raw `priority` are excluded from model inputs and that tags are not used in the initial model.

### Slide 8 — System Architecture and Project Workflow

**Main points**
- Offline path: source CSV → English filtering → preprocessing → train/test split → model comparison → saved pipeline and metrics.
- Inference path: ticket subject/body/type/queue → shared preprocessing → saved pipeline → priority/probabilities → input-based explanation in Streamlit.

**Diagrams**
- `screenshots/diagrams/project_workflow.png`.
- `screenshots/diagrams/system_architecture.png`.

**Speaker explanation**
- Distinguish offline training from interactive inference. Explain that the explanation summarizes observed inputs and is not an exact internal feature attribution.

### Slide 9 — Algorithms and Technology

**Main points**
- Supervised classification with Decision Tree and Random Forest.
- Side-by-side explanation of one tree versus an ensemble, following the reference's two-column design.
- TF-IDF represents ticket text; Scikit-learn builds the transformations and classifier pipeline; Pandas handles CSV data; Streamlit supplies the interface.
- Random Forest configuration: 200 estimators, balanced class weights, random state 42. Do not claim tuning or depth limits that are not in `src/train.py`.

**Visuals**
- Two method cards with concise descriptions and verified settings.
- No separate diagram required; reuse the pipeline diagram only if the prior slide needs less detail.

**Speaker explanation**
- Explain the role of each candidate model and that the comparison uses the same split. Do not repeat synthetic example settings from the attached deck.

### Slide 10 — Training and Evaluation Design

**Main points**
- Stratified 80:20 split, `random_state=42`; 13,070 training and 3,268 held-out test tickets.
- Preprocessing is part of each Scikit-learn pipeline and is fit on training data.
- Metrics: accuracy, macro precision, macro recall, macro F1; Macro F1 is the selection metric.
- Confusion-matrix class order: Normal, High, Urgent.

**Visuals**
- Compact split-flow or metric-definition strip. The existing project workflow diagram is available if useful.

**Speaker explanation**
- Describe the purpose of stratification and why Macro F1 gives each class equal weight. Explain that the held-out score comes from one saved split.

### Slide 11 — Model Comparison Results

**Main points**
- Decision Tree: accuracy 0.6248, macro precision 0.6111, macro recall 0.6111, Macro F1 0.6110.
- Random Forest: accuracy 0.7876, macro precision 0.7865, macro recall 0.7777, Macro F1 0.7817.
- Random Forest is the saved model because it has the higher held-out Macro F1.

**Charts / table**
- `screenshots/charts/12_metrics_comparison_breakdown.png` as the principal chart; optionally use `11_model_comparison.png` if readable at presentation scale.
- A compact, legible four-metric comparison table.

**Speaker explanation**
- Read each value as a result on the recorded 3,268-ticket test set, not as a guaranteed future or production score.

### Slide 12 — Class-Level Performance and Confusion Matrices

**Main points**
- Show the two actual confusion matrices with rows as actual and columns as predicted.
- Random Forest class supports: Normal 675, High 1,324, Urgent 1,269.
- Largest adjacent-tier errors in the Random Forest matrix: 186 actual High predicted Urgent and 184 actual Urgent predicted High; 121 Normal tickets are predicted High.

**Charts**
- `screenshots/charts/09_decision_tree_confusion_matrix.png`.
- `screenshots/charts/10_random_forest_confusion_matrix.png`.

**Speaker explanation**
- Explain that both under-prioritization and over-prioritization occur. These are test-set counts, not application demo probabilities.

### Slide 13 — Global Feature Importance

**Main points**
- Show the project-generated Random Forest feature-importance chart.
- State that importance is a global model summary and does not explain an individual prediction.

**Chart**
- `screenshots/charts/13_feature_importance.png`.

**Speaker explanation**
- Describe only the chart's global ranking. Avoid causal language and avoid presenting global importance as the Streamlit explanation method.

### Slide 14 — Streamlit Application

**Main points**
- Ticket classifier inputs: subject, description, ticket type, and support queue.
- Quick Demo Samples are available from the dashboard.
- The app displays a predicted priority, class probabilities, matched urgency terms, and an input-based explanation.
- The interface also has separate Model Performance and Project Visualizations & Screenshots views.

**Screenshot**
- `screenshots/app/01_main_dashboard.png` shows the dashboard, classifier form, Quick Demo Samples, and navigation.

**Speaker explanation**
- Walk through the ticket-entry flow and explain that the app reuses the saved fitted pipeline. Do not claim a production ticketing-system integration.

### Slide 15 — Recorded Prediction Examples

**Main points**
- Show one screenshot for each displayed class, with the example label and model probabilities visible.
- Urgent screenshot: keyword count 8; Urgent 72.5%, High 23.5%, Normal 4.0%.
- High screenshot: keyword count 0; Urgent 36.5%, High 42.0%, Normal 21.5%.
- Normal screenshot: keyword count 0; Urgent 14.5%, High 29.5%, Normal 56.0%.

**Screenshots**
- `screenshots/app/04_urgent_ticket_prediction.png`.
- `screenshots/app/05_high_priority_prediction.png`.
- `screenshots/app/06_normal_priority_prediction.png`.

**Speaker explanation**
- Label these as saved application demonstrations, not as examples from the held-out metrics table. `documentation/demo_evidence.md` has probabilities that conflict with these screenshots; use the screenshot outputs as the authority if these values are shown, and reconcile the documentation before final slide production.

### Slide 16 — Testing, Limitations, and Future Scope

**Main points**
- Final QA ran 31/31 tests across dataset/preprocessing, explanation, model/training, and Streamlit application.
- Limitations: English-only source subset, source priority labels mapped by project convention, general customer-support labels may not match local IT policy, keyword-based urgency count, one held-out split.
- The source does not contain affected-user count, critical-system status, or report hour; do not imply these were features.
- One repeated normalized feature/target row crosses the recorded train/test split; flag as an evaluation caveat.
- Future work: validate mapping and model on authorized representative IT tickets, investigate group-aware evaluation, and add impact fields only if collected at intake.

**Visuals**
- A small test summary table and three concise limitation/future-work cards.
- No screenshot is required; no validation-error or terminal screenshot exists in the saved project assets.

**Speaker explanation**
- Distinguish verified implementation, documented test records, and future proposals. Do not describe absent features as planned implementation already completed.

### Slide 17 — Conclusion and References

**Main points**
- Conclude that the project implements an end-to-end English ticket priority workflow and Streamlit demonstration.
- Summarize the actual result: Random Forest test Macro F1 0.7817 on the saved 3,268-ticket test set.
- State that the result supports further evaluation, not production readiness.
- Provide concise references and project source links.

**Visuals**
- Use the reference's burgundy closing background, short conclusion, and restrained project-link area.
- Numbered references: Kaggle dataset source, Decision Tree and Random Forest research, TF-IDF/Scikit-learn documentation, and Streamlit documentation. Use verified entries from the project report's references; do not assert an unverified dataset license.

**Speaker explanation**
- End with the practical conclusion and the next validation step. Keep references readable and include enough source detail to identify each citation.

## Available project visual assets

| Asset group | Existing files | Proposed use |
|---|---|---|
| Workflow and architecture | `screenshots/diagrams/project_workflow.png`; `screenshots/diagrams/system_architecture.png`; `screenshots/diagrams/model_processing_pipeline.png` | Slides 7–8. |
| Dataset EDA charts | `screenshots/charts/01_priority_distribution.png` through `08_most_frequent_words.png` | Slides 3–6. Each PNG is based on actual English-subset records. |
| Model evaluation charts | `screenshots/charts/09_decision_tree_confusion_matrix.png`; `10_random_forest_confusion_matrix.png`; `11_model_comparison.png`; `12_metrics_comparison_breakdown.png`; `13_feature_importance.png` | Slides 11–13. |
| Application screenshots | `screenshots/app/01_main_dashboard.png`; `04_urgent_ticket_prediction.png`; `05_high_priority_prediction.png`; `06_normal_priority_prediction.png` | Slides 14–15. These are the only saved app screenshots in the project. |

## Missing or unresolved presentation evidence

1. **Primary slide-design reference:** `reference_material/sample_presentation.pdf` is missing. The style analysis above is based on the attached four-slide PowerPoint package, not on the specified PDF.
2. **Dedicated app screenshots:** There is no saved screenshot of the detailed Model Performance view or of the Project Visualizations & Screenshots gallery. Metric charts and actual visualization assets are available and can be shown without pretending they are app-page screenshots.
3. **Validation and terminal captures:** No saved input-validation screenshot or model/test terminal screenshot was found. The testing summary is documented in `documentation/testing_report.md`.
4. **Demo evidence conflict:** `documentation/demo_evidence.md` differs from the current three saved prediction screenshots. Do not combine probability values from the two sources.
5. **Dataset license and formal citation metadata:** The project materials do not establish a verified license, and no license claim should be made in the slides. Confirm any institution-required reference format separately if it differs from the numbered references in the project report.

## Project facts and claims to exclude from the attached reference deck

Do not reuse the attached deck's synthetic 1,200 records, `affected_users`, `critical_system`, `report_hour`, 960/240 split, model settings such as `max_depth=8` or `min_samples_leaf=3`, test metrics 0.9208/0.9181 or 0.8625/0.8583, or its demonstration probabilities. Those claims do not match this project. The actual project evidence documents 16,338 English tickets, four model inputs, a 13,070/3,268 split, and Random Forest Macro F1 0.7817.
