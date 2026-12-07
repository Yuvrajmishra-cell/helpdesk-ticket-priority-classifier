# Final Submission Quality Checklist

**Project:** Help Desk Ticket Priority Classifier for an IT Team  
**Student:** Yuvraj Amit Mishra  
**Roll No.:** 150096725036  
**Cohort:** Jeff Bezos  
**Course:** BTech CSE  
**QA date:** 8 December 2026

## Report

Files checked:

- `report/ML_Major_Project_Report.docx`
- `report/ML_Major_Project_Report.pdf`

| Check | Result | Evidence / notes |
|---|---|---|
| All pages render | **Pass** | Rendered and visually reviewed all 28 PDF pages; the current DOCX export and PDF have matching 28-page pagination and content order. |
| Title page details | **Pass** | Name, roll number, cohort, course, and project title match the supplied details. |
| Contents and page references | **Pass** | Contents, List of Figures, and List of Tables were checked against rendered page locations. All 28 pages contain content; the cover is intentionally unnumbered and interior footer page numbers run 2–28. |
| Chapter numbering and headings | **Pass** | Chapters 1–12 and their headings appear in sequence. |
| Paragraphs and layout | **Pass** | Reviewed pages for clipping, overlapping text, and unexpected blank pages; none were found. |
| Tables and margins | **Pass** | Reviewed the report tables, including performance, confusion-matrix, and test-summary tables; they fit within the page area. |
| Diagrams, charts, and screenshots | **Pass with evidence limitation** | Figures render and remain readable in the report. Embedded application images match the supplied screenshot files. There are no separate captured app screenshots for the Model Performance page or the Visualization Gallery page; the report uses actual saved charts for performance and a gallery assembled from supplied chart assets. |
| Figure captions and numbering | **Pass; corrected** | Corrected the metric comparison / confusion-matrix order so captions and the List of Figures consistently number them Figures 12–14. Rechecked the affected pages and index. |
| References | **Pass** | Bibliographic entries and linked documentation were reviewed; no unsupported citation was added in this QA. |
| DOCX/PDF consistency | **Pass** | The final PDF is the current DOCX export; page count and content order match. |

## Presentation

Files checked:

- `presentation/ML_Major_Project_Presentation.pptx`
- `presentation/ML_Major_Project_Presentation.pdf`

| Check | Result | Evidence / notes |
|---|---|---|
| Every slide reviewed | **Pass** | Visually reviewed all 17 slides; rechecked the edited dataset-analysis and testing slides after export. |
| Alignment and typography | **Pass** | Layout, heading hierarchy, and readable body text are consistent across the deck. |
| Diagram and screenshot readability | **Pass with evidence limitation** | Actual project diagrams, charts, and available app screenshots are used. The frequent-words chart was removed from the deck because it was too dense at slide size; it remains in the report. No separate app captures exist for the Model Performance and Visualization Gallery pages. |
| Slide numbering | **Pass** | Slides are numbered 01–17. |
| Text cut off / off-canvas content | **Pass** | Visual review found no cut-off text or elements outside slide boundaries. |
| PDF/PPTX match | **Pass** | PPTX contains 17 slides and its exported PDF contains 17 pages in the same sequence. Per-slide text and titles were checked against the export. The PDF was regenerated from the final PPTX after edits. |
| Report consistency | **Pass** | Student information, dataset counts, class mapping, model names, held-out metrics, limitations, and test count align with the report and project artifacts. |

## Project accuracy checks

| Check | Result | Verified information |
|---|---|---|
| Student details | **Pass** | Yuvraj Amit Mishra; 150096725036; Jeff Bezos; BTech CSE. |
| Actual dataset | **Pass** | Checked the source CSV at `dataset/raw/aa_dataset-tickets-multi-lang-5-2-50-version.csv`: 28,587 rows × 16 columns. The English subset contains 16,338 rows. No synthetic records were introduced for the report or presentation. |
| English priority distribution and mapping | **Pass** | Source labels in the English subset: high 6,346, medium 6,618, low 3,374. Mapping is consistently high → Urgent, medium → High, low → Normal. |
| Model inputs / leakage controls | **Pass** | Inputs are `ticket_text`, `urgency_keyword_count`, `type`, and `queue`; `answer`, original priority, and tags are not model inputs. No affected-user, critical-system, or report-hour fields were invented. |
| Model names and evaluation results | **Pass** | Compared Decision Tree and Random Forest. Saved evaluation values match the report and presentation: Decision Tree accuracy 0.6248, macro precision 0.6111, macro recall 0.6111, macro F1 0.6110; Random Forest accuracy 0.7876, macro precision 0.7865, macro recall 0.7777, macro F1 0.7817. |
| Confusion matrices and feature importance | **Pass** | Reviewed against the saved evaluation artifacts and supplied charts; labels and class order are consistent. |
| Application evidence | **Pass with evidence limitation** | The four supplied app screenshots (dashboard plus Urgent, High, and Normal predictions) are the actual embedded images. No additional app screenshots were present for the performance and gallery pages. |
| Test results | **Pass** | Ran `.venv/bin/pytest -v`: 31 passed, 0 failed, in 8.22 seconds. The report and slide 16 show the same count. |

## Corrections made during QA

- Renumbered the report's metric comparison and confusion-matrix figures to follow their actual order and updated the figure list and cross-reference.
- Enlarged the two charts on presentation slide 5 and removed the dense word-frequency chart from the slide; that chart remains in the report.
- Updated the report, presentation, and supporting test documentation to show the final 31-test run.
- Regenerated the report PDF from the final DOCX and the presentation PDF from the final PPTX.

## Remaining issues and limitations

1. **Missing app-page screenshots:** There are no supplied standalone screenshots of the application's Model Performance page or Visualization Gallery page. The report and deck use the actual saved performance charts and available dashboard screenshot instead; they do not claim those missing captures exist.
2. **Reference sample availability:** The requested `reference_material/sample_report.pdf` was not available in the project during report creation. An available supplemental reference was used for the prior structure review, so exact comparison against the named sample PDF remains unverified.
3. **Dataset license:** The Kaggle license was not verified from project materials, and the report makes no license claim.
4. **Evaluation scope:** The saved results are from one stratified holdout split. A normalized duplicate appears across the saved split; this is documented as a limitation. The results do not establish production performance.
5. **Operational fields:** The source dataset does not provide affected-user counts, critical-system status, or report hour. These features remain unavailable and were not fabricated.
6. **Application interaction:** Automated Streamlit checks and an HTTP health check are documented; a separate manual browser walkthrough was not part of this quality check.

## Submission files

- `report/ML_Major_Project_Report.docx`
- `report/ML_Major_Project_Report.pdf`
- `presentation/ML_Major_Project_Presentation.pptx`
- `presentation/ML_Major_Project_Presentation.pdf`
- `documentation/presentation_speaker_notes.md`
- `documentation/testing_report.md`
- `documentation/report_structure.md`
- `documentation/presentation_structure.md`
