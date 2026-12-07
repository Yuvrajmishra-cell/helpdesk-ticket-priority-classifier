# Speaker Notes — Help Desk Ticket Priority Classifier

**Presenter:** Yuvraj Amit Mishra · **Roll No.:** 150096725036 · **Cohort:** Jeff Bezos · **Course:** BTech CSE

These notes follow the 17 slides in `presentation/ML_Major_Project_Presentation.pptx`. The requested `reference_material/sample_presentation.pdf` was unavailable in the workspace. The deck follows the observed burgundy, white, and magenta style of the supplementary four-slide presentation reviewed earlier. Its synthetic data and unsupported model claims were not reused.

## Slide 1 — Help Desk Ticket Priority Classifier for an IT Team

**What it contains:** Project title, verified student details, short project description, and the actual project workflow diagram.

**What to say:** “This project uses a real Kaggle customer-support ticket dataset to build a three-class priority classifier. The goal is to provide an initial recommendation from ticket information available at intake. The predicted priority is a decision-support aid for a human reviewer.”

**Technical terms:** *Classifier* means a program that selects one label from a set of categories. *Triage* means the first review and routing of incoming tickets.

**Possible panel questions:**
- What is the output of the project?
- Is the prediction intended to replace the helpdesk team’s decision?

## Slide 2 — Problem, objectives, and scope

**What it contains:** The triage problem, the project objective, scope, and a simple intake-to-human-review flow.

**What to say:** “The project compares a Decision Tree and Random Forest for recommending Urgent, High, or Normal priority. It uses English ticket text, type, queue, and an urgency keyword count. It does not use information that is unavailable in this dataset.”

**Technical terms:** *Supervised classification* learns a relationship between examples and known labels. *Scope* describes what this implementation covers.

**Possible panel questions:**
- Why is an automated recommendation useful in triage?
- Why should a person still review the result?

## Slide 3 — Kaggle dataset and priority mapping

**What it contains:** Dataset size and columns, English filtering, mapped class counts, and the priority distribution chart.

**What to say:** “The original CSV has 28,587 rows and 16 columns. Filtering to `language == 'en'` gives 16,338 tickets. The source labels are remapped for this project: high becomes Urgent, medium becomes High, and low becomes Normal. This is a project mapping, not a universal IT severity policy.”

**Technical terms:** *Subset* is a selected part of a dataset. *Label mapping* changes the names used for target categories according to a defined rule.

**Possible panel questions:**
- Why did you filter to English?
- Why does the project’s “Urgent” label correspond to the source label `high`?
- Was the Kaggle license verified?

**Answer note:** The dataset license was not verified in the inspected project files, so the presentation makes no license claim.

## Slide 4 — Dataset analysis: ticket categories

**What it contains:** Actual ticket type and support queue distribution charts.

**What to say:** “These plots show how the 16,338 English records are distributed across ticket types and queues. The categories become model inputs, but their frequency does not mean that a category causes a ticket to be urgent.”

**Technical terms:** *Categorical feature* is a field that takes named groups rather than a continuous numeric value.

**Possible panel questions:**
- How are `type` and `queue` represented by the model?
- Do these plots show incident severity by themselves?

## Slide 5 — Dataset analysis: urgency terms and ticket text

**What it contains:** Observed urgency keyword counts and ticket text length, shown as larger charts for readability.

**What to say:** “The keyword count is a simple signal based on a fixed list of words and phrases. Text length describes the cleaned ticket text. The report also includes a frequent-words chart; this slide keeps the two distribution charts large enough to read. These plots do not show what the model relies on for one prediction.”

**Technical terms:** *Rule-based feature* is calculated using a predefined rule. *Text length* is the number of characters or tokens used by the plotted project chart.

**Possible panel questions:**
- Which terms are counted?
- Can a keyword count understand negation, such as ‘the service is not down’?

**Answer note:** The implemented keyword count uses urgent, critical, emergency, outage, down, failure, blocked, unavailable, security breach, data breach, and crash. It does not fully resolve context or negation.

## Slide 6 — Priority patterns across type and queue

**What it contains:** Priority counts plotted across ticket types and support queues.

**What to say:** “The plots compare the mapped classes across the dataset’s categories. They show association in these records. They do not demonstrate that ticket type or support queue causes a priority label.”

**Technical terms:** *Association* means two observed values vary together in the dataset; it does not establish cause and effect.

**Possible panel questions:**
- Which priority labels appear across each category?
- Can the plots justify changing a ticket’s priority policy?

## Slide 7 — Preprocessing and feature engineering

**What it contains:** The actual model-processing diagram, four final input features, and leakage controls.

**What to say:** “Missing subject and body values are handled safely, the text is cleaned and combined as `ticket_text`, and the configured urgency terms are counted. Type and queue remain categorical. The model receives only `ticket_text`, `urgency_keyword_count`, `type`, and `queue`. The answer and original priority are excluded from inputs, and tags are not used.”

**Technical terms:** *Feature engineering* creates model inputs from source fields. *Data leakage* occurs when information unavailable at prediction time or the target itself improperly enters training features. *TF-IDF* assigns weights using how informative words are within a document set.

**Possible panel questions:**
- Why is the `answer` column excluded?
- How are new ticket types or queues handled?
- What is the purpose of TF-IDF?

## Slide 8 — System architecture and project workflow

**What it contains:** Actual system architecture and workflow diagrams for dataset processing, training, artifact storage, and Streamlit inference.

**What to say:** “Training starts from the CSV and produces a saved fitted pipeline and evaluation files. During inference, the app accepts a ticket, prepares the same four features, and passes them through the saved model. Training and prediction are separate paths.”

**Technical terms:** *Pipeline* chains preprocessing and a model so that the same transformations are applied consistently. *Inference* means using a trained model to predict on new input.

**Possible panel questions:**
- What artifacts are saved after training?
- Does the Streamlit app retrain the model?
- Is the application connected to a live helpdesk system?

## Slide 9 — Machine learning algorithms and tools

**What it contains:** Concise explanation of Decision Tree and Random Forest, verified settings, and the primary software libraries.

**What to say:** “A Decision Tree makes a sequence of splits. A Random Forest combines votes from 200 trees in this project. Both models use the same data split. Pandas supports table handling, Scikit-learn supplies the preprocessing and model pipeline, TF-IDF represents text, and Streamlit provides the interface.”

**Technical terms:** *Ensemble* combines multiple models. *Class weighting* adjusts how strongly training errors for each class affect fitting.

**Possible panel questions:**
- How does Random Forest differ from one Decision Tree?
- What does `n_estimators=200` mean?
- Was hyperparameter tuning performed?

**Answer note:** The recorded code uses 200 estimators and balanced class weights for Random Forest; this presentation does not claim a parameter search.

## Slide 10 — Model training and evaluation design

**What it contains:** Stratified 80:20 split counts, fitting scope, and metric definitions.

**What to say:** “The saved run uses 13,070 training tickets and 3,268 held-out test tickets with stratification and random state 42. The transformations are inside the training pipeline, so they are fitted on training data. Macro F1 is the selection metric because it averages the class F1 scores equally.”

**Technical terms:** *Stratification* keeps class proportions similar across split partitions. *Macro average* computes each class’s score, then averages classes equally. *Held-out test set* is reserved for evaluation after fitting.

**Possible panel questions:**
- Why use a stratified split?
- How is Macro F1 different from accuracy?
- What does `random_state=42` do?

## Slide 11 — Model comparison

**What it contains:** Actual aggregate test metrics for both models, the generated metric chart, and the selected model.

**What to say:** “On the same 3,268-ticket test set, the Decision Tree reached accuracy 0.6248 and Macro F1 0.6110. The Random Forest reached accuracy 0.7876 and Macro F1 0.7817. Random Forest was selected because the recorded selection metric was Macro F1.”

**Technical terms:** *Precision* measures how often predictions of a class are correct. *Recall* measures how many actual examples of that class are found. *F1* combines precision and recall.

**Possible panel questions:**
- Which model was selected, and by what criterion?
- Does 0.7876 accuracy guarantee future performance?
- What is the difference between weighted and macro averages?

## Slide 12 — Confusion matrices

**What it contains:** Decision Tree and Random Forest confusion matrix charts, with actual/predicted axis interpretation and selected error counts.

**What to say:** “The diagonal cells are correct predictions. Off-diagonal cells show misclassifications. In the Random Forest test results, 186 actual High tickets were predicted Urgent and 184 actual Urgent tickets were predicted High. There were also 65 Normal tickets predicted Urgent.”

**Technical terms:** *Confusion matrix* counts actual and predicted classes. *False positive* and *false negative* depend on which class is being treated as the positive class.

**Possible panel questions:**
- Which class order is used in the matrices?
- What kinds of errors remain?
- Why are adjacent-tier mistakes operationally relevant?

## Slide 13 — Global feature importance

**What it contains:** The actual Random Forest feature-importance chart.

**What to say:** “This chart ranks features at the model level. It summarizes how features contributed to the fitted forest overall. It is not a causal analysis and it is not the explanation shown for an individual ticket in the application.”

**Technical terms:** *Global importance* summarizes model behavior across examples. *Local explanation* describes evidence associated with one prediction.

**Possible panel questions:**
- What does a high importance value indicate?
- Does feature importance prove causation?
- How does this differ from the app’s explanation?

## Slide 14 — Streamlit application overview

**What it contains:** The saved dashboard screenshot, including the real classifier input area and Quick Demo Samples section, plus the implemented prediction flow.

**What to say:** “The user enters a subject and description, selects a ticket type and queue, and submits the ticket. The app reuses the saved pipeline and shows the predicted class, probabilities, matched keywords, and an input-based explanation. The saved project only includes this dashboard screenshot for the main page; there is no separate saved classifier-page capture.”

**Technical terms:** *Probability output* is the model’s estimated class probability for this input. It is not a guarantee of correctness.

**Possible panel questions:**
- What fields can the user enter?
- What does the app explanation show?
- Is the app deployed or integrated into a production ticketing system?

## Slide 15 — Recorded prediction examples

**What it contains:** The three actual saved application screenshots for Urgent, High, and Normal examples, with their captured probabilities.

**What to say:** “These screenshots show three different saved demo inputs and their displayed model outputs. The probability values are specific to the screenshot examples; they are not accuracy scores or guaranteed outcomes.”

**Technical terms:** *Class probability* is the model’s estimated relative likelihood for a class for one input. *Prediction example* is a demonstration, not a test-set performance measure.

**Possible panel questions:**
- Why can an Urgent prediction have less than 100% probability?
- Are these percentages model accuracy?
- Why can a ticket with no counted keyword still receive a higher class probability?

## Slide 16 — Testing, limitations, and future scope

**What it contains:** The verified final QA test result, key limitations, and supported future work.

**What to say:** “I ran the current test suite during final quality checking: all 31 tests passed. The tests cover data, preprocessing, models, explanations, and the Streamlit interface. The main limitations are the generic dataset labels, missing operational fields, limited keyword handling, a repeated normalized row across the saved split, and the lack of evaluation on a target organization’s tickets.”

**Technical terms:** *Duplicate/group-aware split* keeps related repeated records together when splitting. *Temporal validation* evaluates on later records to better represent future use.

**Possible panel questions:**
- What do the 31 tests validate?
- Why do missing operational impact fields matter?
- What evaluation should come next?

## Slide 17 — Conclusion, references, and thank you

**What it contains:** Project summary, selected verified references, and the closing thank-you.

**What to say:** “The project demonstrates a complete workflow from real Kaggle ticket records through preprocessing, model comparison, saved artifacts, and an interactive interface. The Random Forest has the strongest recorded Macro F1 on the held-out data. The result supports a prototype demonstration, not a claim of production readiness. Thank you; I’m happy to answer questions.”

**Technical terms:** *Prototype* is an implemented demonstration used to explore an approach; it may need additional validation and controls before operational deployment.

**Possible panel questions:**
- What is the main contribution of the project?
- What is the first improvement you would make?
- What evidence would be needed before using this model in an IT team?

**Answer note:** Explain that a priority policy validated by IT staff and a representative, authorized evaluation dataset would be necessary before operational claims.
