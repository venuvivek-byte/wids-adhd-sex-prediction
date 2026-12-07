# PRML submission compliance audit

This audit uses the supplied Final Project Brief and the final preparation instructions. The submission copy is isolated from the research workspace.

## Model and holdout history

The executable corrected notebook designates **corrected stacking** as the assignment final model. It returns the Final ensemble CV row and produces the archived competition submission and Table 2. Tuned L2 is the strongest single-model comparator in that notebook and the benchmark in later sex-model work. The later brief's informal description of tuned L2 as a final model does not match the executable assignment artifacts. Tuned L2 has no archived holdout evaluation. No later candidate was promoted.

The original ensemble strategy used outer development results to select a stack. In the corrected version the stack is predeclared, and the deeper cross-fitting excludes the entire meta-validation block. The historical holdout score had already been published internally before the correction. The available scripts and records show development-only model and cutoff fitting and a final score computed after freezing, with no recorded use of holdout labels or scores to tune the corrected stack. The corrected result is a historical reevaluation on the same cohort, rather than a new independent confirmation. The archive cannot independently establish decisions outside the recorded workflow.

## Checklist

| Requirement | Evidence and status |
| --- | --- |
| WiDS data only and traditional ML | TRAIN_NEW categorical, quantitative, and connectome data aligned by participant ID with the training solutions. Unlabelled TEST files used to predict the submission. No external labelled data or neural networks. |
| Fixed seed and joint-stratified 80/20 holdout | Seed 42. The verified historical split has 970 development and 243 held-out IDs out of 1,213. Joint ADHD and sex stratification is implemented in the split helper. The archived ID ledger is included locally. |
| Shared development folds | Five fixed joint-stratified outer folds. All 22 rows in Table 1 use these folds. The Final ensemble line represents the predeclared Stack row. Other development protocols are documented separately in FINAL_PROJECT_STATUS.md. |
| Leakage controls and final fit | Fold-local preprocessing, inner-only cutoffs and stacking cross-fitting. The archived final refit used the full development partition. No course holdout or test labels were used for fresh preparation runs. |
| Metric and class imbalance | One shared score function averages positive-class F1 for ADHD and recorded female sex, with row weight 2 for true female ADHD cases and 1 otherwise. Plain accuracy is unweighted. The Kaggle Evaluation page returned no readable metric text; the package follows the supplied brief's exact weighting. |
| Table 1 | Six specified headers with fold mean ± sample SD to three decimals for every comparable row. Frozen model rows, alternatives, and ablations included. |
| Table 2 | Five metrics and both confusion matrices for the designated stack. Uses verified archived aggregate output with the original held-out IDs. Scores: 0.898 ADHD F1, 0.658 sex F1, 0.778 project score, 0.811 ADHD accuracy and 0.510 sex accuracy. |
| Figures | Title, axes, captions and consistent styling for the CV score bar chart, both Table 2 confusion matrices, and feature/imbalance ablation. |
| Written report | A4, 11 pt body, 4–6 content pages, and the nine required sections in sequence. DOCX and PDF in the top-level submission folder. |
| Presentation | Five slides in the required order, 16:9, minimum 18 pt, editable PPTX and matching PDF. Slide 4 includes both score tables and the CV bar chart. Student name and roll number need replacement. |
| Raw-to-results notebook and ZIP | One notebook, pinned dependencies and only imported source helpers. It regenerates Table 1, figures and the submission from raw WiDS files. Table 2 re-evaluation is explicitly gated and only for use where permitted by the holdout protocol. |
| Three-run holdout proof | The three original fresh-kernel archives dated 6 December 2026 have matching 0.778 scores, Table 1, Table 2, prediction and split hashes. New preparation replays use the protected development ledger and do not score the holdout. |
| Filenames and identity | ROLLNO and STUDENT NAME are placeholders. No explicit verified student name or roll number was found. |
| Protection | Original source, reports and experiment artifacts were hashed before checking. All preparation writes go to FINAL_SUBMISSION or its isolated verification scratch directory. |

The notebook reads the local archive or extracted files. Access to the dataset remains subject to the [Kaggle competition terms](https://www.kaggle.com/competitions/widsdatathon2025/data). The original dataset download date was unavailable.

## Final verification

All three fresh preparation notebooks completed and matched. They regenerated Table 1, the competition predictions, and the three figures. They used the historical aggregate for Figure 2 and produced no new historical holdout score. The original three holdout scores remained verified.

The report PDF has six A4 content pages plus references, and the editable DOCX was generated from the same content and checked for all sections and figure embeds. The deck has five 16:9 slides with all text at 18 pt or larger. The three supplied figures match the reported results. All 237 protected workspace hashes were unchanged.

Microsoft Word opened the final DOCX and exported six A4 content pages plus references. The source Git status outside FINAL_SUBMISSION matches the initial snapshot. Verification receipts and previews were retained in the separate local audit archive.
