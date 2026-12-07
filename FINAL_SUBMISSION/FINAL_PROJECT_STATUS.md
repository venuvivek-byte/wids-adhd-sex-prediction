# Final project status

**Corrected stacking is the submission model.** It appears as the Final ensemble row. The saved notebook and archived Table 2 designate this model. Tuned L2 remains the single-model benchmark and has no archived holdout score.

Original PCA256 remains an experimental alternative. Recall-constrained PCA256 is the frozen follow-up candidate. The 2× male-training-weight variant is an exploratory candidate and has not replaced the frozen candidate or assignment final model. Its training weight did not alter the evaluation weighting.

## Historical model comparison

The original and corrected stacking protocols differ at the meta-validation and ensemble-selection stages. Those runs used the same cohort. This table records their provenance separately from the comparable assignment Table 1.

| Model or protocol | Historical CV project score | Historical holdout project score |
| --- | ---: | ---: |
| Original tuned L2 | 0.774 ± 0.015 | — |
| Original stacking | 0.771 ± 0.014 | 0.778 |
| Corrected implementation | 0.765 ± 0.020 | 0.778 |

## Separate exploratory development comparison

These results use two previously examined development repeats and the sex-model protocol. Female-with-ADHD recall refers to correctly predicting female in that group. These rows are excluded from the main five-fold submission table. No exploratory model received a historical holdout score.

| Model or variant | Weighted sex F1 | Project score | Female recall | Female-with-ADHD sex recall | Male specificity |
| --- | ---: | ---: | ---: | ---: | ---: |
| PCA256 | 0.6966 | 0.7888 | 82.88% | 81.25% | 55.26% |
| PCA256 recall-constrained | 0.6860 | 0.7835 | 90.09% | 89.00% | 39.95% |
| Tuned L2 | 0.6616 | 0.7713 | 87.24% | 85.25% | 37.52% |
| PCA256 + regional summaries | 0.6743 | 0.7777 | 87.39% | 83.75% | 42.31% |
| Male training weight x1.25 | 0.6866 | 0.7838 | 89.79% | 89.00% | 40.42% |
| Male training weight x1.50 | 0.6823 | 0.7817 | 89.94% | 88.75% | 39.01% |
| Male training weight x2.00 | 0.6887 | 0.7849 | 89.79% | 89.00% | 41.13% |
| Metadata + connectivity blend | 0.6794 | 0.7802 | 92.94% | 93.00% | 32.34% |
| Cutoff strict F1 floor | 0.6860 | 0.7835 | 90.09% | 89.00% | 39.95% |
| Cutoff tuned L2 F1 floor | 0.6884 | 0.7847 | 89.49% | 88.50% | 41.60% |

Original PCA256 missed both 3-percentage-point recall limits in its comparison with tuned L2. Those limits were internal advancement criteria. The assignment specifies the weighted F1 score and does not prescribe either recall limit.

The five-block stacking comparison used one development fold only. The earlier adaptive sex-selection analysis used a different inner-selection policy, and the leave-one-scan-site-out results used grouped splits. Their original results and settings remain in the research workspace. No independent labelled cohort became available.

## Reproducibility and protection

All three archived runs scored 0.778. During preparation, 3 fresh kernels matched the development fold metrics, frozen settings, split IDs and competition predictions. The preparation runs excluded the historical holdout.
All 237 protected inputs retained their original SHA-256 hashes. The raw data and archived experiment results remain in the research workspace. The package includes the holdout ID ledger and the unlabeled-test predictions for local academic submission.

## Before handing in

Replace STUDENT NAME and ROLLNO on slide 1 and in the report. Replace ROLLNO in all five filenames, then export the updated PDF copies. The original Kaggle download date is unavailable. The exact wording of the Kaggle Evaluation tab was inaccessible, so the score follows the supplied project brief.
