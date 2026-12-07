# WiDS ADHD and sex prediction

Traditional machine learning for predicting ADHD diagnosis and recorded sex from functional connectivity and participant metadata. The corrected stacking ensemble scored 0.765 ± 0.020 across five development folds and 0.778 on the historical holdout. The project score is the mean of the two weighted F1 scores.

- [Final submission](FINAL_SUBMISSION/), [report](FINAL_SUBMISSION/ROLLNO_report.pdf), and [slides](FINAL_SUBMISSION/ROLLNO_slides.pdf)
- [Executed notebook](FINAL_SUBMISSION/rollno_code/run_all.ipynb) and [run instructions](FINAL_SUBMISSION/rollno_code/README.md)
- [Cross-validation results](FINAL_SUBMISSION/rollno_code/outputs/table1.csv), [historical holdout results](FINAL_SUBMISSION/rollno_code/outputs/table2.csv), and [reproducibility log](FINAL_SUBMISSION/rollno_code/outputs/run_log.txt)
- [Compliance audit](FINAL_SUBMISSION/SUBMISSION_COMPLIANCE_AUDIT.md) and [experiment history](FINAL_SUBMISSION/FINAL_PROJECT_STATUS.md)

Download the data from the [WiDS Datathon 2025 Kaggle page](https://www.kaggle.com/competitions/widsdatathon2025/data). The raw data, participant-level outputs, and complete academic ZIP are stored locally. The notebook regenerates the competition predictions and split files when run with the competition data.
