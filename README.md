# WiDS ADHD and sex prediction

Traditional machine learning for predicting ADHD diagnosis and recorded sex from functional connectivity and participant metadata. The final stacked ensemble scored 0.771 mean weighted F1 in cross-validation and 0.778 on the local holdout.

- [Executed notebook](rollno_code/run_all.ipynb)
- [Run instructions](rollno_code/README.md)
- [Report](rollno_report.pdf) and [slides](rollno_slides.pdf)
- [Cross-validation results](rollno_code/outputs/table1.csv), [holdout results](rollno_code/outputs/table2.csv), and [reproducibility log](rollno_code/outputs/run_log.txt)

Download the data from the [WiDS Datathon 2025 Kaggle page](https://www.kaggle.com/competitions/widsdatathon2025/data). The raw dataset and participant-level outputs are stored locally. The notebook regenerates the submission and split files when run with the competition data. The public code ZIP contains the same shareable files as the code directory.
