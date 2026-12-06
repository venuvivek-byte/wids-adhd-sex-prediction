# Predicting ADHD and Sex from Brain Connectivity

**Final Project Brief**

## Overview and scope

You will build a traditional machine learning pipeline that predicts two things about a child from brain-scan data: whether the child has an ADHD diagnosis, and whether the child is female or male. You will score it with a given metric, present it in a short slide deck, explain it in a report, and prove that your code reproduces your results.

You must hand in four items:

| Item | Limit | Section |
|---|---|---|
| Slide deck | 5 to 7 slides, fixed layout | The slide deck |
| Report | 4 to 6 pages | The written report |
| Code package | Runs from the raw files to the final predictions | Code and reproducibility |
| Reproducibility proof | Three runs with matching scores | Code and reproducibility |

**Scope.** In scope: data exploration, validation design, model building and comparison, imbalance handling, ensembles, error analysis, and honest reporting. Out of scope: neural networks of any kind, pretrained models and external labelled data.

## Rules

- Use traditional machine learning only: linear and regression models, support vector machines, tree ensembles, gradient boosting and similar methods. Neural networks, including graph neural networks and pretrained models, are not allowed.
- Anything your pipeline learns from data (scaling, transformations, model fitting) must be learned from training data only. Test children must never influence it.
- No external labelled data. Do not look for or use test labels. The held-out children of Table 2 may not be used in any decision before the final score.
- All work must be your own. You will be asked questions about your notebook, slides and report in a viva, and marks depend on your explanations as well as your files.
- Late or incomplete packages, extra slides and reports over the limit lose marks.

**Background.** ADHD is one of the most common childhood neurodevelopmental conditions and is diagnosed from behaviour and questionnaires. It is also diagnosed later, and missed more often, in girls than in boys. If measurable patterns in brain activity could support earlier and fairer diagnosis, especially for girls, that would matter in practice. This is why the metric below gives extra weight to the group that is most often missed.

## How you are assessed

- Whether your validation gives an honest estimate of performance on unseen children, including keeping the held-out children untouched until the final score.
- The quality of your preparation of the data, models and ensemble, and the evidence you give for each choice.
- How well you handle the imbalance between the classes and the extra weight on the group that is most often missed.
- Whether your numbers are presented in the required format and are consistent across slides, report and code.
- Whether your results reproduce from your folder.
- Whether you follow the slide layout and the page limits.
- Your answers in the viva.

## Dataset

The dataset is the 2025 Women in Data Science (WiDS) Datathon data on Kaggle: <https://www.kaggle.com/competitions/widsdatathon2025>. Use only this data.

To get it:

1. Sign in to Kaggle and open the competition page above.
2. Accept the competition rules (Join Competition, or Late Submission if it has closed).
3. Open the Data tab to see the file list, then attach the data to a Kaggle Notebook with Add Input, or download it.

Each row is one child, with three kinds of information: a brain-connectivity record from a functional MRI scan (how strongly each pair of brain regions' activity moves together, given as one long row of numbers), background information about the child and family (sociodemographic, emotional and parenting measures), and, in the training data only, the two labels. The test data has the same inputs without labels.

The data comes from the Healthy Brain Network (Child Mind Institute) and the Reproducible Brain Charts project. The exact file names, columns and sizes are on the Data tab. Read them before you start, and describe what you found in your report.

**Dataset reference for your report:** WiDS Datathon 2025, Kaggle, <https://www.kaggle.com/competitions/widsdatathon2025>, accessed on the date you downloaded it.

**Sources:** WiDS Datathon 2025 on Kaggle (<https://www.kaggle.com/competitions/widsdatathon2025>), the competition page; WiDS Worldwide datathon post (<https://www.widsworldwide.org/?p=21392>), background on the task.

## Task and required metric

For every child in the test set, predict two binary outcomes: ADHD diagnosis (1 = yes, 0 = no) and sex (1 = female, 0 = male).

The required metric is the F1 score of each target, averaged. F1 balances precision (how many predicted positives are real) and recall (how many real positives you found), so it is not fooled by a model that always predicts the majority class. Children who are both female and diagnosed with ADHD are weighted 2× when F1 is computed.

Implement the metric once, in your own code, and use the same function everywhere: in validation, in the results table and in the slides. A sketch, to be checked against the Evaluation tab on Kaggle:

```python
from sklearn.metrics import f1_score

def project_score(y_adhd, y_sex, p_adhd, p_sex):
    w = 1 + ((y_adhd == 1) & (y_sex == 1))  # 2 for female ADHD, else 1
    f1_adhd = f1_score(y_adhd, p_adhd, sample_weight=w)
    f1_sex = f1_score(y_sex, p_sex, sample_weight=w)
    return (f1_adhd + f1_sex) / 2
```

If the Evaluation tab defines the weights differently from this sketch, follow the Evaluation tab and say so in your report.

Also report, for context only, the plain accuracy of each target. Accuracy is not the project metric, and a model that always predicts the majority class scores well on it.

## How to present your metrics

Every score in your slides and report must come from one results table in the format below, so that results can be compared across students and checked quickly.

**Table 1 (mandatory): cross-validated results.** One row per model you trained, including every baseline and the final ensemble. Use the same folds for every row, computed on the training children that remain after the held-out children of Table 2 are removed. Give each value as mean ± standard deviation over the folds, with three decimals.

| Model | ADHD F1 (weighted) | Sex F1 (weighted) | Project score (mean of the two) | ADHD accuracy | Sex accuracy |
|---|---|---|---|---|---|
| Baseline 1 (name it) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 | 0.000 |
| Model 2 (name it) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 | 0.000 |
| Final ensemble | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 | 0.000 |

**Table 2 (mandatory): the held-out test.** Before you start modelling, set aside a random 20% of the training children, stratified by the two labels, with a fixed seed that you write in your README. Do not use these children for anything during development: not for choosing models, settings or thresholds. When your final model is fixed, train it on the remaining 80% and score it once on the held-out children. Report ADHD F1, sex F1, the project score and both accuracies to three decimals, and the confusion matrices. This is a single score, so no spread is needed. The competition's own test set has no labels you can use, so this held-out check is your test result. If Kaggle still shows a score for a late submission, you may add it, clearly labelled as a second result.

**Figures (mandatory).**

1. A bar chart of the project score from Table 1, with error bars, one bar per model.
2. A confusion matrix for the final model, for each of the two targets, with the counts shown.
3. One figure of your choice that supports your main claim, for example an ablation chart or a per-fold score plot.

**Rules for presenting numbers:**

- The same function and the same folds produce every number. Do not mix scores computed in different ways.
- Report spread (standard deviation over folds) with every cross-validated score. A single number without spread will not be accepted.
- Label every axis and give every figure a caption that states the claim it supports.
- Round to three decimals, and never report a number in the slides that is not in Table 1 or Table 2.

## The slide deck

Your deck must have between 5 and 7 slides and must follow the layout below, slide by slide and in this order. A deck outside that range, with the slides in a different order, or with appendix slides will lose marks. Slides 1 to 5 are mandatory; slides 6 and 7 are optional, and you may use at most those two extra slides.

| Slide | Title | Must contain |
|---|---|---|
| 1 | Problem and data | The task in one sentence, the dataset (with the Kaggle link), the two targets, and the metric in one line. Your name and roll number. |
| 2 | Novelty | What is different about your approach compared with the obvious baseline. Two or three claims, each backed by a number from Table 1. If your approach is standard, say so and say what you did well. |
| 3 | Methodology | One diagram of your pipeline from raw files to predictions, with the key settings: validation scheme, models, how imbalance was handled, how the final model was built. |
| 4 | Scores | Table 1 (cross-validated results), Table 2 (the held-out test score), and the bar chart. Highlight the final model. |
| 5 | Improvements and limitations | What you would do next, what you could not test, risks to your result (noise, small groups, data limits), and what you would check before trusting the model. |
| 6 (optional) | Analysis | Confusion matrices, an ablation of what helped and what did not, and the errors the model makes. |
| 7 (optional) | Reproducibility | Proof that your code reproduces your results: the three run scores described in the code section. |

**Slide rules:**

- Use 16:9 slides. Text no smaller than 18 pt, no more than six bullets per slide, one main message per slide, stated in the slide title.
- Do not paste screenshots of code. Show results as tables and charts you made yourself.
- Every number on a slide must appear in Table 1 or Table 2.
- Submit the deck as a PDF, and the original file, named `rollno_slides`.
- The page limit is a hard limit. A slide that is crowded to fit more in is penalised in the same way as an extra slide.

## The written report

The report is 4 to 6 pages (A4 or Letter, 11 pt, references and the declaration not counted), submitted as a PDF named `rollno_report`. It must follow this structure:

1. **Summary:** the problem, your approach and your final scores, in about 150 words.
2. **Data:** what the files contain, class balance of both targets, missing values, and anything unusual you found.
3. **Validation design:** how you split the data, why it is a fair estimate of performance on unseen children, how you avoided using test information, and how you set aside and protected the held-out children.
4. **Methods:** each model and preprocessing step, with the settings you used, and how the final model was built.
5. **Results:** Table 1, Table 2 and the three figures, with a short reading of what they show.
6. **Discussion:** what worked, what did not, why you think so, and the limits of the result.
7. **Improvements:** what you would try with more time or data.
8. **Reproducibility statement:** the environment, the random seeds, the commands that reproduce the results, and a summary of the three-run proof.
9. **References and declaration:** the dataset reference and every source you used; a short declaration of any tools, including AI tools, that you used and for what.

Write in your own words. Claims in the report must be supported by numbers in Table 1 or Table 2. You may be asked in a viva to explain any sentence.

## Code and reproducibility

You must submit all the code you ran, and show that anyone can run it from the raw files and get your results again. Submit one folder (zipped, named `rollno_code`) with this layout:

```
rollno_code/
  README.md            how to run it, in five lines or fewer
  requirements.txt     every library with its version
  run_all.ipynb        one notebook: raw files -> final predictions and Table 1
  src/                 any helper code you import (optional)
  outputs/
    submission.csv     your final predictions
    table1.csv         the cross-validated results table
    figures/           every figure used in the slides and report
    run_log.txt        the log of the reproducibility runs
```

**Code requirements:**

- One notebook, `run_all.ipynb`, must run from top to bottom without manual steps, and create `submission.csv`, `table1.csv` and the figures.
- Set the random seed once at the top and use it everywhere (data splits, models, resampling). Write the seed in the README. Save the IDs of the held-out children in `outputs/holdout_ids.csv`.
- Every number in the slides and report must be produced by this notebook. Do not hard-code results.
- Read the data from the Kaggle input path or from one clearly named folder. Do not use any file that is not part of the competition data.
- The code must be your own and must be commented well enough that you can explain it in a viva.

**Proof of reproducibility.** Run `run_all.ipynb` three times, each time from a fresh session (on Kaggle, use Save Version with Save & Run All, or restart the kernel and run all). After each run, record the project score of your best (final) model on the held-out children. The three scores must be identical to three decimals. Put the three scores and the date of each run in `run_log.txt`, and show them as a three-row table in your report.

Some libraries use several threads and can give tiny differences between runs even with a fixed seed. If your three scores differ, say so, explain why, and show that the difference is below 0.005. List your library versions in `requirements.txt`.
