"""The project metric and the unweighted accuracy reported alongside it."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def participant_weights(y_adhd, y_sex):
    return 1 + ((np.asarray(y_adhd) == 1) & (np.asarray(y_sex) == 1))


def project_score(y_adhd, y_sex, p_adhd, p_sex, *, components=False):
    weights = participant_weights(y_adhd, y_sex)
    adhd = f1_score(y_adhd, p_adhd, sample_weight=weights, zero_division=0)
    sex = f1_score(y_sex, p_sex, sample_weight=weights, zero_division=0)
    score = (adhd + sex) / 2
    return (adhd, sex, score) if components else score


def accuracy(y_adhd, y_sex, p_adhd, p_sex):
    return accuracy_score(y_adhd, p_adhd), accuracy_score(y_sex, p_sex)


def check_metric():
    # Missing one female ADHD positive counts as two false negatives in both F1s.
    adhd, sex = [0, 1, 1, 1], [0, 0, 1, 0]
    assert np.isclose(project_score(adhd, sex, [0, 1, 0, 1], [0, 0, 0, 0]), 1 / 3)
    assert np.isclose(project_score(adhd, sex, [1] * 4, [0] * 4), 4 / 9)
    assert project_score(adhd, sex, adhd, sex) == 1
    assert project_score([0, 0], [0, 0], [0, 0], [0, 0]) == 0
