"""Shared outer folds with nested out-of-fold decisions for tuning and ensembling."""

from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.utils import check_random_state

from .data import stratified_folds
from .features import FoldFeatures
from .metric import accuracy, participant_weights, project_score

METRICS = ['adhd_f1_weighted', 'sex_f1_weighted', 'project_score', 'adhd_accuracy', 'sex_accuracy']
MAJORITY = 'Majority'
L2 = 'L2 balanced'
META = 'L2 metadata'
BRAIN = 'L2 connectome'
TOP_K = 'L2 top-K edges'
L1 = 'L2 L1-selected edges'
WEIGHTED = 'L2 joint weighting'
OVERSAMPLE = 'L2 oversampling'
TUNED = 'L2 tuned'
ELASTIC = 'Elastic net'
SVM = 'RBF SVM'
TREES = 'ExtraTrees'
BOOST = 'LightGBM'
AVG = 'Simple average'
WEIGHT_AVG = 'Weighted average'
STACK = 'Stacking'
FINAL = 'Final ensemble'
ENSEMBLES = [AVG, WEIGHT_AVG, STACK]
TUNING_C = (0.03, 0.30)


@dataclass(frozen=True)
class Model:
    variant: str
    estimator: object
    sampling: str = 'none'


def models(seed):
    logistic = partial(LogisticRegression, max_iter=3000, random_state=seed)
    balanced = partial(logistic, C=0.10, class_weight='balanced')
    return {
        MAJORITY: Model('constant', partial(DummyClassifier, strategy='most_frequent')),
        L2: Model('pca', balanced),
        META: Model('metadata', balanced),
        BRAIN: Model('connectome', balanced),
        TOP_K: Model('top_k', balanced),
        L1: Model('l1', balanced),
        WEIGHTED: Model('pca', partial(logistic, C=0.10), 'joint'),
        OVERSAMPLE: Model('pca', partial(logistic, C=0.10), 'oversample'),
        ELASTIC: Model('pca', partial(logistic, C=0.12, solver='saga', l1_ratio=0.35,
                                     class_weight='balanced', tol=0.001), 'joint'),
        SVM: Model('pca', partial(SVC, C=2, gamma='scale', probability=True,
                                 class_weight='balanced', random_state=seed)),
        TREES: Model('pca', partial(ExtraTreesClassifier, n_estimators=140,
                                   min_samples_leaf=4, max_features=0.65,
                                   class_weight='balanced', n_jobs=1, random_state=seed)),
        BOOST: Model('metadata', partial(LGBMClassifier, n_estimators=110, num_leaves=15,
                                        learning_rate=0.045, min_child_samples=25,
                                        class_weight='balanced', deterministic=True,
                                        force_col_wise=True, n_jobs=1, verbosity=-1,
                                        random_state=seed), 'joint'),
    }


def oversample(target, seed):
    rng = check_random_state(seed)
    groups = [np.flatnonzero(target == value) for value in (0, 1)]
    largest = max(map(len, groups))
    added = [rng.choice(group, size=largest - len(group), replace=True) for group in groups]
    return np.concatenate([np.arange(len(target)), *added])


def fit_predict(fold, model, seed):
    probabilities = []
    for target in range(2):
        labels = fold.y[:, target]
        if model.variant == 'constant':
            train = np.zeros((len(labels), 1))
            val = np.zeros((len(fold.validation.frame), 1))
        else:
            train, val = fold.matrices(model.variant, target)
        training_options = {}
        if model.sampling == 'joint':
            training_options['sample_weight'] = participant_weights(*fold.y.T)
        if model.sampling == 'oversample':
            indices = oversample(labels, seed)
            train, labels = train[indices], labels[indices]
        estimator = model.estimator()
        if isinstance(estimator, LGBMClassifier):
            columns = [f'x{i}' for i in range(train.shape[1])]
            train, val = pd.DataFrame(train, columns=columns), pd.DataFrame(val, columns=columns)
        estimator.fit(train, labels, **training_options)
        probabilities.append(estimator.predict_proba(val)[:, 1])
    return np.column_stack(probabilities)


def evaluate(y, prediction):
    return (*project_score(*y.T, *prediction.T, components=True), *accuracy(*y.T, *prediction.T))


def tuned_thresholds(y, probabilities):
    # Each F1 depends on a single threshold. Grid ties favour the default.
    grid = sorted(np.linspace(0.10, 0.90, 33), key=lambda x: (abs(x - 0.5), x))
    default = probabilities >= 0.5
    thresholds = []
    for target in range(2):
        def score(threshold):
            predictions = default.copy()
            predictions[:, target] = probabilities[:, target] >= threshold
            return project_score(*y.T, *predictions.T, components=True)[target]

        thresholds.append(max(grid, key=score))
    return np.array(thresholds)


def stack_fit(matrix, y, seed):
    # Each target uses only probabilities for that target and the training labels.
    weights = participant_weights(*y.T)
    return [LogisticRegression(C=1.0, max_iter=1000, random_state=seed).fit(
        matrix[:, target, :], y[:, target], sample_weight=weights,
    ) for target in range(2)]


def stack_predict(estimators, matrix):
    return np.column_stack([model.predict_proba(matrix[:, k, :])[:, 1]
                            for k, model in enumerate(estimators)])


@dataclass
class Decisions:
    tuned_model: Model
    tuned_c: float
    members: list
    weights: np.ndarray
    thresholds: dict
    stack: list

    def record(self):
        return {
            'l2_tuned_c': self.tuned_c, 'members': self.members,
            'weight_by_member': dict(zip(self.members, self.weights.tolist())),
            'thresholds_adhd_then_sex': {k: v.tolist() for k, v in self.thresholds.items()},
        }


def inner_decisions(training, y, candidates, seed, n_folds):
    folds = stratified_folds(y, n_folds, seed)
    pool = [L2, ELASTIC, SVM, TREES, BOOST]
    specification = {key: candidates[key] for key in pool}
    for c in TUNING_C:
        specification[c] = Model('pca', partial(LogisticRegression, C=c, max_iter=3000,
                                                class_weight='balanced', random_state=seed))
    oof = {key: np.empty(y.shape) for key in specification}

    for fit, validation in folds:
        features = FoldFeatures(training.take(fit), training.take(validation), y[fit], seed)
        for key, model in specification.items():
            oof[key][validation] = fit_predict(features, model, seed)

    def score(prob, threshold):
        return project_score(*y.T, *(prob >= threshold).T)

    c_thresholds = {c: tuned_thresholds(y, oof[c]) for c in TUNING_C}
    tuned_c = max(TUNING_C, key=lambda c: score(oof[c], c_thresholds[c]))
    # Choose one linear member and keep three other families for diversity.
    strength = {key: score(oof[key], 0.5) for key in pool}
    linear = max([L2, ELASTIC], key=strength.get)
    members = [linear, SVM, TREES, BOOST]
    weights = np.array([strength[key] for key in members])
    weights /= weights.sum()
    matrix = np.stack([oof[name] for name in members], axis=-1)

    # Cross-fit the stack's OOF probabilities used for its threshold. All of
    # these decisions stay within the corresponding outer training partition.
    stack_oof = np.empty(y.shape)
    for fit, validation in folds:
        stack_oof[validation] = stack_predict(stack_fit(matrix[fit], y[fit], seed), matrix[validation])
    thresholds = {
        TUNED: c_thresholds[tuned_c],
        AVG: tuned_thresholds(y, matrix.mean(axis=-1)),
        WEIGHT_AVG: tuned_thresholds(y, matrix @ weights),
        STACK: tuned_thresholds(y, stack_oof),
    }
    return Decisions(specification[tuned_c], tuned_c, members, weights, thresholds,
                     stack_fit(matrix, y, seed))


def ensemble_probabilities(decisions, probabilities):
    matrix = np.stack([probabilities[key] for key in decisions.members], axis=-1)
    return {
        AVG: matrix.mean(axis=-1),
        WEIGHT_AVG: matrix @ decisions.weights,
        STACK: stack_predict(decisions.stack, matrix),
    }


def cross_validate(development, y, folds, seed, inner_folds):
    candidates = models(seed)
    rows, tuning_log = [], []
    for fold_number, (fit, validation) in enumerate(folds, start=1):
        training, valid = development.take(fit), development.take(validation)
        decisions = inner_decisions(training, y[fit], candidates, seed, inner_folds)
        tuning_log.append({'outer_fold': fold_number, **decisions.record()})
        features = FoldFeatures(training, valid, y[fit], seed)
        probabilities = {name: fit_predict(features, model, seed)
                         for name, model in candidates.items()}
        probabilities[TUNED] = fit_predict(features, decisions.tuned_model, seed)
        probabilities.update(ensemble_probabilities(decisions, probabilities))
        for name, probs in probabilities.items():
            prediction = probs >= decisions.thresholds.get(name, 0.5)
            rows.append({'model': name, 'fold': fold_number,
                         **dict(zip(METRICS, evaluate(y[validation], prediction)))})
        print(f'Completed outer fold {fold_number}/{len(folds)}', flush=True)

    scores = pd.DataFrame(rows)
    means = scores.groupby('model', sort=False)['project_score'].mean()
    winner = max(ENSEMBLES, key=means.get)
    final = scores.loc[scores['model'] == winner].assign(model=FINAL)
    scores = pd.concat([scores, final], ignore_index=True)
    summary = scores.groupby('model', sort=False)[METRICS].agg(['mean', 'std'])
    summary.columns = ['_'.join(pair) for pair in summary.columns]
    summary.index.name = 'model'
    return scores, summary, winner, tuning_log


def fit_final(development, targets, evaluation_inputs, decisions, winner, seed):
    # Evaluate and predict the competition data after a single full-dev refit.
    # The final ensemble bundle has no code path to the held-out labels.
    features = FoldFeatures(development, evaluation_inputs, targets, seed)
    candidates = models(seed)
    probs = {name: fit_predict(features, candidates[name], seed) for name in decisions.members}
    return (ensemble_probabilities(decisions, probs)[winner] >= decisions.thresholds[winner]).astype(int)

