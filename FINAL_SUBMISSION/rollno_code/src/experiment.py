"""Shared outer folds with nested out-of-fold decisions for tuning and ensembling."""

from dataclasses import dataclass
from functools import partial
from itertools import combinations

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
MEMBERS = (ELASTIC, SVM, TREES, BOOST)
UNWEIGHTED = 'L2 no weighting'
BOTH_WEIGHTS = 'L2 class and joint weighting'
NO_SYMPTOMS = 'L2 metadata without SDQ'
BOTH_NO_SYMPTOMS = 'L2 both without SDQ'
MISSING = 'L2 quantitative missing flags'
FEATURE_ABLATIONS = [META, BRAIN, L2, NO_SYMPTOMS, BOTH_NO_SYMPTOMS]
IMBALANCE_ABLATIONS = [UNWEIGHTED, L2, WEIGHTED, BOTH_WEIGHTS, OVERSAMPLE]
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
        NO_SYMPTOMS: Model('metadata_no_symptoms', balanced),
        BOTH_NO_SYMPTOMS: Model('pca_no_symptoms', balanced),
        MISSING: Model('pca_missing', balanced),
        UNWEIGHTED: Model('pca', partial(logistic, C=0.10)),
        BOTH_WEIGHTS: Model('pca', balanced, 'joint'),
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
    calibrators: dict

    def record(self):
        return {
            'l2_tuned_c': self.tuned_c, 'members': self.members,
            'weight_by_member': dict(zip(self.members, self.weights.tolist())),
            'thresholds_adhd_then_sex': {k: v.tolist() for k, v in self.thresholds.items()},
        }

def base_matrix(training, validation, y, candidates, seed):
    features = FoldFeatures(training, validation, y, seed)
    return np.stack([fit_predict(features, candidates[name], seed)
                     for name in MEMBERS], axis=-1)


def blend_weights(matrix, y):
    scores = np.array([project_score(*y.T, *(matrix[:, :, i] >= 0.5).T)
                       for i in range(len(MEMBERS))])
    return scores / scores.sum() if scores.sum() else np.full(len(MEMBERS), 1 / len(MEMBERS))


def strict_meta_oof(training, y, candidates, seed, folds, base_oof):
    # For the pair (held block, meta-training row block), use a base fit
    # on the complement of both. The reverse pair can reuse the same fit.
    blocks = [validation for _, validation in folds]
    if len(blocks) < 3:
        raise ValueError('Nested stacking requires at least three inner blocks')
    predictions = {}
    for a, b in combinations(range(len(blocks)), 2):
        fit = np.concatenate([ids for k, ids in enumerate(blocks) if k not in (a, b)])
        evaluation = np.concatenate([blocks[a], blocks[b]])
        fitted = base_matrix(training.take(fit), training.take(evaluation), y[fit], candidates, seed)
        predictions[b, a], predictions[a, b] = np.split(fitted, [len(blocks[a])])

    stack_oof = np.empty(y.shape)
    weighted_oof = np.empty(y.shape)
    for held, valid in enumerate(blocks):
        remaining = [k for k in range(len(blocks)) if k != held]
        meta_train = np.concatenate([predictions[held, k] for k in remaining])
        meta_y = y[np.concatenate([blocks[k] for k in remaining])]
        # base_oof[valid] comes from base estimators refitted on all other blocks.
        stack_oof[valid] = stack_predict(stack_fit(meta_train, meta_y, seed), base_oof[valid])
        weighted_oof[valid] = base_oof[valid] @ blend_weights(meta_train, meta_y)
    return stack_oof, weighted_oof


def sigmoid_features(p):
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def fit_calibrators(matrix, y, seed):
    # A diagnostic sigmoid fit on base OOF only. This is evaluated on outer
    # validation and does not change the predefined stack's inputs.
    calibrators = {}
    for i, name in enumerate(MEMBERS):
        calibrators[name] = [
            LogisticRegression(C=1.0, random_state=seed).fit(
                sigmoid_features(matrix[:, target, i]), y[:, target],
            ) for target in range(2)
        ]
    return calibrators


def predict_calibrated(calibrators, probabilities):
    return {
        name: np.column_stack([
            calibrator.predict_proba(sigmoid_features(probabilities[name][:, target]))[:, 1]
            for target, calibrator in enumerate(estimators)
        ]) for name, estimators in calibrators.items()
    }


def inner_decisions(training, y, candidates, seed, n_folds, *, calibration=False):
    folds = stratified_folds(y, n_folds, seed)
    specification = {name: candidates[name] for name in MEMBERS}
    for c in TUNING_C:
        specification[c] = Model('pca', partial(LogisticRegression, C=c, max_iter=3000,
                                                class_weight='balanced', random_state=seed))
    oof = {key: np.empty(y.shape) for key in specification}
    for fit, validation in folds:
        features = FoldFeatures(training.take(fit), training.take(validation), y[fit], seed)
        for key, model in specification.items():
            oof[key][validation] = fit_predict(features, model, seed)

    c_thresholds = {c: tuned_thresholds(y, oof[c]) for c in TUNING_C}
    tuned_c = max(TUNING_C, key=lambda c: project_score(*y.T, *(oof[c] >= c_thresholds[c]).T))
    matrix = np.stack([oof[name] for name in MEMBERS], axis=-1)
    stack_oof, weighted_oof = strict_meta_oof(training, y, candidates, seed, folds, matrix)
    thresholds = {
        TUNED: c_thresholds[tuned_c],
        AVG: tuned_thresholds(y, matrix.mean(axis=-1)),
        WEIGHT_AVG: tuned_thresholds(y, weighted_oof),
        STACK: tuned_thresholds(y, stack_oof),
    }
    calibrators = fit_calibrators(matrix, y, seed) if calibration else {}
    return Decisions(specification[tuned_c], tuned_c, list(MEMBERS), blend_weights(matrix, y),
                     thresholds, stack_fit(matrix, y, seed), calibrators)


def ensemble_probabilities(decisions, probabilities):
    matrix = np.stack([probabilities[key] for key in decisions.members], axis=-1)
    return {
        AVG: matrix.mean(axis=-1),
        WEIGHT_AVG: matrix @ decisions.weights,
        STACK: stack_predict(decisions.stack, matrix),
    }


def cross_validate(development, y, folds, seed, inner_folds):
    # Stacking is declared up front. Outer validation is used for measurement.
    candidates = models(seed)
    rows, tuning_log = [], []
    outer = {key: np.empty(y.shape) for key in [*MEMBERS, STACK]}
    calibrated = {key: np.empty(y.shape) for key in MEMBERS}
    stack_labels = np.empty_like(y)
    for fold_number, (fit, validation) in enumerate(folds, start=1):
        training, valid = development.take(fit), development.take(validation)
        decisions = inner_decisions(training, y[fit], candidates, seed, inner_folds, calibration=True)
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
        for key in outer:
            outer[key][validation] = probabilities[key]
        for key, values in predict_calibrated(decisions.calibrators, probabilities).items():
            calibrated[key][validation] = values
        stack_labels[validation] = probabilities[STACK] >= decisions.thresholds[STACK]
        print(f'Completed outer fold {fold_number}/{len(folds)}', flush=True)

    scores = pd.DataFrame(rows)
    final = scores.loc[scores['model'] == STACK].assign(model=FINAL)
    scores = pd.concat([scores, final], ignore_index=True)
    summary = scores.groupby('model', sort=False)[METRICS].agg(['mean', 'std'])
    summary.columns = ['_'.join(pair) for pair in summary.columns]
    summary.index.name = 'model'
    return scores, summary, STACK, tuning_log, outer, calibrated, stack_labels


def fit_final(development, targets, evaluation_inputs, decisions, winner, seed):
    features = FoldFeatures(development, evaluation_inputs, targets, seed)
    candidates = models(seed)
    probs = {name: fit_predict(features, candidates[name], seed) for name in decisions.members}
    return (ensemble_probabilities(decisions, probs)[winner] >= decisions.thresholds[winner]).astype(int)

