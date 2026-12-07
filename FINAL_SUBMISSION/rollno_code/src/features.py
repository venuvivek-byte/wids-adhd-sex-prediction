"""Fold-local feature pipelines shared by the model comparisons."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, SelectFromModel, VarianceThreshold, f_classif
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC


def feature_pipeline(groups, variant, seed):
    """Use column names from the source files, and fit all statistics on the fold."""
    categorical = groups['categorical']
    quantitative = groups['quantitative']
    if variant == 'metadata_no_symptoms':
        quantitative = [name for name in quantitative if not name.startswith('SDQ_')]
    connectome = groups['connectome']
    metadata = [
        ('categories', Pipeline([
            ('mode', SimpleImputer(strategy='most_frequent', keep_empty_features=True)),
            ('one_hot', OneHotEncoder(handle_unknown='ignore', sparse_output=False,
                                      dtype=np.float32)),
        ]), categorical),
        ('category_missing', MissingIndicator(features='all'), categorical),
        ('numbers', Pipeline([
            ('median', SimpleImputer(strategy='median', keep_empty_features=True)),
            ('scale', StandardScaler()),
        ]), quantitative),
    ]
    if variant == 'metadata_missing':
        metadata.append(('number_missing', MissingIndicator(features='all'), quantitative))
    if variant in ('metadata', 'metadata_no_symptoms', 'metadata_missing'):
        return ColumnTransformer(metadata)

    # PCA preserves broad covariance structure. The supervised alternatives
    # select edges per target, so their pipelines must be fitted separately.
    steps = [
        ('impute', SimpleImputer(strategy='mean')),
        ('variance', VarianceThreshold(1e-8)),
        ('scale', StandardScaler()),
    ]
    if variant in ('pca', 'connectome'):
        steps.extend([
            ('pca', PCA(n_components=64, svd_solver='randomized', iterated_power=2,
                        random_state=seed)),
            ('component_scale', StandardScaler()),
        ])
    elif variant == 'top_k':
        steps.append(('select', SelectKBest(f_classif, k=256)))
    elif variant == 'l1':
        steps.extend([
            ('screen', SelectKBest(f_classif, k=1024)),
            ('select', SelectFromModel(
                LinearSVC(penalty='l1', dual=False, C=0.04, random_state=seed),
                threshold=-np.inf, max_features=128,
            )),
        ])
    else:
        raise ValueError(f'Unknown feature variant: {variant}')
    brain = [('connectome', Pipeline(steps), connectome)]
    return ColumnTransformer(brain if variant == 'connectome' else metadata + brain)


class FoldFeatures:
    """Reuse fitted transforms inside one split and release them between splits."""

    def __init__(self, training, validation, y, seed):
        self.training = training
        self.validation = validation
        self.y = y
        self.seed = seed
        self.cache = {}

    def matrices(self, variant, target):
        supervised_target = target if variant in ('top_k', 'l1') else None
        key = (variant, supervised_target)
        if key not in self.cache:
            combined = {
                'pca': 'metadata',
                'pca_no_symptoms': 'metadata_no_symptoms',
                'pca_missing': 'metadata_missing',
            }
            if variant in combined:
                metadata = self.matrices(combined[variant], target)
                brain = self.matrices('connectome', target)
                self.cache[key] = tuple(np.column_stack((a, b)) for a, b in zip(metadata, brain))
            else:
                pipeline = feature_pipeline(self.training.groups, variant, self.seed)
                labels = None if supervised_target is None else self.y[:, target]
                fit = pipeline.fit_transform(self.training.frame, labels)
                val = pipeline.transform(self.validation.frame)
                self.cache[key] = (fit.astype(np.float32), val.astype(np.float32))
        return self.cache[key]
