"""Read the competition files and enforce one-to-one participant alignment."""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ID = 'participant_id'
TARGETS = ['ADHD_Outcome', 'Sex_F']
TRAIN_FILES = {
    'categorical': 'TRAIN_NEW/TRAIN_CATEGORICAL_METADATA_new.xlsx',
    'quantitative': 'TRAIN_NEW/TRAIN_QUANTITATIVE_METADATA_new.xlsx',
    'connectome': 'TRAIN_NEW/TRAIN_FUNCTIONAL_CONNECTOME_MATRICES_new_36P_Pearson.csv',
}
TEST_FILES = {
    'categorical': 'TEST/TEST_CATEGORICAL.xlsx',
    'quantitative': 'TEST/TEST_QUANTITATIVE_METADATA.xlsx',
    'connectome': 'TEST/TEST_FUNCTIONAL_CONNECTOME_MATRICES.csv',
}


class CompetitionFiles:
    def __init__(self, location):
        self.location = location
        if not location.exists():
            raise FileNotFoundError(f'Set DATA_DIR to the WiDS ZIP or extracted directory: {location}')

    @contextmanager
    def open(self, name):
        if self.location.is_dir():
            with (self.location / name).open('rb') as handle:
                yield handle
        else:
            with ZipFile(self.location) as archive, archive.open(name) as handle:
                yield handle

    def read(self, name, *, ids_only=False):
        with self.open(name) as handle:
            if name.endswith('.csv'):
                # Correlations need much less memory as single-precision floats.
                dtypes = defaultdict(lambda: np.float32, {ID: str})
                frame = pd.read_csv(handle, dtype=dtypes)
            else:
                columns = [ID] if ids_only else None
                frame = pd.read_excel(handle, dtype={ID: str}, usecols=columns, engine='openpyxl')
        if frame[ID].isna().any() or frame[ID].duplicated().any():
            raise ValueError(f'Missing or duplicate IDs in {name}')
        return frame.set_index(ID)


@dataclass
class Inputs:
    frame: pd.DataFrame
    groups: dict

    def take(self, indices):
        return Inputs(self.frame.iloc[indices], self.groups)


def load_inputs(source, filenames, ids):
    groups = {}
    frames = []
    for group, name in filenames.items():
        frame = source.read(name)
        if not frame.index.difference(ids).empty or not ids.difference(frame.index).empty:
            raise ValueError(f'Participant IDs do not match in {name}')
        groups[group] = frame.columns.tolist()
        frames.append(frame.reindex(ids))
    return Inputs(pd.concat(frames, axis=1, verify_integrity=True), groups)


def joint_label(y):
    return 2 * y[:, 0] + y[:, 1]


def split_labels(source, seed, outputs):
    labels = source.read('TRAIN_NEW/TRAINING_SOLUTIONS.xlsx')
    if list(labels) != TARGETS or not labels.isin([0, 1]).all().all():
        raise ValueError('Expected two complete binary training targets')
    dev, holdout = train_test_split(
        np.arange(len(labels)), test_size=0.20, random_state=seed,
        stratify=joint_label(labels.to_numpy()),
    )
    labels.index[holdout].to_series(index=None).to_csv(outputs / 'holdout_ids.csv', index=False)
    return labels, dev, holdout


def stratified_folds(y, count, seed):
    splitter = StratifiedKFold(n_splits=count, shuffle=True, random_state=seed)
    return list(splitter.split(y, joint_label(y)))


def audit(inputs, y, outputs):
    # Before modelling, only inspect the development participants.
    tables = []
    for group, columns in inputs.groups.items():
        frame = inputs.frame[columns]
        tables.append(pd.DataFrame({
            'group': group, 'feature': columns, 'dtype': frame.dtypes.astype(str).values,
            'missing': frame.isna().sum().values, 'missing_rate': frame.isna().mean().values,
        }))
    columns = pd.concat(tables, ignore_index=True)
    columns.to_csv(outputs / 'audit_columns.csv', index=False)
    balance = pd.crosstab(y[:, 0], y[:, 1], rownames=[TARGETS[0]], colnames=[TARGETS[1]])
    balance.to_csv(outputs / 'audit_class_balance.csv')
    print(f'Development feature matrix {inputs.frame.shape}; duplicate IDs: {inputs.frame.index.duplicated().sum()}')
    print(columns.groupby(['group', 'dtype']).size().rename('columns').to_string())
    print(columns.sort_values('missing_rate', ascending=False).head(8).to_string(index=False))
    print(balance.to_string())
    return columns, balance


def load_competition_test(source, training):
    # The template supplies only the ID order and the competition schema.
    template = source.read('SAMPLE_SUBMISSION.xlsx', ids_only=True)
    if not training.frame.index.intersection(template.index).empty:
        raise ValueError('Overlap between competition train and test IDs')
    test = load_inputs(source, TEST_FILES, template.index)
    if test.groups != training.groups:
        raise ValueError('Training and competition test columns differ')
    print(f'Competition test feature matrix {test.frame.shape}; columns and participant IDs validated.')
    return test
