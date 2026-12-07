"""Safe development replay and assignment-format result exports."""

from collections import defaultdict
from tempfile import TemporaryFile

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from .data import ID, TARGETS, TRAIN_FILES, Inputs
from .experiment import METRICS

HEADERS = ('Model', 'ADHD F1 (weighted)', 'Sex F1 (weighted)', 'Project score',
           'ADHD accuracy', 'Sex accuracy')


def locked_development(source, ledger_path, holdout_path):
    """Materialize only approved development rows, in their archived order."""
    ledger = pd.read_csv(ledger_path, dtype={ID: str}).set_index(ID, verify_integrity=True)
    held = pd.read_csv(holdout_path, dtype={ID: str})[ID]
    ids = ledger.index
    allowed = set(ids)
    if not ids.intersection(held).empty or len(ids) != 970 or held.nunique() != len(held) or len(held) != 243:
        raise ValueError('The protected split ledger is invalid')

    def read(filename):
        with source.open(filename) as handle:
            if filename.endswith('.csv'):
                with TemporaryFile(mode='w+b') as selected:
                    selected.write(handle.readline())
                    for line in handle:
                        if line.split(b',', 1)[0].strip(b'"').decode('ascii') in allowed:
                            selected.write(line)
                    selected.seek(0)
                    frame = pd.read_csv(selected, dtype=defaultdict(lambda: np.float32, {ID: str}))
            else:
                book = load_workbook(handle, read_only=True, data_only=True)
                try:
                    iterator = book.worksheets[0].values
                    columns = next(iterator)
                    id_column = columns.index(ID)
                    selected = [row for row in iterator if row[id_column] in allowed]
                    frame = pd.DataFrame(selected, columns=columns)
                finally:
                    book.close()
        aligned = frame.set_index(ID, verify_integrity=True)
        if set(aligned.index) != allowed:
            raise ValueError(f'Development participant mismatch in {filename}')
        return aligned.reindex(ids)

    blocks = {group: read(name) for group, name in TRAIN_FILES.items()}
    labels = read('TRAIN_NEW/TRAINING_SOLUTIONS.xlsx')[TARGETS]
    if not labels.isin([0, 1]).all().all():
        raise ValueError('Expected binary development labels')
    development = Inputs(pd.concat(blocks.values(), axis=1, verify_integrity=True),
                         {group: frame.columns.tolist() for group, frame in blocks.items()})
    return development, labels.to_numpy(dtype=int), ledger, held


def write_table1(summary, path):
    rows = [[model, *(f'{scores[key + "_mean"]:.3f} ± {scores[key + "_std"]:.3f}'
                      for key in METRICS)] for model, scores in summary.iterrows()]
    result = pd.DataFrame(rows, columns=HEADERS)
    result.to_csv(path, index=False, encoding='utf-8')
    return result


def matrices_from_aggregate(path):
    """Rebuild the figure from the published aggregate, without individual labels."""
    row, = pd.read_csv(path).to_dict(orient='records')
    matrices = [np.array([[row[f'{target}_tn'], row[f'{target}_fp']],
                          [row[f'{target}_fn'], row[f'{target}_tp']]])
                for target in ('adhd', 'sex')]
    return matrices
