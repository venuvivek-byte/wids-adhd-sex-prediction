"""Execute the notebook three times with a new kernel each time."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
import csv

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / 'run_all.ipynb'
OUTPUTS = ROOT / 'outputs'
CLIENT_ZONE = timezone(timedelta(hours=5, minutes=30), name='IST')
CHECK_FILES = ('table1.csv', 'table2.csv', 'submission.csv', 'holdout_ids.csv', 'cv_folds.csv')


def display_output(cell, cell_index, execute_reply):
    for output in cell.get('outputs', []):
        if output.output_type == 'stream':
            print(output.text.rstrip(), flush=True)


def run_three_sessions():
    source = nbformat.reads(NOTEBOOK.read_text(encoding='utf-8-sig'), as_version=4)
    OUTPUTS.mkdir(exist_ok=True)
    records = []
    fingerprints = []
    for run in range(1, 4):
        print(f'Run {run} of 3 | starting a fresh kernel', flush=True)
        notebook = nbformat.from_dict(source)
        runner = NotebookClient(notebook, timeout=3600, kernel_name='python3',
                                resources={'metadata': {'path': str(ROOT)}},
                                on_cell_executed=display_output)
        completed = runner.execute()
        with (OUTPUTS / 'table2.csv').open(encoding='utf-8', newline='') as handle:
            score = next(csv.DictReader(handle))['project_score']
        day = datetime.now(CLIENT_ZONE).date().isoformat()
        records.append((run, day, score))
        fingerprints.append(tuple(sha256((OUTPUTS / name).read_bytes()).hexdigest()
                                  for name in CHECK_FILES))
        print(f'Run {run} finished | {day} IST | held-out project score {score}', flush=True)

    score_range = max(float(record[2]) for record in records) - min(float(record[2]) for record in records)
    artifacts_match = len(set(fingerprints)) == 1
    with (OUTPUTS / 'run_log.txt').open('w', encoding='utf-8', newline='') as handle:
        handle.write('Three independent Jupyter kernels executing run_all.ipynb\n')
        writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
        writer.writerow(('Run', 'Date (IST)', 'Held-out project score'))
        writer.writerows(records)
        handle.write(f'Score range {score_range:.3f}\n')
        handle.write(f'Byte-identical scores, submission and split files: {artifacts_match}\n')
        for name, digest in zip(CHECK_FILES, fingerprints[-1]):
            handle.write(f'SHA-256 {name} {digest}\n')
    nbformat.write(completed, NOTEBOOK)
    if score_range >= 0.005:
        raise RuntimeError(f'Held-out score range {score_range:.3f} meets or exceeds 0.005')
    print(f'Reproducibility proof saved. Identical artifacts: {artifacts_match}', flush=True)


if __name__ == '__main__':
    run_three_sessions()

