"""Generate and check the course submission files from completed notebook outputs."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import json

import nbformat
import pandas as pd
from pypdf import PdfReader
from pptx import Presentation

from src.experiment import FINAL, METRICS
from src.report import report
from src.slides import slides

CODE = Path(__file__).resolve().parent
OUTPUTS = CODE / 'outputs'


@dataclass
class DeliverablesData:
    summary: pd.DataFrame
    test: pd.Series
    settings: dict
    audit: pd.DataFrame
    balance: pd.DataFrame
    competition: int
    figures: Path
    runs: list
    score_range: float
    identical: bool


def read_outputs():
    summary = pd.read_csv(OUTPUTS / 'table1.csv', index_col='model')
    test = pd.read_csv(OUTPUTS / 'table2.csv').iloc[0]
    settings = json.loads((OUTPUTS / 'model_settings.json').read_text(encoding='utf-8'))
    audit = pd.read_csv(OUTPUTS / 'audit_columns.csv')
    balance = pd.read_csv(OUTPUTS / 'audit_class_balance.csv', index_col=0)
    balance.columns = balance.columns.astype(int)
    submission = pd.read_csv(OUTPUTS / 'submission.csv')
    log = (OUTPUTS / 'run_log.txt').read_text(encoding='utf-8').splitlines()
    runs = [line.split('\t') for line in log[2:5]]
    scores = [float(row[2]) for row in runs]
    spread = max(scores) - min(scores)
    identical = 'Byte-identical scores, submission and split files: True' in log
    if len(runs) != 3 or spread >= 0.005 or scores[-1] != test['project_score']:
        raise ValueError('The notebook run log does not agree with Table 2')

    expected = [f'{metric}_{stat}' for metric in METRICS for stat in ('mean', 'std')]
    assert summary.columns.to_list() == expected and summary.index.is_unique
    assert summary.loc[FINAL].equals(summary.loc[settings['winning_strategy']])
    fold_scores = pd.read_csv(OUTPUTS / 'fold_scores.csv')
    assert not fold_scores.duplicated(['model', 'fold']).any()
    assert fold_scores.groupby('model')['fold'].nunique().eq(settings['outer_folds']).all()
    derived = fold_scores.groupby('model', sort=False)[METRICS].agg(['mean', 'std'])
    derived.columns = ['_'.join(pair) for pair in derived.columns]
    assert summary.equals(derived.round(3))
    for line in log:
        if line.startswith('SHA-256 '):
            _, name, digest = line.split()
            assert sha256((OUTPUTS / name).read_bytes()).hexdigest() == digest
    notebook = nbformat.read(CODE / 'run_all.ipynb', as_version=4)
    nbformat.validate(notebook)
    assert all(cell['execution_count'] and all(o['output_type'] != 'error' for o in cell['outputs'])
               for cell in notebook.cells if cell['cell_type'] == 'code')
    assert len((CODE / 'README.md').read_text(encoding='utf-8-sig').splitlines()) <= 5
    folds = pd.read_csv(OUTPUTS / 'cv_folds.csv')
    held = pd.read_csv(OUTPUTS / 'holdout_ids.csv')
    assert folds['participant_id'].is_unique and held['participant_id'].is_unique
    assert set(folds['participant_id']).isdisjoint(held['participant_id'])
    assert set(folds['validation_fold']) == set(range(1, settings['outer_folds'] + 1))
    for target in ('adhd', 'sex'):
        counts = [int(test[f'{target}_{k}']) for k in ('tn', 'fp', 'fn', 'tp')]
        assert sum(counts) == len(held)
        assert round((counts[0] + counts[3]) / len(held), 3) == test[f'{target}_accuracy']
    assert list(submission) == ['participant_id', 'ADHD_Outcome', 'Sex_F']
    assert submission['participant_id'].is_unique and len(submission) > 0
    assert submission.iloc[:, 1:].isin([0, 1]).all().all()
    assert set(submission['participant_id']).isdisjoint(held['participant_id'])
    assert set(submission['participant_id']).isdisjoint(folds['participant_id'])
    return DeliverablesData(summary, test, settings, audit, balance, len(submission),
                            OUTPUTS / 'figures', runs, spread, identical)


def check_documents(report_path, slide_base):
    report_pages = PdfReader(report_path).pages
    reference_pages = [i for i, page in enumerate(report_pages)
                       if '9. References and declaration' in page.extract_text()]
    if len(reference_pages) != 1 or not (4 <= reference_pages[0] <= 6):
        raise ValueError(f'Report content exceeds the page limit: reference pages {reference_pages}')
    pdf_pages = PdfReader(slide_base.with_suffix('.pdf')).pages
    ppt = Presentation(slide_base.with_suffix('.pptx'))
    assert 5 <= len(ppt.slides) == len(pdf_pages) <= 7
    assert ppt.slide_width * 9 == ppt.slide_height * 16
    titles = ['Problem and data', 'Novelty', 'Methodology', 'Scores', 'Improvements and limitations']
    for i, (title, page) in enumerate(zip(titles, pdf_pages)):
        assert title in page.extract_text()
        assert page.mediabox.width * 9 == page.mediabox.height * 16
        for shape in ppt.slides[i].shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    for run in paragraph.runs:
                        assert run.font.size.pt >= 18
    print(f'Checked {reference_pages[0]} report pages plus references, and {len(ppt.slides)} slides.')


def zip_code(path, folder):
    primary = [CODE / name for name in
               ('README.md', 'requirements.txt', 'run_all.ipynb', 'reproduce.py', 'make_deliverables.py')]
    source = sorted((CODE / 'src').glob('*.py'))
    outputs = sorted(p for p in OUTPUTS.rglob('*') if p.is_file())
    temporary = path.with_suffix('.tmp')
    with ZipFile(temporary, mode='w', compression=ZIP_DEFLATED, compresslevel=5) as archive:
        for file in [*primary, *source, *outputs]:
            archive.write(file, (Path(folder) / file.relative_to(CODE)).as_posix())
    with ZipFile(temporary) as archive:
        assert archive.testzip() is None
    temporary.replace(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='', help='Name as it should appear on the slide')
    parser.add_argument('--roll', default='', help='Roll number for the slide and filenames')
    parser.add_argument('--download-date', default='', help='Original dataset download date, if known')
    options = parser.parse_args()
    roll = options.roll.strip()
    if roll and (roll in ('.', '..') or any(not (c.isalnum() or c in '_-') for c in roll)):
        parser.error('Use letters, digits, hyphens or underscores in the roll number')
    prefix = roll or 'rollno'
    data = read_outputs()
    report_path = CODE.parent / f'{prefix}_report.pdf'
    slide_base = CODE.parent / f'{prefix}_slides'
    report(report_path, data, options.name.strip(), roll, options.download_date.strip())
    slides(slide_base, data, options.name.strip(), roll)
    check_documents(report_path, slide_base)
    zip_code(CODE.parent / f'{prefix}_code.zip', f'{prefix}_code')
    print('Report, slide PDF, editable PowerPoint and code ZIP generated.')


if __name__ == '__main__':
    main()

