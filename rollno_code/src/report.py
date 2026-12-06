"""Build the six-page report from the files produced by the notebook."""

from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from .experiment import BRAIN, FINAL, L1, L2, MAJORITY, META, METRICS, TOP_K, TUNED, WEIGHTED, OVERSAMPLE

INK = colors.HexColor('#162D42')
TEAL = colors.HexColor('#087E83')
PALE = colors.HexColor('#E9F5F4')
RULE = colors.HexColor('#C7D8E5')
TAB = ['ADHD F1', 'Sex F1', 'Project score', 'ADHD accuracy', 'Sex accuracy']
KAGGLE = 'https://www.kaggle.com/competitions/widsdatathon2025'
WIDS = 'https://www.widsworldwide.org/events/event/wids-datathon-2025-unraveling-the-mysteries-of-the-female-brain/'
WORKSHOP = 'https://www.widsworldwide.org/get-inspired/video/wids-2025-global-datathon-workshop-3-building-evaluating-a-machine-learning-model/'

BASE = ParagraphStyle('body', fontName='Times-Roman', fontSize=11, leading=15.2,
                      textColor=INK, spaceAfter=10)
HEADING = ParagraphStyle('heading', parent=BASE, fontName='Times-Bold',
                         fontSize=17, leading=21, spaceBefore=10, spaceAfter=8)
TITLE = ParagraphStyle('title', parent=BASE, fontName='Times-Bold',
                       fontSize=28, leading=30, spaceAfter=15)
CAPTION = ParagraphStyle('caption', parent=BASE, spaceBefore=3, spaceAfter=12)
CELL = ParagraphStyle('cell', parent=BASE, leading=12.4, spaceAfter=0)
HEADER_CELL = ParagraphStyle('header cell', parent=CELL, alignment=TA_CENTER,
                             fontName='Times-Bold', textColor=colors.white)
MID = ParagraphStyle('centered cell', parent=CELL, alignment=TA_CENTER)


def number(value):
    return f'{value:.3f}'


def cv_cell(summary, model, metric='project_score'):
    row = summary.loc[model]
    return f'{row[metric + "_mean"]:.3f} ± {row[metric + "_std"]:.3f}'


def make_table(headers, values, widths, *, highlight=None, tight=False, center_first=False):
    header = [Paragraph(escape(str(value)), HEADER_CELL) for value in headers]
    body = [[Paragraph(escape(str(value)), CELL if i == 0 and not center_first else MID)
             for i, value in enumerate(row)] for row in values]
    table = Table([header, *body], colWidths=widths, repeatRows=1, hAlign='CENTER')
    commands = [
        ('BACKGROUND', (0, 0), (-1, 0), INK),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F3F7FA')]),
        ('LINEBELOW', (0, 0), (-1, 0), 0.7, RULE),
        ('LINEBELOW', (0, -1), (-1, -1), 0.7, RULE),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 3 if tight else 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 3 if tight else 6),
        ('TOPPADDING', (0, 0), (-1, -1), 3 if tight else 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3 if tight else 6),
    ]
    if highlight is not None:
        commands.extend([
            ('BACKGROUND', (0, highlight), (-1, highlight), PALE),
            ('LINEABOVE', (0, highlight), (-1, highlight), 1, TEAL),
        ])
    table.setStyle(TableStyle(commands))
    return table


def report(path, data, name, roll, download_date):
    s, t = data.summary, data.test
    config = data.settings
    frozen = config['frozen_settings']
    best = config['winning_strategy']
    final_thresholds = frozen['thresholds_adhd_then_sex'][best]
    female = int(data.balance[1].sum())
    adhd = int(data.balance.loc[1].sum())
    development = int(data.balance.to_numpy().sum())
    holdout = int(t['adhd_tn'] + t['adhd_fp'] + t['adhd_fn'] + t['adhd_tp'])
    competition = data.competition
    full_adhd = adhd + int(t['adhd_fn'] + t['adhd_tp'])
    full_female = female + int(t['sex_fn'] + t['sex_tp'])
    metadata_missing = data.audit.query("group != 'connectome'").nlargest(3, 'missing')
    missing = ', '.join(f'{r.feature} ({r.missing_rate:.1%})' for r in metadata_missing.itertuples())
    edge_missing = int(data.audit.query("group == 'connectome'")['missing'].sum())
    winner_features = max([BRAIN, META, L2], key=lambda m: s.loc[m, 'project_score_mean'])
    best_single = s.drop(index=[FINAL, 'Simple average', 'Weighted average', 'Stacking'])[
        'project_score_mean'].idxmax()
    best_imbalance = max([L2, WEIGHTED, OVERSAMPLE, TUNED],
                         key=lambda m: s.loc[m, 'project_score_mean'])
    reference_date = (f'Downloaded {escape(download_date)}.' if download_date
                      else 'The original download date of the supplied archive was unavailable.')
    story = []

    def heading(value):
        story.append(Paragraph(value, HEADING))

    def paragraph(value):
        story.append(Paragraph(value, BASE))

    def caption(value):
        story.append(Paragraph(value, CAPTION))

    def figure(filename, width, height):
        story.append(Image(str(data.figures / filename), width=width, height=height, kind='proportional'))

    document = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=49, rightMargin=49,
                                 topMargin=46, bottomMargin=43,
                                 title='Predicting ADHD and sex from brain connectivity')

    def footer(canvas, doc):
        canvas.setStrokeColor(RULE)
        canvas.line(49, 31, A4[0] - 49, 31)
        canvas.setFillColor(INK)
        canvas.setFont('Times-Roman', 11)
        canvas.drawString(49, 17, 'WiDS Datathon 2025')
        canvas.drawRightString(A4[0] - 49, 17, str(doc.page))

    story.append(Paragraph('Predicting ADHD and sex from brain connectivity', TITLE))
    if name:
        paragraph(f'{escape(name)} | {escape(roll)}' if roll else escape(name))

    heading('1. Summary')
    paragraph(
        'This project predicts ADHD diagnosis and recorded sex from WiDS Datathon brain connectivity '
        'and background measures. The metric averages two positive-class F1 scores and gives female '
        'participants with ADHD twice the sample weight in both calculations. The development '
        'workflow compares majority prediction, regularised classifiers, a support vector machine, '
        'tree ensembles and several ways to combine predictors. Cross-validation uses the joint '
        'labels to preserve representation of the four groups, and each training partition learns '
        'its own preprocessing. Inner out-of-fold predictions determine the decision thresholds. '
        f'The final ensemble used {best.lower()} and reached a project score of {cv_cell(s, FINAL)} '
        f'in cross-validation. On the locked holdout it scored {number(t["project_score"])}, '
        f'with ADHD F1 of {number(t["adhd_f1_weighted"])} and sex F1 of '
        f'{number(t["sex_f1_weighted"])}. The holdout measures performance on new participants '
        'under this split. The findings support further investigation of the contribution of '
        'metadata and connectivity, and motivate evaluation at unseen acquisition sites.'
    )

    heading('2. Data')
    paragraph(
        f'The local competition archive contained updated and older training releases. The pipeline '
        f'used the TRAIN_NEW release and joined every source by participant_id, with one row per child. '
        f'There were {development + holdout:,} labelled participants and {competition:,} '
        f'competition test participants. The labelled set contained {full_adhd} ADHD cases '
        f'and {full_female} female participants. The final test schema matched the training features. '
        'The data dictionary describes the questionnaire fields and coding of categories.'
    )
    group_names = [('categorical', 'Categorical workbook'), ('quantitative', 'Quantitative workbook'),
                   ('connectome', '36P Pearson connectome CSV')]
    feature_rows = [(label, int((data.audit['group'] == group).sum()),
                     'Train and test') for group, label in group_names]
    story.append(make_table(['Source', 'Features or labels', 'Availability'],
                            [*feature_rows, ('Training solutions workbook', len(METRICS[:2]), 'Training only'),
                             ('Sample submission workbook', 'Identifier order', 'Competition test')],
                            [218, 134, 124]))
    story.append(Spacer(1, 10))
    paragraph(
        'The training feature files were TRAIN_CATEGORICAL_METADATA_new.xlsx, '
        'TRAIN_QUANTITATIVE_METADATA_new.xlsx and '
        'TRAIN_FUNCTIONAL_CONNECTOME_MATRICES_new_36P_Pearson.csv. The corresponding test '
        'files were TEST_CATEGORICAL.xlsx, TEST_QUANTITATIVE_METADATA.xlsx and '
        'TEST_FUNCTIONAL_CONNECTOME_MATRICES.csv. The labels came from the TRAIN_NEW copy '
        'of TRAINING_SOLUTIONS.xlsx.'
    )
    paragraph(
        f'The most incomplete development metadata fields were {escape(missing)}. '
        f'The development connectome contained {edge_missing:,} missing feature cells. '
        'Categorical fields include study site, scan location and parental background. '
        'Quantitative data include age at scan and questionnaire scores, including measures '
        'of hyperactivity and emotional or behavioural difficulties.'
    )
    story.append(PageBreak())

    heading('3. Validation design')
    paragraph(
        f'The seed was {config["seed"]}. A joint-stratified random split reserved {holdout} labelled '
        f'participants (20% after rounding) and left {development} for model development. '
        'The holdout labels were used to establish the stratified split and were then reserved for '
        'the frozen final evaluation. The code records the holdout IDs and development fold membership. '
        f'The development sample included {adhd} ADHD-positive participants ({adhd/development:.1%}) '
        f'and {female} female participants ({female/development:.1%}).'
    )
    story.append(make_table(['Development group', 'Male', 'Female'],
                            [['No ADHD', *data.balance.loc[0].tolist()],
                             ['ADHD', *data.balance.loc[1].tolist()]], [248, 114, 114]))
    story.append(Spacer(1, 9))
    paragraph(
        f'All candidates used the same {config["outer_folds"]} shuffled joint-stratified outer folds. '
        f'Each outer training partition used {config["inner_folds"]} joint-stratified inner folds '
        'for choices that depend on predictions, including threshold and regularisation selection. '
        'Each feature map was fitted within the training portion of its split. The CV spread is the '
        'sample standard deviation across outer folds. Selecting the ensemble strategy by the outer '
        'means can favour the selected row, so the final holdout serves as the independent check.'
    )

    heading('4. Methods')
    paragraph(
        'Categorical variables used mode imputation, one-hot encoding and explicit missingness flags. '
        'Quantitative variables used median imputation and standard scaling. Connectome edges used mean '
        'imputation, variance filtering and standard scaling. The primary connectome representation '
        'used 64 standardised principal components. Target-specific alternatives used the top 256 '
        'ANOVA edges or an ANOVA screen of 1,024 edges followed by an L1 linear SVM ranking '
        'that retained up to 128 edges. The ANOVA and L1 steps were recomputed separately for each target.'
    )
    paragraph(
        'The majority baseline predicted the most frequent label per target. The L2 baseline used '
        'balanced class weights and C = 0.10. Logistic ablations changed the feature set or '
        'replaced class weights with joint sample weights or within-fold random oversampling. '
        'The tuned L2 model selected C from 0.03 and 0.30. Elastic net used C = 0.12 and L1 ratio '
        '0.35. The RBF SVM used C = 2 with scale-based gamma and probability calibration. '
        'ExtraTrees used 140 trees and minimum leaf size 4. LightGBM used metadata, 110 trees, '
        '15 leaves per tree, learning rate 0.045 and minimum child size 25. '
        'SVM and ExtraTrees used balanced class weights. Elastic net and LightGBM combined '
        'balanced class weights with joint sample weights.'
    )
    paragraph(
        'Each ensemble used a logistic-family model, the SVM, ExtraTrees and LightGBM. The weighted '
        'average used inner OOF project scores as weights. Stacking used a separate logistic '
        'meta-model per target trained on inner OOF probabilities and weighted on female ADHD cases. '
        'The threshold grid ranged from 0.10 to 0.90 in steps of 0.025 and maximised each target’s '
        'weighted F1. The final fit used ' + escape(', '.join(frozen['members'])) +
        f', with thresholds of {final_thresholds[0]:.3f} for ADHD '
        f'and {final_thresholds[1]:.3f} for sex.'
    )
    story.append(PageBreak())

    heading('5. Results')
    caption('Table 1. Shared development cross-validation folds. Values are mean ± sample SD. '
            'F1 uses participant weights, and accuracy gives each participant equal weight.')
    values = [[model, *[cv_cell(s, model, metric) for metric in METRICS]] for model in s.index]
    story.append(make_table(['Model', *TAB], values, [127, 68, 68, 71, 71, 71],
                            highlight=len(values), tight=True))
    story.append(Spacer(1, 14))
    paragraph(
        f'The majority baseline reached {cv_cell(s, MAJORITY)} project score with '
        f'{cv_cell(s, MAJORITY, "sex_accuracy")} sex accuracy. Its sex F1 was '
        f'{cv_cell(s, MAJORITY, "sex_f1_weighted")}. The best individual model was '
        f'{escape(best_single)} at {cv_cell(s, best_single)}. '
        f'The selected {best.lower()} ensemble reached {cv_cell(s, FINAL)}. '
        + ('The best individual model had a slightly higher mean, and the reported holdout '
           'result follows the required final-ensemble protocol. '
           if s.loc[best_single, 'project_score_mean'] > s.loc[FINAL, 'project_score_mean']
           else '') +
        'The ensemble rows show the alternatives under the same folds and their own '
        'inner-fold thresholds.'
    )
    story.append(PageBreak())

    heading('5. Results (continued)')
    figure('figure1_scores.png', 465, 292)
    caption(f'Figure 1. The final ensemble scored {cv_cell(s, FINAL)} across outer folds '
            f'and the majority baseline scored {cv_cell(s, MAJORITY)}. Bars show project-score '
            'means and whiskers show one sample standard deviation.')
    caption('Table 2. Frozen ensemble on the held-out participants. Accuracy is unweighted.')
    story.append(make_table(TAB, [[number(t[k]) for k in METRICS]],
                            [95, 95, 96, 95, 95], center_first=True))
    story.append(Spacer(1, 9))
    counts = [(label, *[int(t[f'{target}_{key}']) for key in ['tn', 'fp', 'fn', 'tp']])
              for label, target in [('ADHD diagnosis', 'adhd'), ('Recorded sex', 'sex')]]
    story.append(make_table(['Table 2 counts', 'True neg.', 'False pos.', 'False neg.', 'True pos.'],
                            counts, [144, 83, 83, 83, 83], tight=True))
    story.append(Spacer(1, 8))
    figure('figure2_confusion.png', 454, 151)
    caption(f'Figure 2. The frozen ensemble missed {int(t["adhd_fn"])} ADHD positives '
            f'and {int(t["sex_fn"])} female participants. False alarms were '
            f'{int(t["adhd_fp"])} for ADHD and {int(t["sex_fp"])} for recorded female sex.')
    story.append(PageBreak())

    heading('5. Results (continued)')
    figure('figure3_ablation.png', 477, 151)
    caption(
        f'Figure 3. {escape(winner_features)} led the L2 feature-set comparison and '
        f'{escape(best_imbalance)} led the L2 imbalance and tuning comparison. '
        'Bars show outer means with one sample standard deviation.'
    )
    caption('Table 2 (continued). ADHD recall by recorded sex on the holdout.')
    subgroup = [(group.title(), int(t[f'{group}_adhd_n']), number(t[f'{group}_adhd_recall']))
                for group in ('female', 'male')]
    story.append(make_table(['Recorded sex', 'ADHD positives', 'ADHD recall'],
                            subgroup, [176, 150, 150], tight=True))
    heading('6. Discussion')
    paragraph(
        f'The feature comparison gave {cv_cell(s, BRAIN)} for connectome only, '
        f'{cv_cell(s, META)} for metadata only and {cv_cell(s, L2)} for their combination. '
        'These comparisons concern the tested L2 representations. Among supervised alternatives, '
        f'top-K scored {cv_cell(s, TOP_K)} and L1 selection scored {cv_cell(s, L1)}. '
        'Reading the per-target columns alongside the project score helps locate trade-offs that '
        'would be hidden by a single mean.'
    )
    paragraph(
        f'On the holdout, ADHD recall was {number(t["female_adhd_recall"])} among '
        f'{int(t["female_adhd_n"])} females with ADHD, and {number(t["male_adhd_recall"])} among '
        f'{int(t["male_adhd_n"])} males with ADHD (subgroup counts and recall from Table 2). '
        f'The female prediction had {int(t["sex_fp"])} false positives and {int(t["sex_fn"])} false '
        f'negatives, yielding sex accuracy of {number(t["sex_accuracy"])}. '
        'Small groups make the subgroup recall estimates sensitive to a few participants. The weighting '
        'gives extra influence to female ADHD cases and does not enforce equal recall. '
        'Questionnaire fields that measure ADHD-related behaviour can make questionnaire-assisted '
        'prediction easier and may limit use when those inputs are unavailable.'
    )
    heading('7. Improvements')
    paragraph(
        'Repeat the evaluation with scan site as a held-out group and measure how acquisition '
        'differences and questionnaire missingness affect performance. An ablation of symptom-related '
        'fields would measure how performance changes for an earlier screening setting. '
        'Report subgroup uncertainty intervals and check calibration before using the outputs '
        'as decision support. External validation would require a separate, appropriately '
        'authorised cohort and comparable definitions of the targets.'
    )
    story.append(PageBreak())

    heading('8. Reproducibility statement')
    paragraph(
        f'The notebook ran on Windows with Python {config["python"]}, seed {config["seed"]}, '
        f'a BLAS thread limit of {config["threads"]} and one fitting worker for each tree ensemble. '
        'The dependency versions are pinned in requirements.txt. The run process starts three '
        'fresh IPython kernels and executes all notebook cells in order. Each run recreates the '
        'same development experiment and evaluates the frozen ensemble on the same holdout.'
    )
    caption('Table 3. Reproducibility proof from the notebook run log.')
    story.append(make_table(['Run', 'Date (IST)', 'Held-out project score'], data.runs, [85, 153, 238]))
    story.append(Spacer(1, 10))
    paragraph(
        f'The displayed score range was {number(data.score_range)}. '
        + ('SHA-256 hashes matched across all runs for both score tables, the submission, the holdout '
           'IDs and development fold assignments.' if data.identical else
           'At least one score, prediction or split file differed at the byte level. See the run log.')
    )
    paragraph(
        'From the code folder, install dependencies with <font name="Courier">'
        'python -m pip install -r requirements.txt</font>. Put the supplied archive beside the '
        'code folder or point DATA_DIR at the archive or extracted directory. Run '
        '<font name="Courier">python reproduce.py</font> to repeat the three runs. '
        'A single run can also be started through Jupyter by restarting the kernel and running all cells.'
    )
    paragraph(
        'The Kaggle-format CSV includes the competition test predictions in sample order. '
        'The evaluation used the labelled local holdout. No Kaggle leaderboard score is reported.'
    )

    story.append(PageBreak())
    heading('9. References and declaration')
    paragraph(f'WiDS Datathon 2025, Kaggle. Competition and data page. '
              f'<link href="{KAGGLE}" color="#087E83">Kaggle competition</link>. {reference_date}')
    paragraph(f'WiDS Worldwide, WiDS Datathon 2025. '
              f'<link href="{WIDS}" color="#087E83">Official event page</link>.')
    paragraph(f'WiDS Worldwide, Global Datathon Workshop 3. '
              f'<link href="{WORKSHOP}" color="#087E83">Building and evaluating a model</link>.')
    paragraph(
        'Final Project Brief and Codex Build Plan supplied with the assignment. The local metric '
        'uses the brief’s double weight for female ADHD participants on both binary F1 scores. '
        'The official workshop identifies F1 as the evaluation metric. The Kaggle Evaluation '
        'tab did not expose the exact weighting text to the available reader.'
    )
    paragraph(
        '<b>Declaration.</b> OpenAI Codex was used to inspect the archive, write the pipeline and '
        'document-generation code, execute the notebook, and draft this report and the slides from '
        'generated artifacts. Modelling used only the supplied competition features and training '
        'labels. The project used traditional machine learning throughout.'
    )
    document.build(story, onFirstPage=footer, onLaterPages=footer)

