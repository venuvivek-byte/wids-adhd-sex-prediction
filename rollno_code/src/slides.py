"""Render one slide layout into an editable PowerPoint and a matching PDF."""

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Pt
from reportlab.lib import colors
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

from .experiment import BRAIN, FINAL, L2, MAJORITY, META, METRICS, OVERSAMPLE, TUNED, WEIGHTED
from .report import KAGGLE, cv_cell, number

INK = '162D42'
TEAL = '087E83'
BLUE = '577D9C'
MUTED = '42627A'
GRID = 'D4E0EA'
ICE = 'F3F7FA'
PALE = 'E9F5F4'
WHITE = 'FFFFFF'
SCALE = 108  # A 24 × 13.5 inch page has room for an 18 pt results table.


def rgb(value):
    return RGBColor.from_string(value)


class Deck:
    def __init__(self, base):
        self.base = base
        self.ppt = Presentation()
        self.ppt.slide_width = Pt(16 * SCALE)
        self.ppt.slide_height = Pt(9 * SCALE)
        self.pdf = Canvas(str(base.with_suffix('.pdf')), pagesize=(16 * SCALE, 9 * SCALE))
        self.pdf.setTitle('Predicting ADHD and sex from brain connectivity')

    def new(self, title):
        self.slide = self.ppt.slides.add_slide(self.ppt.slide_layouts[6])
        self.rect(0, 0, 16, 9, WHITE)
        self.rect(0.64, 0.61, 0.70, 0.07, TEAL)
        self.text(title, 0.64, 0.83, 14.7, 54, bold=True)

    def finish(self):
        self.pdf.showPage()

    def save(self):
        self.ppt.save(str(self.base.with_suffix('.pptx')))
        self.pdf.save()

    def rect(self, x, y, w, h, fill):
        if w <= 0 or h <= 0:
            return
        self.pdf.setFillColor(colors.HexColor('#' + fill))
        self.pdf.rect(x * SCALE, (9 - y - h) * SCALE, w * SCALE, h * SCALE, stroke=0, fill=1)
        shape = self.slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Pt(x * SCALE),
                                            Pt(y * SCALE), Pt(w * SCALE), Pt(h * SCALE))
        shape.fill.solid()
        shape.fill.fore_color.rgb = rgb(fill)
        shape.line.fill.background()

    def text(self, value, x, y, w, size=27, *, color=INK, bold=False, center=False, link=None):
        font = 'Helvetica-Bold' if bold else 'Helvetica'
        lines = []
        for paragraph in value.split('\n'):
            line = ''
            for word in paragraph.split():
                next_line = line + ' ' + word if line else word
                if line and stringWidth(next_line, font, size) > w * SCALE:
                    lines.append(line)
                    line = word
                else:
                    line = next_line
            lines.append(line)

        self.pdf.setFont(font, size)
        self.pdf.setFillColor(colors.HexColor('#' + color))
        for index, line in enumerate(lines):
            top = y * SCALE + index * size * 1.22
            box = self.slide.shapes.add_textbox(Pt(x * SCALE), Pt(top), Pt(w * SCALE), Pt(size * 1.22))
            frame = box.text_frame
            frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
            frame.vertical_anchor = MSO_ANCHOR.MIDDLE
            frame.word_wrap = False
            paragraph = frame.paragraphs[0]
            paragraph.alignment = PP_ALIGN.CENTER if center else PP_ALIGN.LEFT
            run = paragraph.add_run()
            run.text = line
            run.font.name = 'Arial'
            run.font.bold = bold
            run.font.size = Pt(size)
            if link:
                run.hyperlink.address = link
            run.font.color.rgb = rgb(color)
            start = x * SCALE
            baseline = 9 * SCALE - top - 0.89 * size
            if center:
                start += (w * SCALE - stringWidth(line, font, size)) / 2
            self.pdf.drawString(start, baseline, line)
            if link:
                self.pdf.linkURL(link, (start, baseline - 4,
                                        start + stringWidth(line, font, size), baseline + size),
                                 relative=0, thickness=0)


def scores_slide(deck, data):
    d = deck
    s, test = data.summary, data.test
    d.new('Scores')
    d.text('Table 1. Cross-validation, mean ± SD. F1 uses participant weights.', 0.66, 1.48, 9.9, 25, bold=True)
    d.text('Project score by model', 10.99, 1.48, 4.35, 25, bold=True)
    x = [0.66, 3.46, 4.77, 6.08, 7.59, 9.03]
    widths = [2.80, 1.31, 1.31, 1.51, 1.44, 1.49]
    heads = ['Model', 'ADHD F1', 'Sex F1', 'Project score', 'ADHD acc.', 'Sex acc.']
    for i, (left, width, value) in enumerate(zip(x, widths, heads)):
        d.rect(left, 1.86, width, 0.32, INK)
        d.text(value, left + (0.08 if i == 0 else 0), 1.93, width, 19, bold=True,
               color=WHITE, center=i != 0)

    chart_x, chart_w = 11.00, 4.34
    row_h = 0.267
    start = 2.20
    bottom = start + row_h * len(s)
    for tick in range(6):
        position = chart_x + chart_w * tick / 5
        d.rect(position, 2.18, 0.010, bottom - 2.18, GRID)
        d.text(f'{tick/5:.1f}', position - 0.24, bottom + 0.045, 0.48, 18, center=True)
    for row, model in enumerate(s.index):
        y = start + row * row_h
        final = model == FINAL
        if row % 2 == 1 or final:
            d.rect(0.66, y, 9.86, row_h, PALE if final else ICE)
        if final:
            d.rect(0.66, y, 0.035, row_h, TEAL)
        d.text(model, 0.75, y + 0.022, 2.66, 21, bold=final, color=TEAL if final else INK)
        for left, width, metric in zip(x[1:], widths[1:], METRICS):
            d.text(cv_cell(s, model, metric), left, y + 0.022, width, 21,
                   bold=final, center=True, color=TEAL if final else INK)

        # Bars share the model labels and row order with the adjacent table.
        mean, sd = s.loc[model, ['project_score_mean', 'project_score_std']]
        d.rect(chart_x, y + 0.058, chart_w * mean, 0.145, TEAL if final else BLUE)
        low, high = chart_x + chart_w * (mean - sd), chart_x + chart_w * (mean + sd)
        d.rect(low, y + 0.124, high - low, 0.015, INK)
        for end in (low, high):
            d.rect(end, y + 0.082, 0.014, 0.10, INK)

    d.text('Weighted F1 mean', 11.0, bottom + 0.28, 4.35, 18, center=True, color=MUTED)
    d.text('The final ensemble is highlighted. Whiskers show one SD.', 10.98, bottom + 0.58,
           4.38, 18, color=MUTED)
    d.text('Table 2. Held-out evaluation', 0.66, 7.05, 9.86, 25, bold=True)
    labels = ['ADHD weighted F1', 'Sex weighted F1', 'Project score', 'ADHD accuracy', 'Sex accuracy']
    for i, (label, metric) in enumerate(zip(labels, METRICS)):
        left = 0.66 + i * 1.985
        d.rect(left, 7.48, 1.90, 0.80, PALE if metric == 'project_score' else ICE)
        d.text(label, left + 0.03, 7.60, 1.84, 18, center=True)
        d.text(number(test[metric]), left + 0.03, 7.86, 1.84, 26, bold=True,
               center=True, color=TEAL if metric == 'project_score' else INK)
    d.finish()


def slides(base, data, name, roll):
    d = Deck(base)
    s = data.summary
    strategy = data.settings['winning_strategy']
    d.new('Problem and data')
    d.text('Predict ADHD diagnosis and recorded sex from resting-state fMRI connectivity and background measures.',
           0.65, 2.0, 13.4, 49, bold=True)
    d.text('WiDS Datathon 2025 on Kaggle', 0.65, 3.69, 11.6, 34, color=TEAL, bold=True,
           link=KAGGLE)
    d.text('ADHD diagnosis', 0.65, 4.86, 6.85, 31, bold=True)
    d.text('ADHD present or absent', 0.65, 5.31, 6.85, 27, color=MUTED)
    d.text('Recorded sex', 8.04, 4.86, 6.85, 31, bold=True)
    d.text('Female or male', 8.04, 5.31, 6.85, 27, color=MUTED)
    d.rect(0.64, 6.15, 14.70, 0.94, PALE)
    d.text('Score = mean of the two weighted F1 scores. Female ADHD cases count twice.', 0.83, 6.45,
           14.2, 29, color=TEAL, bold=True)
    d.text(f'{name or "[Name]"}   |   {roll or "[Roll number]"}', 0.65, 7.88, 14, 26, color=MUTED)
    d.finish()

    d.new('Novelty')
    d.text('Standard models with a controlled comparison of features and decision rules.', 0.65, 1.68,
           14.6, 34, bold=True)
    best_features = max([META, BRAIN, L2], key=lambda key: s.loc[key, 'project_score_mean'])
    imbalance = max([L2, WEIGHTED, OVERSAMPLE, TUNED], key=lambda key: s.loc[key, 'project_score_mean'])
    features = {META: 'Metadata alone', BRAIN: 'Connectivity alone', L2: 'Metadata with connectivity'}
    d.rect(0.65, 2.38, 14.68, 1.50, ICE)
    d.text(f'{features[best_features]} led the L2 feature comparison.', 0.90, 2.58, 14, 30, bold=True)
    d.text(f'Metadata {cv_cell(s, META)}     Connectivity {cv_cell(s, BRAIN)}     Both {cv_cell(s, L2)}',
           0.90, 3.17, 14, 25, color=MUTED)
    d.rect(0.65, 4.08, 14.68, 1.50, ICE)
    d.text(f'{imbalance} led the L2 imbalance and tuning comparison.', 0.90, 4.28, 14, 30, bold=True)
    d.text(f'{cv_cell(s, imbalance)} project score   |   {cv_cell(s, L2)} for balanced L2',
           0.90, 4.87, 14, 25, color=MUTED)
    d.rect(0.65, 5.78, 14.68, 1.50, PALE)
    d.text(f'{strategy} had the highest mean among the ensemble strategies.', 0.90, 5.98, 14, 30,
           color=TEAL, bold=True)
    d.text(f'{cv_cell(s, FINAL)} project score   |   {cv_cell(s, MAJORITY)} for majority prediction',
           0.90, 6.57, 14, 25, color=INK)
    d.finish()

    d.new('Methodology')
    d.text('Freeze the model before the holdout evaluation.', 0.65, 1.75, 14.7, 36, bold=True)
    blocks = [
        ('Join and split', 'Join modalities by participant ID. Stratify by ADHD and sex. Set aside 20% as holdout.'),
        ('Train and transform', 'Five development folds. Fit imputation, encoding, scaling and connectome reduction within each split.'),
        ('Tune and combine', 'Inner out-of-fold predictions choose thresholds and ensemble settings. Compare voting and stacking.'),
        ('Evaluate and predict', 'Refit the selected ensemble on development data. Score the holdout and predict the Kaggle cases.'),
    ]
    for index, (head, detail) in enumerate(blocks):
        left = 0.65 + index * 3.75
        d.rect(left, 2.68, 3.46, 2.91, PALE if index == 3 else ICE)
        d.text(head, left + 0.18, 2.91, 3.1, 26, bold=True, color=TEAL if index == 3 else INK)
        d.text(detail, left + 0.18, 3.48, 3.10, 24, color=MUTED)
        if index < 3:
            d.text('›', left + 3.50, 3.65, 0.18, 26, bold=True, color=TEAL)
    d.text('Models', 0.65, 6.15, 6.9, 26, bold=True)
    d.text('Majority, logistic regression, elastic net, RBF SVM, ExtraTrees and LightGBM.',
           0.65, 6.56, 6.9, 25, color=MUTED)
    d.text('Imbalance', 8.12, 6.15, 7.0, 26, bold=True)
    d.text('Compare class weights, female ADHD weights, oversampling and thresholds.',
           8.12, 6.56, 7.0, 25, color=MUTED)
    d.finish()

    scores_slide(d, data)

    d.new('Improvements and limitations')
    d.text('Validate on unseen sites and check subgroup performance.', 0.65, 1.77, 14.6, 38, bold=True)
    cards = [
        ('Acquisition and noise', 'Hold out scan sites to see how performance changes with scanners and acquisition settings.'),
        ('Subgroup uncertainty', 'Estimate uncertainty for female ADHD recall. A few missed cases can shift the subgroup estimate.'),
        ('Questionnaire dependence', 'Remove symptom measures in an ablation to test whether earlier screening inputs are sufficient.'),
        ('Before considering use', 'Check calibration, repeat validation with an independent cohort and review errors for each subgroup.'),
    ]
    for index, (head, detail) in enumerate(cards):
        left = 0.65 + (index % 2) * 7.46
        top = 2.64 + (index // 2) * 2.26
        d.rect(left, top, 7.19, 1.98, ICE)
        d.text(head, left + 0.23, top + 0.23, 6.65, 29, bold=True, color=TEAL)
        d.text(detail, left + 0.23, top + 0.78, 6.65, 26)
    d.finish()
    d.save()

