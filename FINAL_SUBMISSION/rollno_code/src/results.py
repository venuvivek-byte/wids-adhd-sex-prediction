"""Write reproducible scores and plots straight from prediction arrays."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from .experiment import (
    BRAIN, FINAL, L2, META, METRICS, OVERSAMPLE, TUNED, WEIGHTED, evaluate,
)

TEAL = '#087E83'
BLUE = '#577D9C'
INK = '#162D42'
GRID = '#D4DFEA'


def report_holdout(y, prediction, out):
    row = dict(zip(METRICS, evaluate(y, prediction)))
    matrices = []
    for index, target in enumerate(('adhd', 'sex')):
        matrix = confusion_matrix(y[:, index], prediction[:, index], labels=[0, 1])
        matrices.append(matrix)
        row.update({f'{target}_{key}': int(count)
                    for key, count in zip(('tn', 'fp', 'fn', 'tp'), matrix.ravel())})
    for sex, name in [(0, 'male'), (1, 'female')]:
        cases = (y[:, 0] == 1) & (y[:, 1] == sex)
        row[f'{name}_adhd_n'] = int(cases.sum())
        row[f'{name}_adhd_recall'] = prediction[cases, 0].mean()
    pd.DataFrame([row]).to_csv(out / 'table2.csv', index=False, float_format='%.3f')
    return row, matrices


def score_chart(table, path, *, slide=False):
    fig, ax = plt.subplots(figsize=(7.3, 5.5) if slide else (7.3, 4.9),
                           layout='constrained')
    fig.suptitle('Cross-validated project score')
    names = table.index.to_list()
    values = table['project_score_mean']
    errors = table['project_score_std']
    ax.barh(names, values, xerr=errors, color=[TEAL if n == FINAL else BLUE for n in names],
            capsize=3, height=0.63, error_kw={'ecolor': INK, 'linewidth': 0.95})
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel='Project score (weighted F1 mean)\nBars show five-fold means; whiskers show sample SD.', ylabel='Model')
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax.grid(axis='x', color=GRID, linewidth=0.65)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    if slide:
        ax.tick_params(labelsize=10.8)
        ax.xaxis.label.set_size(11.2)
        ax.yaxis.label.set_size(11.2)
    ax.get_yticklabels()[-1].set_color(TEAL)
    ax.get_yticklabels()[-1].set_weight('bold')
    fig.savefig(path, dpi=230, facecolor='white')
    plt.close(fig)


def confusion_chart(matrices, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.05), layout='constrained')
    fig.suptitle('Final ensemble on the historical holdout')
    fig.supxlabel('Counts show more false female predictions than missed female cases.', fontsize=10)
    maximum = np.max(matrices)
    for ax, counts, name, classes in zip(
        axes, matrices, ('ADHD diagnosis', 'Recorded sex'),
        (('No ADHD', 'ADHD'), ('Male', 'Female')),
    ):
        ax.imshow(counts, cmap='Blues', vmin=0, vmax=maximum)
        ax.set(title=name, xlabel='Predicted class', ylabel='True class',
               xticks=[0, 1], yticks=[0, 1], xticklabels=classes, yticklabels=classes)
        for (i, j), count in np.ndenumerate(counts):
            ax.text(j, i, str(count), ha='center', va='center', fontsize=13,
                    weight='bold', color='white' if count > maximum * 0.55 else INK)
    fig.savefig(path, dpi=230, facecolor='white')
    plt.close(fig)


def ablation_chart(table, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.85), layout='constrained', sharex=True)
    fig.suptitle('L2 feature and training comparisons')
    fig.supxlabel('Metadata alone scored close to the combined PCA representation.', fontsize=9)
    for ax, title, models, labels in [
        (axes[0], 'Feature sets', [BRAIN, META, L2], ['Connectome', 'Metadata', 'Both']),
        (axes[1], 'Imbalance handling', [L2, WEIGHTED, OVERSAMPLE, TUNED],
         ['Class weights', 'Joint weights', 'Oversampling', 'Tuned L2']),
    ]:
        part = table.loc[models]
        ax.barh(labels, part['project_score_mean'], xerr=part['project_score_std'],
                color=[TEAL if name == L2 else BLUE for name in models], capsize=3, height=0.54)
        ax.set(title=title, xlabel='Project score', xlim=(0, 1))
        ax.invert_yaxis()
        ax.grid(axis='x', color=GRID, linewidth=0.65)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
    axes[0].set_ylabel('L2 configuration')
    fig.savefig(path, dpi=230, facecolor='white')
    plt.close(fig)


def save_figures(summary, matrices, out):
    figures = Path(out) / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    score_chart(summary, figures / 'figure1_scores.png')
    if matrices is not None:
        confusion_chart(matrices, figures / 'figure2_confusion.png')
    ablation_chart(summary, figures / 'figure3_ablation.png')

