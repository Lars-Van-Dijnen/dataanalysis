"""Draw the RQ1 coefficient plot and the RQ2 standardized predictions."""

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullLocator, ScalarFormatter
import numpy as np

from model_core import inference, prediction_and_gradient


def save_figure(fig, output, name, caption):
    fig.tight_layout(pad=1.2)
    for extension in ['pdf', 'svg', 'png']:
        fig.savefig(output / f'{name}.{extension}', dpi=600, bbox_inches='tight', facecolor='white')
    (output / f'{name}_caption.md').write_text(caption + '\n', encoding='utf-8')
    plt.close(fig)


def export_figures(output, coefficients, fit, design, cfg):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': False, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    blue, orange = '#0072B2', '#D55E00'
    rq1 = coefficients.loc[coefficients.model.eq('RQ1')].set_index('term').loc[['D', 'W', 'F', 'J']]
    fig, axis = plt.subplots(figsize=(7.5, 3.7))
    axis.errorbar(rq1.OR, range(4), xerr=np.vstack([rq1.OR - rq1.OR_low, rq1.OR_high - rq1.OR]),
                  fmt='o', color=blue, capsize=4)
    axis.set_yticks(range(4), ['Make a difference', 'Build wealth', 'Family tradition', 'Jobs scarce'])
    axis.invert_yaxis()
    axis.set_xscale('log')
    axis.xaxis.set_major_locator(MaxNLocator(5))
    axis.xaxis.set_major_formatter(ScalarFormatter())
    axis.xaxis.set_minor_locator(NullLocator())
    axis.axvline(1, color='0.4', ls='--', lw=1)
    axis.set(xlabel='Adjusted odds ratio per one-category increase (log scale)',
             title='RQ1. Motivation associations with HGEE')
    save_figure(fig, output, 'figure1_rq1', 'Adjusted odds ratios and pointwise 95% country-clustered CR1 intervals '
                'for the four motivation ratings in the unweighted RQ1 model. The reference odds ratio is 1.')

    contrasts = cfg['contrasts']
    grid = range(1, 6)
    fit_scores = {(wealth, jobs): prediction_and_gradient(fit, design, cfg, wealth, jobs)
                  for wealth in grid for jobs in {contrasts['jobs_low'], contrasts['jobs_high']}}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for wealth, color, marker, ls in [(contrasts['wealth_low'], blue, 'o', '-'),
                                     (contrasts['wealth_high'], orange, 's', '--')]:
        estimates = []
        for jobs in grid:
            pair = (wealth, jobs)
            if pair not in fit_scores:
                fit_scores[pair] = prediction_and_gradient(fit, design, cfg, *pair)
            estimates.append(inference(*fit_scores[pair], fit))
        axes[0].plot(grid, [row['estimate'] for row in estimates], color=color, marker=marker, ls=ls,
                     label=f'Wealth = {wealth}')
        axes[0].fill_between(grid, [row['ci_low'] for row in estimates], [row['ci_high'] for row in estimates],
                             color=color, alpha=.14)
    axes[0].set(xlabel='Jobs-scarce motivation', ylabel='Standardized HGEE probability', ylim=(0, 1), xticks=grid,
                title='A. Predicted probabilities')
    axes[0].legend(frameon=False)
    changes, intervals = [], []
    low, high = contrasts['jobs_low'], contrasts['jobs_high']
    for wealth in grid:
        ph, gh = fit_scores[wealth, high]
        pl, gl = fit_scores[wealth, low]
        row = inference(100 * (ph - pl), 100 * (gh - gl), fit)
        changes.append(row['estimate'])
        intervals.append([row['estimate'] - row['ci_low'], row['ci_high'] - row['estimate']])
    axes[1].errorbar(grid, changes, yerr=np.asarray(intervals).T, color=blue, marker='o', capsize=4)
    axes[1].axhline(0, color='0.4', ls='--', lw=1)
    axes[1].set(xlabel='Wealth motivation', ylabel=f'Jobs-scarce {low}-to-{high} change (percentage points)',
                xticks=grid, title='B. Change in predicted probability')
    save_figure(fig, output, 'figure2_rq2', 'Predictions average over the observed estimation cohort. Shading and '
                'bars are pointwise 95% country-clustered delta-method intervals. H2a is assessed using the '
                'wealth × jobs-scarce interaction coefficient.')
