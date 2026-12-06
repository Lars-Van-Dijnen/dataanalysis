"""Run the revised HGEE analysis and write the validated results beside this script."""

import importlib.metadata
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')

import numpy as np
import pandas as pd

from model_core import build_design, coefficient_table, fit_logit, holm_adjust, inference, prediction_and_gradient
from cohort import MODEL_ALIASES, prepare_cohort
from export_fsqca_paper import main as export_paper
from export_tables import export_word
from figures import export_figures
from fsqca import sufficiency
from source_metadata import fingerprint, save_json
from validate import validate_fit, validate_fixture, validate_real_data


HYPOTHESES = {
    'D': ('H1a', 1), 'W': ('H1b', 1), 'F': ('H1c', 1),
    'J': ('H1d', -1), 'Wc:Jc': ('H2a', 1),
}


def focal_results(coefficients, alpha):
    focal = coefficients.loc[coefficients.term.isin([*HYPOTHESES, 'Wc', 'Jc'])].copy()
    rq1 = focal.model.eq('RQ1')
    focal.loc[rq1, 'p_holm'] = holm_adjust(focal.loc[rq1, 'p'])
    focal['hypothesis'] = ''
    focal['decision'] = ''
    for row in focal.itertuples():
        if (row.model == 'RQ1' and row.term in HYPOTHESES) or row.term == 'Wc:Jc':
            hypothesis, direction = HYPOTHESES[row.term]
            focal.loc[row.Index, 'hypothesis'] = hypothesis
            decision = 'Unsupported'
            if row.p < alpha:
                decision = 'Supported' if row.beta * direction > 0 else 'Significant in opposite direction'
            focal.loc[row.Index, 'decision'] = decision
    return focal


def marginal_results(fit, design, cfg):
    c = cfg['contrasts']
    predictions, contrasts = [], []
    for wealth in [c['wealth_low'], c['wealth_high']]:
        low, low_gradient = prediction_and_gradient(fit, design, cfg, wealth, c['jobs_low'])
        high, high_gradient = prediction_and_gradient(fit, design, cfg, wealth, c['jobs_high'])
        for jobs, probability, gradient in [(c['jobs_low'], low, low_gradient), (c['jobs_high'], high, high_gradient)]:
            result = inference(probability, gradient, fit)
            predictions.append(dict(wealth=wealth, jobs_scarce=jobs, probability=probability,
                                    se=result['se'], ci_low=result['ci_low'], ci_high=result['ci_high']))
        result = inference(100 * (high - low), 100 * (high_gradient - low_gradient), fit)
        contrasts.append(dict(wealth=wealth, jobs_from=c['jobs_low'], jobs_to=c['jobs_high'],
                              change_pp=result.pop('estimate'), **result))
    return pd.DataFrame(predictions), pd.DataFrame(contrasts)


def main():
    fixture = validate_fixture()
    config_path = Path(__file__).resolve().with_name('config.json')
    cfg = json.loads(config_path.read_text(encoding='utf-8'))
    cohort, flow, flow_by_year, coding, source_checks = prepare_cohort(ROOT / 'data', cfg['releases'])
    np.testing.assert_equal(flow.retained.tolist(), [630574, 72833, 72833, 70298, 70298, 70296,
                                                   69012, 69012, 69012, 64308, 62147])
    data = cohort.rename(columns=MODEL_ALIASES).set_index('record_key')
    cfg['centers'] = {name: float(data[name].mean()) for name in ['W', 'J']}
    print(f'Validated cohort and four releases. N={len(data):,}, HGEE={int(data.HGEE.sum()):,}.', flush=True)

    coefficient_tables, sample_rows, model_checks = [], [], {}
    for model in ['RQ1', 'RQ2']:
        design, columns = build_design(data, cfg, model)
        fit = fit_logit(design, data.HGEE, data.country, columns, model,
                        maxiter=cfg['max_iterations'], tol=cfg['tolerance'])
        model_checks[model] = {**validate_fit(data, design, fit), 'reference_codes': cfg['references'],
                               'converged': True, 'iterations': fit.iterations}
        coefficients = coefficient_table(fit)
        coefficients['beta_ci_low'] = np.log(coefficients.OR_low)
        coefficients['beta_ci_high'] = np.log(coefficients.OR_high)
        coefficient_tables.append(coefficients)
        sample_rows.append(dict(analysis=model, n=fit.n, hgee=fit.events, countries=fit.clusters))
        print(f'{model} fit and independent country-clustered covariance check passed.', flush=True)

    predictions, contrasts = marginal_results(fit, design, cfg)
    coefficients = pd.concat(coefficient_tables, ignore_index=True)
    focal = focal_results(coefficients, cfg['alpha'])
    summary, distribution, valid = sufficiency(data)
    benchmarks = validate_real_data(data, cfg, focal, fit, predictions, contrasts, summary, distribution, valid)
    sample_rows.append(dict(analysis='RQ3', n=summary['n'], hgee=summary['hgee'],
                            countries=int(data.loc[valid.index, 'country'].nunique())))
    samples = pd.DataFrame(sample_rows)

    out = config_path.parent / 'results'
    tables = out / 'tables'
    tables.mkdir(parents=True, exist_ok=True)
    cohort_dir = ROOT / 'data' / 'analysis'
    cohort_dir.mkdir(exist_ok=True)
    cohort_path = cohort_dir / 'principal_sample.csv'
    cohort.to_csv(cohort_path, index=False)
    for filename, table in {
        'analysis_samples': samples,
        'main_regression_table': focal,
        'all_model_coefficients': coefficients,
        'rq2_predictions': predictions,
        'rq2_contrasts': contrasts,
        'rq3_sufficiency': pd.DataFrame([summary]),
        'rq3_membership_distribution': distribution,
        'sample_flow': flow,
        'sample_flow_by_year': flow_by_year,
    }.items():
        table.to_csv(tables / f'{filename}.csv', index=False)
    save_json(out / 'source_coding.json', coding)
    export_word(tables / 'main_tables.docx', focal, predictions, contrasts, summary, distribution, samples, cfg)
    export_paper()
    export_figures(out / 'figures', focal, fit, design, cfg)

    code = [*config_path.parent.glob('*.py'), config_path, ROOT / 'requirements.txt']
    packages = ['numpy', 'pandas', 'pyreadstat', 'scipy', 'statsmodels', 'python-docx', 'matplotlib']
    save_json(out / 'validation.json', dict(
        status='PASS', source_checks=source_checks, fixture=fixture, regression_checks=model_checks,
        real_data_benchmarks=benchmarks, sample_flow_check='PASS',
        cohort={cohort_path.relative_to(ROOT).as_posix(): fingerprint(cohort_path)},
        centering_means=cfg['centers'], rq3=summary, python=sys.version.split()[0],
        package_versions={name: importlib.metadata.version(name) for name in packages},
        code_sha256={path.relative_to(ROOT).as_posix(): fingerprint(path) for path in sorted(code)},
        outputs_sha256={path.relative_to(out).as_posix(): fingerprint(path) for path in sorted(out.rglob('*'))
                        if path.is_file() and path.name != 'validation.json'},
    ))
    print(f'Fixture and real-data benchmarks passed. Results: {out}', flush=True)


if __name__ == '__main__':
    main()
