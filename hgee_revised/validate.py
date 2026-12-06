"""Validate the requested fixtures, model reproduction and real-data benchmarks."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.sandwich_covariance import cov_cluster

from model_core import build_design
from fsqca import profile_membership, sufficiency


def validate_fixture():
    fixture = pd.DataFrame({'D': [5] * 5, 'W': [5, 5, 3, 5, 5], 'F': [5, 5, 5, 5, -1],
                            'J': [1, 2, 1, 5, 1], 'HGEE': [1, 0, 1, 1, 1]})
    np.testing.assert_equal(profile_membership(fixture).to_numpy(), [1., .75, .50, 0., np.nan])
    summary, distribution, valid = sufficiency(fixture)
    np.testing.assert_equal(
        [summary[key] for key in ['n', 'hgee', 'overlap', 'sum_X', 'sum_Y', 'raw_consistency', 'raw_coverage']],
        [4, 3, 1.50, 2.25, 3, 2 / 3, 0.50],
    )
    np.testing.assert_equal(summary['benchmark_met'], False)
    np.testing.assert_equal(distribution.n.sum(), len(valid))

    # Check each zero denominator independently and retain valid outcome zeros.
    no_membership, _, _ = sufficiency(fixture.iloc[[3]])
    np.testing.assert_equal(no_membership['raw_consistency'], None)
    np.testing.assert_equal(no_membership['benchmark_met'], None)
    np.testing.assert_equal(no_membership['raw_coverage'], 0.)
    no_events, _, _ = sufficiency(fixture.iloc[[1]])
    np.testing.assert_equal(no_events['raw_consistency'], 0.)
    np.testing.assert_equal(no_events['raw_coverage'], None)
    invalid, _, _ = sufficiency(fixture.iloc[:1].assign(J=-2, HGEE=-1))
    np.testing.assert_equal(invalid['n'], 0)
    invalid_y, _, _ = sufficiency(fixture.iloc[:1].assign(HGEE=-2))
    np.testing.assert_equal(invalid_y['sum_X'], 0.)

    # Exactly 0.80 meets the benchmark. A percentage that rounds to 80.0 does not.
    exact = pd.concat([fixture.iloc[[0]]] * 4 + [fixture.iloc[[0]].assign(HGEE=0)], ignore_index=True)
    np.testing.assert_equal(sufficiency(exact)[0]['benchmark_met'], True)
    below = pd.concat([exact] * 1000 + [fixture.iloc[[0]].assign(HGEE=0)], ignore_index=True)
    np.testing.assert_equal(sufficiency(below)[0]['benchmark_met'], False)
    return {'status': 'PASS', **summary, 'zero_denominator_checks': 'PASS', 'unrounded_benchmark_check': 'PASS'}


def validate_fit(data, design, fit):
    reference = sm.GLM(data.HGEE.to_numpy(), design, family=sm.families.Binomial()).fit(maxiter=100, tol=1e-10)
    np.testing.assert_equal(reference.converged, True)
    covariance = cov_cluster(reference, data.country.to_numpy(), use_correction=True)
    np.testing.assert_allclose(fit.beta, reference.params, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(fit.covariance, covariance, rtol=1e-5, atol=1e-7)
    return dict(max_beta_difference=float(np.max(np.abs(fit.beta - reference.params))),
                max_cr1_difference=float(np.max(np.abs(fit.covariance - covariance))), status='PASS')


def validate_real_data(data, cfg, coefficients, m2, predictions, contrasts, fsqca, distribution, valid):
    np.testing.assert_equal([len(data), int(data.HGEE.sum()), data.country.nunique()], [62147, 19887, 66])
    np.testing.assert_equal([fsqca['n'], fsqca['hgee']], [len(data), int(data.HGEE.sum())])
    np.testing.assert_equal(distribution[['n', 'hgee']].sum().tolist(), [fsqca['n'], fsqca['hgee']])
    np.testing.assert_equal(fsqca['overlap'], valid.loc[valid.Y.eq(1), 'X'].sum())
    np.testing.assert_equal(fsqca['sum_X'], (distribution.X * distribution.n).sum())
    np.testing.assert_equal(fsqca['overlap'], (distribution.X * distribution.hgee).sum())

    # Independently express the former binary coding for the calibration check.
    binary = data[['D', 'W', 'F']].ge(4).all(axis=1) & data.J.le(2)
    pd.testing.assert_series_equal(valid.X.gt(.50), binary, check_names=False)
    above_crossover = valid.loc[valid.X.gt(.50)]
    profile_n, profile_events = len(above_crossover), int(above_crossover.Y.sum())
    np.testing.assert_equal([profile_n, profile_events], [809, 404])

    for row in predictions.itertuples(index=False):
        design, columns = build_design(data.assign(W=row.wealth, J=row.jobs_scarce), cfg, 'RQ2')
        np.testing.assert_equal(columns, m2.columns)
        np.testing.assert_allclose(row.probability, expit(design @ m2.beta).mean(), atol=1e-12, rtol=0)
    corners = predictions.pivot(index='wealth', columns='jobs_scarce', values='probability')
    expected_changes = 100 * (corners[cfg['contrasts']['jobs_high']] - corners[cfg['contrasts']['jobs_low']])
    np.testing.assert_allclose(contrasts.set_index('wealth').change_pp, expected_changes, atol=1e-12, rtol=0)

    rq1 = coefficients.loc[coefficients.model.eq('RQ1')].set_index('term').loc[['D', 'W', 'F', 'J']]
    np.testing.assert_allclose(rq1.p_holm, multipletests(rq1.p, method='holm')[1], atol=1e-15, rtol=0)
    interaction = coefficients.loc[coefficients.term.eq('Wc:Jc')].iloc[0]
    np.testing.assert_equal(rq1.OR.round(3).tolist(), [1.169, 1.123, 1.021, 0.916])
    np.testing.assert_equal([round(interaction.OR, 3), round(interaction.p, 3)], [1.002, 0.767])
    np.testing.assert_equal(contrasts.change_pp.round(2).tolist(), [-3.31, -3.41])
    return dict(status='PASS', n=len(data), hgee=int(data.HGEE.sum()), countries=int(data.country.nunique()),
                above_crossover_n=profile_n, above_crossover_hgee=profile_events,
                above_crossover_hgee_share=profile_events / profile_n,
                rq1_or=rq1.OR.to_dict(), rq2_interaction_or=float(interaction.OR),
                rq2_interaction_p=float(interaction.p), rq2_changes_pp=contrasts.change_pp.tolist())
