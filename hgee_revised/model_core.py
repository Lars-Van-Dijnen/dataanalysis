"""Binomial logistic MLE, country CR1 inference, and standardized contrasts."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import linalg, stats
from scipy.special import expit


@dataclass
class Fit:
    name: str
    beta: np.ndarray
    covariance: np.ndarray
    columns: list
    n: int
    events: int
    clusters: int
    df: int
    iterations: int


def build_design(data, cfg, kind):
    age = data.age.to_numpy(dtype=float)
    arrays = [np.ones(len(data)), age, age * age]
    names = ['Intercept', 'age', 'age_squared']
    references = cfg['references']
    for factor, reference in references.items():
        values = data[factor]
        levels = sorted(values.dropna().unique(), key=lambda v: str(v))
        if reference not in levels:
            raise ValueError(f'{factor}: requested reference {reference} is absent')
        for level in levels:
            if level == reference:
                continue
            arrays.append(values.eq(level).to_numpy(dtype=float))
            names.append(f'{factor}[{level}]')
    if kind == 'RQ1':
        arrays += [data[name].to_numpy(dtype=float) for name in ['D', 'W', 'F', 'J']]
        names += ['D', 'W', 'F', 'J']
    elif kind == 'RQ2':
        wc = data.W.to_numpy(dtype=float) - cfg['centers']['W']
        jc = data.J.to_numpy(dtype=float) - cfg['centers']['J']
        arrays += [data.D.to_numpy(dtype=float), data.F.to_numpy(dtype=float), wc, jc, wc * jc]
        names += ['D', 'F', 'Wc', 'Jc', 'Wc:Jc']
    else:
        raise ValueError(f'Unknown regression {kind}')
    X = np.column_stack(arrays)
    if not np.isfinite(X).all():
        raise ValueError('Design matrix has missing/nonfinite values')
    return X, names


def fit_logit(X, y, groups, columns, name, maxiter=150, tol=1e-8):
    y = np.asarray(y, dtype=float)
    if not np.isin(y, [0, 1]).all():
        raise ValueError('Invalid binary outcome')
    n, k = X.shape
    if np.linalg.matrix_rank(X) != k:
        raise ValueError('Rank-deficient design; no automatic removal of model terms')
    beta = np.zeros(k)
    beta[0] = np.log(y.mean() / (1 - y.mean()))

    def loss(parameters):
        linear = X @ parameters
        return float(np.sum(np.logaddexp(0, linear) - y * linear))

    converged = False
    for iteration in range(1, maxiter + 1):
        p = expit(X @ beta)
        score = X.T @ (y - p)
        hessian = X.T @ ((p * (1 - p))[:, None] * X)
        step = linalg.solve(hessian, score, assume_a='pos')
        current_loss = loss(beta)
        fraction = 1.
        while loss(beta + fraction * step) > current_loss + 1e-8 and fraction > 2**-22:
            fraction *= .5
        beta += fraction * step
        if np.max(np.abs(fraction * step)) < tol or np.max(np.abs(score)) < tol:
            converged = True
            break
    if not converged or not np.isfinite(beta).all() or np.max(np.abs(beta)) > 40:
        raise ValueError(f'Logistic MLE unstable/separated or did not converge: {name}')
    p = expit(X @ beta)
    hessian = X.T @ ((p * (1 - p))[:, None] * X)
    bread = linalg.inv(hessian)
    cluster_values, cluster_id = np.unique(np.asarray(groups), return_inverse=True)
    G = len(cluster_values)
    if G < 2 or n <= k:
        raise ValueError('Insufficient clusters or residual degrees of freedom')
    scores = np.zeros((G, k))
    np.add.at(scores, cluster_id, X * (y - p)[:, None])
    correction = G / (G - 1) * (n - 1) / (n - k)
    covariance = correction * bread @ (scores.T @ scores) @ bread
    covariance = (covariance + covariance.T) / 2
    return Fit(name, beta, covariance, columns, n, int(y.sum()), G, G - 1, iteration)


def inference(value, gradient, fit):
    variance = float(gradient @ fit.covariance @ gradient)
    if variance < -1e-10:
        raise ValueError('Negative contrast variance')
    se = np.sqrt(max(variance, 0))
    critical = stats.t.ppf(.975, fit.df)
    p = 2 * stats.t.sf(abs(value / se), fit.df) if se > 0 else np.nan
    return dict(estimate=float(value), se=float(se), ci_low=float(value-critical*se), ci_high=float(value+critical*se), p=float(p), df=fit.df)


def coefficient_table(fit):
    se = np.sqrt(np.maximum(np.diag(fit.covariance), 0))
    critical = stats.t.ppf(.975, fit.df)
    p = 2 * stats.t.sf(np.abs(fit.beta/se), fit.df)
    return pd.DataFrame(dict(model=fit.name, term=fit.columns, beta=fit.beta, cluster_se=se,
        OR=np.exp(fit.beta), OR_low=np.exp(fit.beta-critical*se), OR_high=np.exp(fit.beta+critical*se), p=p,
        n=fit.n, events=fit.events, clusters=fit.clusters, df=fit.df, weighted=False))


def prediction_and_gradient(fit, X, cfg, wealth, jobs):
    """Average RQ2 predictions after updating both scores and their product."""
    z = X.copy()
    wc, jc = wealth-cfg['centers']['W'], jobs-cfg['centers']['J']
    z[:, fit.columns.index('Wc')] = wc
    z[:, fit.columns.index('Jc')] = jc
    z[:, fit.columns.index('Wc:Jc')] = wc * jc
    p = expit(z @ fit.beta)
    return float(p.mean()), (z * (p * (1-p))[:, None]).mean(axis=0)


def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate((len(p)-np.arange(len(p))) * p[order]))
    return adjusted
