"""Calibration and sufficiency of the predefined H3a configuration."""

import numpy as np
import pandas as pd


MOTIVES = ['D', 'W', 'F', 'J']
MEMBERSHIP_LEVELS = [0.0, 0.25, 0.50, 0.75, 1.0]
BENCHMARK = 0.80


def profile_membership(data):
    scores = data[MOTIVES]
    high = (scores.where(scores.isin([1, 2, 3, 4, 5])) - 1) / 4
    high['J'] = 1 - high['J']
    return high.min(axis=1, skipna=False).rename('X')


def sufficiency(data):
    """Use the same complete X and Y rows for the overlap and both denominators."""
    x = profile_membership(data)
    y = data.HGEE.where(data.HGEE.isin([0, 1])).rename('Y')
    valid = pd.concat([x, y], axis=1).dropna()
    overlap = float(np.minimum(valid.X, valid.Y).sum())
    sum_x = float(valid.X.sum())
    sum_y = int(valid.Y.sum())
    consistency = overlap / sum_x if sum_x else None
    coverage = overlap / sum_y if sum_y else None
    summary = dict(
        cohort_n=len(data), n=len(valid), excluded=len(data) - len(valid), hgee=sum_y,
        overlap=overlap, sum_X=sum_x, sum_Y=sum_y, raw_consistency=consistency,
        consistency_status='Defined' if sum_x else 'Undefined because sum(X) is zero',
        raw_coverage=coverage, coverage_status='Defined' if sum_y else 'Undefined because sum(Y) is zero',
        benchmark=BENCHMARK, benchmark_met=consistency >= BENCHMARK if consistency is not None else None,
    )
    distribution = valid.groupby('X').Y.agg(n='size', hgee='sum').reindex(MEMBERSHIP_LEVELS, fill_value=0)
    distribution['hgee'] = distribution.hgee.astype(int)
    distribution['non_hgee'] = distribution.n - distribution.hgee
    distribution['cohort_share'] = distribution.n / len(valid) if len(valid) else np.nan
    return summary, distribution.reset_index(), valid
