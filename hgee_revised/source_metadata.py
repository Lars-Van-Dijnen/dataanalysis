"""SPSS metadata, missing-value handling and the GEM age/TEA eligibility rules."""

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


def norm(value):
    return re.sub(r'\s+', ' ', str(value or '')).strip().casefold()


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (datetime, Path)):
        return str(value)
    raise TypeError(type(value).__name__)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                               default=json_default, allow_nan=False), encoding='utf-8')


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def unique_label(meta, predicate, description):
    hits = [n for n, label in meta.column_names_to_labels.items() if predicate(norm(label))]
    if len(hits) != 1:
        raise ValueError(f'{description}: expected exactly one metadata match; found {hits}')
    return hits[0]


def yes_code(meta, name):
    codes = [k for k, label in meta.variable_value_labels.get(name, {}).items()
             if norm(label) == 'yes']
    if len(codes) != 1:
        raise ValueError(f'{name}: cannot identify unique Yes response from metadata')
    return codes[0]


def declared_missing(series, meta, name):
    result = series.isna()
    for interval in meta.missing_ranges.get(name, []):
        lo, hi = interval['lo'], interval['hi']
        if lo == hi:
            result |= series.eq(lo)
        else:
            result |= series.between(lo, hi)
    return result


def label_missing_codes(meta, name):
    """Supplement SPSS definitions only with explicit nonresponse labels."""
    return [code for code, label in meta.variable_value_labels.get(name, {}).items()
            if re.search(r"refus|don.?t\s*know|do not know|missing|not applicable|no answer|not asked",
                         norm(label))]


def missing_mask(series, meta, name):
    return declared_missing(series, meta, name) | series.isin(label_missing_codes(meta, name))


def valid_labels(meta, name):
    labels = meta.variable_value_labels.get(name, {})
    result = {}
    for code, label in labels.items():
        test = pd.Series([code])
        if not bool(missing_mask(test, meta, name).iloc[0]):
            result[str(code)] = norm(label)
    return result


def band_codes(meta, name):
    result = []
    for code, label in meta.variable_value_labels.get(name, {}).items():
        match = re.fullmatch(r'(\d+)\s*[-\u2013]\s*(\d+)', norm(label))
        if match and 18 <= int(match[1]) <= int(match[2]) <= 64:
            result.append(code)
    if not result:
        raise ValueError(f'{name}: no age bands wholly within 18-64 identified in labels')
    return result


def select_sample(raw, meta, mapping):
    age = raw[mapping['age']].mask(missing_mask(raw[mapping['age']], meta, mapping['age']))
    # Exact age has priority; fall back only when exact age is missing.
    eligible = age.between(18, 64)
    basis = pd.Series('exact_age', index=raw.index, dtype='str')
    known = age.notna()
    conflict = pd.Series(False, index=raw.index)
    for field, codes_field in [('age_band', 'age_band_codes'), ('age_fallback', 'age_fallback_codes')]:
        name = mapping[field]
        band = raw[name].mask(missing_mask(raw[name], meta, name))
        recognized = band.isin(meta.variable_value_labels.get(name, {}))
        inside = band.isin(mapping[codes_field])
        conflict |= age.notna() & recognized & eligible.ne(inside)
        use = ~known & recognized
        eligible = eligible.where(~use, inside)
        basis = basis.where(~use, name)
        known |= use
    basis = basis.where(known, 'unknown')
    tea = raw[mapping['tea']].eq(mapping['tea_yes'])
    return eligible & tea, eligible, known, basis, conflict, tea
