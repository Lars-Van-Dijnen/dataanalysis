"""Read the four GEM releases and reconstruct the common RQ1–RQ3 cohort."""

import numpy as np
import pandas as pd
import pyreadstat

from source_metadata import band_codes, fingerprint, label_missing_codes, missing_mask, norm, select_sample, valid_labels, yes_code


ROUTES = [('SUBOANW1', 'SU'), ('SUBOANWC', 'OM'), ('BABYBUS1', 'OM'), ('OMBABYX', 'SU')]
MOTIVATIONS = ['motivation_difference', 'motivation_wealth', 'motivation_family', 'motivation_jobs_scarce']
MOTIVE_CONCEPTS = ['make a difference', 'build great wealth', 'family tradition', 'jobs are scarce']
MOTIVE_FIELDS = {route: [f'{route.lower()}motiv{score}' for score in range(1, 5)] for route in ['SU', 'OM']}
SOURCE_FIELDS = ['TEAyy', 'yrsurv', 'ID', 'country', 'age', 'age9c', 'age7c', 'gender', 'GEMEDUC', 'TEAJOBEX',
                 'TEAyySTA', 'TEAISIC4_1D', *[flag for flag, _ in ROUTES], *MOTIVE_FIELDS['SU'], *MOTIVE_FIELDS['OM'],
                 'SUTYPE_ISIC4', 'OMTYPE_ISIC4', 'SU_ISIC4_4D', 'BB_ISIC4_4D', 'SU_ISIC4_1D', 'BB_ISIC4_1D']
KEEP = ['record_key', 'source_file', 'source_row', 'ID', 'country', 'year', 'age', 'gender', 'GEMEDUC', 'TEAyySTA',
        'TEAISIC4_1D', 'analysis_route_rule', 'analysis_motivation_route', 'analysis_hgee', *MOTIVATIONS]
MODEL_ALIASES = {'GEMEDUC': 'education', 'TEAISIC4_1D': 'industry', 'TEAyySTA': 'stage', 'analysis_hgee': 'HGEE',
                 **dict(zip(MOTIVATIONS, ['D', 'W', 'F', 'J']))}


def select_motivations(frame):
    rule = np.select([frame[flag].eq(1) for flag, _ in ROUTES], [1, 2, 3, 4], default=0)
    route = pd.Series(rule, index=frame.index).map({number: block for number, (_, block) in enumerate(ROUTES, 1)})
    values = {output: frame[su].where(route.eq('SU'), frame[om]).where(route.notna())
              for output, su, om in zip(MOTIVATIONS, MOTIVE_FIELDS['SU'], MOTIVE_FIELDS['OM'], strict=True)}
    return frame.assign(analysis_route_rule=rule, analysis_motivation_route=route, **values)


def filter_release(frame, original_n):
    stage = frame.analysis_route_rule.map({1: 1, 2: 1, 3: 2, 4: 2})
    su = frame.analysis_motivation_route.eq('SU')
    raw_industry = frame.SUTYPE_ISIC4.where(su, frame.OMTYPE_ISIC4)
    stage_industry = frame.SU_ISIC4_4D.where(stage.eq(1), frame.BB_ISIC4_4D)
    industry = frame.SU_ISIC4_1D.where(stage.eq(1), frame.BB_ISIC4_1D)
    conditions = [
        ('unresolved_route', frame.analysis_route_rule.ne(0)),
        ('incomplete_motivations', frame[MOTIVATIONS].isin(range(1, 6)).all(axis=1)),
        ('missing_or_invalid_TEAJOBEX', frame.TEAJOBEX.isin([0, 1])),
        ('unknown_gender', frame.gender.isin([1, 2])),
        ('unknown_education', frame.GEMEDUC.isin([0, 111, 1212, 1316, 1720])),
        ('unknown_country_year', frame.country.notna() & frame.yrsurv.eq(frame.year)),
        ('unknown_selected_stage', stage.isin([1, 2])),
        ('unknown_or_unlinked_selected_industry', raw_industry.eq(stage_industry) & industry.isin(range(1, 13))),
        ('missing_or_invalid_exact_age', frame.age.between(18, 64)),
    ]
    flow = [('Original source records', 0, original_n), ('TEA and age 18-64', original_n - len(frame), len(frame))]
    keep = pd.Series(True, index=frame.index)
    for label, valid in conditions:
        excluded = int((keep & ~valid).sum())
        keep &= valid
        flow.append((label, excluded, int(keep.sum())))

    final = frame.loc[keep].assign(analysis_hgee=frame.loc[keep, 'TEAJOBEX'])
    # The archived selection used a verified venture link. The models use the released controls.
    if not (final.TEAyySTA.eq(stage[keep]) & final.TEAISIC4_1D.eq(industry[keep])).all():
        raise ValueError('Retained stage/industry differs from the released TEAyySTA/TEAISIC4_1D')
    return final[KEEP], pd.DataFrame(flow, columns=['step', 'excluded', 'retained'])


def read_release(path, expected_hash, year):
    actual_hash = fingerprint(path)
    if actual_hash != expected_hash:
        raise ValueError(f'{path}: differs from the analysis release fingerprint')
    _, meta = pyreadstat.read_sav(str(path), metadataonly=True, user_missing=True)
    names = {name.casefold(): name for name in meta.column_names}
    if len(names) != len(meta.column_names):
        raise ValueError(f'{path.name}: case-insensitive variable collision')
    missing = [field for field in SOURCE_FIELDS if field.casefold() not in names]
    if missing:
        raise ValueError(f'{path.name}: missing fields {missing}')
    source = {field: names[field.casefold()] for field in SOURCE_FIELDS}
    mapping = dict(tea=source['TEAyy'], tea_yes=yes_code(meta, source['TEAyy']), age=source['age'],
                   age_band=source['age9c'], age_fallback=source['age7c'],
                   age_band_codes=band_codes(meta, source['age9c']), age_fallback_codes=band_codes(meta, source['age7c']))
    for flag in ['TEAyy', 'TEAJOBEX', *[flag for flag, _ in ROUTES]]:
        labels = valid_labels(meta, source[flag])
        if labels.get('1.0') != 'yes' or labels.get('0.0') != 'no':
            raise ValueError(f'{path.name}: {flag} does not have the expected binary coding')
    if 'expects more than 5 employees in next five years' not in norm(meta.column_names_to_labels[source['TEAJOBEX']]):
        raise ValueError(f'{path.name}: cannot verify the released TEAJOBEX definition')
    for fields in MOTIVE_FIELDS.values():
        for field, concept in zip(fields, MOTIVE_CONCEPTS, strict=True):
            native = source[field]
            if concept not in norm(meta.column_names_to_labels[native]) or set(map(float, valid_labels(meta, native))) != set(range(1, 6)):
                raise ValueError(f'{path.name}: cannot verify the response scale for {native}')

    raw, _ = pyreadstat.read_sav(str(path), usecols=list(source.values()), user_missing=True,
                                 apply_value_formats=False, disable_datetime_conversion=True)
    if len(raw) != meta.number_rows or not raw[source['yrsurv']].eq(year).all():
        raise ValueError(f'{path.name}: unexpected row count or survey year')
    if raw[[source['country'], source['yrsurv'], source['ID']]].duplicated().any():
        raise ValueError(f'{path.name}: duplicate country/year/ID keys in the release')
    keep, *_ = select_sample(raw, meta, mapping)
    selected = raw.loc[keep]
    frame = pd.DataFrame({field: selected[native].mask(missing_mask(selected[native], meta, native))
                          for field, native in source.items()})
    row_numbers = np.flatnonzero(keep.to_numpy()) + 1
    frame = frame.assign(year=year, source_file=path.name, source_row=row_numbers,
                         record_key=[f'{year}:{row}' for row in row_numbers])
    final, flow = filter_release(select_motivations(frame), len(raw))
    coding = [dict(year=year, field=field, source_field=native, label=meta.column_names_to_labels[native],
                   responses=meta.variable_value_labels.get(native, {}),
                   spss_missing=meta.missing_ranges.get(native, []),
                   labelled_nonresponse=label_missing_codes(meta, native)) for field, native in source.items()]
    provenance = dict(status='PASS', file=path.name, sha256=actual_hash, original_rows=len(raw),
                      eligible_tea_rows=int(keep.sum()), cohort_rows=len(final), source_variables_read=len(source))
    return final, flow, coding, provenance


def prepare_cohort(data_dir, releases):
    cohorts, flows, coding, source_checks = [], [], [], {}
    for year, release in sorted(releases.items()):
        final, flow, definitions, provenance = read_release(data_dir / release['file'], release['sha256'], int(year))
        cohorts.append(final)
        flows.append(flow.assign(year=int(year)))
        coding.extend(definitions)
        source_checks[year] = provenance
        print(f'{year} source check passed. Retained {len(final):,} records.', flush=True)

    cohort = pd.concat(cohorts, ignore_index=True)
    if not cohort.record_key.is_unique or cohort[['country', 'year', 'ID']].duplicated().any() or cohort.isna().any().any():
        raise ValueError('The final cohort must have unique respondent keys and complete analysis fields')
    flow_by_year = pd.concat(flows, ignore_index=True)
    flow = flow_by_year.groupby('step', sort=False, as_index=False)[['excluded', 'retained']].sum()
    return cohort, flow, flow_by_year[['year', 'step', 'excluded', 'retained']], coding, source_checks
