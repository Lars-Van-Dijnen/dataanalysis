"""Export editable tables in the GEM project's Word format."""

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt


LABELS = {'D': 'Make a difference', 'W': 'Build wealth', 'F': 'Continue a family tradition',
          'J': 'Jobs scarce', 'Wc': 'Build wealth (centred)', 'Jc': 'Jobs scarce (centred)',
          'Wc:Jc': 'Wealth × jobs scarce'}



def pformat(p):
    return '<0.001' if p < .001 else f'{p:.3f}' if np.isfinite(p) else 'Not estimable'


def word_document():
    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = Inches(11.69), Inches(8.27)
    section.top_margin = section.bottom_margin = Inches(.55)
    section.left_margin = section.right_margin = Inches(.6)
    normal = doc.styles['Normal']
    normal.font.name, normal.font.size = 'Calibri', Pt(9)
    normal.paragraph_format.space_after = Pt(4)
    return doc


def add_table(doc, title, frame, note=''):
    doc.add_heading(title, level=1)
    table = doc.add_table(rows=1, cols=len(frame.columns))
    table.style = 'Light Shading Accent 1'
    for cell, value in zip(table.rows[0].cells, frame.columns):
        cell.text = str(value)
    header = OxmlElement('w:tblHeader')
    table.rows[0]._tr.get_or_add_trPr().append(header)
    for values in frame.itertuples(index=False, name=None):
        for cell, value in zip(table.add_row().cells, values):
            cell.text = '' if pd.isna(value) else str(value)
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8)
    if note:
        doc.add_paragraph(note)
    doc.add_paragraph('')


def export_word(path, focal, predictions, contrasts, fsqca, distribution, samples, cfg):
    doc = word_document()
    doc.add_heading('GEM motivations and high growth employment expectations', 0)
    doc.add_paragraph('Pooled Adult Population Survey, 2019–2022. HGEE uses released TEAJOBEX, which '
                      'indicates at least six expected employees in five years, excluding owners.')
    for model, title in [('RQ1', 'RQ1. Motivation associations with HGEE'), ('RQ2', 'RQ2. Wealth × jobs scarce')]:
        rows = focal.loc[focal.model.eq(model)]
        table = pd.DataFrame({
            'Term': rows.term.map(LABELS), 'Coefficient': rows.beta.map('{:.4f}'.format),
            'Adjusted OR (95% CI)': [f'{row.OR:.3f} ({row.OR_low:.3f}, {row.OR_high:.3f})'
                                    for row in rows.itertuples()],
            'Two-sided p': rows.p.map(pformat),
        })
        if model == 'RQ1':
            table['Holm p'] = rows.p_holm.map(pformat)
        table['Hypothesis'] = rows.hypothesis
        table['Decision'] = rows.decision
        add_table(doc, title, table)
    doc.add_paragraph('Both models are unweighted and adjust for exact age, age squared, gender, education, '
                      'industry, stage, country fixed effects and year fixed effects. Reference groups are male, '
                      'no formal education, agriculture/forestry/fishing, nascent entrepreneur, United States '
                      'and 2019. Inference uses country-clustered CR1 standard errors and a t distribution '
                      'with 65 degrees of freedom.')

    doc.add_page_break()
    predictions_table = pd.DataFrame({
        'Wealth score': predictions.wealth, 'Jobs-scarce score': predictions.jobs_scarce,
        'Predicted HGEE': predictions.probability.map('{:.2%}'.format),
        '95% CI': [f'{row.ci_low:.2%} to {row.ci_high:.2%}' for row in predictions.itertuples()],
    })
    add_table(doc, 'RQ2. Standardised predicted probabilities', predictions_table,
              f'Predictions average over the observed estimation cohort. Wealth and jobs-scarce scores '
              f'are centred at the fitted means ({cfg["centers"]["W"]:.6f} and {cfg["centers"]["J"]:.6f}).')
    changes = pd.DataFrame({
        'Wealth score': contrasts.wealth, 'Jobs-scarce score change': [f'{row.jobs_from} to {row.jobs_to}'
                                                                      for row in contrasts.itertuples()],
        'HGEE change (pp)': contrasts.change_pp.map('{:.2f}'.format),
        '95% CI (pp)': [f'{row.ci_low:.2f} to {row.ci_high:.2f}' for row in contrasts.itertuples()],
    })
    add_table(doc, 'RQ2. Changes in predicted probability', changes,
              'The two probability changes illustrate the fitted interaction. The decision for H2a uses '
              'the wealth × jobs-scarce coefficient.')

    doc.add_page_break()
    metrics = pd.DataFrame([
        ('Fuzzy overlap Σ min(X, Y)', f'{fsqca["overlap"]:,.2f}'),
        ('Profile membership sum Σ X', f'{fsqca["sum_X"]:,.2f}'),
        ('HGEE membership sum Σ Y', f'{fsqca["sum_Y"]:,}'),
        ('Raw consistency', f'{fsqca["raw_consistency"]:.4f}' if fsqca['raw_consistency'] is not None
         else fsqca['consistency_status']),
        ('Raw coverage', f'{fsqca["raw_coverage"]:.4f}' if fsqca['raw_coverage'] is not None
         else fsqca['coverage_status']),
        ('H3a benchmark', f'{fsqca["benchmark"]:.2f}'),
        ('H3a decision', {None: 'Undefined', True: 'Benchmark met', False: 'Benchmark unmet'}[fsqca['benchmark_met']]),
    ], columns=['Measure', 'Result'])
    add_table(doc, 'RQ3. Predefined profile sufficiency', metrics,
              'Profile membership is the minimum of high wealth, high make-a-difference, high family tradition '
              'and low jobs-scarce membership. All valid fuzzy scores contribute. Raw coverage is the share '
              'of the HGEE outcome set captured by the profile.')
    membership = distribution.copy()
    membership['X'] = membership.X.map('{:.2f}'.format)
    membership['cohort_share'] = membership.cohort_share.map('{:.2%}'.format)
    add_table(doc, 'RQ3. Distribution of profile membership', membership.rename(columns={
        'X': 'Membership X', 'n': 'Respondents', 'hgee': 'HGEE', 'non_hgee': 'Non-HGEE', 'cohort_share': 'Cohort share'}))
    add_table(doc, 'Analysis samples', samples.rename(columns={
        'analysis': 'Analysis', 'n': 'Respondents', 'hgee': 'HGEE', 'countries': 'Countries'}))
    doc.save(path)
