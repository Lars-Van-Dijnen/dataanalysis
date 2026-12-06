"""Build the RQ3 manuscript tables from the validated GEM analysis outputs."""

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

from fsqca import MEMBERSHIP_LEVELS


RESULTS = Path(__file__).resolve().parent / 'results'
RESPONSE_LABELS = [
    'Strongly disagree', 'Somewhat disagree', 'Neither agree nor disagree',
    'Somewhat agree', 'Strongly agree',
]


def add_table(doc, number, title, headers, rows, widths, note, left_aligned=(0,)):
    label = doc.add_paragraph()
    label.add_run(number).bold = True
    label.paragraph_format.keep_with_next = True
    caption = doc.add_paragraph()
    caption.add_run(title).italic = True
    caption.paragraph_format.keep_with_next = True

    table = doc.add_table(rows=0, cols=len(headers))
    table.autofit = False
    for column, width in zip(table.columns, widths, strict=True):
        column.width = Inches(width)
    borders = OxmlElement('w:tblBorders')
    for edge in ['top', 'bottom']:
        rule = OxmlElement(f'w:{edge}')
        rule.set(qn('w:val'), 'single')
        rule.set(qn('w:sz'), '6')
        borders.append(rule)
    table._tbl.tblPr.append(borders)

    for row_index, values in enumerate([headers, *rows]):
        row = table.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        for column_index, (cell, value, width) in enumerate(zip(row.cells, values, widths, strict=True)):
            cell.width = Inches(width)
            if row_index == 0:
                cell_borders = OxmlElement('w:tcBorders')
                rule = OxmlElement('w:bottom')
                rule.set(qn('w:val'), 'single')
                rule.set(qn('w:sz'), '4')
                cell_borders.append(rule)
                cell._tc.get_or_add_tcPr().append(cell_borders)
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_before = Pt(3)
            paragraph.paragraph_format.space_after = Pt(3)
            paragraph.paragraph_format.keep_with_next = row_index == 0
            if column_index not in left_aligned:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.add_run(str(value)).bold = row_index == 0 or values[0] == 'Total'
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))

    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(5)
    paragraph.paragraph_format.space_after = Pt(14)
    paragraph.add_run('Note. ').italic = True
    paragraph.add_run(note)
    for run in paragraph.runs:
        run.font.size = Pt(10)


def main():
    tables = RESULTS / 'tables'
    summary, = pd.read_csv(tables / 'rq3_sufficiency.csv').itertuples(index=False)
    distribution = pd.read_csv(tables / 'rq3_membership_distribution.csv')
    countries = pd.read_csv(tables / 'analysis_samples.csv').set_index('analysis').loc['RQ3', 'countries']
    distribution['sum_x'] = distribution.X * distribution.n
    distribution['overlap'] = distribution.X * distribution.hgee
    totals = distribution[['n', 'hgee', 'non_hgee', 'cohort_share', 'sum_x', 'overlap']].sum()
    if (totals.n, totals.hgee, totals.sum_x, totals.overlap) != (summary.n, summary.sum_Y, summary.sum_X, summary.overlap):
        raise ValueError('The RQ3 membership distribution does not reconcile with the sufficiency summary')

    doc = Document()
    doc.core_properties.title = 'RQ3 manuscript tables for the GEM fuzzy-set sufficiency analysis'
    doc.core_properties.author = ''
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.27), Inches(11.69)
    section.top_margin = section.bottom_margin = section.left_margin = section.right_margin = Inches(1)
    normal = doc.styles['Normal']
    normal.font.name, normal.font.size = 'Times New Roman', Pt(11)
    normal.paragraph_format.space_after = Pt(4)

    calibration = [(score, label, f'{high:.2f}', f'{1 - high:.2f}') for score, (label, high) in
                   enumerate(zip(RESPONSE_LABELS, MEMBERSHIP_LEVELS, strict=True), start=1)]
    add_table(doc, 'Table 1', 'Calibration of the motivational conditions',
              ['GEM score', 'GEM response', 'High wealth, high make-a-difference, or high family tradition (each)',
               'Low jobs scarce'], calibration, [0.8, 2.0, 2.37, 1.10],
              'The neutral response is the crossover (0.50). Scores 1 and 5 anchor full non-membership and '
              'full membership in each high-endorsement set. Low jobs-scarce membership is the complement of '
              'high jobs-scarce endorsement. The outcome is crisp (1 = HGEE and 0 = non-HGEE).', left_aligned=(1,))

    decision = ('Undefined' if pd.isna(summary.benchmark_met) else
                'Met' if summary.benchmark_met else 'Unmet')
    consistency = f'{summary.raw_consistency:.4f}' if pd.notna(summary.raw_consistency) else 'Undefined'
    coverage = f'{summary.raw_coverage:.4f}' if pd.notna(summary.raw_coverage) else 'Undefined'
    results_row = ('High wealth AND high make-a-difference AND high family tradition AND low jobs scarce',
                   consistency, coverage, f'{summary.benchmark:.2f}', decision)
    add_table(doc, 'Table 2', 'Sufficiency of the prespecified motivational profile for HGEE',
              ['Configuration (H3a)', 'Raw consistency', 'Raw coverage', 'Consistency benchmark', 'Benchmark decision'],
              [results_row], [2.67, 0.9, 0.8, 0.98, 0.92],
              f'Pooled GEM APS, 2019–2022, with {summary.n:,} respondents, {summary.hgee:,} HGEE cases, and '
              f'{countries} countries. HGEE denotes an expected workforce of at least six employees in five years, '
              'excluding owners. Profile membership X is the minimum of the four calibrated condition memberships. '
              f'Raw consistency divides overlap ({summary.overlap:,.2f}) by the sum of profile memberships '
              f'({summary.sum_X:,.2f}). Raw coverage divides the same overlap by the sum of HGEE memberships '
              f'({summary.sum_Y:,}) (Ragin, 2006). H3a is assessed using unrounded consistency.')

    doc.add_page_break()
    rows = [(f'{row.X:.2f}', f'{row.n:,}', f'{row.hgee:,}', f'{row.non_hgee:,}', f'{row.cohort_share:.2%}',
             f'{row.sum_x:,.2f}', f'{row.overlap:,.2f}') for row in distribution.itertuples(index=False)]
    rows.append(('Total', f'{totals.n:,.0f}', f'{totals.hgee:,.0f}', f'{totals.non_hgee:,.0f}',
                 f'{totals.cohort_share:.2%}', f'{totals.sum_x:,.2f}', f'{totals.overlap:,.2f}'))
    add_table(doc, 'Table A1', 'Profile membership distribution and contributions to fuzzy overlap',
              ['Membership (X)', 'Respondents', 'HGEE', 'Non-HGEE', 'Cohort share', 'Σ X', 'Σ min(X, Y)'], rows,
              [0.98, 1.03, 0.72, 0.84, 0.86, 0.82, 1.02],
              'All valid membership scores enter the calculations, including the crossover at 0.50. '
              'Y denotes membership in the HGEE outcome set. Each membership level contributes its score '
              'times the number of HGEE cases at that level to the fuzzy overlap.')
    path = RESULTS / 'fsqca_paper_tables.docx'
    doc.save(path)
    print(path)


if __name__ == '__main__':
    main()
