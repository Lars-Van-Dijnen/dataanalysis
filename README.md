# GEM motivations and HGEE

The active pipeline analyses the 2019–2022 Global Entrepreneurship Monitor Adult Population Survey for three research questions. It estimates the four motivation associations with HGEE (RQ1), the wealth × jobs-scarce interaction (RQ2), and the sufficiency of one prespecified fuzzy-set configuration (RQ3).

## Reproduce the analysis

Obtain the 2019–2022 Adult Population Survey releases from the [GEM data portal](https://gemconsortium.org/data/sets?id=aps). Place the four original SPSS files listed in [the configuration](hgee_revised/config.json) in `data/`. The pipeline verifies their SHA-256 fingerprints before rebuilding the harmonised cohort. From the project root in PowerShell, run the analysis with the existing environment.

```powershell
.\.venv\Scripts\python.exe -B .\hgee_revised\run_all.py
```

To set up the environment on a fresh checkout, use Python 3.11 and the pinned dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Outputs

- `data/analysis/principal_sample.csv` contains the harmonised respondent-level cohort and source keys.
- `hgee_revised/results/tables/` contains the pooled and annual exclusion counts, the RQ1–RQ3 results, and editable Word tables.
- `hgee_revised/results/fsqca_paper_tables.docx` contains the RQ3 calibration, sufficiency, and membership tables for the manuscript.
- `hgee_revised/results/figures/` contains the RQ1 and RQ2 figures, captions, and export formats.
- `hgee_revised/results/source_coding.json` records the questionnaire labels, response codes, and missing-value definitions used in the analysis.
- `hgee_revised/results/validation.json` records the validation checks, software versions, and file fingerprints.

See [the analysis notes](hgee_revised/README.txt) for the selection rules. Earlier models, data exports, and supporting documentation are in `archive/pre_fsQCA/`. Git ignores the local data, archive, and virtual environment.
