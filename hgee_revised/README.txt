GEM HGEE analysis
=================

Run from the project root in PowerShell.

    .\.venv\Scripts\python.exe -B .\hgee_revised\run_all.py

Use the dependencies pinned in the root requirements.txt. Place the four original
GEM APS SPSS releases listed in config.json in the root data directory. Each run
reads those files directly, verifies their SHA-256 fingerprints, and reconstructs
the common analytic cohort for 2019–2022. The SPSS files are opened read-only.

The selection uses the first matching flag in the order SUBOANW1 (SU), SUBOANWC
(OM), BABYBUS1 (OM), OMBABYX (SU). The four original responses come from the
selected block. The pipeline uses released TEAJOBEX as HGEE and verifies the
selected venture industry link before using the released TEAISIC4_1D and TEAyySTA
controls in the models. The final cohort requires exact age from 18 to 64 and
the other prespecified controls. The analysis uses the same rows for RQ1–RQ3.

The derived cohort is written to data/analysis/principal_sample.csv. The
hgee_revised/results directory contains the pooled and annual exclusion counts,
regression and sufficiency tables, the editable fsQCA manuscript tables, and
RQ1/RQ2 figures. source_coding.json records the questionnaire labels, response
codes, and missing-value definitions. validation.json records the source checks,
fixture and numerical checks, software versions, and output fingerprints.
