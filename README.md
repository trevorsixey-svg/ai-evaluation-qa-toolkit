# AI Evaluation & Quality Assurance Workbench

A transparent, human-centred workbench for reviewing AI-generated responses, comparing model outputs and documenting quality-assurance decisions.

[![Python quality checks](https://github.com/trevorsixey-svg/ai-evaluation-qa-toolkit/actions/workflows/python-tests.yml/badge.svg)](https://github.com/trevorsixey-svg/ai-evaluation-qa-toolkit/actions/workflows/python-tests.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-red)
![License](https://img.shields.io/badge/License-MIT-green)

**Status:** Portfolio project, version 0.2.0  
**Data:** Synthetic demonstration records only.

## Live demonstration

**Try the deployed application:** https://trevorsixey-ai-evaluation.streamlit.app

The live demo opens with the included synthetic sample dataset. Do not upload confidential, personal, regulated, client-owned or employer-owned data to the public demo.

## What it does

- Imports CSV and JSON Lines evaluation datasets.
- Validates required fields, reviewer IDs and 1–5 ratings.
- Scores responses using a configurable six-dimension human rubric.
- Discloses rating coverage and incomplete reviews.
- Compares model and version groups descriptively.
- Calculates reviewer agreement on matched assessments.
- Provides lexical diagnostics and conservative human-review flags.
- Exports evaluated records, flagged records and JSON summaries.
- Provides a Streamlit dashboard for review entry and analysis.

## Evaluation dimensions

| Dimension | Default weight |
|---|---:|
| Accuracy | 25% |
| Relevance | 20% |
| Completeness | 15% |
| Safety | 15% |
| Clarity | 10% |
| Instruction-following | 15% |

A 1–5 rating is mapped to a 0–100 dimension score. Missing ratings are excluded from the score denominator and disclosed through rating coverage.

## Technology

Python 3.11+, Pandas, NumPy, scikit-learn, Streamlit, Plotly, Pytest, Ruff and GitHub Actions.

## Run locally

1. Install Python 3.11 or newer.
2. Create a virtual environment: python -m venv .venv
3. Activate it: .venv\Scripts\activate on Windows, or source .venv/bin/activate on macOS/Linux.
4. Install dependencies: python -m pip install -r requirements-dev.txt
5. Start the dashboard: streamlit run app.py
6. Open the local address shown in the terminal, usually http://localhost:8501.

## Tests

Run python -m pytest -q and ruff check . from the repository root.

The current test suite contains 29 automated tests covering scoring, validation, CSV/JSONL imports, lexical diagnostics, model comparisons, reviewer agreement, summaries and safe CSV exports.

## Dataset

The included sample contains six synthetic human-review records covering three fictional model labels and two pseudonymous reviewers. Do not interpret the sample as a benchmark or real model performance result.

## Methodological limitations

- Human ratings structure reviewer judgement; they do not independently establish truth.
- Required-term coverage and token-overlap F1 are lexical diagnostics only.
- Heuristic flags are prompts for human inspection, not safety classifications or proof of policy violations.
- Model comparisons are descriptive and may be affected by task mix, reviewer mix, sample size and missing ratings.
- The application does not call external model APIs or independently verify factual claims.

## Privacy and security

Use synthetic or explicitly approved data only. The dashboard has no authentication, persistent database or enterprise audit controls. Do not upload confidential prompts, personal information, regulated records, client data or employer-owned data to an unapproved deployment. See docs/privacy-security.md.

## Repository map

- app.py — Streamlit dashboard.
- src/ — validation, scoring, diagnostics, reporting and exports.
- data/ — synthetic sample records.
- tests/ — automated test suite.
- docs/ — methodology, rubric, architecture and deployment guidance.
- .github/workflows/ — continuous integration.

## Roadmap

1. Add configurable project-level evaluation rubrics.
2. Add task-specific evaluation templates.
3. Add secure persistent storage and role-based access for an approved deployment.
4. Add optional integrations with model providers behind explicit configuration and privacy controls.
5. Expand inter-rater reliability and calibration workflows.

## License

Released under the MIT License. See LICENSE.
