# Portfolio case study: AI Evaluation & QA Workbench

## Problem

Teams need a repeatable way to review AI-generated responses across multiple quality dimensions. A single automated metric can conceal incomplete reviews, inconsistent judgements and important limitations.

## Solution

A Python and Streamlit workbench that combines structured human ratings, transparent weighted scoring, review coverage, descriptive model comparisons, reviewer-agreement statistics and conservative prompts for human investigation.

## Product features

- CSV and JSON Lines ingestion with validation.
- Six-dimension human evaluation rubric.
- Weighted scoring with missing-rating coverage disclosure.
- Manual review entry and reviewer notes.
- Model/version comparison.
- Pairwise reviewer agreement statistics.
- Lexical diagnostics and heuristic QA flags.
- CSV and JSON report exports.
- Automated tests and GitHub Actions CI.

## Technical design

The Streamlit interface is separated from the core Python modules. Input validation, scoring, quality diagnostics, reporting and exports are implemented as independently testable modules.

## Validation

The repository includes 29 automated tests and a CI matrix for Python 3.11, 3.12 and 3.13. The public demonstration uses synthetic records only.

## Responsible-use boundaries

This application does not independently verify factual accuracy, certify safety, or make consequential decisions. Heuristic flags are review prompts. Model comparisons are descriptive and must be interpreted in context. The public demo has no authentication or persistent database and must not receive confidential or personal data.

## Live demonstration

https://trevorsixey-ai-evaluation.streamlit.app

## Source code

https://github.com/trevorsixey-svg/ai-evaluation-qa-toolkit
