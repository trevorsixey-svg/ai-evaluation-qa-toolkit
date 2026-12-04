# Changelog

## Unreleased

- Added CodeQL security analysis for Python and GitHub Actions workflows.
- Added weekly Dependabot updates for Python dependencies and GitHub Actions.
- Pinned CI actions to immutable commit references.
- Added an installed-dependency consistency check to the Python CI workflow.


## 0.4.0 - 2026-12-01

- Added task-oriented rubric presets for balanced, research, safety-sensitive, instruction-compliance, customer-support and creative evaluation.
- Added exact-prompt and task-category paired model comparisons with score differences and win/tie summaries.
- Added reviewer alignment diagnostics against matched-panel medians, with dimension-level and reviewer-level summaries.
- Added an adjudication note workflow for recording consensus, further-review and no-change outcomes with reviewer rationale.
- Added self-contained HTML and detailed JSON reports containing rubric weights, model comparisons, reviewer agreement, reviewer alignment, heuristic flags and adjudication notes.
- Expanded automated tests for paired comparisons, reviewer alignment, report completeness and HTML escaping.
- Retained session-only data handling and explicit limitations: alignment is not ground truth, and lexical flags do not certify factuality or safety.

## 0.3.0 - 2026-11-28

- Redesigned the Streamlit interface with a responsive portfolio hero, KPI cards and consistent visual styling.
- Improved workspace navigation, review queue presentation and quality-assurance summaries.
- Added a polished GitHub project landing page with a live demonstration link and architecture overview.
- Retained the human-centred scoring methodology and synthetic-only public demo.

## 0.2.0 - 2026-11-28

- Added modular input validation, human-rubric scoring, quality diagnostics and reporting.
- Added reviewer agreement statistics and model/version comparisons.
- Added a Streamlit dashboard with review entry and export workflows.
- Added synthetic demonstration data, automated tests, CI and methodology documentation.
- Added CSV formula-injection protection for text fields.

## 0.1.0

- Initial project concept and sample evaluation workflow.
