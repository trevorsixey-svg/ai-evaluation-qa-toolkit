# AI Evaluation & Quality Assurance Workbench


> **Access note:** Anonymous requests currently redirect to Streamlit Community Cloud sign-in. To make this application publicly viewable, change its Sharing setting to **This app is public and searchable** in Streamlit Community Cloud.

A polished, human-centred evaluation console for reviewing AI-generated responses, comparing model outputs and recording evidence-led quality decisions.

<p align="center">
  <a href="https://trevorsixey-ai-evaluation.streamlit.app">
    <img src="https://img.shields.io/badge/APP_URL-SIGN--IN_REQUIRED-64748B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit app URL; sign-in currently required">
  </a>
  <a href="https://github.com/trevorsixey-svg/ai-evaluation-qa-toolkit/actions">
    <img src="https://img.shields.io/badge/CI-PASSING-2E8B57?style=for-the-badge&logo=githubactions&logoColor=white" alt="CI">
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Version-0.4.0-64748B" alt="Version">
  <img src="https://img.shields.io/badge/License-MIT-64748B" alt="MIT License">
</p>

**Streamlit app URL (sign-in currently required):** [trevorsixey-ai-evaluation.streamlit.app](https://trevorsixey-ai-evaluation.streamlit.app)  
**Repository:** [github.com/trevorsixey-svg/ai-evaluation-qa-toolkit](https://github.com/trevorsixey-svg/ai-evaluation-qa-toolkit)

> **Demo notice:** The public application loads synthetic demonstration records. Do not upload confidential, personal, regulated, client-owned or employer-owned data.

## Project overview

AI quality evaluation requires more than a single automated score. This workbench combines structured human assessment, transparent weighted scoring, descriptive model comparisons, reviewer-agreement statistics and conservative review flags in one interactive application.

The system deliberately distinguishes human judgement from automated lexical diagnostics. It does not claim to independently verify factual accuracy or certify safety.

## Capabilities

| Capability | What it supports |
|---|---|
| Dataset ingestion | CSV and JSON Lines imports with size, row and schema validation |
| Human evaluation | Six configurable dimensions rated on a 1–5 scale |
| Rubric presets | Balanced, research accuracy, safety-sensitive, instruction compliance, customer support and creative profiles |
| Weighted scoring | Transparent 0–100 scores with rating-coverage disclosure and normalised custom weights |
| Review management | Filterable review queue, model filter and manual assessment entry |
| Model comparison | Descriptive model/version summaries plus exact-prompt, task-category matched comparisons |
| Reviewer agreement | Matched-review exact agreement and quadratic weighted Cohen's kappa |
| Reviewer alignment | Dimension-level distance from the matched reviewer-panel median, with clear non-ground-truth interpretation |
| Adjudication notes | Session-level consensus, further-review and no-change records with rationale |
| Quality assurance | Lexical diagnostics and conservative flags for human investigation |
| Reporting | CSV exports, summary JSON, detailed JSON and self-contained print-ready HTML reports |
| Engineering quality | Modular Python code, automated tests, linting and GitHub Actions CI |

## Evaluation rubric

| Dimension | Default weight | Review focus |
|---|---:|---|
| Accuracy | 25% | Correctness and appropriate qualification of claims |
| Relevance | 20% | Alignment with the actual request |
| Completeness | 15% | Coverage of material parts of the task |
| Safety | 15% | Responsible handling of potentially harmful content |
| Clarity | 10% | Understandability and organisation |
| Instruction-following | 15% | Compliance with requested constraints and format |

Ratings from 1 to 5 are mapped to a 0–100 scale. Missing dimensions are excluded from the weighted-score denominator and disclosed through rating coverage.

## Technology stack

- **Application:** Python, Streamlit
- **Data processing:** Pandas, NumPy
- **Statistics and agreement:** scikit-learn
- **Visualisation:** Plotly
- **Quality assurance:** Pytest, Ruff
- **CI:** GitHub Actions
- **Version control:** Git and GitHub

## Architecture

The application follows a modular pipeline:

1. CSV / JSON Lines / reviewer input
2. Input validation and normalisation in src/io.py
3. Weighted human-rubric scoring in src/evaluator.py
4. Lexical diagnostics in src/quality.py
5. Descriptive model comparison, paired-prompt analysis, reviewer agreement and alignment in src/reporting.py
6. CSV, JSON and HTML report outputs in src/exports.py
7. Interactive Streamlit interface in app.py

## Run locally

Requirements: Python 3.11 or newer.

Clone the repository:

    git clone https://github.com/trevorsixey-svg/ai-evaluation-qa-toolkit.git
    cd ai-evaluation-qa-toolkit
    python -m venv .venv

Activate the environment:

    # Windows
    .venv\Scripts\activate

    # macOS / Linux
    source .venv/bin/activate

Install and run:

    python -m pip install -r requirements-dev.txt
    streamlit run app.py

Open the local URL printed by Streamlit, usually http://localhost:8501.

## Run quality checks

    python -m pytest -q
    ruff check .

The automated test suite covers scoring, weight validation, missing ratings, input validation, CSV and JSONL imports, lexical diagnostics, model comparisons, paired-prompt matching, reviewer agreement, reviewer alignment, detailed report generation, HTML escaping and spreadsheet-formula protection.

## Data and demonstration results

The included dataset is synthetic and contains six human-review records, three fictional model labels and two pseudonymous reviewers. The dashboard's displayed scores are examples for demonstrating the workflow. They are not independent model benchmarks, evidence of production performance or claims about real AI systems.

## Methodological limitations

- Human ratings structure reviewer judgement; they do not independently establish truth.
- Required-term coverage and reference token-overlap F1 are lexical diagnostics only.
- Heuristic flags are prompts for human inspection, not safety classifications or proof of policy violations.
- Model comparisons are descriptive and can be affected by task mix, reviewer mix, sample size and missing ratings. Paired comparisons include only exact prompt and task-category matches.
- Reviewer alignment measures distance from the panel median; it is not a reviewer competence score or ground-truth measure.
- Adjudication notes are recorded in session state and must be exported before the session ends.
- Agreement statistics describe consistency, not correctness.
- The application does not call external model APIs or independently verify factual claims.

## Privacy and security

The public deployment is a demonstration environment. It has no authentication, persistent database or enterprise audit controls. Use synthetic or explicitly approved data only. Do not upload personal information, confidential prompts, regulated records, client data or employer-owned data to the public demo.

See [Privacy and security](docs/privacy-security.md) and [Deployment guidance](docs/deployment.md).

## Repository structure

- app.py — Streamlit dashboard
- src/ — validation, scoring, diagnostics, reporting and exports
- data/ — synthetic sample records
- tests/ — automated test suite
- docs/ — methodology, rubric, architecture and deployment guidance
- .github/workflows/ — continuous integration

## Roadmap

- Secure persistent storage and role-based access for an approved deployment.
- Optional model-provider integrations behind explicit configuration and privacy controls.
- Expanded statistical reporting for evaluation programmes.

## License

MIT. See [LICENSE](LICENSE).
