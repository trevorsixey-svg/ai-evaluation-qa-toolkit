# Deployment guide

## Local deployment

1. Install Python 3.11 or later.
2. Create and activate a virtual environment.
3. Install dependencies with python -m pip install -r requirements.txt.
4. Run streamlit run app.py.
5. Open the local URL printed in the terminal, normally http://localhost:8501.

## Streamlit Community Cloud

1. Push the repository to GitHub.
2. Sign in to Streamlit Community Cloud with an account that can access the repository.
3. Create a new app and select the repository, main branch and app.py entry point.
4. Select a supported Python version (3.11 or newer).
5. Deploy and confirm the dashboard loads with the synthetic sample dataset.

## Public deployment warning

The application does not include authentication, role-based access, persistent storage, encryption-at-rest configuration or enterprise audit logging. Do not use a public demo deployment to process confidential, personal, regulated or client-owned records. A production deployment requires a security and privacy review, access controls, retention policies, logging controls and an approved hosting environment.
