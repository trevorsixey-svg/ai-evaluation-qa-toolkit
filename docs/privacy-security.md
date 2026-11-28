# Privacy and security notes

- The included dataset is synthetic and must remain clearly labelled as such.
- Do not upload personal data, confidential prompts, client records, employer-owned data, regulated data or proprietary model outputs unless the data owner has approved the processing environment.
- Use pseudonymous reviewer IDs. Do not place reviewer names, email addresses or direct identifiers in public examples.
- The dashboard has no authentication or persistent database. A public deployment is a demonstration only and should use synthetic data.
- Uploaded records remain in the active Streamlit session and can be exported by the user. They are not sent to an external LLM by this application.
- Keep credentials and API keys out of source control.
- CSV exports prefix text values that could be interpreted as spreadsheet formulas. This reduces formula-injection risk but does not replace safe handling of untrusted files.
- Heuristic flags are not safety classifications, factuality verification or policy decisions.
