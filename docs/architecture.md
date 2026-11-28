# Architecture

The application uses a small layered architecture:

CSV / JSONL / manual review -> src/io.py -> src/evaluator.py -> src/quality.py -> src/reporting.py -> src/exports.py -> app.py.

The source modules contain business logic and can be tested independently of Streamlit. The dashboard stores imported and newly entered records in Streamlit session state; it does not use a persistent database or send records to an external model API. The included sample records are synthetic.
