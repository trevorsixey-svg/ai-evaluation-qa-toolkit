"""Input normalisation and validation for evaluation records."""

from __future__ import annotations

import re
import uuid
from io import BytesIO
from pathlib import Path

import pandas as pd

RATING_COLUMNS = [
    "accuracy",
    "relevance",
    "completeness",
    "safety",
    "clarity",
    "instruction_following",
]
REQUIRED_COLUMNS = ["prompt", "model_response"]
TEXT_COLUMNS = [
    "prompt", "model_response", "model_name", "model_version", "task_category",
    "reference_answer", "required_terms", "reviewer_id", "review_notes", "created_at",
]
DEFAULTS = {
    "model_name": "Unspecified model",
    "model_version": "unspecified",
    "task_category": "general",
    "reference_answer": "",
    "required_terms": "",
    "reviewer_id": "unassigned",
    "review_notes": "",
    "created_at": "",
}
ALIASES = {
    "response": "model_response", "answer": "model_response",
    "generated_response": "model_response", "reference": "reference_answer",
    "reference_response": "reference_answer", "model": "model_name",
    "model_id": "model_name", "version": "model_version", "category": "task_category",
    "reviewer": "reviewer_id", "notes": "review_notes",
    "instruction_following_score": "instruction_following",
}


class DataValidationError(ValueError):
    """Raised when an uploaded evaluation file is invalid."""


def _clean_column_name(value: object) -> str:
    name = str(value).strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
    return ALIASES.get(name, name)


def validate_reviews(data: pd.DataFrame, max_rows: int = 50_000) -> pd.DataFrame:
    """Return a standardised copy of the review table or raise a clear error."""
    if not isinstance(data, pd.DataFrame):
        raise DataValidationError("The input must be a tabular dataset.")
    if data.empty:
        raise DataValidationError("The dataset contains no review records.")
    if len(data) > max_rows:
        raise DataValidationError(f"The dataset exceeds the {max_rows:,}-row limit.")

    frame = data.copy().reset_index(drop=True)
    frame.columns = [_clean_column_name(column) for column in frame.columns]
    if frame.columns.duplicated().any():
        duplicates = sorted(set(frame.columns[frame.columns.duplicated()].tolist()))
        raise DataValidationError(
            "Column names are duplicated after normalisation: " + ", ".join(duplicates)
        )

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise DataValidationError("Missing required column(s): " + ", ".join(missing))

    for column, default in DEFAULTS.items():
        if column not in frame.columns:
            frame[column] = default

    for column in TEXT_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
        frame[column] = frame[column].fillna("").astype(str).str.strip()

    if "evaluation_id" not in frame.columns:
        frame["evaluation_id"] = ""
    frame["evaluation_id"] = frame["evaluation_id"].fillna("").astype(str).str.strip()
    if "review_id" not in frame.columns:
        frame["review_id"] = ""
    frame["review_id"] = frame["review_id"].fillna("").astype(str).str.strip()

    for ordinal, index in enumerate(frame.index, start=1):
        if not frame.at[index, "evaluation_id"]:
            frame.at[index, "evaluation_id"] = f"evaluation-{ordinal:05d}"
        if not frame.at[index, "review_id"]:
            frame.at[index, "review_id"] = f"review-{uuid.uuid4().hex[:12]}"

    if frame["review_id"].duplicated().any():
        duplicated = frame.loc[frame["review_id"].duplicated(), "review_id"].head(5)
        raise DataValidationError(
            "review_id values must be unique. Duplicate value(s): "
            + ", ".join(duplicated.astype(str).tolist())
        )

    assigned = frame[frame["reviewer_id"].ne("unassigned")]
    duplicate_assignments = assigned.duplicated(subset=["evaluation_id", "reviewer_id"], keep=False)
    if duplicate_assignments.any():
        raise DataValidationError(
            "Each reviewer may submit only one assessment per evaluation_id. "
            "Use a new evaluation_id for a distinct response."
        )

    for column in RATING_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
        numeric = pd.to_numeric(frame[column], errors="coerce")
        invalid_text = frame[column].notna() & frame[column].astype(str).str.strip().ne("") & numeric.isna()
        if invalid_text.any():
            raise DataValidationError(f"{column} must contain whole-number ratings from 1 to 5.")
        out_of_range = numeric.notna() & (~numeric.between(1, 5) | (numeric % 1 != 0))
        if out_of_range.any():
            raise DataValidationError(f"{column} must contain whole-number ratings from 1 to 5.")
        frame[column] = numeric.astype("Int64")

    standard = [
        "evaluation_id", "review_id", "prompt", "model_response", "model_name",
        "model_version", "task_category", "reference_answer", "required_terms",
        "reviewer_id", *RATING_COLUMNS, "review_notes", "created_at",
    ]
    extra = [column for column in frame.columns if column not in standard]
    return frame[standard + extra].reset_index(drop=True)


def load_reviews_file(
    file_bytes: bytes,
    filename: str,
    max_bytes: int = 10_000_000,
    max_rows: int = 50_000,
) -> pd.DataFrame:
    """Load CSV or JSONL bytes with conservative size and row limits."""
    if not file_bytes:
        raise DataValidationError("The uploaded file is empty.")
    if len(file_bytes) > max_bytes:
        raise DataValidationError(f"The upload exceeds the {max_bytes / 1_000_000:.0f} MB limit.")

    suffix = Path(filename).suffix.lower()
    try:
        if suffix == ".csv":
            data = pd.read_csv(BytesIO(file_bytes), dtype_backend="numpy_nullable")
        elif suffix in {".jsonl", ".ndjson"}:
            data = pd.read_json(BytesIO(file_bytes), lines=True)
        else:
            raise DataValidationError("Unsupported file type. Upload a .csv, .jsonl or .ndjson file.")
    except DataValidationError:
        raise
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise DataValidationError(f"Could not read the uploaded file: {exc}") from exc

    return validate_reviews(data, max_rows=max_rows)


def load_reviews_path(path: str | Path) -> pd.DataFrame:
    """Load a local CSV or JSONL file."""
    file_path = Path(path)
    return load_reviews_file(file_path.read_bytes(), file_path.name)
