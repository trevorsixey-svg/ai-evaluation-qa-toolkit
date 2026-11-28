"""Safe exports for evaluation records and summary reports."""

from __future__ import annotations

import json
import re

import pandas as pd

from src.reporting import build_summary

FORMULA_PREFIX = re.compile(r"^\s*[=+@\-\t\r]")


def protect_spreadsheet_formulas(frame: pd.DataFrame) -> pd.DataFrame:
    """Prefix risky text cells so spreadsheet programs do not execute formulas."""
    safe = frame.copy()
    for column in safe.columns:
        if pd.api.types.is_object_dtype(safe[column]) or pd.api.types.is_string_dtype(safe[column]):
            safe[column] = safe[column].map(
                lambda value: "'" + value if isinstance(value, str) and FORMULA_PREFIX.match(value) else value
            )
    return safe


def csv_bytes(frame: pd.DataFrame) -> bytes:
    """Return UTF-8 CSV bytes with spreadsheet formula protection."""
    return protect_spreadsheet_formulas(frame).to_csv(index=False).encode("utf-8-sig")


def summary_json_bytes(evaluated: pd.DataFrame) -> bytes:
    """Return a formatted UTF-8 JSON summary."""
    return json.dumps(build_summary(evaluated), indent=2, ensure_ascii=False).encode("utf-8")
