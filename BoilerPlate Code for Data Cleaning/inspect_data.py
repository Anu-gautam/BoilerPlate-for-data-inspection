"""Production-grade dataset inspection utilities for pandas DataFrames.

This module provides a reusable, object-oriented data quality inspection flow
for detecting common forms of "data dirt" in raw datasets.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Pattern, Sequence, Tuple

import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_numeric_dtype, is_string_dtype


DEFAULT_MASKED_NULLS: Tuple[str, ...] = (
    "na",
    "n/a",
    "null",
    "none",
    "?",
    "",
)


@dataclass(frozen=True)
class NumericRule:
    """Defines a numeric rule for expected value constraints.

    Attributes:
        column: Target column name.
        must_be_positive: Whether values must be strictly > 0.
        allow_zero: If True and must_be_positive is True, allows 0.
    """

    column: str
    must_be_positive: bool = True
    allow_zero: bool = False


class DatasetInspector:
    """Comprehensive data quality inspector for pandas DataFrames.

    The inspector executes structural, missingness, duplicate, anomaly, text,
    datetime, and numerical consistency checks and returns a unified report.
    """

    def __init__(
        self,
        *,
        id_columns: Optional[Sequence[str]] = None,
        numeric_rules: Optional[Sequence[NumericRule]] = None,
        masked_null_tokens: Optional[Sequence[str]] = None,
        email_columns: Optional[Sequence[str]] = None,
        phone_columns: Optional[Sequence[str]] = None,
        date_columns: Optional[Sequence[str]] = None,
        date_bounds: Optional[Dict[str, Tuple[pd.Timestamp, pd.Timestamp]]] = None,
        zscore_threshold: float = 3.0,
        iqr_multiplier: float = 1.5,
    ) -> None:
        """Initialize inspection settings.

        Args:
            id_columns: Columns expected to behave as unique identifiers.
            numeric_rules: Numeric quality rules for logical checks.
            masked_null_tokens: Tokens to treat as masked null values.
            email_columns: Columns expected to contain emails.
            phone_columns: Columns expected to contain phone numbers.
            date_columns: Columns to inspect as date-like fields.
            date_bounds: Column-specific valid date ranges.
            zscore_threshold: Threshold for absolute z-score outlier flags.
            iqr_multiplier: IQR multiplier used for lower/upper bounds.
        """
        self.id_columns = list(id_columns or [])
        self.numeric_rules = list(numeric_rules or [])
        self.masked_null_tokens = tuple(
            token.strip().lower()
            for token in (masked_null_tokens or DEFAULT_MASKED_NULLS)
        )
        self.email_columns = list(email_columns or [])
        self.phone_columns = list(phone_columns or [])
        self.date_columns = list(date_columns or [])
        self.date_bounds = date_bounds or {}
        self.zscore_threshold = zscore_threshold
        self.iqr_multiplier = iqr_multiplier

        self._email_pattern: Pattern[str] = re.compile(
            r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"
        )
        self._phone_pattern: Pattern[str] = re.compile(r"^\+?[0-9][0-9\-\s()]{6,}$")

    def run_full_inspection(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Run all data quality checks and return a structured report.

        Args:
            df: Input DataFrame to inspect.

        Returns:
            Dictionary containing section-wise quality check outputs.

        Raises:
            TypeError: If df is not a pandas DataFrame.
            ValueError: If df is empty.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")
        if df.empty:
            raise ValueError("Input DataFrame is empty. Cannot run inspection.")

        report: Dict[str, Any] = {
            "dataset_summary": self._dataset_summary(df),
            "structural_metadata": self._check_structural_metadata(df),
            "missing_and_nulls": self._check_missing_and_masked_nulls(df),
            "duplicates": self._check_duplicates(df),
            "outliers_anomalies": self._check_outliers(df),
            "text_string_dirt": self._check_text_dirt(df),
            "datetime_inconsistencies": self._check_datetime_issues(df),
            "numerical_logical_inconsistencies": self._check_numeric_logic(df),
            "errors": [],
        }
        return report

    @staticmethod
    def _dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
        """Generate high-level metadata summary."""
        return {
            "n_rows": int(df.shape[0]),
            "n_columns": int(df.shape[1]),
            "columns": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "memory_usage_bytes": int(df.memory_usage(deep=True).sum()),
        }

    def _check_structural_metadata(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Inspect column naming issues and mixed-type anomalies."""
        results: Dict[str, Any] = {
            "column_name_issues": [],
            "mixed_type_columns": [],
        }
        try:
            for col in df.columns:
                issues: List[str] = []
                col_str = str(col)
                if " " in col_str:
                    issues.append("contains spaces")
                if not re.match(r"^[A-Za-z0-9_]+$", col_str):
                    issues.append("contains special characters")
                if col_str.lower() != col_str and col_str.upper() != col_str:
                    issues.append("mixed casing")
                if issues:
                    results["column_name_issues"].append(
                        {"column": col_str, "issues": issues}
                    )

                non_null = df[col].dropna()
                inferred_types = non_null.map(type).value_counts()
                if len(inferred_types) > 1:
                    results["mixed_type_columns"].append(
                        {
                            "column": col_str,
                            "types": {
                                t.__name__: int(c) for t, c in inferred_types.items()
                            },
                        }
                    )
        except Exception as exc:
            results["error"] = f"structural metadata check failed: {exc}"
        return results

    def _check_missing_and_masked_nulls(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Inspect null and masked null values per column."""
        results: Dict[str, Any] = {}
        try:
            null_count = df.isna().sum()
            null_pct = (df.isna().mean() * 100).round(2)

            masked_map: Dict[str, int] = {}
            for col in df.columns:
                series = df[col]
                if is_string_dtype(series) or series.dtype == "object":
                    normalized = (
                        series.astype("string")
                        .fillna(pd.NA)
                        .str.strip()
                        .str.lower()
                    )
                    masked_map[col] = int(normalized.isin(self.masked_null_tokens).sum())
                else:
                    masked_map[col] = 0

            results["null_counts"] = null_count.astype(int).to_dict()
            results["null_percentages"] = null_pct.to_dict()
            results["masked_null_counts"] = masked_map
        except Exception as exc:
            results["error"] = f"missing/null check failed: {exc}"
        return results

    def _check_duplicates(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Inspect duplicate rows, key duplicates, and duplicate columns."""
        results: Dict[str, Any] = {}
        try:
            full_dup_mask = df.duplicated(keep=False)
            results["full_row_duplicate_count"] = int(full_dup_mask.sum())
            results["full_row_duplicate_indices"] = (
                df.index[full_dup_mask].tolist()[:1000]
            )

            key_dups: Dict[str, Any] = {}
            for col in self.id_columns:
                if col not in df.columns:
                    key_dups[col] = {"error": "column not found"}
                    continue
                dup_mask = df[col].duplicated(keep=False) & df[col].notna()
                key_dups[col] = {
                    "duplicate_count": int(dup_mask.sum()),
                    "duplicate_values_sample": (
                        df.loc[dup_mask, col].astype("string").head(20).tolist()
                    ),
                }
            results["id_duplicate_summary"] = key_dups

            duplicate_columns = self._find_duplicate_columns(df)
            results["duplicate_columns"] = duplicate_columns
        except Exception as exc:
            results["error"] = f"duplicate check failed: {exc}"
        return results

    @staticmethod
    def _find_duplicate_columns(df: pd.DataFrame) -> List[Tuple[str, str]]:
        """Identify exact duplicate columns by content."""
        duplicate_pairs: List[Tuple[str, str]] = []
        columns = list(df.columns)
        for i, col_a in enumerate(columns):
            for col_b in columns[i + 1 :]:
                try:
                    if df[col_a].equals(df[col_b]):
                        duplicate_pairs.append((str(col_a), str(col_b)))
                except Exception:
                    continue
        return duplicate_pairs

    def _check_outliers(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Inspect numeric outliers via IQR and Z-score."""
        results: Dict[str, Any] = {"by_column": {}}
        try:
            numeric_cols = [c for c in df.columns if is_numeric_dtype(df[c])]
            for col in numeric_cols:
                series = pd.to_numeric(df[col], errors="coerce")
                clean = series.dropna()
                if clean.empty:
                    continue

                q1 = clean.quantile(0.25)
                q3 = clean.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - (self.iqr_multiplier * iqr)
                upper = q3 + (self.iqr_multiplier * iqr)
                iqr_mask = (series < lower) | (series > upper)

                std = clean.std(ddof=0)
                if std == 0:
                    z_mask = pd.Series(False, index=series.index)
                else:
                    z_scores = (series - clean.mean()) / std
                    z_mask = z_scores.abs() > self.zscore_threshold

                results["by_column"][col] = {
                    "iqr": {
                        "lower_bound": float(lower),
                        "upper_bound": float(upper),
                        "outlier_count": int(iqr_mask.fillna(False).sum()),
                        "indices_sample": series.index[iqr_mask.fillna(False)]
                        .tolist()[:50],
                    },
                    "zscore": {
                        "threshold": float(self.zscore_threshold),
                        "outlier_count": int(z_mask.fillna(False).sum()),
                        "indices_sample": series.index[z_mask.fillna(False)]
                        .tolist()[:50],
                    },
                }
        except Exception as exc:
            results["error"] = f"outlier check failed: {exc}"
        return results

    def _check_text_dirt(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Inspect text-specific data dirt patterns."""
        results: Dict[str, Any] = {
            "whitespace_issues": {},
            "hidden_character_issues": {},
            "inconsistent_casing": {},
            "regex_validation": {},
        }
        try:
            object_cols = [
                col for col in df.columns if is_string_dtype(df[col]) or df[col].dtype == "object"
            ]
            for col in object_cols:
                s = df[col].astype("string")
                stripped = s.str.strip()
                whitespace_mask = s.notna() & (s != stripped)
                results["whitespace_issues"][col] = {
                    "count": int(whitespace_mask.sum()),
                    "indices_sample": s.index[whitespace_mask].tolist()[:50],
                }

                hidden_mask = s.notna() & s.apply(self._has_hidden_character)
                results["hidden_character_issues"][col] = {
                    "count": int(hidden_mask.sum()),
                    "indices_sample": s.index[hidden_mask].tolist()[:50],
                }

                lower_unique = stripped.dropna().str.lower().nunique(dropna=True)
                raw_unique = stripped.dropna().nunique(dropna=True)
                results["inconsistent_casing"][col] = {
                    "possible_case_inconsistency": bool(raw_unique > lower_unique),
                    "raw_unique_count": int(raw_unique),
                    "casefold_unique_count": int(lower_unique),
                }

            for col in self.email_columns:
                results["regex_validation"][col] = self._validate_by_regex(
                    df=df, column=col, pattern=self._email_pattern, label="email"
                )
            for col in self.phone_columns:
                results["regex_validation"][col] = self._validate_by_regex(
                    df=df, column=col, pattern=self._phone_pattern, label="phone"
                )
        except Exception as exc:
            results["error"] = f"text dirt check failed: {exc}"
        return results

    @staticmethod
    def _has_hidden_character(value: Any) -> bool:
        """Return True if value has control/format invisible characters."""
        if pd.isna(value):
            return False
        text = str(value)
        for ch in text:
            cat = unicodedata.category(ch)
            if cat in {"Cc", "Cf"}:
                return True
        return False

    def _validate_by_regex(
        self, *, df: pd.DataFrame, column: str, pattern: Pattern[str], label: str
    ) -> Dict[str, Any]:
        """Validate column values against a regex pattern."""
        if column not in df.columns:
            return {"error": f"{label} column not found"}
        try:
            s = df[column].astype("string").str.strip()
            non_null = s.notna() & (s != "")
            invalid_mask = non_null & ~s.str.match(pattern, na=False)
            return {
                "invalid_count": int(invalid_mask.sum()),
                "invalid_indices_sample": s.index[invalid_mask].tolist()[:50],
                "invalid_values_sample": s[invalid_mask].head(20).tolist(),
            }
        except Exception as exc:
            return {"error": f"{label} validation failed: {exc}"}

    def _check_datetime_issues(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Inspect date/time parsing quality and bounds."""
        results: Dict[str, Any] = {"by_column": {}}
        try:
            candidate_cols = set(self.date_columns)
            for col in df.columns:
                if is_datetime64_any_dtype(df[col]):
                    candidate_cols.add(col)

            for col in candidate_cols:
                if col not in df.columns:
                    results["by_column"][col] = {"error": "column not found"}
                    continue

                series = df[col]
                col_result: Dict[str, Any] = {}
                if is_datetime64_any_dtype(series):
                    parsed = series
                else:
                    s = series.astype("string")
                    parsed = pd.to_datetime(s, errors="coerce", infer_datetime_format=True)
                    unparsed_mask = s.notna() & parsed.isna()
                    unparsed_count = int(unparsed_mask.sum())
                    col_result["unparsed_string_dates_count"] = unparsed_count
                    col_result["unparsed_indices_sample"] = (
                        s.index[unparsed_mask].tolist()[:50]
                    )

                    format_signatures = (
                        s.dropna()
                        .str.strip()
                        .str.replace(r"[0-9]", "D", regex=True)
                        .str.replace(r"[A-Za-z]", "A", regex=True)
                        .value_counts()
                    )
                    col_result["possible_mixed_format"] = bool(len(format_signatures) > 1)
                    col_result["format_signatures_top"] = (
                        format_signatures.head(5).to_dict()
                    )

                if col in self.date_bounds:
                    min_dt, max_dt = self.date_bounds[col]
                    oob_mask = parsed.notna() & ((parsed < min_dt) | (parsed > max_dt))
                    col_result["out_of_bounds_count"] = int(oob_mask.sum())
                    col_result["out_of_bounds_indices_sample"] = (
                        parsed.index[oob_mask].tolist()[:50]
                    )
                    col_result["bounds"] = {
                        "min": str(min_dt),
                        "max": str(max_dt),
                    }
                else:
                    col_result["out_of_bounds_count"] = 0
                    col_result["out_of_bounds_indices_sample"] = []

                results["by_column"][col] = col_result
        except Exception as exc:
            results["error"] = f"datetime check failed: {exc}"
        return results

    def _check_numeric_logic(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Inspect logical inconsistencies in numeric columns."""
        results: Dict[str, Any] = {
            "negative_in_positive_only_columns": {},
            "zero_variance_columns": [],
        }
        try:
            for rule in self.numeric_rules:
                if rule.column not in df.columns:
                    results["negative_in_positive_only_columns"][rule.column] = {
                        "error": "column not found"
                    }
                    continue
                series = pd.to_numeric(df[rule.column], errors="coerce")
                if not rule.must_be_positive:
                    continue
                if rule.allow_zero:
                    invalid_mask = series < 0
                else:
                    invalid_mask = series <= 0
                invalid_mask = invalid_mask.fillna(False)
                results["negative_in_positive_only_columns"][rule.column] = {
                    "invalid_count": int(invalid_mask.sum()),
                    "indices_sample": series.index[invalid_mask].tolist()[:50],
                }

            numeric_cols = [c for c in df.columns if is_numeric_dtype(df[c])]
            zero_var_cols = [c for c in numeric_cols if df[c].nunique(dropna=False) <= 1]
            results["zero_variance_columns"] = zero_var_cols
        except Exception as exc:
            results["error"] = f"numeric logic check failed: {exc}"
        return results

    @staticmethod
    def print_report(report: Dict[str, Any]) -> None:
        """Print a scannable, section-based inspection report."""
        divider = "=" * 88
        section_divider = "-" * 88

        print(divider)
        print("DATA QUALITY INSPECTION REPORT")
        print(divider)

        for section, content in report.items():
            print(f"\n{section_divider}")
            print(section.upper())
            print(section_divider)
            if isinstance(content, dict):
                for key, value in content.items():
                    print(f"{key}: {value}")
            else:
                print(content)

        print(f"\n{divider}")
        print("END OF REPORT")
        print(divider)


def run_full_inspection(
    df: pd.DataFrame,
    *,
    id_columns: Optional[Sequence[str]] = None,
    numeric_rules: Optional[Sequence[NumericRule]] = None,
    masked_null_tokens: Optional[Sequence[str]] = None,
    email_columns: Optional[Sequence[str]] = None,
    phone_columns: Optional[Sequence[str]] = None,
    date_columns: Optional[Sequence[str]] = None,
    date_bounds: Optional[Dict[str, Tuple[pd.Timestamp, pd.Timestamp]]] = None,
    zscore_threshold: float = 3.0,
    iqr_multiplier: float = 1.5,
    print_output: bool = True,
) -> Dict[str, Any]:
    """Master function that executes all data quality checks.

    Args:
        df: Input pandas DataFrame.
        id_columns: Columns expected to be unique identifiers.
        numeric_rules: Column-level numeric rule definitions.
        masked_null_tokens: Tokens treated as masked nulls.
        email_columns: Columns expected to contain emails.
        phone_columns: Columns expected to contain phone numbers.
        date_columns: Columns to parse as dates.
        date_bounds: Per-column datetime bounds.
        zscore_threshold: Absolute z-score threshold for outliers.
        iqr_multiplier: IQR multiplier for outlier bounds.
        print_output: Whether to print formatted report.

    Returns:
        A nested dictionary containing complete inspection results.
    """
    inspector = DatasetInspector(
        id_columns=id_columns,
        numeric_rules=numeric_rules,
        masked_null_tokens=masked_null_tokens,
        email_columns=email_columns,
        phone_columns=phone_columns,
        date_columns=date_columns,
        date_bounds=date_bounds,
        zscore_threshold=zscore_threshold,
        iqr_multiplier=iqr_multiplier,
    )
    report = inspector.run_full_inspection(df)
    if print_output:
        inspector.print_report(report)
    return report


__all__ = ["NumericRule", "DatasetInspector", "run_full_inspection"]
