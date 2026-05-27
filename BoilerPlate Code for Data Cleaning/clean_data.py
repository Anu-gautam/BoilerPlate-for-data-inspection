"""Production-grade dataset cleaning blueprint for pandas DataFrames.

This module provides a modular, parameterized `DatasetCleaner` class where each
method performs a single cleaning concern on a DataFrame copy and returns the
cleaned DataFrame to avoid side effects.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_string_dtype


NumericImputeStrategy = Literal["mean", "median", "mode", "ffill"]
OutlierStrategy = Literal["clip", "nan", "median"]
TextCaseStrategy = Literal["lower", "upper", "title", "none"]
NegativeFixStrategy = Literal["abs", "nan", "zero"]


class DatasetCleaner:
    """Comprehensive and reusable data cleaning utility class."""

    def __init__(self, verbose: bool = True) -> None:
        """Initialize cleaner.

        Args:
            verbose: Whether to print operation summaries for each cleaning step.
        """
        self.verbose = verbose

    def _log(self, message: str) -> None:
        """Print logs when verbose mode is enabled."""
        if self.verbose:
            print(message)

    @staticmethod
    def _copy_df(df: pd.DataFrame) -> pd.DataFrame:
        """Return a deep copy of input DataFrame after type validation."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")
        return df.copy(deep=True)

    def standardize_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names to snake_case and ASCII-safe identifiers."""
        cleaned = self._copy_df(df)
        original_columns = list(cleaned.columns)
        new_columns: List[str] = []

        for col in cleaned.columns:
            col_name = str(col).strip()
            col_name = unicodedata.normalize("NFKD", col_name).encode(
                "ascii", "ignore"
            ).decode("ascii")
            col_name = re.sub(r"[^A-Za-z0-9]+", "_", col_name)
            col_name = re.sub(r"_+", "_", col_name).strip("_").lower()
            if not col_name:
                col_name = "col"
            new_columns.append(col_name)

        deduped_columns: List[str] = []
        seen: Dict[str, int] = {}
        for col in new_columns:
            if col not in seen:
                seen[col] = 0
                deduped_columns.append(col)
            else:
                seen[col] += 1
                deduped_columns.append(f"{col}_{seen[col]}")

        cleaned.columns = deduped_columns
        renamed_count = sum(
            int(old != new) for old, new in zip(original_columns, deduped_columns)
        )
        self._log(f"[standardize_column_names] Renamed {renamed_count} columns.")
        return cleaned

    def cast_dtypes(
        self, df: pd.DataFrame, dtype_map: Mapping[str, str], errors: str = "raise"
    ) -> pd.DataFrame:
        """Cast columns to explicit data types.

        Args:
            df: Input DataFrame.
            dtype_map: Mapping of column -> dtype string.
            errors: Casting behavior, one of {'raise', 'ignore'}.
        """
        cleaned = self._copy_df(df)
        if errors not in {"raise", "ignore"}:
            raise ValueError("errors must be either 'raise' or 'ignore'.")

        success_count = 0
        for col, dtype in dtype_map.items():
            if col not in cleaned.columns:
                self._log(f"[cast_dtypes] Skipped missing column: {col}")
                continue
            try:
                cleaned[col] = cleaned[col].astype(dtype)
                success_count += 1
            except Exception as exc:
                if errors == "raise":
                    raise TypeError(f"Failed casting '{col}' to '{dtype}': {exc}") from exc
                self._log(f"[cast_dtypes] Failed casting '{col}' to '{dtype}': {exc}")
        self._log(f"[cast_dtypes] Successfully cast {success_count} columns.")
        return cleaned

    def drop_missing_by_threshold(
        self,
        df: pd.DataFrame,
        *,
        axis: Literal[0, 1] = 0,
        threshold_ratio: float = 0.5,
    ) -> pd.DataFrame:
        """Drop rows or columns if non-null ratio falls below threshold ratio."""
        if not 0.0 <= threshold_ratio <= 1.0:
            raise ValueError("threshold_ratio must be between 0 and 1.")
        cleaned = self._copy_df(df)

        if axis == 0:
            min_non_null = int(np.ceil(cleaned.shape[1] * threshold_ratio))
            before = cleaned.shape[0]
            cleaned = cleaned.dropna(axis=0, thresh=min_non_null)
            dropped = before - cleaned.shape[0]
            self._log(
                f"[drop_missing_by_threshold] Dropped {dropped} rows "
                f"(threshold_ratio={threshold_ratio})."
            )
        else:
            min_non_null = int(np.ceil(cleaned.shape[0] * threshold_ratio))
            before = cleaned.shape[1]
            cleaned = cleaned.dropna(axis=1, thresh=min_non_null)
            dropped = before - cleaned.shape[1]
            self._log(
                f"[drop_missing_by_threshold] Dropped {dropped} columns "
                f"(threshold_ratio={threshold_ratio})."
            )
        return cleaned

    def impute_numeric(
        self,
        df: pd.DataFrame,
        *,
        columns: Optional[Sequence[str]] = None,
        strategy: NumericImputeStrategy = "median",
    ) -> pd.DataFrame:
        """Impute missing values in numeric columns with selected strategy."""
        cleaned = self._copy_df(df)
        target_columns = (
            list(columns)
            if columns is not None
            else [c for c in cleaned.columns if is_numeric_dtype(cleaned[c])]
        )
        if strategy not in {"mean", "median", "mode", "ffill"}:
            raise ValueError("strategy must be one of: mean, median, mode, ffill.")

        total_imputed = 0
        for col in target_columns:
            if col not in cleaned.columns:
                self._log(f"[impute_numeric] Skipped missing column: {col}")
                continue
            if not is_numeric_dtype(cleaned[col]):
                self._log(f"[impute_numeric] Skipped non-numeric column: {col}")
                continue

            before_null = int(cleaned[col].isna().sum())
            if before_null == 0:
                continue

            if strategy == "mean":
                fill_value = cleaned[col].mean()
                cleaned[col] = cleaned[col].fillna(fill_value)
            elif strategy == "median":
                fill_value = cleaned[col].median()
                cleaned[col] = cleaned[col].fillna(fill_value)
            elif strategy == "mode":
                mode_values = cleaned[col].mode(dropna=True)
                if mode_values.empty:
                    self._log(f"[impute_numeric] Mode unavailable for column: {col}")
                    continue
                cleaned[col] = cleaned[col].fillna(mode_values.iloc[0])
            else:
                cleaned[col] = cleaned[col].ffill()

            after_null = int(cleaned[col].isna().sum())
            total_imputed += before_null - after_null
        self._log(
            f"[impute_numeric] Imputed {total_imputed} values using strategy='{strategy}'."
        )
        return cleaned

    def fill_categorical_unknown(
        self, df: pd.DataFrame, columns: Optional[Sequence[str]] = None
    ) -> pd.DataFrame:
        """Fill missing values in categorical/text columns with 'Unknown'."""
        cleaned = self._copy_df(df)
        target_columns = (
            list(columns)
            if columns is not None
            else [
                c
                for c in cleaned.columns
                if is_string_dtype(cleaned[c]) or cleaned[c].dtype == "object"
            ]
        )
        filled = 0
        for col in target_columns:
            if col not in cleaned.columns:
                self._log(f"[fill_categorical_unknown] Skipped missing column: {col}")
                continue
            before = int(cleaned[col].isna().sum())
            cleaned[col] = cleaned[col].fillna("Unknown")
            after = int(cleaned[col].isna().sum())
            filled += before - after
        self._log(f"[fill_categorical_unknown] Filled {filled} categorical null values.")
        return cleaned

    def remove_duplicate_rows(self, df: pd.DataFrame, keep: str = "first") -> pd.DataFrame:
        """Remove exact duplicate rows based on full-row comparison."""
        cleaned = self._copy_df(df)
        before = cleaned.shape[0]
        cleaned = cleaned.drop_duplicates(keep=keep)
        dropped = before - cleaned.shape[0]
        self._log(f"[remove_duplicate_rows] Dropped {dropped} duplicate rows.")
        return cleaned

    def remove_duplicate_ids(
        self, df: pd.DataFrame, id_column: str, keep: Literal["first", "last"] = "first"
    ) -> pd.DataFrame:
        """Deduplicate rows based on unique identifier column."""
        cleaned = self._copy_df(df)
        if id_column not in cleaned.columns:
            raise KeyError(f"ID column '{id_column}' not found in DataFrame.")

        before = cleaned.shape[0]
        cleaned = cleaned.drop_duplicates(subset=[id_column], keep=keep)
        dropped = before - cleaned.shape[0]
        self._log(
            f"[remove_duplicate_ids] Dropped {dropped} rows using id='{id_column}', keep='{keep}'."
        )
        return cleaned

    def handle_outliers_iqr(
        self,
        df: pd.DataFrame,
        *,
        columns: Optional[Sequence[str]] = None,
        multiplier: float = 1.5,
        strategy: OutlierStrategy = "clip",
    ) -> pd.DataFrame:
        """Handle numeric outliers using IQR with configurable replacement strategy."""
        if multiplier <= 0:
            raise ValueError("multiplier must be positive.")
        if strategy not in {"clip", "nan", "median"}:
            raise ValueError("strategy must be one of: clip, nan, median.")

        cleaned = self._copy_df(df)
        target_columns = (
            list(columns)
            if columns is not None
            else [c for c in cleaned.columns if is_numeric_dtype(cleaned[c])]
        )
        total_touched = 0

        for col in target_columns:
            if col not in cleaned.columns:
                self._log(f"[handle_outliers_iqr] Skipped missing column: {col}")
                continue
            if not is_numeric_dtype(cleaned[col]):
                self._log(f"[handle_outliers_iqr] Skipped non-numeric column: {col}")
                continue

            s = pd.to_numeric(cleaned[col], errors="coerce")
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            if pd.isna(iqr) or iqr == 0:
                continue
            lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr
            mask = (s < lower) | (s > upper)
            touched = int(mask.sum())
            if touched == 0:
                continue

            if strategy == "clip":
                cleaned[col] = s.clip(lower=lower, upper=upper)
            elif strategy == "nan":
                cleaned.loc[mask, col] = np.nan
            else:
                median_value = s.median()
                cleaned.loc[mask, col] = median_value
            total_touched += touched

        self._log(
            f"[handle_outliers_iqr] Processed {total_touched} outlier values "
            f"(strategy='{strategy}', multiplier={multiplier})."
        )
        return cleaned

    def standardize_text(
        self,
        df: pd.DataFrame,
        *,
        columns: Optional[Sequence[str]] = None,
        case_strategy: TextCaseStrategy = "lower",
        strip_whitespace: bool = True,
        remove_non_ascii: bool = True,
    ) -> pd.DataFrame:
        """Standardize textual columns by casing and character normalization."""
        cleaned = self._copy_df(df)
        target_columns = (
            list(columns)
            if columns is not None
            else [
                c
                for c in cleaned.columns
                if is_string_dtype(cleaned[c]) or cleaned[c].dtype == "object"
            ]
        )
        touched_columns = 0
        for col in target_columns:
            if col not in cleaned.columns:
                self._log(f"[standardize_text] Skipped missing column: {col}")
                continue
            s = cleaned[col].astype("string")

            if strip_whitespace:
                s = s.str.strip()
            if remove_non_ascii:
                s = s.str.normalize("NFKD").str.encode("ascii", "ignore").str.decode("ascii")

            if case_strategy == "lower":
                s = s.str.lower()
            elif case_strategy == "upper":
                s = s.str.upper()
            elif case_strategy == "title":
                s = s.str.title()
            elif case_strategy != "none":
                raise ValueError("case_strategy must be one of: lower, upper, title, none.")

            cleaned[col] = s
            touched_columns += 1

        self._log(f"[standardize_text] Standardized {touched_columns} text columns.")
        return cleaned

    def regex_replace_text(
        self,
        df: pd.DataFrame,
        *,
        column_patterns: Mapping[str, Sequence[Tuple[str, str]]],
    ) -> pd.DataFrame:
        """Apply ordered regex replacements to specified text columns."""
        cleaned = self._copy_df(df)
        total_replacements = 0
        for col, replacements in column_patterns.items():
            if col not in cleaned.columns:
                self._log(f"[regex_replace_text] Skipped missing column: {col}")
                continue
            s = cleaned[col].astype("string")
            for pattern, replacement in replacements:
                before = s.copy()
                s = s.str.replace(pattern, replacement, regex=True)
                changed = int((before != s).fillna(False).sum())
                total_replacements += changed
            cleaned[col] = s
        self._log(f"[regex_replace_text] Applied {total_replacements} regex replacements.")
        return cleaned

    def normalize_datetime(
        self,
        df: pd.DataFrame,
        *,
        columns: Sequence[str],
        utc: bool = True,
        dayfirst: bool = False,
    ) -> pd.DataFrame:
        """Convert date-like strings to a unified datetime64 format with coercion."""
        cleaned = self._copy_df(df)
        parsed_total = 0
        nat_total = 0
        for col in columns:
            if col not in cleaned.columns:
                self._log(f"[normalize_datetime] Skipped missing column: {col}")
                continue
            parsed = pd.to_datetime(
                cleaned[col], errors="coerce", utc=utc, dayfirst=dayfirst
            )
            parsed_total += int(parsed.notna().sum())
            nat_total += int(parsed.isna().sum())
            cleaned[col] = parsed
        self._log(
            f"[normalize_datetime] Parsed {parsed_total} datetime values; "
            f"coerced {nat_total} values to NaT."
        )
        return cleaned

    def drop_zero_variance_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop columns containing a single distinct value (including NaN-only)."""
        cleaned = self._copy_df(df)
        zero_var_cols = [c for c in cleaned.columns if cleaned[c].nunique(dropna=False) <= 1]
        cleaned = cleaned.drop(columns=zero_var_cols)
        self._log(f"[drop_zero_variance_columns] Dropped {len(zero_var_cols)} constant columns.")
        return cleaned

    def fix_negative_values(
        self,
        df: pd.DataFrame,
        *,
        columns: Sequence[str],
        strategy: NegativeFixStrategy = "abs",
    ) -> pd.DataFrame:
        """Fix negative values in strictly non-negative business columns."""
        if strategy not in {"abs", "nan", "zero"}:
            raise ValueError("strategy must be one of: abs, nan, zero.")
        cleaned = self._copy_df(df)
        total_fixed = 0

        for col in columns:
            if col not in cleaned.columns:
                self._log(f"[fix_negative_values] Skipped missing column: {col}")
                continue
            if not is_numeric_dtype(cleaned[col]):
                raise TypeError(f"Column '{col}' must be numeric for negative value fixes.")

            mask = cleaned[col] < 0
            fixed = int(mask.sum())
            if fixed == 0:
                continue

            if strategy == "abs":
                cleaned.loc[mask, col] = cleaned.loc[mask, col].abs()
            elif strategy == "nan":
                cleaned.loc[mask, col] = np.nan
            else:
                cleaned.loc[mask, col] = 0
            total_fixed += fixed

        self._log(f"[fix_negative_values] Fixed {total_fixed} negative values (strategy='{strategy}').")
        return cleaned

    def run_pipeline(
        self,
        df: pd.DataFrame,
        *,
        enable: Mapping[str, bool],
        config: Optional[Mapping[str, Any]] = None,
    ) -> pd.DataFrame:
        """Run toggled cleaning steps using a centralized pipeline controller.

        Args:
            df: Input DataFrame.
            enable: Mapping of step names to booleans.
            config: Optional parameter mapping per step.

        Returns:
            Cleaned DataFrame after enabled steps are applied in sequence.
        """
        cleaned = self._copy_df(df)
        cfg: Dict[str, Any] = dict(config or {})

        if enable.get("standardize_column_names", False):
            cleaned = self.standardize_column_names(cleaned)
        if enable.get("cast_dtypes", False):
            cleaned = self.cast_dtypes(cleaned, **cfg.get("cast_dtypes", {}))
        if enable.get("drop_missing_by_threshold", False):
            cleaned = self.drop_missing_by_threshold(
                cleaned, **cfg.get("drop_missing_by_threshold", {})
            )
        if enable.get("impute_numeric", False):
            cleaned = self.impute_numeric(cleaned, **cfg.get("impute_numeric", {}))
        if enable.get("fill_categorical_unknown", False):
            cleaned = self.fill_categorical_unknown(
                cleaned, **cfg.get("fill_categorical_unknown", {})
            )
        if enable.get("remove_duplicate_rows", False):
            cleaned = self.remove_duplicate_rows(
                cleaned, **cfg.get("remove_duplicate_rows", {})
            )
        if enable.get("remove_duplicate_ids", False):
            cleaned = self.remove_duplicate_ids(
                cleaned, **cfg.get("remove_duplicate_ids", {})
            )
        if enable.get("handle_outliers_iqr", False):
            cleaned = self.handle_outliers_iqr(
                cleaned, **cfg.get("handle_outliers_iqr", {})
            )
        if enable.get("standardize_text", False):
            cleaned = self.standardize_text(cleaned, **cfg.get("standardize_text", {}))
        if enable.get("regex_replace_text", False):
            cleaned = self.regex_replace_text(cleaned, **cfg.get("regex_replace_text", {}))
        if enable.get("normalize_datetime", False):
            cleaned = self.normalize_datetime(cleaned, **cfg.get("normalize_datetime", {}))
        if enable.get("drop_zero_variance_columns", False):
            cleaned = self.drop_zero_variance_columns(cleaned)
        if enable.get("fix_negative_values", False):
            cleaned = self.fix_negative_values(cleaned, **cfg.get("fix_negative_values", {}))

        self._log("[run_pipeline] Pipeline execution completed.")
        return cleaned


def build_mock_dirty_dataframe() -> pd.DataFrame:
    """Create a mock dirty dataset to demonstrate cleaning workflow."""
    return pd.DataFrame(
        {
            " Customer ID ": [1, 2, 2, 3, 4],
            "Name*": [" Alice ", "BOB", "BOB", "charlie  ", None],
            "email address": [
                "alice@example.com",
                "bob at example.com",
                "bob@example.com",
                "CHARLIE@Example.Com ",
                None,
            ],
            "phone": ["+1 202-555-0101", "???", "+1 202-555-0102", None, "+1(202)5550103"],
            "age": [25, -30, -30, np.nan, 40],
            "price": [100.0, 200000.0, 200000.0, 150.0, np.nan],
            "signup date": ["2024-01-10", "10/02/2024", "invalid", "2024-03-05Z", None],
            "constant_col": ["x", "x", "x", "x", "x"],
        }
    )


if __name__ == "__main__":
    cleaner = DatasetCleaner(verbose=True)
    dirty_df = build_mock_dirty_dataframe()

    print("Raw input:")
    print(dirty_df)
    print("\n" + "=" * 80 + "\n")

    pipeline_enable = {
        "standardize_column_names": True,
        "drop_missing_by_threshold": False,
        "impute_numeric": True,
        "fill_categorical_unknown": True,
        "remove_duplicate_rows": True,
        "remove_duplicate_ids": True,
        "handle_outliers_iqr": True,
        "standardize_text": True,
        "regex_replace_text": True,
        "normalize_datetime": True,
        "drop_zero_variance_columns": True,
        "fix_negative_values": True,
    }

    pipeline_config = {
        "impute_numeric": {"strategy": "median"},
        "remove_duplicate_ids": {"id_column": "customer_id", "keep": "first"},
        "handle_outliers_iqr": {"columns": ["price"], "multiplier": 1.5, "strategy": "clip"},
        "standardize_text": {
            "columns": ["name", "email_address", "phone"],
            "case_strategy": "lower",
            "strip_whitespace": True,
            "remove_non_ascii": True,
        },
        "regex_replace_text": {
            "column_patterns": {
                "email_address": [(r"\s+", ""), (r"\bat\b", "@")],
                "phone": [(r"[^0-9+]+", "")],
            }
        },
        "normalize_datetime": {"columns": ["signup_date"], "utc": True},
        "fix_negative_values": {"columns": ["age"], "strategy": "abs"},
    }

    cleaned_df = cleaner.run_pipeline(
        dirty_df,
        enable=pipeline_enable,
        config=pipeline_config,
    )

    print("\nCleaned output:")
    print(cleaned_df)
