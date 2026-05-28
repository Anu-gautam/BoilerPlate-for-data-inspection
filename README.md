# BoilerPlate for Data Inspection & Cleaning

This repository provides two reusable Python modules for **data quality inspection** and **data cleaning** using pandas DataFrames.

## Repository structure

```text
BoilerPlate-for-data-inspection/
└── BoilerPlate Code for Data Cleaning/
    ├── inspect_data.py
    └── clean_data.py
```

## What each file does

### 1) `inspect_data.py` — Data quality inspection

This module identifies common data-quality problems and returns a structured report.

#### Main components
- `NumericRule` (dataclass): defines numeric validation expectations per column.
- `DatasetInspector` (class): runs section-wise checks.
- `run_full_inspection(...)` (function): convenience wrapper to run all checks.

#### Checks included
- Dataset summary (shape, columns, dtypes, memory)
- Structural metadata issues (column naming problems, mixed types)
- Missing values + masked null tokens (`na`, `n/a`, `null`, etc.)
- Duplicates (full-row, ID-based duplicates, duplicate columns)
- Outliers (IQR and Z-score methods)
- Text dirt checks (whitespace, hidden characters, casing inconsistency)
- Regex validation for email/phone columns
- Datetime parsing issues and optional date-bound checks
- Numeric logical checks (positive-only rule validation, zero-variance numeric columns)

#### Typical usage
1. Configure the inspector (`id_columns`, `numeric_rules`, `email_columns`, `date_columns`, etc.).
2. Call `run_full_inspection(df, ...)`.
3. Use returned dictionary (or `print_output=True`) for diagnostics/reporting.

---

### 2) `clean_data.py` — Data cleaning pipeline

This module provides a modular cleaning class where each method handles one cleaning concern and returns a cleaned DataFrame copy.

#### Main components
- `DatasetCleaner` (class): collection of reusable cleaning methods.
- `build_mock_dirty_dataframe()` (function): sample dirty dataset for demonstration.
- `run_pipeline(...)` (method): toggleable pipeline executor that applies selected steps in order.

#### Cleaning operations included
- `standardize_column_names`: snake_case + ASCII-safe + duplicate-safe names
- `cast_dtypes`: explicit type casting using a column-to-dtype map
- `drop_missing_by_threshold`: row/column drop based on non-null ratio
- `impute_numeric`: fill numeric nulls (`mean`, `median`, `mode`, `ffill`)
- `fill_categorical_unknown`: fill text/category nulls with `"Unknown"`
- `remove_duplicate_rows`: full-row deduplication
- `remove_duplicate_ids`: deduplication by unique identifier column
- `handle_outliers_iqr`: outlier handling (`clip`, `nan`, `median`)
- `standardize_text`: whitespace, ASCII normalization, casing controls
- `regex_replace_text`: regex-based text normalization rules
- `normalize_datetime`: parse date columns into datetime (`NaT` on invalid)
- `drop_zero_variance_columns`: remove constant columns
- `fix_negative_values`: fix negatives for non-negative business fields (`abs`, `nan`, `zero`)

#### Typical usage
1. Build `enable` map to toggle steps.
2. Provide per-step `config` dictionary.
3. Run `cleaner.run_pipeline(df, enable=..., config=...)`.
4. Persist or pass cleaned DataFrame to downstream analytics/ML workflows.

The file also includes a runnable `__main__` demo showing end-to-end cleaning on mock dirty data.

## Setup

Use Python 3.10+ and install core dependencies:

```bash
pip install pandas numpy
```

## Minimal examples

### Run inspection
```python
import sys
import pandas as pd
sys.path.append("BoilerPlate Code for Data Cleaning")

from inspect_data import run_full_inspection, NumericRule

df = pd.DataFrame({"id": [1, 1, 2], "email": ["a@x.com", "bad", None], "price": [10, -5, 10]})
report = run_full_inspection(
    df,
    id_columns=["id"],
    email_columns=["email"],
    numeric_rules=[NumericRule(column="price", must_be_positive=True, allow_zero=False)],
    print_output=True,
)
```

### Run cleaning pipeline
```python
import sys
sys.path.append("BoilerPlate Code for Data Cleaning")

from clean_data import DatasetCleaner, build_mock_dirty_dataframe

df = build_mock_dirty_dataframe()
cleaner = DatasetCleaner(verbose=True)

enable = {
    "standardize_column_names": True,
    "impute_numeric": True,
    "fill_categorical_unknown": True,
    "remove_duplicate_rows": True,
}

config = {
    "impute_numeric": {"strategy": "median"},
}

cleaned_df = cleaner.run_pipeline(df, enable=enable, config=config)
```

## Notes for contributors

- Both modules are designed for reuse: methods avoid mutating input DataFrames directly.
- Most operations include safeguards for missing columns and type checks.
- The inspection report is dictionary-based, making it easy to serialize (JSON) or integrate into dashboards.
