"""Load -> Validate -> Clean -> Explore -> Transform -> Export -> Summary."""
import logging
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# Allowed (min, max) for each numeric habit column, following the UCI coding.
RANGES = {
    "studytime": (1, 4),
    "failures": (0, 4),
    "absences": (0, 93),
    "freetime": (1, 5),
    "goout": (1, 5),
}
# Sensitive columns such as sex, age and family background are deliberately unused.
FEATURES = list(RANGES) + ["schoolsup"]


class DataError(ValueError):
    """Raised when input data cannot be used."""


def load_data(source):
    """Load a CSV (comma or semicolon separated) from a path or uploaded file."""
    try:
        frame = pd.read_csv(source, sep=None, engine="python")
    except Exception as error:  # any parser failure becomes one readable message
        logger.exception("Could not read CSV")
        raise DataError(f"Could not read the CSV file: {error}") from error
    frame.columns = [str(c).strip() for c in frame.columns]
    logger.info("Loaded %d rows", len(frame))
    return frame


def validate(frame):
    """Check required columns exist. Return a report of problem values."""
    missing = [c for c in FEATURES if c not in frame.columns]
    if missing:
        raise DataError(f"Missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise DataError("The file has no data rows.")
    report = {"rows": len(frame), "duplicate_rows": int(frame.duplicated().sum())}
    for column, (low, high) in RANGES.items():
        values = pd.to_numeric(frame[column], errors="coerce")
        valid = values.between(low, high)
        if column != "absences":
            valid &= values % 1 == 0
        report[f"invalid_{column}"] = int((~valid).sum())
    support = frame["schoolsup"].astype(str).str.strip().str.lower()
    report["invalid_schoolsup"] = int((~support.isin(["yes", "no"])).sum())
    return report


def clean(frame):
    """Drop exact duplicate records and rows with missing or invalid habit values."""
    # Duplicates are judged on ALL columns: two students may share the same habits.
    result = frame.drop_duplicates().copy()
    result["schoolsup"] = result["schoolsup"].astype(str).str.strip().str.lower()
    keep = result["schoolsup"].isin(["yes", "no"])
    for column, (low, high) in RANGES.items():
        result[column] = pd.to_numeric(result[column], errors="coerce")
        keep &= result[column].between(low, high)
        if column != "absences":
            keep &= result[column] % 1 == 0
    result = result[keep].reset_index(drop=True)
    if result.empty:
        raise DataError("No valid rows remain after cleaning.")
    logger.info("Cleaning removed %d rows", len(frame) - len(result))
    return result


def explore(frame):
    """Descriptive statistics and correlations for the habit columns."""
    numeric = frame[list(RANGES)]
    return numeric.describe().T, numeric.corr()


def encode(frame):
    """Numeric feature table with yes/no mapped to 1/0."""
    table = frame[FEATURES].copy()
    table["schoolsup"] = table["schoolsup"].map({"yes": 1, "no": 0})
    return table.astype(float)


def transform(frame):
    """Standardise features. Return the matrix and the fitted scaler."""
    scaler = StandardScaler()
    return scaler.fit_transform(encode(frame)), scaler


def export(frame, folder, name):
    """Save a table as CSV and return its path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    frame.to_csv(path, index=False)
    return path


def summarize(raw, cleaned):
    """Short record of what the pipeline did."""
    return {
        "input_rows": len(raw),
        "clean_rows": len(cleaned),
        "removed_rows": len(raw) - len(cleaned),
    }
