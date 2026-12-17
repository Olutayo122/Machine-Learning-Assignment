"""Clean the supplied Excel workbook without changing the original file."""
from pathlib import Path
import argparse, json, re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "original_dataset.xlsx"
DEST = ROOT / "data" / "cleaned_dataset.csv"
MISSING = {"", "na", "n/a", "nan", "null", "none", "missing",
           "unknown", "?", "-", "--", "not available", "not recorded"}
POSITIVE = {"1", "1.0", "yes", "true", "positive", "pos", "diabetic",
            "diabetes", "present", "detected"}
NEGATIVE = {"0", "0.0", "no", "false", "negative", "neg",
            "non diabetic", "nondiabetic", "absent", "not detected"}
ZERO_SENTINEL_COLUMNS = {
    "glucose_level_mg_dl", "blood_pressure", "skin_thickness",
    "insulin_mu_u_ml", "bmi"
}

def clean_name(value):
    s = str(value).strip().lower()
    s = re.sub(r"\([^)]*\)", lambda m: "_" + m.group(0)[1:-1] + "_", s)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s

def parse_number(value, column=None):
    if pd.isna(value):
        return np.nan
    s = str(value).strip().strip('"').strip("'").replace("\u00a0", "").replace(" ", "")
    if s.lower() in MISSING:
        return np.nan
    match = re.search(r"[-+]?(?:\d[\d.,]*|[.,]\d+)(?:[eE][-+]?\d+)?", s)
    if not match:
        return np.nan
    token = match.group(0)
    if "," in token and "." in token:
        if token.rfind(",") > token.rfind("."):
            token = token.replace(".", "").replace(",", ".")
        else:
            token = token.replace(",", "")
    elif "," in token:
        parts = token.split(",")
        # Pedigree-function measurements are fractional; a three-digit
        # suffix after a comma is a decimal fraction, not a thousands group.
        if column == "diabetes_pedigree_func":
            token = token.replace(",", ".")
        elif len(parts) == 2 and len(parts[1]) in (1, 2):
            token = token.replace(",", ".")
        else:
            token = token.replace(",", "")
    try:
        result = float(token)
        return result if np.isfinite(result) else np.nan
    except (ValueError, OverflowError):
        return np.nan

def normalise_target(series):
    result = []
    unknown = set()
    for value in series:
        if pd.isna(value) or str(value).strip().lower() in MISSING:
            result.append(np.nan)
            continue
        key = str(value).strip().strip('"').strip("'").lower()
        if key in POSITIVE:
            result.append(1)
        elif key in NEGATIVE:
            result.append(0)
        else:
            unknown.add(key)
            result.append(np.nan)
    if unknown:
        raise ValueError(f"Unrecognised target labels: {sorted(unknown)}")
    if pd.Series(result).isna().any():
        raise ValueError("Target contains missing values after normalisation.")
    return pd.Series(result, index=series.index, dtype="int64")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default=None,
                        help="Optional raw target column name.")
    args = parser.parse_args()
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    raw = pd.read_excel(SOURCE, header=None, engine="openpyxl")
    # Locate the actual header row; this workbook has a blank leading row.
    header_idx = None
    for i in range(min(15, len(raw))):
        vals = raw.iloc[i].dropna().astype(str).str.strip().str.lower().tolist()
        if any("outcome" in x or "target" in x for x in vals) and len(vals) >= 5:
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("Could not identify the header row in the workbook.")

    headers = [clean_name(x) for x in raw.iloc[header_idx].tolist()]
    data = raw.iloc[header_idx + 1:].copy()
    data.columns = headers
    data = data.dropna(how="all").reset_index(drop=True)
    data = data.loc[:, [c for c in data.columns if c and c != "nan"]]

    target_matches = [c for c in data.columns if "outcome" in c or "target" in c]
    target = args.target or (target_matches[0] if len(target_matches) == 1 else None)
    if target is None or target not in data.columns:
        raise ValueError(f"Target is ambiguous. Candidate columns: {target_matches}")

    before_shape = data.shape
    before_missing = data.isna().sum().to_dict()
    before_duplicates = int(data.duplicated().sum())

    format_audit = {}
    for col in data.columns:
        if col == target:
            continue
        original = data[col]
        parsed = original.map(lambda value: parse_number(value, col))
        format_audit[col] = {
            "quoted_examples": [str(v) for v in original.dropna()
                                if str(v).strip().startswith(('"', "'"))][:8],
            "unit_examples": [str(v) for v in original.dropna()
                              if re.search(r"[A-Za-z]", str(v)) and parse_number(v, col) == parse_number(v, col)][:8],
            "decimal_comma_examples": [str(v) for v in original.dropna()
                                       if re.search(r"\d,\d", str(v))][:8],
            "unparsed_nonmissing": int((original.notna() & parsed.isna()).sum())
        }
        data[col] = parsed

    raw_target = data[target].copy()
    data[target] = normalise_target(raw_target)

    zero_audit = {}
    for col in data.columns:
        if col == target or not pd.api.types.is_numeric_dtype(data[col]):
            continue
        zero_count = int((data[col] == 0).sum())
        zero_audit[col] = {
            "zero_count_before_decision": zero_count,
            "decision": "retain as valid zero"
        }
        # These are physiologically implausible zero measurements in this
        # clinical feature set; treat them as missing, not as zero measurements.
        if col in ZERO_SENTINEL_COLUMNS:
            data.loc[data[col] == 0, col] = np.nan
            zero_audit[col]["decision"] = (
                "convert zero to missing: zero is not a plausible measured "
                "value for this clinical quantity"
            )
        elif col == "age":
            data.loc[data[col] <= 0, col] = np.nan
            data.loc[data[col] > 120, col] = np.nan
            zero_audit[col]["decision"] = (
                "age zero or above 120 converted to missing; pregnancies zero "
                "and pedigree-function zero are retained"
            )

    # Explicit sentinel codes and impossible negative measurements.
    sentinel_audit = {}
    for col in data.columns:
        if col == target:
            continue
        sentinel_mask = data[col].isin([-999, -9999, 9999, 99999, 999999])
        sentinel_audit[col] = int(sentinel_mask.sum())
        data.loc[sentinel_mask, col] = np.nan
        if col != "age":
            data.loc[data[col] < 0, col] = np.nan

    # Age is the only feature with a conservative hard plausibility limit.
    # Other high values are reported as IQR outliers, not deleted automatically.
    outlier_audit = {}
    for col in data.columns:
        if col == target:
            continue
        vals = data[col].dropna()
        if len(vals) >= 4:
            q1, q3 = vals.quantile([0.25, 0.75])
            iqr = q3 - q1
            lo, hi = (q1 - 1.5 * iqr, q3 + 1.5 * iqr) if iqr else (q1, q3)
            count = int(((vals < lo) | (vals > hi)).sum())
            outlier_audit[col] = {
                "lower_iqr_bound": float(lo),
                "upper_iqr_bound": float(hi),
                "flagged_count": count,
                "action": "retained; statistical outliers are not automatically invalid"
            }

    # Deduplicate after canonical numeric parsing and target normalisation,
    # catching rows that differed only in quotes, whitespace, or number format.
    duplicates_after_normalisation = int(data.duplicated().sum())
    data = data.drop_duplicates().reset_index(drop=True)

    # Remove completely empty predictor rows only; do not delete rows merely
    # because one or more predictors are missing.
    data = data.dropna(subset=[target]).reset_index(drop=True)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(DEST, index=False)

    report = {
        "source": str(SOURCE.name),
        "output": str(DEST.relative_to(ROOT)),
        "header_row_zero_based": int(header_idx),
        "target_column": target,
        "shape_before_cleaning": list(before_shape),
        "shape_after_cleaning": list(data.shape),
        "missing_before": before_missing,
        "missing_after": data.isna().sum().to_dict(),
        "duplicates_before": before_duplicates,
        "duplicates_after_format_normalisation": duplicates_after_normalisation,
        "duplicates_removed": int(duplicates_after_normalisation),
        "format_audit": format_audit,
        "zero_audit": zero_audit,
        "sentinel_counts": sentinel_audit,
        "outlier_audit": outlier_audit,
        "target_distribution": data[target].value_counts().to_dict()
    }
    with open(ROOT / "data" / "cleaning_audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    print("\nBEFORE CLEANING")
    print("Shape:", before_shape)
    print("Missing values:", before_missing)
    print("Exact duplicates:", before_duplicates)
    print("\nAFTER CLEANING")
    print("Shape:", data.shape)
    print("Dtypes:\n", data.dtypes)
    print("Missing values:\n", data.isna().sum())
    print("Duplicates after canonicalisation:", duplicates_after_normalisation)
    print("Target distribution:\n", data[target].value_counts())
    print("\nSaved:", DEST)
    print("Audit:", ROOT / "data" / "cleaning_audit.json")

if __name__ == "__main__":
    main()
