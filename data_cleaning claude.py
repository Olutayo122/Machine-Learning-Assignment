"""
Step 1 - Dataset inspection and cleaning (Claude implementation).

Run from the repository root:   python claude_implementation/data_cleaning.py

Principles
----------
* Values stored in the wrong *format* (text numbers, quotes, units, decimal commas, word
  "zero") are CONVERTED, never treated as missing.
* Only genuinely absent/impossible values become NaN ("?", "missing", "n/a", physiologically
  impossible zeros).
* No row is dropped for missing values; only exact duplicates are removed (after format
  normalisation, so duplicates hidden by formatting differences are caught).
* All operations here are row-wise / rule-based and use NO dataset statistics, so they
  cannot leak test information. Statistical imputation (median) is done later inside the
  cross-validation Pipelines, fitted on training folds only.
"""
import re
import numpy as np
import pandas as pd
from common import (ORIGINAL_XLSX, CLEAN_CSV, METRICS, FEATURES, TARGET, save_json)

RENAME = {
    "pregnancies": "Pregnancies", "glucose_level (mg/dl)": "Glucose",
    "blood pressure": "BloodPressure", "skin_thickness": "SkinThickness",
    "insulin (mu u/ml)": "Insulin", "bmi": "BMI",
    "diabetes_pedigree_func": "DiabetesPedigreeFunction", "age": "Age",
    "outcome / target": TARGET,
}
MISSING_TOKENS = {"", "?", "n/a", "na", "nan", "none", "null", "missing", "-"}
UNIT_RE = re.compile(r"\s*(mg/dl|mmhg|kg/m2|kg/m²|mu u/ml|µiu/ml)\s*$", re.I)
WORD_NUMBERS = {"zero": 0.0}
POS_LABELS = {"1", "true", "positive", "pos", "yes"}
NEG_LABELS = {"0", "false", "negative", "neg", "no"}

# Plausible physiological limits (documented, conservative). Anything outside -> NaN.
PLAUSIBLE = {"Pregnancies": (0, 25), "Glucose": (30, 600), "BloodPressure": (20, 250),
             "SkinThickness": (1, 100), "Insulin": (1, 1500), "BMI": (10, 80),
             "DiabetesPedigreeFunction": (0.0, 5.0), "Age": (1, 120)}
# Columns where a value of 0 is valid
ZERO_VALID = {"Pregnancies"}


def parse_number(x, log):
    """Convert one raw cell to float, recording which kind of defect it had."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        log["empty_cell"] += 1
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        log["clean_numeric"] += 1
        return float(x)
    s = str(x).strip()
    low = s.lower()
    if low in MISSING_TOKENS:
        log["text_missing_token"] += 1
        return np.nan
    if low in WORD_NUMBERS:
        log["number_as_word"] += 1
        return WORD_NUMBERS[low]
    if '"' in s or "'" in s:
        s = s.replace('"', "").replace("'", "").strip()
        log["quoted_number"] += 1
    if UNIT_RE.search(s):
        s = UNIT_RE.sub("", s).strip()
        log["unit_suffix"] += 1
    if re.fullmatch(r"-?\d+,\d+", s):
        s = s.replace(",", ".")
        log["decimal_comma"] += 1
    try:
        return float(s)
    except ValueError:
        log["unparseable"] += 1
        return np.nan


def parse_target(x, log):
    s = str(x).strip().lower()
    if s in POS_LABELS:
        log["to_positive"] += 1
        return 1
    if s in NEG_LABELS:
        log["to_negative"] += 1
        return 0
    log["unknown_label"] += 1
    return np.nan


def quality_report(df, label):
    rows = []
    for c in df.columns:
        s = df[c]
        num = pd.to_numeric(s, errors="coerce")
        rows.append({
            "stage": label, "column": c, "dtype": str(s.dtype),
            "missing_NaN": int(s.isna().sum()),
            "non_numeric_text": int((num.isna() & s.notna()).sum()),
            "zeros": int((num == 0).sum()),
            "unique": int(s.nunique(dropna=True)),
        })
    return pd.DataFrame(rows)


def load_raw():
    raw = pd.read_excel(ORIGINAL_XLSX, header=1, dtype=object)
    raw.columns = [RENAME[re.sub(r"\s+", " ", c).strip().lower()] for c in raw.columns]
    return raw


def clean(raw, zeros_as_missing=True, verbose=True):
    """Return (clean_df, report_dict). `zeros_as_missing=False` is used only by the
    sensitivity analysis to show what the zero investigation is worth."""
    report = {"format_fixes": {}, "zero_investigation": [], "range_checks": {}}
    out = pd.DataFrame(index=raw.index)
    for c in FEATURES:
        log = {k: 0 for k in ["clean_numeric", "quoted_number", "unit_suffix", "decimal_comma",
                              "number_as_word", "text_missing_token", "empty_cell", "unparseable"]}
        out[c] = raw[c].map(lambda v: parse_number(v, log))
        report["format_fixes"][c] = log
    tlog = {k: 0 for k in ["to_positive", "to_negative", "unknown_label"]}
    out[TARGET] = raw[TARGET].map(lambda v: parse_target(v, tlog))
    report["format_fixes"][TARGET] = tlog
    assert out[TARGET].notna().all(), "unrecognised target label"
    out[TARGET] = out[TARGET].astype(int)

    # --- zero investigation (evidence, then decision) --------------------------------
    for c in FEATURES:
        s = out[c]
        nz = s[(s > 0)]
        n0 = int((s == 0).sum())
        pos_rate_zero = out.loc[s == 0, TARGET].mean() if n0 else np.nan
        pos_rate_nonzero = out.loc[s > 0, TARGET].mean()
        decision = "keep (zero is a valid value)" if c in ZERO_VALID else \
            "treat as missing (zero is physiologically impossible/implausible)"
        report["zero_investigation"].append({
            "column": c, "n_zero": n0, "pct_zero": round(100 * n0 / len(out), 1),
            "min_nonzero": float(nz.min()), "median_nonzero": float(nz.median()),
            "positive_rate_when_zero": None if np.isnan(pos_rate_zero) else round(float(pos_rate_zero), 3),
            "positive_rate_when_nonzero": round(float(pos_rate_nonzero), 3),
            "decision": decision})
    if zeros_as_missing:
        for c in FEATURES:
            if c not in ZERO_VALID:
                out.loc[out[c] == 0, c] = np.nan

    # --- plausibility range checks (non-zero impossible values) ----------------------
    for c, (lo, hi) in PLAUSIBLE.items():
        bad = out[c].notna() & ((out[c] < lo) | (out[c] > hi))
        if zeros_as_missing or c in ZERO_VALID:
            report["range_checks"][c] = {"limits": [lo, hi], "n_outside": int(bad.sum()),
                                         "offending_values": sorted(out.loc[bad, c].unique().tolist())}
            out.loc[bad, c] = np.nan
        else:
            bad = bad & (out[c] != 0)
            report["range_checks"][c] = {"limits": [lo, hi], "n_outside_excl_zero": int(bad.sum())}
            out.loc[bad, c] = np.nan

    # --- duplicates (after normalisation) --------------------------------------------
    n_before = len(out)
    dup_mask = out.duplicated(keep="first")
    report["duplicates"] = {"rows_before": n_before, "exact_duplicates_removed": int(dup_mask.sum())}
    out = out.loc[~dup_mask].reset_index(drop=True)
    report["rows_after"] = len(out)
    return out, report


def main():
    raw = load_raw()
    raw_dups = int(raw.duplicated().sum())
    before = quality_report(raw, "before")
    clean_df, report = clean(raw)
    after = quality_report(clean_df, "after")
    report["duplicates"]["exact_duplicates_in_raw_text_form"] = raw_dups
    report["class_counts"] = clean_df[TARGET].value_counts().sort_index().to_dict()
    report["positive_rate"] = round(float(clean_df[TARGET].mean()), 4)
    report["missing_per_feature_after"] = clean_df[FEATURES].isna().sum().to_dict()
    report["rows_with_any_missing"] = int(clean_df[FEATURES].isna().any(axis=1).sum())

    # outlier screen (IQR rule on the cleaned data; flagged, NOT removed - see README/report)
    outl = []
    for c in FEATURES:
        s = clean_df[c].dropna()
        q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outl.append({"column": c, "lower_fence": lo, "upper_fence": hi,
                     "n_outliers": int(((s < lo) | (s > hi)).sum()),
                     "pct_outliers": round(100 * ((s < lo) | (s > hi)).mean(), 1)})
    report["outliers_iqr"] = outl

    clean_df.to_csv(CLEAN_CSV, index=False)
    pd.concat([before, after]).to_csv(METRICS / "data_quality_before_after.csv", index=False)
    pd.DataFrame(report["zero_investigation"]).to_csv(METRICS / "zero_investigation.csv", index=False)
    pd.DataFrame(outl).to_csv(METRICS / "outlier_screen_iqr.csv", index=False)
    pd.DataFrame(report["format_fixes"]).T.to_csv(METRICS / "format_fixes_per_column.csv")
    save_json(report, METRICS / "cleaning_report.json")

    print(f"Raw rows: {len(raw)} | after cleaning: {len(clean_df)} "
          f"(duplicates removed: {report['duplicates']['exact_duplicates_removed']})")
    print("Class counts:", report["class_counts"], "positive rate:", report["positive_rate"])
    print("\nFormat fixes per column:\n", pd.DataFrame(report["format_fixes"]).T.to_string())
    print("\nZero investigation:\n", pd.DataFrame(report["zero_investigation"]).to_string())
    print("\nMissing per feature after cleaning:", report["missing_per_feature_after"])
    print("\nIQR outlier screen:\n", pd.DataFrame(outl).to_string())
    print("\nSaved:", CLEAN_CSV)


if __name__ == "__main__":
    main()
