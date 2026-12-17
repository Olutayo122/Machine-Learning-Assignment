"""Shared, leakage-safe utilities for the diabetes classification project."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "cleaned_dataset.csv"
OUT = ROOT / "results" / "chatgpt"
PLOTS = OUT / "plots"
METRICS = OUT / "metrics"
MODELS = OUT / "models"
RANDOM_STATE = 42
SPLITS = {"80_20": 0.20, "70_30": 0.30}
CV_FOLDS = 5

def ensure_dirs():
    for p in (PLOTS, METRICS, MODELS):
        p.mkdir(parents=True, exist_ok=True)

def load_xy(target_arg=None):
    if not DATA_FILE.exists():
        raise FileNotFoundError("Run data_cleaning.py first.")
    df = pd.read_csv(DATA_FILE)
    preferred = ["outcome_target", "outcome", "target", "diabetes",
                 "diabetes_binary", "class", "label", "diagnosis"]
    target = target_arg
    if target is None:
        for candidate in preferred:
            match = [c for c in df.columns if c.lower() == candidate]
            if match:
                target = match[0]
                break
    if target is None or target not in df.columns:
        candidates = [c for c in df.columns if df[c].dropna().nunique() == 2]
        if len(candidates) == 1:
            target = candidates[0]
        else:
            raise ValueError(f"Target is ambiguous. Binary columns: {candidates}. "
                             "Pass --target with the exact cleaned column name.")
    y = pd.to_numeric(df[target], errors="raise").astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError("Target must contain exactly labels 0 and 1.")
    X = df.drop(columns=[target]).copy()
    if X.empty:
        raise ValueError("No predictor columns remain.")
    return X, y, target

def make_preprocessor(X):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", SimpleImputer(strategy="median"), numeric))
    if categorical:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(("categorical", cat_pipe, categorical))
    if not transformers:
        raise ValueError("No usable predictor columns.")
    return ColumnTransformer(transformers=transformers, remainder="drop")

def metrics_dict(y_true, y_pred, y_prob):
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
        f1_score, roc_auc_score, average_precision_score)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob))
    }

def json_dump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
