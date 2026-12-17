"""Shared helpers for the Claude implementation (paths, seeds, metrics, plotting style)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, balanced_accuracy_score,
                             matthews_corrcoef, confusion_matrix)

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ORIGINAL_XLSX = DATA_DIR / "original_dataset.xlsx"
CLEAN_CSV = DATA_DIR / "cleaned_dataset.csv"
OUT = ROOT / "results" / "claude"
PLOTS, METRICS, MODELS = OUT / "plots", OUT / "metrics", OUT / "models"
for _d in (PLOTS, METRICS, MODELS):
    _d.mkdir(parents=True, exist_ok=True)

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
TARGET = "Outcome"
CLASS_NAMES = ["Negative", "Positive"]

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 200, "font.family": "serif",
                     "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
PALETTE = {"Negative": "#1f4e79", "Positive": "#c0504d", "RF": "#2e7d32", "XGB": "#e07b00"}


def load_clean():
    """Cleaned dataset (NaN retained - imputation happens inside CV pipelines)."""
    if not CLEAN_CSV.exists():
        raise SystemExit("Run claude_implementation/data_cleaning.py first.")
    df = pd.read_csv(CLEAN_CSV)
    return df[FEATURES], df[TARGET].astype(int)


def classification_metrics(y_true, y_pred, y_proba):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def bootstrap_auc_ci(y_true, y_proba, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    y_true, y_proba = np.asarray(y_true), np.asarray(y_proba)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(roc_auc_score(y_true[idx], y_proba[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def save_json(obj, path):
    def conv(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        return str(o)
    Path(path).write_text(json.dumps(obj, indent=2, default=conv))


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=13,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], CLASS_NAMES); ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label"); ax.set_title(title)
    ax.spines[:].set_visible(True)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
