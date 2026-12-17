"""Sensitivity of data-preparation decisions (default RF/XGB, 5x3 repeated stratified CV, ROC-AUC).
Run: python claude_implementation/sensitivity.py"""
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from common import *
import data_cleaning as dc

class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip to 1.5xIQR fences learned on the TRAINING fold only."""
    def fit(self, X, y=None):
        X = np.asarray(X, float); q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
        self.lo_, self.hi_ = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1); return self
    def transform(self, X): return np.clip(np.asarray(X, float), self.lo_, self.hi_)

def models():
    return {"RF": lambda: RandomForestClassifier(random_state=SEED),
            "XGB": lambda: XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=1)}

X0, y0 = load_clean()
raw = dc.load_raw(); keep_zero, _ = dc.clean(raw, zeros_as_missing=False)
Xz, yz = keep_zero[FEATURES], keep_zero[TARGET]
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
rows = []
for mname, mk in models().items():
    variants = {
        "Baseline (zeros->NaN, median impute)": (X0, y0, Pipeline([("i", SimpleImputer(strategy="median")), ("c", mk())])),
        "Zeros kept as real values": (Xz, yz, Pipeline([("i", SimpleImputer(strategy="median")), ("c", mk())])),
        "Median impute + IQR winsorising": (X0, y0, Pipeline([("i", SimpleImputer(strategy="median")), ("w", Winsorizer()), ("c", mk())])),
        "Median impute + SMOTE (train folds)": (X0, y0, ImbPipeline([("i", SimpleImputer(strategy="median")), ("s", SMOTE(random_state=SEED)), ("c", mk())])),
    }
    for vname, (X, y, pipe) in variants.items():
        s = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=2)
        rows.append({"model": mname, "variant": vname, "cv_auc_mean": round(s.mean(), 4), "cv_auc_sd": round(s.std(), 4)})
        print(rows[-1])
pd.DataFrame(rows).to_csv(METRICS / "sensitivity_data_prep.csv", index=False)
