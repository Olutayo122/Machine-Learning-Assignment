"""Shared experiment runner used by random_forest.py and xgboost_model.py.
For each train/test split: default model -> 5-fold stratified CV -> RandomizedSearchCV on the
TRAINING part only -> single evaluation on the held-out test part. The test part is never
used for hyper-parameter selection."""
import time, joblib
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import (train_test_split, StratifiedKFold, RandomizedSearchCV,
                                     cross_validate, validation_curve)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.metrics import (classification_report, confusion_matrix, roc_curve,
                             precision_recall_curve)
from common import *

SPLITS = {"80_20": 0.20, "70_30": 0.30}
SCORING = {"roc_auc": "roc_auc", "f1": "f1", "recall": "recall", "precision": "precision",
           "accuracy": "accuracy", "average_precision": "average_precision"}
N_ITER = 40


def make_pipe(clf):
    # Median imputer is fitted inside every CV fold / on the training set only (no leakage).
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("clf", clf)])


def cv_summary(pipe, X, y, cv):
    r = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, n_jobs=2)
    return {k: (float(np.mean(r[f"test_{k}"])), float(np.std(r[f"test_{k}"]))) for k in SCORING}


def run(tag, name, default_clf, space, curve_fn, importance_fn):
    X, y = load_clean()
    summary = {}
    for split, ts in SPLITS.items():
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=ts, stratify=y, random_state=SEED)
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        print(f"\n=== {name} | split {split} | train={len(Xtr)} test={len(Xte)} | "
              f"train pos-rate={ytr.mean():.3f} test pos-rate={yte.mean():.3f}")
        res = {"n_train": len(Xtr), "n_test": len(Xte)}
        dpipe = make_pipe(default_clf()).fit(Xtr, ytr)
        res["default_cv"] = cv_summary(make_pipe(default_clf()), Xtr, ytr, cv)
        t0 = time.time()
        search = RandomizedSearchCV(make_pipe(default_clf()), space(ytr), n_iter=N_ITER, cv=cv,
                                    scoring=SCORING, refit="roc_auc", random_state=SEED,
                                    n_jobs=2, return_train_score=False)
        search.fit(Xtr, ytr)
        best = search.best_estimator_
        res["best_params"] = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
        res["tuned_cv"] = {k: (float(search.cv_results_[f"mean_test_{k}"][search.best_index_]),
                               float(search.cv_results_[f"std_test_{k}"][search.best_index_]))
                           for k in SCORING}
        res["tuning_seconds"] = round(time.time() - t0, 1)
        pd.DataFrame(search.cv_results_).sort_values("rank_test_roc_auc").to_csv(
            METRICS / f"{tag}_{split}_tuning_results.csv", index=False)
        # evaluate once on the test set
        for variant, model in (("default", dpipe), ("tuned", best)):
            proba = model.predict_proba(Xte)[:, 1]; pred = model.predict(Xte)
            m = classification_metrics(yte, pred, proba)
            m["auc_ci95"] = bootstrap_auc_ci(yte, proba)
            res[f"{variant}_test"] = m
            pd.DataFrame({"row_index": Xte.index, "y_true": yte.values, "proba": proba,
                          "pred": pred}).to_csv(METRICS / f"{tag}_{split}_{variant}_predictions.csv", index=False)
            (METRICS / f"{tag}_{split}_{variant}_classification_report.txt").write_text(
                classification_report(yte, pred, target_names=CLASS_NAMES, digits=3))
            plot_confusion(confusion_matrix(yte, pred, labels=[0, 1]),
                           f"{name} {variant}, {split.replace('_', ':')}",
                           PLOTS / f"cm_{tag}_{split}_{variant}.png")
            print(f"{variant:>7}: AUC={m['roc_auc']:.3f} acc={m['accuracy']:.3f} "
                  f"prec={m['precision']:.3f} rec={m['recall']:.3f} f1={m['f1']:.3f}")
        print("best params:", res["best_params"])
        print(f"CV (train) tuned ROC-AUC {res['tuned_cv']['roc_auc'][0]:.3f} vs default "
              f"{res['default_cv']['roc_auc'][0]:.3f}")
        joblib.dump(best, MODELS / f"{tag}_{split}_tuned.joblib")
        joblib.dump(dpipe, MODELS / f"{tag}_{split}_default.joblib")
        if split == "80_20":
            curve_fn(best, Xtr, ytr, cv)
            importance_fn(best, Xtr, ytr, Xte, yte)
        summary[split] = res
    save_json(summary, METRICS / f"{tag}_summary.json")
    return summary


def perm_importance_plot(model, Xte, yte, tag, name, native, native_label):
    pi = permutation_importance(model, Xte, yte, scoring="roc_auc", n_repeats=30, random_state=SEED, n_jobs=2)
    df = pd.DataFrame({"feature": FEATURES, native_label: native,
                       "permutation_mean": pi.importances_mean, "permutation_std": pi.importances_std})
    df.sort_values("permutation_mean", ascending=False).to_csv(METRICS / f"{tag}_feature_importance.csv", index=False)
    d = df.sort_values(native_label)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].barh(d["feature"], d[native_label], color=PALETTE["RF" if tag == "rf" else "XGB"])
    ax[0].set_xlabel(native_label); ax[0].set_title(f"(a) {name}: {native_label}")
    d = df.sort_values("permutation_mean")
    ax[1].barh(d["feature"], d["permutation_mean"], xerr=d["permutation_std"], color="#555555")
    ax[1].set_xlabel("Drop in test ROC-AUC when permuted"); ax[1].set_title("(b) Permutation importance")
    fig.tight_layout(); fig.savefig(PLOTS / f"feature_importance_{tag}.png"); plt.close(fig)
