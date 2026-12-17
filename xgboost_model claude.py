"""XGBoost implementation. Run from repo root: python claude_implementation/xgboost_model.py"""
import numpy as np, matplotlib.pyplot as plt
from scipy.stats import randint, uniform, loguniform
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from common import *
import modelling as M

def default_clf():  # library defaults, only the seed fixed
    return XGBClassifier(random_state=SEED, n_jobs=1, eval_metric="logloss")

def space(ytr):
    ratio = float((ytr == 0).sum() / (ytr == 1).sum())
    return {"clf__n_estimators": randint(50, 600), "clf__learning_rate": loguniform(0.01, 0.3),
            "clf__max_depth": randint(2, 7), "clf__min_child_weight": randint(1, 10),
            "clf__subsample": uniform(0.6, 0.4), "clf__colsample_bytree": uniform(0.5, 0.5),
            "clf__gamma": uniform(0, 2), "clf__reg_lambda": loguniform(0.1, 20),
            "clf__reg_alpha": loguniform(1e-3, 5), "clf__scale_pos_weight": [1.0, ratio]}

def curve(best, Xtr, ytr, cv):
    """Loss/AUC per boosting round: inner split of TRAIN only (test never touched)."""
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.25, stratify=ytr, random_state=SEED)
    imp = SimpleImputer(strategy="median").fit(Xa)
    params = {k: v for k, v in best.named_steps["clf"].get_params().items()}
    m = XGBClassifier(**{**params, "eval_metric": ["logloss", "auc"], "n_jobs": 1})
    m.fit(imp.transform(Xa), ya, eval_set=[(imp.transform(Xa), ya), (imp.transform(Xv), yv)], verbose=False)
    ev = m.evals_result()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for i, (met, lab) in enumerate((("logloss", "Log-loss"), ("auc", "ROC-AUC"))):
        ax[i].plot(ev["validation_0"][met], label="Training", color="#7f7f7f")
        ax[i].plot(ev["validation_1"][met], label="Validation", color=PALETTE["XGB"])
        ax[i].set_xlabel("Boosting round"); ax[i].set_ylabel(lab)
        ax[i].set_title(f"({'ab'[i]}) {lab} per boosting round"); ax[i].legend()
    fig.tight_layout(); fig.savefig(PLOTS / "curve_xgb_rounds.png"); plt.close(fig)
    pd.DataFrame({"round": range(len(ev["validation_0"]["logloss"])),
                  "train_logloss": ev["validation_0"]["logloss"], "val_logloss": ev["validation_1"]["logloss"],
                  "train_auc": ev["validation_0"]["auc"], "val_auc": ev["validation_1"]["auc"]}
                 ).to_csv(METRICS / "xgb_round_curve.csv", index=False)

def importance(best, Xtr, ytr, Xte, yte):
    M.perm_importance_plot(best, Xte, yte, "xgb", "XGBoost",
                           best.named_steps["clf"].feature_importances_, "Gain-based importance")

if __name__ == "__main__":
    M.run("xgb", "XGBoost", default_clf, space, curve, importance)
