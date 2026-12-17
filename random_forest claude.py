"""Random Forest implementation. Run from repo root: python claude_implementation/random_forest.py"""
import numpy as np, matplotlib.pyplot as plt
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import validation_curve, StratifiedKFold
from common import *
import modelling as M

def default_clf():  # library defaults, only the seed is fixed
    return RandomForestClassifier(random_state=SEED, n_jobs=1)

def space(ytr):
    return {"clf__n_estimators": randint(100, 800), "clf__max_depth": [None, 3, 5, 8, 12, 20],
            "clf__min_samples_split": randint(2, 25), "clf__min_samples_leaf": randint(1, 12),
            "clf__max_features": ["sqrt", "log2", 0.5, 0.8],
            "clf__class_weight": [None, "balanced", "balanced_subsample"],
            "clf__max_samples": [None, 0.7, 0.9]}

def curve(best, Xtr, ytr, cv):
    """Performance vs number of trees (the tree-ensemble analogue of 'epochs'); CV on TRAIN only."""
    grid = [5, 10, 25, 50, 100, 200, 300, 500, 800]
    tr, va = validation_curve(best, Xtr, ytr, param_name="clf__n_estimators", param_range=grid,
                              cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                              scoring="roc_auc", n_jobs=2)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for s, lab, c in ((tr, "Training folds", "#7f7f7f"), (va, "Validation folds", PALETTE["RF"])):
        ax.plot(grid, s.mean(1), marker="o", label=lab, color=c)
        ax.fill_between(grid, s.mean(1) - s.std(1), s.mean(1) + s.std(1), alpha=0.15, color=c)
    ax.set_xlabel("Number of trees (n_estimators)"); ax.set_ylabel("ROC-AUC")
    ax.set_title("Random Forest: ROC-AUC vs number of trees"); ax.legend()
    fig.tight_layout(); fig.savefig(PLOTS / "curve_rf_estimators.png"); plt.close(fig)
    pd.DataFrame({"n_estimators": grid, "train_auc": tr.mean(1), "val_auc": va.mean(1),
                  "val_auc_std": va.std(1)}).to_csv(METRICS / "rf_estimator_curve.csv", index=False)

def importance(best, Xtr, ytr, Xte, yte):
    M.perm_importance_plot(best, Xte, yte, "rf", "Random Forest",
                           best.named_steps["clf"].feature_importances_, "Impurity importance")

if __name__ == "__main__":
    M.run("rf", "Random Forest", default_clf, space, curve, importance)
