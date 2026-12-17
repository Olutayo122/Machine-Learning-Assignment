"""Compare RF vs XGBoost: tables, ROC/PR overlays, default-vs-tuned, split-fraction study.
Run after random_forest.py and xgboost_model.py:  python claude_implementation/compare_models.py"""
import json
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, f1_score
from xgboost import XGBClassifier
from common import *
from modelling import make_pipe

S = {t: json.load(open(METRICS / f"{t}_summary.json")) for t in ("rf", "xgb")}
NAME = {"rf": "Random Forest", "xgb": "XGBoost"}
KEYS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]

rows = []
for t in S:
    for sp, r in S[t].items():
        for v in ("default", "tuned"):
            m = r[f"{v}_test"]
            rows.append({"model": NAME[t], "split": sp.replace("_", ":"), "variant": v,
                         **{k: round(m[k], 3) for k in KEYS},
                         "auc_ci95": f"[{m['auc_ci95'][0]:.3f}, {m['auc_ci95'][1]:.3f}]",
                         "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"],
                         "cv_auc_train": f"{r[v + '_cv']['roc_auc'][0]:.3f} +/- {r[v + '_cv']['roc_auc'][1]:.3f}"})
tab = pd.DataFrame(rows); tab.to_csv(METRICS / "model_comparison_table.csv", index=False)
print(tab.to_string())

fig, ax = plt.subplots(2, 2, figsize=(9, 7.4))
for j, sp in enumerate(("80_20", "70_30")):
    for t, c in (("rf", PALETTE["RF"]), ("xgb", PALETTE["XGB"])):
        for v, ls in (("default", ":"), ("tuned", "-")):
            p = pd.read_csv(METRICS / f"{t}_{sp}_{v}_predictions.csv")
            fpr, tpr, _ = roc_curve(p.y_true, p.proba)
            ax[0, j].plot(fpr, tpr, ls, color=c, label=f"{NAME[t]} {v} (AUC {roc_auc_score(p.y_true, p.proba):.3f})")
            pr, rc, _ = precision_recall_curve(p.y_true, p.proba)
            ax[1, j].plot(rc, pr, ls, color=c, label=f"{NAME[t]} {v}")
    ax[0, j].plot([0, 1], [0, 1], "k--", lw=0.8); ax[0, j].legend(fontsize=7, loc="lower right")
    ax[0, j].set_xlabel("False positive rate"); ax[0, j].set_ylabel("True positive rate")
    ax[0, j].set_title(f"ROC curves, {sp.replace('_', ':')} split")
    base = p.y_true.mean(); ax[1, j].axhline(base, color="k", ls="--", lw=0.8)
    ax[1, j].set_xlabel("Recall"); ax[1, j].set_ylabel("Precision"); ax[1, j].legend(fontsize=7)
    ax[1, j].set_title(f"Precision-recall curves, {sp.replace('_', ':')} split")
fig.tight_layout(); fig.savefig(PLOTS / "roc_pr_comparison.png"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for j, sp in enumerate(("80:20", "70:30")):
    sub = tab[tab.split == sp]; labels = KEYS; x = np.arange(len(labels)); w = 0.2
    for i, ((mname, v), g) in enumerate(sub.groupby(["model", "variant"], sort=False)):
        ax[j].bar(x + (i - 1.5) * w, g[KEYS].iloc[0].values, w, label=f"{mname} {v}",
                  color=PALETTE["RF" if mname == "Random Forest" else "XGB"], alpha=1 if v == "tuned" else 0.45)
    ax[j].set_xticks(x, ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"], rotation=20)
    ax[j].set_title(f"Test metrics, {sp} split"); ax[j].set_ylim(0.4, 0.95)
ax[0].set_ylabel("Score"); ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(PLOTS / "default_vs_tuned.png"); plt.close(fig)

# ---- repeated-split study: effect of train/test fraction (default params, no tuning => no leakage) ----
def mk(t): return make_pipe(RandomForestClassifier(random_state=SEED) if t == "rf" else
                            XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=1))
X, y = load_clean(); rec = []
for ts in (0.1, 0.2, 0.3, 0.4):
    for seed in range(20):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=ts, stratify=y, random_state=seed)
        for t in ("rf", "xgb"):
            m = mk(t).fit(Xtr, ytr); p = m.predict_proba(Xte)[:, 1]
            rec.append({"test_size": ts, "seed": seed, "model": NAME[t],
                        "roc_auc": roc_auc_score(yte, p), "f1": f1_score(yte, (p > .5).astype(int))})
rep = pd.DataFrame(rec); rep.to_csv(METRICS / "split_study_raw.csv", index=False)
agg = rep.groupby(["model", "test_size"]).agg(auc_mean=("roc_auc", "mean"), auc_std=("roc_auc", "std"),
                                                f1_mean=("f1", "mean"), f1_std=("f1", "std")).round(4).reset_index()
agg.to_csv(METRICS / "split_study_summary.csv", index=False); print("\n", agg.to_string())
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for i, (k, lab) in enumerate((("auc", "ROC-AUC"), ("f1", "F1 (positive class)"))):
    for mname, c in (("Random Forest", PALETTE["RF"]), ("XGBoost", PALETTE["XGB"])):
        g = agg[agg.model == mname]
        ax[i].errorbar([f"{int(100*(1-t))}:{int(100*t)}" for t in g.test_size], g[f"{k}_mean"],
                       yerr=g[f"{k}_std"], marker="o", capsize=3, label=mname, color=c)
    ax[i].set_xlabel("Train:test split"); ax[i].set_ylabel(f"Mean {lab} over 20 seeds (+/- SD)")
    ax[i].set_title(f"({'ab'[i]}) {lab} vs split"); ax[i].legend()
fig.tight_layout(); fig.savefig(PLOTS / "split_study.png"); plt.close(fig)
# paired RF-vs-XGB difference at 80:20 (AUC) over seeds
d = rep[rep.test_size == 0.2].pivot(index="seed", columns="model", values="roc_auc")
diff = d["Random Forest"] - d["XGBoost"]
print(f"\n80:20 default AUC RF-XGB diff over 20 seeds: mean {diff.mean():+.4f}, sd {diff.std():.4f}, RF better in {(diff>0).sum()}/20")
save_json({"rf_minus_xgb_auc_80_20": {"mean": diff.mean(), "sd": diff.std(), "rf_wins": int((diff > 0).sum())}},
          METRICS / "paired_diff_80_20.json")
