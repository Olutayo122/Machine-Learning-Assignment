"""Head-to-head ChatGPT vs Claude comparison from the two implementations' SAVED outputs.
Run from repo root: python compare_chatgpt_vs_claude.py   (needs both implementations' results)"""
import json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path(__file__).resolve().parent; OUT = R / "results" / "comparison"; OUT.mkdir(parents=True, exist_ok=True)
G = R / "chatgpt_implementation"; C = R / "results" / "claude" / "metrics"

# 1. cleaned data identical?
g = pd.read_csv(G / "data" / "cleaned_dataset.csv"); c = pd.read_csv(R / "data" / "cleaned_dataset.csv"); g.columns = c.columns
same = g.shape == c.shape and (g.isna().values == c.isna().values).all() and np.nanmax(np.abs(g.values - c.values)) == 0
print("Cleaned datasets identical cell-by-cell:", bool(same), g.shape)

gp = pd.read_csv(G / "results" / "chatgpt" / "metrics" / "model_comparison.csv")
rows = []
for _, r in gp.iterrows():
    for m, v in (("Random Forest", "Random Forest"), ("XGBoost", "XGBoost")):
        for var in ("default", "tuned"):
            rows.append({"tool": "ChatGPT", "model": m, "split": r.split.replace("_", ":"), "variant": var, "metric": r.metric, "value": r[f"{v}_{var}"]})
S = {t: json.load(open(C / f"{t}_summary.json")) for t in ("rf", "xgb")}
for t, m in (("rf", "Random Forest"), ("xgb", "XGBoost")):
    for sp, res in S[t].items():
        for var in ("default", "tuned"):
            for k in ("accuracy", "f1", "pr_auc", "precision", "recall", "roc_auc"):
                rows.append({"tool": "Claude", "model": m, "split": sp.replace("_", ":"), "variant": var, "metric": k, "value": res[f"{var}_test"][k]})
long = pd.DataFrame(rows); long.to_csv(OUT / "chatgpt_vs_claude_long.csv", index=False)
wide = long.pivot_table(index=["model", "split", "variant", "metric"], columns="tool", values="value").reset_index()
wide["claude_minus_chatgpt"] = wide["Claude"] - wide["ChatGPT"]; wide.round(4).to_csv(OUT / "chatgpt_vs_claude_wide.csv", index=False)
print(wide[wide.variant == "tuned"].round(3).to_string())

# 3. tuning effort
tn = {"ChatGPT": "RandomizedSearchCV n_iter=2, scoring average_precision (same 2 candidates in both splits)",
      "Claude": "RandomizedSearchCV n_iter=40, scoring roc_auc"}
gparams = {f"{m}_{s}": json.load(open(G / "results" / "chatgpt" / "metrics" / f"{m}_metrics_{s}.json"))["best_parameters"] for m in ("rf", "xgb") for s in ("80_20", "70_30")}
print("\nChatGPT best params identical across splits: RF", gparams["rf_80_20"] == gparams["rf_70_30"], "| XGB", gparams["xgb_80_20"] == gparams["xgb_70_30"])
json.dump({"cleaned_identical": bool(same), "tuning": tn, "chatgpt_best_params": gparams}, open(OUT / "comparison_facts.json", "w"), indent=2, default=str)

plt.rcParams.update({"font.family": "serif", "font.size": 8})
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
for a, met, lab in zip(ax, ("roc_auc", "recall", "f1"), ("ROC-AUC", "Recall (positive)", "F1 (positive)")):
    sub = long[(long.metric == met) & (long.variant == "tuned")]
    labels = [f"{'RF' if m == 'Random Forest' else 'XGB'} {s}" for m in ("Random Forest", "XGBoost") for s in ("80:20", "70:30")]; x = np.arange(4)
    for i, (tool, col) in enumerate((("ChatGPT", "#7f7f7f"), ("Claude", "#c05a2b"))):
        vals = [sub[(sub.tool == tool) & (sub.model == m) & (sub.split == s)].value.iloc[0] for m in ("Random Forest", "XGBoost") for s in ("80:20", "70:30")]
        a.bar(x + (i - .5) * .38, vals, .38, color=col, label=tool)
    a.set_xticks(x, labels, rotation=30, ha="right"); a.set_title(lab); a.set_ylim(0.4, 1.0)
ax[0].legend(fontsize=7, ncol=2, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "chatgpt_vs_claude_tuned.png", dpi=220)
