"""
Step 2 - Exploratory data analysis (Claude implementation).
Run from the repository root:   python claude_implementation/eda.py
Produces labelled figures in results/claude/plots/ and tables in results/claude/metrics/.
EDA uses the cleaned data BEFORE imputation (NaNs are shown, not hidden).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from common import (PLOTS, METRICS, FEATURES, TARGET, CLASS_NAMES, PALETTE, CLEAN_CSV)
from data_cleaning import load_raw, quality_report

df = pd.read_csv(CLEAN_CSV)
df["Class"] = df[TARGET].map({0: "Negative", 1: "Positive"})
pal = {k: PALETTE[k] for k in CLASS_NAMES}

print("Shape:", df[FEATURES + [TARGET]].shape)
print("\nDtypes:\n", df[FEATURES + [TARGET]].dtypes.to_string())
desc = df[FEATURES].describe().T
desc["missing"] = df[FEATURES].isna().sum()
desc["missing_pct"] = (100 * desc["missing"] / len(df)).round(1)
desc["skew"] = df[FEATURES].skew()
desc.round(3).to_csv(METRICS / "descriptive_statistics.csv")
print("\nDescriptive statistics:\n", desc.round(2).to_string())

counts = df["Class"].value_counts().reindex(CLASS_NAMES)
fig, ax = plt.subplots(figsize=(4.2, 3.4))
bars = ax.bar(CLASS_NAMES, counts.values, color=[pal[c] for c in CLASS_NAMES])
for b, v in zip(bars, counts.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 6, f"{v} ({100*v/len(df):.1f}%)", ha="center")
ax.set_ylabel("Number of patients"); ax.set_title("Target class distribution")
ax.set_ylim(0, counts.max() * 1.15)
fig.tight_layout(); fig.savefig(PLOTS / "eda_01_class_distribution.png"); plt.close(fig)
print(f"\nImbalance ratio (neg:pos) = {counts['Negative']/counts['Positive']:.2f}:1")

# ---- 2. missingness before vs after cleaning ---------------------------------------
raw = load_raw()
n_raw = len(raw)
raw_num = {c: pd.to_numeric(raw[c], errors="coerce") for c in FEATURES}
fmt_only = {c: int((raw_num[c].isna() & raw[c].notna()).sum()) for c in FEATURES}  # text cells (mostly fixable)
miss_after = df[FEATURES].isna().sum()
zero_raw = {c: int((raw_num[c] == 0).sum()) if c != "Pregnancies" else 0 for c in FEATURES}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
x = np.arange(len(FEATURES)); w = 0.38
ax[0].bar(x - w/2, [fmt_only[c] for c in FEATURES], w, color="#7f7f7f",
          label="Text-formatted cells in raw file")
ax[0].bar(x + w/2, [int(raw[c].isna().sum()) for c in FEATURES], w, color="#c0504d",
          label="Truly empty cells in raw file")
ax[0].set_xticks(x, FEATURES, rotation=45, ha="right"); ax[0].set_ylabel("Number of cells")
ax[0].set_title("(a) Raw file: format problems vs empty cells"); ax[0].legend(fontsize=7)
ax[1].bar(x, miss_after.values, color="#1f4e79")
for i, v in enumerate(miss_after.values):
    ax[1].text(i, v + 5, f"{100*v/len(df):.1f}%", ha="center", fontsize=7)
ax[1].set_xticks(x, FEATURES, rotation=45, ha="right"); ax[1].set_ylabel("Missing values")
ax[1].set_title("(b) After cleaning: genuinely missing")
fig.tight_layout(); fig.savefig(PLOTS / "eda_02_missingness_before_after.png"); plt.close(fig)

fig, axes = plt.subplots(2, 4, figsize=(11, 5))
for ax, c in zip(axes.ravel(), FEATURES):
    sns.histplot(data=df, x=c, hue="Class", palette=pal, bins=25, kde=True, stat="density",
                 common_norm=False, ax=ax, alpha=0.45, legend=(c == FEATURES[0]))
    ax.set_title(f"{c}  (skew {df[c].skew():.2f})", fontsize=9); ax.set_ylabel("Density")
fig.suptitle("Feature distributions by class (missing values excluded)", y=1.0)
fig.tight_layout(); fig.savefig(PLOTS / "eda_03_histograms.png"); plt.close(fig)

fig, axes = plt.subplots(2, 4, figsize=(11, 5))
for ax, c in zip(axes.ravel(), FEATURES):
    sns.boxplot(data=df, x="Class", y=c, hue="Class", palette=pal, order=CLASS_NAMES,
                ax=ax, fliersize=2.5, legend=False)
    ax.set_title(c, fontsize=9); ax.set_xlabel("")
fig.suptitle("Boxplots by class (points beyond 1.5 x IQR are outliers)", y=1.0)
fig.tight_layout(); fig.savefig(PLOTS / "eda_04_boxplots.png"); plt.close(fig)

corr = df[FEATURES + [TARGET]].corr(method="spearman", min_periods=30)
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
fig, ax = plt.subplots(figsize=(6.6, 5.4))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax,
            cbar_kws={"label": "Spearman correlation"}, annot_kws={"size": 8})
ax.set_title("Spearman correlation matrix (pairwise-complete)")
fig.tight_layout(); fig.savefig(PLOTS / "eda_05_correlation_heatmap.png"); plt.close(fig)
corr.round(3).to_csv(METRICS / "correlation_spearman.csv")

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, (a, b) in zip(axes, [("Glucose", "BMI"), ("Age", "Pregnancies"), ("Glucose", "Insulin")]):
    sns.scatterplot(data=df, x=a, y=b, hue="Class", palette=pal, s=14, alpha=0.6, ax=ax,
                    legend=(a == "Glucose" and b == "BMI"))
    ax.set_title(f"{a} vs {b}", fontsize=10)
fig.suptitle("Pairwise feature relationships coloured by class", y=1.02)
fig.tight_layout(); fig.savefig(PLOTS / "eda_06_feature_relationships.png"); plt.close(fig)

# ---- 7. outlier analysis (IQR) ------------------------------------------------------
out = pd.read_csv(METRICS / "outlier_screen_iqr.csv")
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.barh(out["column"], out["pct_outliers"], color="#1f4e79")
for i, v in enumerate(out["pct_outliers"]):
    ax.text(v + 0.1, i, f"{v}%", va="center", fontsize=8)
ax.set_xlabel("Share of non-missing values outside 1.5 x IQR fences (%)")
ax.set_title("Outlier screen after cleaning"); ax.invert_yaxis()
fig.tight_layout(); fig.savefig(PLOTS / "eda_07_outlier_screen.png"); plt.close(fig)

# ---- 8. statistical tests: feature vs class ----------------------------------------
rows = []
for c in FEATURES:
    a = df.loc[df[TARGET] == 1, c].dropna(); b = df.loc[df[TARGET] == 0, c].dropna()
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    rows.append({"feature": c, "median_pos": a.median(), "median_neg": b.median(),
                 "mannwhitney_p": p, "auc_single_feature": u / (len(a) * len(b))})
tests = pd.DataFrame(rows).sort_values("auc_single_feature", ascending=False)
tests.to_csv(METRICS / "feature_vs_class_tests.csv", index=False)
print("\nFeature vs class (Mann-Whitney U; auc = P(pos>neg)):\n", tests.round(4).to_string())
print("\nTop |Spearman| with target:\n",
      corr[TARGET].drop(TARGET).abs().sort_values(ascending=False).round(3).to_string())
print("\nEDA figures saved to", PLOTS)
