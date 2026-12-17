"""Exploratory data analysis and labelled plots for the cleaned dataset."""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ml_common import DATA_FILE, PLOTS, ensure_dirs, load_xy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default=None)
    args = parser.parse_args()
    ensure_dirs()
    X, y, target = load_xy(args.target)
    df = X.copy()
    df[target] = y

    print("Shape:", df.shape)
    print("\nDtypes:\n", df.dtypes)
    print("\nDescriptive statistics:\n", df.describe(include="all").T)
    print("\nMissing values:\n", df.isna().sum())
    print("\nClass counts:\n", y.value_counts())
    print("\nClass proportions:\n", y.value_counts(normalize=True))
    print("\nDuplicate rows:", df.duplicated().sum())

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    if not numeric:
        raise ValueError("No numeric features available for EDA.")
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x=target, hue=target, legend=False)
    plt.title("Diabetes Outcome Class Distribution")
    plt.xlabel("Outcome (0 = negative, 1 = positive)")
    plt.ylabel("Number of observations")
    plt.tight_layout()
    plt.savefig(PLOTS / "eda_01_class_distribution.png", dpi=250)
    plt.close()

    missing = X.isna().sum().sort_values(ascending=False)
    plt.figure(figsize=(9, 5))
    sns.barplot(x=missing.values, y=missing.index, color="steelblue")
    plt.title("Missing Values by Clinical Feature")
    plt.xlabel("Missing observations")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(PLOTS / "eda_02_missing_values.png", dpi=250)
    plt.close()

    ncols = 2
    nrows = int(np.ceil(len(numeric) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4*nrows))
    axes = np.array(axes).reshape(-1)
    for i, col in enumerate(numeric):
        sns.histplot(data=X, x=col, kde=True, color="steelblue", ax=axes[i])
        axes[i].set_title(f"Distribution: {col}")
    for ax in axes[len(numeric):]:
        ax.set_visible(False)
    fig.suptitle("Clinical Feature Distributions", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS / "eda_03_feature_distributions.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4*nrows))
    axes = np.array(axes).reshape(-1)
    for i, col in enumerate(numeric):
        plot_df = df[[target, col]].dropna()
        sns.boxplot(data=plot_df, x=target, y=col, hue=target,
                    legend=False, ax=axes[i])
        axes[i].set_title(f"{col} by Diabetes Outcome")
        axes[i].set_xlabel("Outcome")
    for ax in axes[len(numeric):]:
        ax.set_visible(False)
    fig.suptitle("Clinical Feature Boxplots by Class", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS / "eda_04_boxplots_by_class.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    corr = df[numeric + [target]].corr(method="spearman")
    plt.figure(figsize=(11, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Spearman Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(PLOTS / "eda_05_correlation_heatmap.png", dpi=250)
    plt.close()

    # 6: IQR outlier counts (flag only)
    records = []
    for col in numeric:
        s = X[col].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3-q1
        lo, hi = (q1-1.5*iqr, q3+1.5*iqr) if iqr else (q1, q3)
        count = int(((s < lo) | (s > hi)).sum())
        records.append({"feature": col, "lower_bound": lo, "upper_bound": hi,
                        "outlier_count": count,
                        "outlier_percent": 100*count/len(s) if len(s) else 0})
    outliers = pd.DataFrame(records)
    outliers.to_csv(PLOTS.parent / "eda_outlier_analysis.csv", index=False)
    plt.figure(figsize=(10, 5))
    sns.barplot(data=outliers, x="feature", y="outlier_count", color="darkorange")
    plt.title("IQR Outlier Counts by Feature (Flagged, Not Removed)")
    plt.xlabel("Feature")
    plt.ylabel("Outlier count")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS / "eda_06_outlier_analysis.png", dpi=250)
    plt.close()

    zeros = pd.DataFrame({
        "feature": numeric,
        "zero_count": [(X[c] == 0).sum() for c in numeric],
        "zero_percent": [100*(X[c] == 0).sum()/X[c].notna().sum()
                         if X[c].notna().sum() else 0 for c in numeric]
    })
    zeros.to_csv(PLOTS.parent / "eda_zero_value_analysis.csv", index=False)
    plt.figure(figsize=(10, 5))
    sns.barplot(data=zeros, x="feature", y="zero_count", color="slateblue")
    plt.title("Zero Values by Clinical Feature")
    plt.xlabel("Feature")
    plt.ylabel("Zero count")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS / "eda_07_zero_values.png", dpi=250)
    plt.close()

    print("\nEDA plots saved to:", PLOTS)

if __name__ == "__main__":
    main()
