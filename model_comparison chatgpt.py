"""Combine saved Random Forest and XGBoost test metrics and plot comparisons."""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ml_common import METRICS, PLOTS, ensure_dirs

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--show",action="store_true",
                        help="Print the comparison table.")
    args=parser.parse_args()
    ensure_dirs()
    inputs=[
        METRICS/"random_forest_metrics_long.csv",
        METRICS/"xgboost_metrics_long.csv"
    ]
    missing=[str(p) for p in inputs if not p.exists()]
    if missing:
        raise FileNotFoundError("Run both model scripts first. Missing: "+", ".join(missing))
    df=pd.concat([pd.read_csv(p) for p in inputs],ignore_index=True)
    wide=df.pivot_table(index=["split","metric"],
        columns=["model","configuration"],values="value").reset_index()
    wide.columns = [
        "_".join(str(part) for part in col if str(part) != "")
        if isinstance(col, tuple) else str(col)
        for col in wide.columns
    ]
    df.to_csv(METRICS/"model_comparison_long.csv",index=False)
    wide.to_csv(METRICS/"model_comparison.csv",index=False)

    if args.show:
        print("\nMODEL COMPARISON (test metrics)")
        print(wide.to_string(index=False))

    # Plot all six requested metrics, grouped by model and configuration.
    sns.set_theme(style="whitegrid")
    metrics=["accuracy","precision","recall","f1","roc_auc","pr_auc"]
    for split in sorted(df["split"].unique()):
        subset=df[df["split"]==split]
        fig,axes=plt.subplots(2,3,figsize=(15,8))
        axes=axes.flatten()
        for ax,metric in zip(axes,metrics):
            part=subset[subset["metric"]==metric]
            sns.barplot(data=part,x="model",y="value",hue="configuration",
                        ax=ax,errorbar=None)
            ax.set_title(metric.replace("_"," ").upper())
            ax.set_xlabel("")
            ax.set_ylabel("Test score")
            ax.set_ylim(0,1)
        fig.suptitle(f"Random Forest vs XGBoost - {split} Test Metrics")
        fig.tight_layout()
        fig.savefig(PLOTS/f"model_comparison_{split}.png",dpi=250,bbox_inches="tight")
        plt.close(fig)

    # Focused PR-AUC and recall chart for imbalanced screening context.
    focus=df[df["metric"].isin(["recall","pr_auc"])]
    plt.figure(figsize=(10,5))
    sns.barplot(data=focus,x="metric",y="value",hue="model",
                errorbar=None, gap=0.1)
    plt.ylim(0,1)
    plt.title("Screening-Oriented Model Comparison: Recall and PR-AUC")
    plt.xlabel("Metric"); plt.ylabel("Test score")
    plt.tight_layout()
    plt.savefig(PLOTS/"model_comparison_screening_metrics.png",dpi=250)
    plt.close()
    print("Saved comparison table:",METRICS/"model_comparison.csv")
    print("Saved comparison plots in:",PLOTS)

if __name__=="__main__":
    main()
