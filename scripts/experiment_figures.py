#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from paper_common import BASE


PALETTE = {
    "duplicate": "#4477AA",
    "inverse": "#66CCEE",
    "composition": "#228833",
    "recurrence": "#CCBB44",
    "popularity": "#EE6677",
    "other": "#AA3377",
}


def save(fig: plt.Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=240, bbox_inches="tight")
    fig.savefig(out / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def leakage_stacked(tables: Path, out: Path) -> None:
    audit = pd.read_csv(tables / "experiment1_leakage_audit.csv")
    long = []
    mapping = {
        "Duplicate %": "duplicate",
        "Inverse %": "inverse",
        "Composition %": "composition",
        "Recurrence %": "recurrence",
        "Popularity %": "popularity",
    }
    for _, row in audit.iterrows():
        for col, label in mapping.items():
            long.append({"Dataset": row["Dataset"], "Witness": label, "Rate": row[col]})
    df = pd.DataFrame(long)
    pivot = df.pivot_table(index="Dataset", columns="Witness", values="Rate", fill_value=0)
    pivot = pivot.loc[audit.sort_values("Certified leakage %", ascending=False)["Dataset"]]
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    bottom = np.zeros(len(pivot))
    for witness in ["duplicate", "inverse", "composition", "recurrence", "popularity"]:
        vals = pivot.get(witness, pd.Series(0, index=pivot.index)).to_numpy()
        ax.bar(pivot.index, vals, bottom=bottom, label=witness, color=PALETTE[witness], width=0.72)
        bottom += vals
    ax.plot(pivot.index, audit.set_index("Dataset").loc[pivot.index, "Certified leakage %"], color="black", marker="o", linewidth=1.6, label="certified")
    ax.set_ylabel("Test edges certified (%)")
    ax.set_xlabel("")
    ax.set_ylim(0, max(100, bottom.max() * 1.1))
    ax.tick_params(axis="x", rotation=25)
    ax.legend(ncol=3, frameon=False, fontsize=8, loc="upper right")
    sns.despine(ax=ax)
    save(fig, out, "fig1_leakage_by_witness")


def deflation_heatmap(tables: Path, out: Path) -> None:
    main_table = tables.parent / "main_tables" / "table3_model_deflation.csv"
    if main_table.exists():
        df = pd.read_csv(main_table)
        pivot = df.pivot_table(index="Dataset", columns="Model", values="Metric drop", aggfunc="first")
    else:
        df = pd.read_csv(tables / "headline_splitwitness_model_deflation.csv")
        pivot = df.pivot_table(index="Dataset", columns="Model", values="MRR drop", aggfunc="first")
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    sns.heatmap(pivot, cmap="RdBu_r", center=0, annot=True, fmt=".3f", linewidths=0.5, ax=ax, cbar_kws={"label": "MRR drop"})
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Performance deflation after SplitWitness repair")
    save(fig, out, "fig2_splitwitness_deflation_heatmap")


def bucket_spread(tables: Path, out: Path) -> None:
    df = pd.read_csv(tables / "headline_leak_bucket_spread.csv").head(20)
    df["Label"] = df["Dataset"] + " / " + df["Model"]
    fig, ax = plt.subplots(figsize=(7.4, 6.0))
    sns.barplot(df, y="Label", x="Bucket spread", color="#4477AA", ax=ax)
    ax.set_xlabel("MRR spread between leak buckets")
    ax.set_ylabel("")
    sns.despine(ax=ax)
    save(fig, out, "fig3_leak_bucket_predictiveness")


def repair_tradeoff(tables: Path, out: Path) -> None:
    dist = pd.read_csv(tables / "distribution_preservation_summary.csv")
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    sns.scatterplot(
        dist,
        x="Max structural divergence",
        y="Leak reduction",
        hue="Repair",
        style="Dataset",
        s=90,
        ax=ax,
    )
    ax.set_xlabel("Max distribution divergence")
    ax.set_ylabel("Mean certified leakage reduction")
    ax.axhline(0, color="black", linewidth=0.7)
    ax.axvline(0, color="black", linewidth=0.7)
    ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    sns.despine(ax=ax)
    save(fig, out, "fig4_repair_tradeoff")


def regression_forest(tables: Path, out: Path) -> None:
    reg = pd.read_csv(tables / "leakage_model_success_regressions.csv")
    reg = reg.dropna(subset=["Leak coef"]).copy()
    reg = reg.sort_values("Leak coef", ascending=False).head(30)
    reg["Label"] = reg["Dataset"] + " / " + reg["Model"]
    fig, ax = plt.subplots(figsize=(7.4, 6.0))
    y = np.arange(len(reg))
    ax.errorbar(
        reg["Leak coef"],
        y,
        xerr=[reg["Leak coef"] - reg["Leak CI low"], reg["Leak CI high"] - reg["Leak coef"]],
        fmt="o",
        color="#4477AA",
        ecolor="#999999",
        elinewidth=1,
        capsize=2,
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(reg["Label"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Regression coefficient for witness strength")
    ax.set_ylabel("")
    sns.despine(ax=ax)
    save(fig, out, "fig5_leakage_regression_coefficients")


def negative_audit_plot(tables: Path, out: Path) -> None:
    p = tables / "negative_set_audit.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    cols = [c for c in df.columns if c.endswith("collision %") or c == "Positive tail included %"]
    long = df.melt(id_vars=["Dataset"], value_vars=cols, var_name="Issue", value_name="Rate")
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    sns.barplot(long, x="Dataset", y="Rate", hue="Issue", ax=ax)
    ax.set_ylabel("Audited negatives (%)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    sns.despine(ax=ax)
    save(fig, out, "appendix_negative_set_audit")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", type=Path, default=BASE / "final_results_cikm_research" / "appendix_tables")
    parser.add_argument("--out", type=Path, default=BASE / "final_results_cikm_research" / "figures")
    args = parser.parse_args()
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)
    leakage_stacked(args.tables, args.out)
    deflation_heatmap(args.tables, args.out)
    bucket_spread(args.tables, args.out)
    repair_tradeoff(args.tables, args.out)
    regression_forest(args.tables, args.out)
    negative_audit_plot(args.tables, args.out)


if __name__ == "__main__":
    main()
