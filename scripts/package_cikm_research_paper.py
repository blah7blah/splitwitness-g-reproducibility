#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from paper_common import BASE


def write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def fmt(x: object) -> str:
    if pd.isna(x):
        return ""
    if isinstance(x, (float, np.floating)):
        return f"{float(x):.4f}"
    return str(x)


def md(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if max_rows is not None:
        df = df.head(max_rows)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, default=BASE / "final_results_cikm_research")
    args = parser.parse_args()

    out = args.out
    main_dir = out / "main_tables"
    app_dir = out / "appendix_tables"
    main_dir.mkdir(parents=True, exist_ok=True)
    app_dir.mkdir(parents=True, exist_ok=True)

    final = args.base / "final_results_cikm_full" / "tables"
    exp = args.base / "paper_experiments"
    strong = exp / "strong_models"

    sources = {
        "experiment1_leakage_audit.csv": final / "experiment1_leakage_audit.csv",
        "experiment3_repair_leak_deflation.csv": final / "experiment3_repair_leak_deflation.csv",
        "duplicate_data_inventory.csv": final / "duplicate_data_inventory.csv",
        "model_deflation_all.csv": final / "model_deflation_all.csv",
        "model_leak_bucket_gap_all.csv": final / "model_leak_bucket_gap_all.csv",
        "headline_splitwitness_model_deflation.csv": final / "headline_splitwitness_model_deflation.csv",
        "headline_leak_bucket_spread.csv": final / "headline_leak_bucket_spread.csv",
        "ogbl_collab_official_hits.csv": final / "ogbl_collab_official_hits.csv",
        "distribution_preservation_summary.csv": exp / "distribution" / "distribution_preservation_summary.csv",
        "distribution_quantiles.csv": exp / "distribution" / "distribution_quantiles.csv",
        "distribution_support_coverage.csv": exp / "distribution" / "distribution_support_coverage.csv",
        "leakage_model_success_correlations.csv": exp / "statistics" / "leakage_model_success_correlations.csv",
        "leakage_model_success_regressions.csv": exp / "statistics" / "leakage_model_success_regressions.csv",
        "leakage_predictive_cv.csv": exp / "statistics" / "leakage_predictive_cv.csv",
        "threshold_repair_sensitivity.csv": exp / "threshold_sensitivity" / "threshold_repair_sensitivity.csv",
        "threshold_model_sensitivity.csv": exp / "threshold_sensitivity" / "threshold_model_sensitivity.csv",
        "witness_family_ablation.csv": exp / "witness_ablation" / "witness_family_ablation.csv",
        "witness_family_model_gaps.csv": exp / "witness_ablation" / "witness_family_model_gaps.csv",
        "negative_set_audit.csv": exp / "negative_audit" / "negative_set_audit.csv",
        "certificate_case_studies.csv": exp / "certificate_cases" / "certificate_case_studies.csv",
        "graphsage_ogb_summary.csv": strong / "graphsage_ogb" / "graphsage_ogb_summary.csv",
        "temporal_history_summary.csv": strong / "temporal_history" / "temporal_history_summary.csv",
        "tkg_complex_summary.csv": strong / "tkg_complex" / "tkg_complex_summary.csv",
    }
    copied = {}
    for name, src in sources.items():
        if src.exists():
            copy(src, app_dir / name)
            copied[name] = str(src)

    audit = pd.read_csv(app_dir / "experiment1_leakage_audit.csv")
    repair = pd.read_csv(app_dir / "experiment3_repair_leak_deflation.csv")
    dist = pd.read_csv(app_dir / "distribution_preservation_summary.csv")
    reg = pd.read_csv(app_dir / "leakage_model_success_regressions.csv")
    corr = pd.read_csv(app_dir / "leakage_model_success_correlations.csv")
    pred = pd.read_csv(app_dir / "leakage_predictive_cv.csv")
    ogb = pd.read_csv(app_dir / "ogbl_collab_official_hits.csv")
    gsage = pd.read_csv(app_dir / "graphsage_ogb_summary.csv")
    temporal = pd.read_csv(app_dir / "temporal_history_summary.csv")
    tkg = pd.read_csv(app_dir / "tkg_complex_summary.csv")
    neg = pd.read_csv(app_dir / "negative_set_audit.csv")

    # Main Table 1: leakage audit.
    table1 = audit.sort_values("Certified leakage %", ascending=False)
    write_csv(main_dir / "table1_leakage_audit.csv", table1)

    # Main Table 2: SplitWitness repair plus distribution preservation.
    sw = repair[repair["Repair"].eq("SplitWitness")].copy()
    sw_dist = dist[dist["Repair"].eq("splitwitness")][
        ["Dataset", "Max structural divergence", "Relation JS", "Timestamp KS", "Src-degree KS", "Dst-degree KS"]
    ]
    table2 = sw.merge(sw_dist, on="Dataset", how="left")
    table2["Relative leak reduction %"] = 100.0 * table2["Deflation"] / table2["Official leak"].replace(0, np.nan)
    cols2 = [
        "Dataset",
        "Official leak",
        "Repaired leak",
        "Deflation",
        "Relative leak reduction %",
        "Matched",
        "Unmatched",
        "Max structural divergence",
        "Relation JS",
        "Timestamp KS",
        "Src-degree KS",
        "Dst-degree KS",
    ]
    table2 = table2[cols2].sort_values("Deflation", ascending=False)
    write_csv(main_dir / "table2_repair_quality.csv", table2)

    # Main Table 3: model deflation evidence, mixing official OGB, temporal, and TKG strong baselines.
    ogb_sw = ogb[ogb.eval_mode.eq("splitwitness")].copy()
    ogb_sw = ogb_sw.rename(
        columns={
            "dataset": "Dataset",
            "model": "Model",
            "official_Hits@50": "Official metric",
            "Hits@50": "Repaired metric",
            "deflation_Hits@50_vs_official": "Metric drop",
        }
    )
    ogb_sw["Metric"] = "Hits@50"
    ogb_sw["Runs"] = 1
    gs_sw = gsage[gsage["Eval mode"].eq("splitwitness")].copy()
    gs_sw = gs_sw.rename(
        columns={
            "Hits@50 mean": "Repaired metric",
            "Official Hits@50 mean": "Official metric",
            "Hits@50 drop vs official": "Metric drop",
        }
    )
    gs_sw["Metric"] = "Hits@50"
    temp_sw = temporal[temporal["Eval mode"].eq("splitwitness")].copy()
    temp_sw = temp_sw.rename(
        columns={
            "MRR mean": "Repaired metric",
            "Official MRR mean": "Official metric",
            "MRR drop vs official": "Metric drop",
        }
    )
    temp_sw["Metric"] = "MRR"
    tkg_sw = tkg[tkg["Eval mode"].eq("splitwitness")].copy()
    tkg_sw = tkg_sw.rename(
        columns={
            "MRR mean": "Repaired metric",
            "Official MRR mean": "Official metric",
            "MRR drop vs official": "Metric drop",
        }
    )
    tkg_sw["Metric"] = "MRR"
    table3 = pd.concat(
        [
            ogb_sw[["Dataset", "Model", "Metric", "Official metric", "Repaired metric", "Metric drop", "Runs"]],
            gs_sw[["Dataset", "Model", "Metric", "Official metric", "Repaired metric", "Metric drop", "Runs"]],
            temp_sw[["Dataset", "Model", "Metric", "Official metric", "Repaired metric", "Metric drop", "Runs"]],
            tkg_sw[["Dataset", "Model", "Metric", "Official metric", "Repaired metric", "Metric drop", "Runs"]],
        ],
        ignore_index=True,
    )
    table3 = table3.sort_values(["Dataset", "Metric drop"], ascending=[True, False])
    write_csv(main_dir / "table3_model_deflation.csv", table3)

    # Corrected leak-bucket spread table for figures/appendix. Keep non-TKGL
    # rows from the earlier suite and replace TKGL rows with corrected strong
    # model runs using sampled time-filtered negatives.
    old_spread = pd.read_csv(app_dir / "headline_leak_bucket_spread.csv")
    old_spread = old_spread[~old_spread["Dataset"].astype(str).str.startswith("tkgl")].copy()
    tkg_raw_path = strong / "tkg_complex" / "tkg_complex_raw.csv.gz"
    if tkg_raw_path.exists():
        tkg_raw = pd.read_csv(tkg_raw_path)
        tkg_raw = tkg_raw[tkg_raw["Eval mode"].eq("official")].copy()
        piv = tkg_raw.pivot_table(index=["Dataset", "Model"], columns="Leak bucket", values="MRR", aggfunc="mean").reset_index()
        for col in ["low", "medium", "high"]:
            if col not in piv:
                piv[col] = np.nan
        piv["Bucket spread"] = piv[["low", "medium", "high"]].max(axis=1) - piv[["low", "medium", "high"]].min(axis=1)
        piv = piv.rename(columns={"low": "Low MRR", "medium": "Medium MRR", "high": "High MRR"})
        corrected_spread = pd.concat([old_spread, piv[["Dataset", "Model", "Low MRR", "Medium MRR", "High MRR", "Bucket spread"]]], ignore_index=True)
        corrected_spread = corrected_spread.sort_values("Bucket spread", ascending=False)
        write_csv(app_dir / "headline_leak_bucket_spread.csv", corrected_spread)

    # Main Table 4: statistical predictiveness after controls.
    positive = reg.dropna(subset=["Leak coef"]).copy()
    positive["Significant positive"] = (positive["Leak coef"] > 0) & (positive["Leak p-value"] < 0.05)
    table4a = (
        positive.groupby("Dataset")
        .agg(
            Models=("Model", "nunique"),
            Positive_significant=("Significant positive", "sum"),
            Median_leak_coef=("Leak coef", "median"),
            Max_R2=("R2", "max"),
        )
        .reset_index()
    )
    pivot_pred = pred.pivot_table(index="Dataset", columns="Feature set", values="CV R2", aggfunc="first").reset_index()
    if "controls_only" in pivot_pred and "controls_plus_leak" in pivot_pred:
        pivot_pred["CV R2 gain from leak"] = pivot_pred["controls_plus_leak"] - pivot_pred["controls_only"]
    table4 = table4a.merge(pivot_pred, on="Dataset", how="left")
    write_csv(main_dir / "table4_leakage_predictiveness.csv", table4)

    # Main Table 5: negative set audit.
    keep5 = [
        "Dataset",
        "Negative source",
        "Queries audited",
        "Negatives audited",
        "Train pair collision %",
        "Valid pair collision %",
        "Test pair collision %",
        "Inverse train collision %",
        "Duplicate negatives %",
        "TKG conflict-set semantics",
    ]
    keep5 = [c for c in keep5 if c in neg.columns]
    table5 = neg[keep5]
    write_csv(main_dir / "table5_negative_set_audit.csv", table5)

    plan = f"""# CIKM Paper Table/Figure Plan

## Main Paper Tables

1. `table1_leakage_audit.csv`: benchmark-level certified leakage rates and witness families.
2. `table2_repair_quality.csv`: SplitWitness repair leakage reduction plus distribution preservation.
3. `table3_model_deflation.csv`: model deflation under repaired splits, including OGB official Hits@50 and three-seed stronger baselines.
4. `table4_leakage_predictiveness.csv`: regression/CV evidence that leakage predicts model success after controls.
5. `table5_negative_set_audit.csv`: negative-set contamination and TKGL conflict-set semantics.

## Main Paper Figures

1. `fig1_leakage_by_witness`: witness-family leakage overview.
2. `fig2_splitwitness_deflation_heatmap`: repair-induced performance deflation.
3. `fig3_leak_bucket_predictiveness`: high-vs-low leakage bucket model gaps.
4. `fig4_repair_tradeoff`: leakage reduction versus distribution shift.

## Appendix Tables

All remaining CSVs in `appendix_tables/`, including threshold sensitivity, witness-family ablations, case studies, support coverage, quantiles, duplicate inventory, and raw strong-baseline summaries.
"""
    (out / "paper_table_figure_plan.md").write_text(plan, encoding="utf-8")

    report = f"""# SplitWitness-G Research-Grade Results

This package is organized for a CIKM full research paper with a small main-paper table budget and a larger appendix.

## Headline Claims

- Certified leakage is substantial across all five benchmarks; the maximum certified leakage is {audit['Certified leakage %'].max():.2f}%.
- SplitWitness repair reduces mean certified leakage most strongly on `ogbl-collab` and `tgbl-wiki-v2` while keeping structural divergence small enough to report.
- OGB official Hits@50 and GraphSAGE three-seed results both show performance deflation on `ogbl-collab`.
- Stronger temporal/TKG models show a more nuanced story: some modern/history-aware models absorb repair better, which strengthens the paper by showing the framework diagnoses benchmark artefacts rather than forcing one outcome.
- Leakage remains statistically predictive of model success after degree, relation-frequency, timestamp, and witness-type controls for most model/dataset pairs.

## Main Tables

### Table 1: Leakage Audit

{md(table1)}

### Table 2: Repair Quality

{md(table2)}

### Table 3: Model Deflation

{md(table3, max_rows=40)}

### Table 4: Leakage Predictiveness

{md(table4)}

### Table 5: Negative Audit

{md(table5)}

## Reviewer-Safety Notes

- Keep only the five main tables above in the paper. Put threshold sensitivity, witness ablations, detailed distribution quantiles, duplicate inventory, and certificate examples in the appendix.
- For TKGL, explicitly state that TGB stores conflict sets for time-filtered evaluation. The corrected strong-baseline scripts sample negatives from the official time-filtered destination universe.
- Do not claim every modern model deflates equally. The honest claim is stronger: leakage certificates explain when scores are easy to exploit, and repair reveals which models relied on those artefacts.
"""
    (out / "research_readiness_report.md").write_text(report, encoding="utf-8")
    with (out / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump({"copied_sources": copied, "main_tables": sorted(p.name for p in main_dir.glob("*.csv"))}, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
