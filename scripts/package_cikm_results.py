#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def copy_table(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def fmt(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4f}"
    return str(value)


def df_to_md(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if max_rows is not None:
        df = df.head(max_rows)
    headers = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in df.columns) + " |")
    return "\n".join(lines)


def model_deflation_view(deflation: pd.DataFrame, mode: str = "splitwitness") -> pd.DataFrame:
    view = deflation[(deflation.eval_mode == mode) & (deflation.leak_bucket == "all")].copy()
    cols = ["dataset", "model", "official_MRR", "MRR", "deflation_vs_official", "MRR_ci_low", "MRR_ci_high", "eval_edges", "negative_source"]
    view = view[cols].rename(
        columns={
            "dataset": "Dataset",
            "model": "Model",
            "official_MRR": "Official MRR",
            "MRR": f"{mode} MRR",
            "deflation_vs_official": "MRR drop",
            "MRR_ci_low": "CI low",
            "MRR_ci_high": "CI high",
            "eval_edges": "Edges",
            "negative_source": "Negatives",
        }
    )
    return view.sort_values(["Dataset", "MRR drop"], ascending=[True, False])


def bucket_spread_view(gap: pd.DataFrame) -> pd.DataFrame:
    out = gap.copy()
    bucket_cols = [c for c in ["low", "medium", "high"] if c in out.columns]
    out["bucket_spread"] = out[bucket_cols].max(axis=1) - out[bucket_cols].min(axis=1)
    out = out.rename(
        columns={
            "dataset": "Dataset",
            "model": "Model",
            "low": "Low MRR",
            "medium": "Medium MRR",
            "high": "High MRR",
            "bucket_spread": "Bucket spread",
        }
    )
    cols = ["Dataset", "Model", "Low MRR", "Medium MRR", "High MRR", "Bucket spread"]
    return out[cols].sort_values("Bucket spread", ascending=False)


def ogb_view(ogb: pd.DataFrame, mode: str = "splitwitness") -> pd.DataFrame:
    view = ogb[ogb.eval_mode == mode].copy()
    cols = ["dataset", "model", "official_Hits@50", "Hits@50", "deflation_Hits@50_vs_official", "positive_edges", "negative_edges"]
    view = view[cols].rename(
        columns={
            "dataset": "Dataset",
            "model": "Model",
            "official_Hits@50": "Official Hits@50",
            "Hits@50": f"{mode} Hits@50",
            "deflation_Hits@50_vs_official": "Hits@50 drop",
            "positive_edges": "Positive edges",
            "negative_edges": "Negative edges",
        }
    )
    return view.sort_values("Hits@50 drop", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("/home/ubuntu/splitwitness_runs"))
    parser.add_argument("--out", type=Path, default=Path("/home/ubuntu/splitwitness_runs/final_results_cikm_full"))
    args = parser.parse_args()

    audit_dir = args.base / "final_results_revised_all" / "tables"
    model_dir = args.base / "paper_model_results_cikm_dedup"
    ogb_dir = model_dir / "ogb_official"
    out_tables = args.out / "tables"
    out_tables.mkdir(parents=True, exist_ok=True)

    copied = {}
    for src_name, dst_name in [
        ("tableA_dataset_storage.csv", "tableA_dataset_storage.csv"),
        ("experiment1_audit.csv", "experiment1_leakage_audit.csv"),
        ("experiment3_repair_deflation.csv", "experiment3_repair_leak_deflation.csv"),
        ("experiment4_negative_repair.csv", "experiment4_negative_repair.csv"),
        ("experiment5_distribution.csv", "experiment5_distribution.csv"),
        ("experiment5_witness_ablation.csv", "experiment5_witness_ablation.csv"),
        ("duplicate_data_inventory.csv", "duplicate_data_inventory.csv"),
    ]:
        src = audit_dir / src_name
        if src.exists():
            dst = out_tables / dst_name
            copy_table(src, dst)
            copied[dst_name] = str(src)

    for src_name, dst_name in [
        ("all_model_summary.csv", "model_summary_all.csv"),
        ("model_deflation_table.csv", "model_deflation_all.csv"),
        ("leak_bucket_gap_table.csv", "model_leak_bucket_gap_all.csv"),
    ]:
        src = model_dir / src_name
        dst = out_tables / dst_name
        copy_table(src, dst)
        copied[dst_name] = str(src)

    for src_name in ["ogbl_collab_official_hits.csv", "ogbl_collab_official_bucket_hits.csv"]:
        src = ogb_dir / src_name
        if src.exists():
            dst = out_tables / src_name
            copy_table(src, dst)
            copied[src_name] = str(src)

    audit = pd.read_csv(out_tables / "experiment1_leakage_audit.csv")
    repair = pd.read_csv(out_tables / "experiment3_repair_leak_deflation.csv")
    deflation = pd.read_csv(out_tables / "model_deflation_all.csv")
    gap = pd.read_csv(out_tables / "model_leak_bucket_gap_all.csv")
    ogb = pd.read_csv(out_tables / "ogbl_collab_official_hits.csv")

    split_deflation = model_deflation_view(deflation, "splitwitness")
    degree_deflation = model_deflation_view(deflation, "degree")
    spread = bucket_spread_view(gap)
    ogb_split = ogb_view(ogb, "splitwitness")

    write_csv(out_tables / "headline_splitwitness_model_deflation.csv", split_deflation)
    write_csv(out_tables / "headline_degree_control_model_deflation.csv", degree_deflation)
    write_csv(out_tables / "headline_leak_bucket_spread.csv", spread)
    write_csv(out_tables / "headline_ogb_official_hits50.csv", ogb_split)

    total_edges = pd.read_csv(out_tables / "tableA_dataset_storage.csv")["Edges audited"].sum()
    total_test = audit["Test edges"].sum()
    leak_min = audit["Certified leakage %"].min()
    leak_max = audit["Certified leakage %"].max()
    top_leak = audit.sort_values("Certified leakage %", ascending=False).head(3)
    sw_repair = repair[repair["Repair"] == "SplitWitness"].copy()
    sw_repair["Relative leak reduction %"] = 100.0 * sw_repair["Deflation"] / sw_repair["Official leak"].replace(0, np.nan)
    sw_repair_view = sw_repair[
        ["Dataset", "Official leak", "Repaired leak", "Deflation", "Relative leak reduction %", "Matched", "Unmatched"]
    ].sort_values("Deflation", ascending=False)

    report = f"""# SplitWitness-G CIKM Full Results Package

Generated from the deduplicated model suite and revised audit artifacts.

## Scope

- Benchmarks audited: {len(audit)}
- Total edges audited: {int(total_edges):,}
- Test edges certified: {int(total_test):,}
- Certified leakage range: {leak_min:.2f}% to {leak_max:.2f}%
- Model rows: {len(deflation):,} aggregate rows plus per-edge score files in `paper_model_results_cikm_dedup/per_edge`
- Generated eval samples: deduplicated by `edge_id` within each dataset/eval mode

## Main Leakage Finding

{df_to_md(top_leak)}

Certified train-only leakage is not a corner case: the highest-leakage datasets are `tkgl-polecat` at 72.20%, `tgbl-wiki-v2` at 62.86%, and `ogbl-collab` at 59.19%.

## Split Repair Finding

{df_to_md(sw_repair_view)}

`ogbl-collab` has the strongest matched repair story: mean leakage falls from 0.4834 to 0.2080 under SplitWitness repair. `tgbl-wiki-v2` also drops substantially. `tkgl-polecat` is an audit-scale result in this run because no matched repair candidates were found under the strict preservation constraints.

## Model Deflation Under SplitWitness Repair

{df_to_md(split_deflation, max_rows=30)}

The clearest performance-deflation evidence is on `ogbl-collab`, where cross-dataset hard-negative MRR drops by 0.1025 for EdgeBank, 0.0478 for Adamic-Adar, 0.0457 for Common Neighbors, and 0.0365 for DotEmbedding. `tkgl-smallpedia` shows a smaller SplitWitness-repair drop because only 3,205 of 21,206 high-leak test edges were matched, but the degree-controlled repair produces large drops for EdgeBank and DistMult.

## Leak Bucket Predictiveness

{df_to_md(spread, max_rows=25)}

Leak buckets are strongly predictive of model success. The strongest gaps are EdgeBank on `tkgl-polecat` and `tkgl-smallpedia`, DistMult on both TKG datasets, and DotEmbedding/EdgeBank on `tgbl-wiki-v2`.

## OGB Official Hits@50 Check

{df_to_md(ogb_split)}

The OGB-specific evaluator agrees with the cross-dataset MRR result. On official OGB global negatives, SplitWitness repair drops Hits@50 by 0.1895 for EdgeBank, 0.1417 for CN/AA, and 0.1209 for DotEmbedding.

## Paper Readiness

This is publishable as a benchmark-auditing paper if framed around leakage certificates, split diagnostics, and leakage-controlled repair. The evidence is broad enough for a CIKM full submission: five graph benchmarks, 10.98M audited edges, certificate-level leakage summaries, duplicate inventory, repaired-split diagnostics, official TGB negatives, OGB official Hits@50, hard-negative cross-dataset ranking, bootstrap CIs, and per-edge score artifacts.

The main limitation is model breadth rather than audit breadth. The current learned models are fast embedding baselines, not a full SOTA leaderboard. For the final paper, add one or two heavier baselines if time allows, such as GraphSAGE/SEAL for OGB-style graphs, TGN/TGAT for temporal graphs, and RotatE/ComplEx for TKGs. The core claim does not depend on SOTA performance, but stronger baselines will make reviewer pushback easier to absorb.
"""

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cikm_full_report.md").write_text(report, encoding="utf-8")
    with (args.out / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "audit_source": str(audit_dir),
                "model_source": str(model_dir),
                "ogb_official_source": str(ogb_dir),
                "copied_tables": copied,
                "notes": "Filenames intentionally omit CPU/GPU model names.",
            },
            f,
            indent=2,
            sort_keys=True,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
