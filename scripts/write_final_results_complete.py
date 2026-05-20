#!/usr/bin/env python3
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd


ROOT = Path("/home/ubuntu")
FINAL = ROOT / "splitwitness_runs" / "final_results_cikm_research"
CORRECTED = ROOT / "splitwitness_runs" / "paper_experiments" / "witness_balanced_full_corrected"
APPENDIX = FINAL / "appendix_tables"
TABLES = FINAL / "final_witness_balanced_tables"


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def fmt(df: pd.DataFrame, ndigits: int = 4) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else round(float(x), ndigits))
    return out


def md(df: pd.DataFrame, ndigits: int = 4) -> str:
    out = fmt(df, ndigits)
    cols = list(out.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in out.iterrows():
        vals = ["" if pd.isna(row[c]) else str(row[c]) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def copy_corrected_tables() -> None:
    APPENDIX.mkdir(parents=True, exist_ok=True)
    for name in [
        "matching_summary_all.csv",
        "shortcut_separability_all.csv",
        "tree_shortcut_separability_all.csv",
        "balance_diagnostics_all.csv",
        "model_sri_pairwise_all.csv",
        "channel_ablation_all.csv",
        "matching_sensitivity_all.csv",
    ]:
        src = CORRECTED / name
        if src.exists():
            dst = APPENDIX / f"corrected_witness_balanced_{name}"
            shutil.copyfile(src, dst)


def build_tables() -> dict[str, pd.DataFrame]:
    TABLES.mkdir(parents=True, exist_ok=True)
    leakage = read(FINAL / "main_tables" / "table1_leakage_audit.csv")
    repair = read(FINAL / "main_tables" / "table2_repair_quality.csv")
    model_deflation = read(FINAL / "main_tables" / "table3_model_deflation.csv")
    extra_deflation = read(APPENDIX / "extra_reviewer_model_deflation.csv")
    negative_audit = read(FINAL / "main_tables" / "table5_negative_set_audit.csv")
    shortcut = read(CORRECTED / "shortcut_separability_all.csv")
    tree = read(CORRECTED / "tree_shortcut_separability_all.csv")
    balance = read(CORRECTED / "balance_diagnostics_all.csv")
    matching = read(CORRECTED / "matching_summary_all.csv")
    sri = read(CORRECTED / "model_sri_pairwise_all.csv")
    channel = read(CORRECTED / "channel_ablation_all.csv")
    sensitivity = read(CORRECTED / "matching_sensitivity_all.csv")
    family = read(APPENDIX / "witness_family_ablation.csv")

    def auc(dataset: str, eval_set: str, feature_set: str, frame: pd.DataFrame = shortcut) -> float:
        row = frame[(frame["Dataset"].eq(dataset)) & (frame["Eval set"].eq(eval_set)) & (frame["Feature set"].eq(feature_set))]
        return float(row["ROC-AUC"].iloc[0])

    sep_rows = []
    for dataset in leakage["Dataset"]:
        sep_rows.append(
            {
                "Dataset": dataset,
                "Official degree-only AUC": auc(dataset, "official", "degree_only"),
                "Official all-witness AUC": auc(dataset, "official", "all_witness"),
                "Degree-balanced all-witness AUC": auc(dataset, "degree_balanced", "all_witness"),
                "Witness-balanced all-witness AUC": auc(dataset, "witness_balanced", "all_witness"),
                "AUC drop official->witness-balanced": auc(dataset, "official", "all_witness") - auc(dataset, "witness_balanced", "all_witness"),
            }
        )
    table2 = pd.DataFrame(sep_rows)

    tree_comp = tree.pivot(index="Dataset", columns="Eval set", values="ROC-AUC").reset_index()
    tree_comp = tree_comp.rename(
        columns={
            "official": "RF official AUC",
            "degree_balanced": "RF degree-balanced AUC",
            "witness_balanced": "RF witness-balanced AUC",
        }
    )
    tree_comp["RF AUC drop official->witness-balanced"] = tree_comp["RF official AUC"] - tree_comp["RF witness-balanced AUC"]

    table3 = balance[balance["Eval set"].isin(["official", "degree_balanced", "witness_balanced"])][
        ["Dataset", "Eval set", "Coverage %", "Max SMD", "Mean SMD", "Witness-only AUC", "Relation JS", "Timestamp KS", "Src-degree KS", "Dst-degree KS"]
    ].copy()

    match_compact = matching[matching["Eval set"].eq("witness_balanced")][
        ["Dataset", "Positive edges", "Matched negatives", "Coverage %", "Median match distance", "P90 match distance"]
    ].copy()

    table4 = sri[(sri["Eval set"].eq("witness_balanced")) & (sri["Model"].isin(["EdgeBank", "DegreePop", "CommonNeighborsProxy", "AllWitnessLinear"]))][
        ["Dataset", "Model", "Official pairwise accuracy", "Pairwise accuracy", "SRI accuracy", "Official pairwise MRR", "Pairwise MRR", "SRI MRR"]
    ].copy()
    table4 = table4.rename(columns={"Pairwise accuracy": "Witness-balanced pairwise accuracy", "Pairwise MRR": "Witness-balanced pairwise MRR"})

    family_top = (
        family.sort_values(["Dataset", "Mean leak drop"], ascending=[True, False])
        .groupby("Dataset", as_index=False)
        .head(1)[["Dataset", "Ablation", "Edges with family present", "Edges with family strongest", "Mean leak drop"]]
    )

    channel_compact = channel[channel["Balancing"].isin(["random", "degree_balanced", "witness_balanced"])][
        ["Dataset", "Balancing", "Max SMD", "Mean SMD", "Witness-only AUC", "AllWitness SRI accuracy"]
    ].copy()

    sensitivity_compact = sensitivity[sensitivity["Constraint"].isin(["distance_caliper_q0.50", "distance_caliper_q0.90", "distance_caliper_q1.00"])][
        ["Dataset", "Constraint", "Coverage %", "Median distance", "P90 distance"]
    ].copy()

    tables = {
        "table1_leakage_audit": leakage,
        "table2_shortcut_separability_logistic": table2,
        "table2b_shortcut_separability_random_forest": tree_comp,
        "table3_balance_diagnostics": table3,
        "table3b_witness_matching_coverage": match_compact,
        "table4_pairwise_shortcut_reliance": table4,
        "table5_split_repair": repair,
        "table6_repair_model_deflation": model_deflation,
        "table6b_extra_strong_model_deflation": extra_deflation,
        "table7_negative_set_audit": negative_audit,
        "table8_top_witness_family_ablation": family_top,
        "table9_channel_ablation": channel_compact,
        "table10_matching_sensitivity": sensitivity_compact,
    }
    for name, frame in tables.items():
        frame.to_csv(TABLES / f"{name}.csv", index=False)
    return tables


def write_markdown(tables: dict[str, pd.DataFrame]) -> None:
    total_edges = int(tables["table1_leakage_audit"]["Test edges"].sum())
    text = f"""# SplitWitness-G Final Results: Witness-Balanced Counterfactual Evaluation

This document is the final CIKM research-results package generated from `final.md` without modifying `final.md`. It combines the earlier leakage-certificate and split-repair experiments with the newer witness-balanced methodology. The corrected witness-balanced run uses every canonical test positive edge across the five datasets ({total_edges:,} positives total) and constructs one matched negative per positive for each evaluation set.

## Methodology

### Problem

Graph link-prediction benchmarks can be shortcut-separable: held-out positives and candidate negatives may differ in train-only evidence such as degree, recurrence, inverse support, composition paths, relation frequency, temporal recency, or invalid-negative collisions. SplitWitness-G treats these artifacts as observable witness variables rather than hidden caveats.

### Existing SplitWitness-G Audit

The first layer mines per-edge leakage certificates for held-out positives. Each certificate records the strongest witness family, supporting evidence, witness strength, support count, and repair action. The completed certificate families are duplicate/recurrence, inverse or reverse-pair evidence, length-2 composition paths, degree/popularity, and negative-set issues.

### New Witness-Balanced Evaluation

The newer method converts each candidate edge `e = (u, r, v, t)` into a train-only witness signature `W(e)`. The core signature used for separability and matching contains source/destination degree, duplicate and recurrence evidence, inverse support, composition support, popularity, relation frequency, and temporal recency. Negative-validity collisions are kept as a separate hygiene channel so the classifier cannot trivially learn that known test positives are positive labels.

For each positive test edge, SplitWitness-G selects a valid negative edge under graph constraints and nearest-neighbor matching over standardized witness signatures. We compare official, random, degree-balanced, recurrence-only, popularity-only, and joint witness-balanced negatives. Balance is measured by standardized mean difference, witness-only AUC, relation JS divergence, timestamp KS, degree KS, and matching coverage.

### Model Evaluation

The evaluation has three layers. First, witness-only classifiers test whether labels are predictable from shortcut signatures alone. Second, pairwise Shortcut Reliance Index (SRI) compares shortcut-aligned scoring functions under official and witness-balanced negatives. Third, the earlier repair experiments evaluate heuristics and learned models, including three-seed GraphSAGE, GraphMixer-style temporal history, ComplEx, RotatE, TComplEx, StructuralMLP, TGNMemoryMLP, and TNTComplExLite.

## Table 1: Witness Prevalence in Official Splits

{md(tables["table1_leakage_audit"])}

**Finding.** Certified leakage is widespread but heterogeneous. Polecat, wiki, and collab exceed 59% certified leakage, while review is dominated by popularity and smallpedia mixes duplicate, inverse, recurrence, and popularity signals.

## Table 2: Shortcut Separability

Logistic regression using core witness features:

{md(tables["table2_shortcut_separability_logistic"])}

Random-forest check using the same core all-witness signature:

{md(tables["table2b_shortcut_separability_random_forest"])}

**Finding.** Official labels are strongly shortcut-separable for collab, wiki, review, and polecat. Witness balancing substantially reduces separability on collab, review, and polecat. Wiki remains partly separable because duplicate/history evidence is hard to erase using the official candidate universe. Smallpedia is not highly separable under the core logistic signature, but the random forest shows stronger nonlinear shortcut structure.

## Table 3: Witness-Balance Diagnostics

{md(tables["table3_balance_diagnostics"])}

Witness-balanced matching coverage:

{md(tables["table3b_witness_matching_coverage"])}

**Finding.** The corrected witness-balanced construction achieves 100% positive coverage on all five datasets while reducing mean witness imbalance and witness-only AUC on the main shortcut-separable datasets. Degree-only matching is a strong baseline for review, smallpedia, and polecat because popularity and destination degree dominate those datasets; collab benefits most from joint balancing beyond pure degree.

## Table 4: Pairwise Shortcut Reliance Index

{md(tables["table4_pairwise_shortcut_reliance"])}

**Finding.** On collab, witness balancing sharply reduces DegreePop, CommonNeighborsProxy, and AllWitnessLinear pairwise performance, giving positive SRI. Review shows negative SRI for the all-witness proxy because the official negative set is unusually easy/pathological and balancing constructs harder but more valid comparisons. This is why SRI is interpreted as a diagnostic, not as a universal collapse claim.

## Table 5: Split Repair Quality

{md(tables["table5_split_repair"])}

**Finding.** Split repair remains important audit evidence, but it is now supporting methodology rather than the main novelty. It strongly reduces certified leakage on collab and meaningfully on wiki while explicitly reporting unmatched cases.

## Table 6: Model Deflation Under Repaired Splits

{md(tables["table6_repair_model_deflation"])}

Additional reviewer-facing models:

{md(tables["table6b_extra_strong_model_deflation"])}

**Finding.** The strongest model-deflation evidence is on collab: heuristic, embedding, MLP, and GraphSAGE-style models all drop under SplitWitness repair. Temporal and TKG models are more nuanced and often absorb repair, especially when strict repair coverage is low. This supports the paper's diagnostic framing rather than an overclaim that every model collapses.

## Table 7: Negative-Set Audit

{md(tables["table7_negative_set_audit"])}

**Finding.** Official negatives are not uniformly clean. Review has a nontrivial train-pair collision rate; TKGL files require conflict-set-aware handling. This justifies treating negative validity as audit evidence while excluding label-trivial validity flags from the core witness separability classifier.

## Ablations

Dominant witness-family ablation per dataset:

{md(tables["table8_top_witness_family_ablation"])}

Single-channel versus joint balancing:

{md(tables["table9_channel_ablation"])}

Matching sensitivity:

{md(tables["table10_matching_sensitivity"])}

**Finding.** Multi-channel auditing is necessary because the responsible witness family changes by dataset. Duplicate/history dominates wiki; duplicate and composition matter for collab; popularity explains much of review; inverse and TKG-specific patterns matter for smallpedia; polecat combines recurrence, popularity, and duplicate evidence. Sensitivity results show that coverage can be traded against tighter calipers rather than hidden.

## Paper-Ready Claims

1. SplitWitness-G is not a new link-prediction model; it is a benchmark evaluation and data-quality framework.
2. Train-only shortcut witnesses are common across static, temporal, and temporal-KG link-prediction benchmarks.
3. Official positive/negative labels are often predictable from witness signatures alone.
4. Witness-balanced evaluation reduces shortcut separability while preserving relation/time support and using every canonical test positive.
5. Model performance changes under repair and witness-balanced evaluation, revealing model-specific shortcut reliance.
6. Negative validity must be audited carefully; it should not be allowed to become a label-identity feature in separability experiments.

## Limitations and Reviewer Notes

The witness-balanced evaluation is post-hoc and only balances observed witness variables; it does not prove the absence of all possible shortcuts. Some datasets, especially wiki and polecat, retain residual separability because the available candidate universe still contains strong temporal/history structure. TKGL evaluation uses corrected time-filtered negative generation because the official files encode conflict-set semantics. Pairwise SRI uses deterministic shortcut-aligned score functions; learned three-seed model results are reported separately under split repair.

## Output Inventory

Corrected witness-balanced appendix tables are stored in `appendix_tables/corrected_witness_balanced_*`. Compact final tables are stored in `final_witness_balanced_tables/`. The full corrected experiment outputs are in `../paper_experiments/witness_balanced_full_corrected/`.
"""
    (FINAL / "final_results_complete.md").write_text(text)


def main() -> None:
    copy_corrected_tables()
    tables = build_tables()
    write_markdown(tables)


if __name__ == "__main__":
    main()
