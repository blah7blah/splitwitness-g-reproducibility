#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/home/ubuntu/splitwitness_runs/final_results_cikm_research")
MAIN = ROOT / "main_tables"
APP = ROOT / "appendix_tables"
OUT = ROOT / "methodology_and_all_results.md"


def fmt(x: object) -> str:
    if pd.isna(x):
        return ""
    if isinstance(x, (float, np.floating)):
        return f"{float(x):.4f}"
    return str(x)


def md_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if max_rows is not None:
        df = df.head(max_rows)
    df = df.copy()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in df.columns) + " |")
    return "\n".join(lines)


def read(name: str, main: bool = False) -> pd.DataFrame:
    return pd.read_csv((MAIN if main else APP) / name)


def section(title: str) -> str:
    return f"\n## {title}\n\n"


def main() -> None:
    t1 = read("table1_leakage_audit.csv", main=True)
    t2 = read("table2_repair_quality.csv", main=True)
    t3 = read("table3_model_deflation.csv", main=True)
    t4 = read("table4_leakage_predictiveness.csv", main=True)
    t5 = read("table5_negative_set_audit.csv", main=True)

    dist = read("distribution_preservation_summary.csv")
    ablation = read("witness_family_ablation.csv")
    ablation_gap = read("witness_family_model_gaps.csv")
    thresh_repair = read("threshold_repair_sensitivity.csv")
    thresh_model = read("threshold_model_sensitivity.csv")
    corr = read("leakage_model_success_correlations.csv")
    reg = read("leakage_model_success_regressions.csv")
    cv = read("leakage_predictive_cv.csv")
    gsage = read("graphsage_ogb_summary.csv")
    temporal = read("temporal_history_summary.csv")
    tkg = read("tkg_complex_summary.csv")
    duplicate = read("duplicate_data_inventory.csv")
    cases = read("certificate_case_studies.csv")

    # Compact views for the methodology/results narrative.
    dist_sw = dist[dist["Repair"].eq("splitwitness")].copy()
    dist_sw = dist_sw[
        [
            "Dataset",
            "Official edges",
            "Repaired edges",
            "Leak reduction",
            "Relation JS",
            "Timestamp KS",
            "Src-degree KS",
            "Dst-degree KS",
            "Max structural divergence",
        ]
    ]

    ablation_view = ablation[
        [
            "Dataset",
            "Ablation",
            "Edges with family present",
            "Edges with family strongest",
            "High-leak % before",
            "High-leak % after",
            "Mean leak drop",
        ]
    ].sort_values(["Dataset", "Mean leak drop"], ascending=[True, False])

    gap_view = ablation_gap[
        [
            "Dataset",
            "Model",
            "Witness family",
            "Mean MRR with witness",
            "Mean MRR without witness",
            "MRR gap",
            "Spearman flag vs MRR",
            "p-value",
        ]
    ].sort_values("MRR gap", ascending=False)

    thresh_repair_view = thresh_repair[
        [
            "Dataset",
            "Threshold",
            "High-leak edges",
            "High-leak %",
            "Matched high-leak repairs",
            "Matched repair coverage %",
            "Mean leak reduction",
        ]
    ]

    thresh_model_view = thresh_model[
        [
            "Dataset",
            "Model",
            "Threshold",
            "High edges evaluated",
            "High MRR",
            "Non-high MRR",
            "High minus non-high MRR",
        ]
    ].sort_values(["Dataset", "Threshold", "High minus non-high MRR"], ascending=[True, True, False])

    corr_view = corr[
        [
            "Dataset",
            "Model",
            "Edges",
            "Spearman leak vs MRR",
            "p-value MRR",
            "Mean low-bucket MRR",
            "Mean high-bucket MRR",
            "High-low MRR gap",
        ]
    ].sort_values(["Dataset", "High-low MRR gap"], ascending=[True, False])

    reg_view = reg[
        [
            "Dataset",
            "Model",
            "Edges",
            "Leak coef",
            "Leak p-value",
            "Leak CI low",
            "Leak CI high",
            "R2",
            "Controls",
        ]
    ].sort_values(["Dataset", "Leak coef"], ascending=[True, False])

    cv_piv = cv.pivot_table(index="Dataset", columns="Feature set", values="CV R2", aggfunc="first").reset_index()
    if "controls_only" in cv_piv and "controls_plus_leak" in cv_piv:
        cv_piv["CV R2 gain from leak"] = cv_piv["controls_plus_leak"] - cv_piv["controls_only"]

    cases_view = cases[
        [
            "Dataset",
            "Edge id",
            "Witness type",
            "All witness types",
            "Strength",
            "Support count",
            "Plain-language interpretation",
        ]
    ].head(30)

    lines: list[str] = []
    lines.append("# SplitWitness-G Methodology and Full Experimental Results\n")
    lines.append(
        "This document describes the methodology used by SplitWitness-G and reports the aggregate results used for the CIKM paper package. "
        "The main paper should keep only four to five compact tables; the remaining aggregate tables belong in the appendix.\n"
    )

    lines.append(section("Methodology"))
    lines.append(
        "SplitWitness-G audits graph link-prediction benchmarks by asking a deliberately strict question: for each held-out test edge, "
        "is there train-only evidence that makes the edge inferable without learning the intended general relational pattern? "
        "The framework treats such evidence as a leakage witness and writes an auditable certificate per affected test edge.\n"
    )
    lines.append("### Data and Split Handling\n")
    lines.append(
        "We evaluate five benchmark families: OGB-style static link prediction (`ogbl-collab`), temporal link prediction "
        "(`tgbl-wiki-v2`, `tgbl-review-v2`), and temporal knowledge graphs (`tkgl-smallpedia`, `tkgl-polecat`). "
        "All experiments use the benchmark train/validation/test splits and deduplicated generated evaluation samples. "
        "Copied or repeated local data files are not treated as additional examples; the final package uses one canonical compact split per dataset.\n"
    )
    lines.append("### Leakage Certificates\n")
    lines.append(
        "For every test edge `(source, relation, target, time)`, SplitWitness-G mines train-only witnesses and records the strongest witness type, "
        "support count, rule confidence, witness strength, and repair action. The witness families are:\n\n"
        "- **Duplicate / recurrence:** the pair or triple already appears in training, or the interaction recurs temporally.\n"
        "- **Inverse:** the reverse edge or inverse relation appears in training.\n"
        "- **Composition:** a short train-only path composes into the held-out relation.\n"
        "- **Popularity:** the target can be predicted by train-set degree/popularity artefacts.\n"
        "- **Negative-set issues:** official negatives collide with known positive edges, inverse edges, or time-filter conflict semantics.\n"
    )
    lines.append("### Split Repair\n")
    lines.append(
        "SplitWitness repair removes high-leak test edges when a low-leak replacement can preserve observable split structure. "
        "The repair matcher prioritizes relation, timestamp, source-degree, destination-degree, and node-support compatibility. "
        "We compare SplitWitness repair against random and degree-controlled repairs, and we separately report unmatched high-leak edges rather than hiding them.\n"
    )
    lines.append("### Model Evaluation\n")
    lines.append(
        "The model suite has two layers. First, interpretable leakage-sensitive baselines measure direct exploitability: EdgeBank, degree popularity, "
        "Common Neighbors, Adamic-Adar, DotEmbedding, and DistMult-style embeddings. Second, reviewer-facing stronger baselines test robustness: "
        "GraphSAGE on OGB-collab with official OGB Hits@50, a GraphMixer-style temporal history model on TGB link prediction, and ComplEx, RotatE, "
        "and TComplEx-style TKG models. Learned strong baselines are run with three seeds. For TKGL, the official TGB files are conflict sets, "
        "so corrected TKG evaluation samples negatives from the official time-filtered destination universe rather than treating conflict-set tails as negatives.\n"
    )
    lines.append("### Statistical Tests, Ablations, and Sensitivity\n")
    lines.append(
        "We test whether witness strength predicts model success using Spearman correlations, heteroskedasticity-robust regressions, and cross-validated prediction "
        "with controls for degree, relation frequency, timestamp, and witness type. We also run witness-family ablations, high-leak threshold sensitivity, "
        "distribution-preservation diagnostics, duplicate inventory, negative-set audits, and certificate case studies.\n"
    )

    lines.append(section("Experiment 1: Leakage Audit"))
    lines.append(md_table(t1))
    lines.append(
        "\n**Finding.** Certified leakage is large and not isolated to one benchmark family. `tkgl-polecat`, `tgbl-wiki-v2`, and `ogbl-collab` "
        "all exceed 59% certified leakage. The witness mix differs by dataset: wiki is dominated by duplicate history, collab combines duplicate and composition witnesses, "
        "review is mostly popularity leakage, and the TKG datasets combine duplicate, inverse, recurrence, and popularity signals.\n"
    )

    lines.append(section("Experiment 2: Split Repair and Distribution Preservation"))
    lines.append("### Main Repair Quality Table\n")
    lines.append(md_table(t2))
    lines.append("\n### SplitWitness Distribution Diagnostics\n")
    lines.append(md_table(dist_sw))
    lines.append(
        "\n**Finding.** SplitWitness repair produces the strongest leakage reduction on `ogbl-collab` and a meaningful reduction on `tgbl-wiki-v2`. "
        "The structural divergence numbers are intentionally reported beside the leak reduction: this prevents the repair from being mistaken for a distribution-shift trick. "
        "`tkgl-polecat` remains an audit-scale result because strict matching found no valid low-leak replacements under the preservation constraints.\n"
    )

    lines.append(section("Experiment 3: Model Deflation and Baselines"))
    lines.append("### Main Model Deflation Table\n")
    lines.append(md_table(t3))
    lines.append("\n### GraphSAGE on OGB-Collab, Three Seeds\n")
    lines.append(md_table(gsage))
    lines.append("\n### Temporal History Baseline on TGB, Three Seeds\n")
    lines.append(md_table(temporal))
    lines.append("\n### TKG Strong Baselines, Three Seeds\n")
    lines.append(md_table(tkg))
    lines.append(
        "\n**Finding.** The cleanest model-deflation evidence is on `ogbl-collab`: official OGB Hits@50 drops sharply for EdgeBank, Common Neighbors, Adamic-Adar, "
        "DotEmbedding, and also drops for GraphSAGE over three seeds. The stronger temporal and TKG models give a more nuanced result: some history-aware or temporal-KG models "
        "absorb SplitWitness repair better, especially where strict repair coverage is low. That nuance is useful for the paper: the contribution is not a claim that every model "
        "always collapses, but that leakage certificates identify where benchmark scores can be explained by split artefacts and where repair changes the evaluation surface.\n"
    )

    lines.append(section("Experiment 4: Leakage Predicts Model Success"))
    lines.append("### Main Predictiveness Summary\n")
    lines.append(md_table(t4))
    lines.append("\n### Spearman Correlations\n")
    lines.append(md_table(corr_view))
    lines.append("\n### Controlled Regressions\n")
    lines.append(md_table(reg_view))
    lines.append("\n### Cross-Validated Prediction\n")
    lines.append(md_table(cv_piv))
    lines.append(
        "\n**Finding.** Witness strength is usually a positive and statistically significant predictor of model success after controlling for degree, timestamp, relation frequency, "
        "and witness type. The regression table is especially important for reviewers because it separates leakage effects from simple popularity or degree effects.\n"
    )

    lines.append(section("Experiment 5: Negative-Set Audit"))
    lines.append(md_table(t5))
    lines.append(
        "\n**Finding.** Official negative sets are not uniformly clean. `tgbl-review-v2` has a nontrivial train-pair collision rate, while TKGL requires special handling because "
        "TGB stores conflict sets for time-filtered evaluation. The corrected pipeline reports TKGL with sampled time-filtered negatives and explicitly marks conflict-set semantics.\n"
    )

    lines.append(section("Experiment 6: Witness-Family Ablation"))
    lines.append("### Leakage After Removing Each Strongest Witness Family\n")
    lines.append(md_table(ablation_view))
    lines.append("\n### Model Gaps by Witness Family\n")
    lines.append(md_table(gap_view, max_rows=80))
    lines.append(
        "\n**Finding.** The responsible witness family depends on the dataset. Duplicate-style witnesses dominate wiki and contribute strongly to collab and polecat. "
        "Popularity witnesses explain a large fraction of review leakage. Inverse and TKG-specific patterns are important for smallpedia. This supports the design choice of using "
        "certificates rather than a single scalar leakage heuristic.\n"
    )

    lines.append(section("Experiment 7: Threshold Sensitivity"))
    lines.append("### Repair Sensitivity Across High-Leak Thresholds\n")
    lines.append(md_table(thresh_repair_view))
    lines.append("\n### Model Sensitivity Across High-Leak Thresholds\n")
    lines.append(md_table(thresh_model_view, max_rows=160))
    lines.append(
        "\n**Finding.** The high-leak population changes smoothly as the threshold increases. The strongest conclusions do not depend on one hand-picked threshold: "
        "datasets with severe leakage retain large high-leak regions across several thresholds, while repair coverage reveals where strict replacement constraints become the bottleneck.\n"
    )

    lines.append(section("Experiment 8: Duplicate and Data-Copy Inventory"))
    lines.append(md_table(duplicate))
    lines.append(
        "\n**Finding.** There are no duplicated edge IDs in the final canonical artifacts. `tgbl-review-v2` contains repeated temporal rows within the same split; these are treated as "
        "real repeated interactions and are reported rather than silently removed.\n"
    )

    lines.append(section("Experiment 9: Certificate Case Studies"))
    lines.append(md_table(cases_view))
    lines.append(
        "\n**Finding.** The certificate examples make the framework auditable: each high-leak prediction can be traced to a concrete witness family and plain-language explanation. "
        "These examples should be placed in the appendix or used as a compact qualitative figure.\n"
    )

    lines.append(section("Paper-Ready Interpretation"))
    lines.append(
        "The final paper should not be framed as a new state-of-the-art link-prediction model. It should be framed as a benchmark-auditing and split-repair methodology. "
        "The strongest claims are:\n\n"
        "1. Train-only leakage witnesses are common across graph benchmark families.\n"
        "2. SplitWitness-G produces auditable per-edge certificates, not just aggregate warnings.\n"
        "3. Leakage-aware repair can substantially reduce certified leakage while reporting distribution preservation and unmatched cases.\n"
        "4. Model scores, especially simple and moderately strong baselines, often track certified leakage.\n"
        "5. Stronger models sometimes absorb repair, which is itself a useful diagnostic: it separates artefact exploitation from more robust relational learning.\n\n"
        "Recommended main-paper artifacts: Tables 1-5 from `main_tables/`, Figures 1-4 from `figures/`, and all remaining tables in the appendix.\n"
    )

    OUT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
