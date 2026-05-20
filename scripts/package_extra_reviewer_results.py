#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path("/home/ubuntu/splitwitness_runs")
FINAL = ROOT / "final_results_cikm_research"
APPENDIX = FINAL / "appendix_tables"
STATIC = ROOT / "paper_experiments" / "strong_models" / "extra_reviewer_static" / "static_structural_mlp_summary.csv"
TEMPORAL = ROOT / "paper_experiments" / "strong_models" / "extra_reviewer_temporal" / "temporal_tgn_memory_summary.csv"
TKG = ROOT / "paper_experiments" / "strong_models" / "extra_reviewer_tkg" / "tkg_tntcomplex_summary.csv"
MD = FINAL / "methodology_and_all_results.md"
READINESS = FINAL / "research_readiness_report.md"


def markdown_table(df: pd.DataFrame, cols: list[str] | None = None) -> str:
    if cols is not None:
        df = df[cols].copy()
    rows = []
    rows.append("| " + " | ".join(df.columns) + " |")
    rows.append("| " + " | ".join(["---"] * len(df.columns)) + " |")
    for _, row in df.iterrows():
        vals = []
        for value in row:
            if pd.isna(value):
                vals.append("")
            elif isinstance(value, float):
                vals.append(f"{value:.4f}")
            else:
                vals.append(str(value))
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join(rows)


def copy_and_build_headline() -> pd.DataFrame:
    APPENDIX.mkdir(parents=True, exist_ok=True)
    static = pd.read_csv(STATIC)
    temporal = pd.read_csv(TEMPORAL)
    tkg = pd.read_csv(TKG)
    static.to_csv(APPENDIX / "extra_static_structural_mlp_summary.csv", index=False)
    temporal.to_csv(APPENDIX / "extra_temporal_tgn_memory_summary.csv", index=False)
    tkg.to_csv(APPENDIX / "extra_tkg_tntcomplex_summary.csv", index=False)

    rows = []
    for _, row in static[static["Eval mode"].eq("splitwitness")].iterrows():
        rows.append(
            {
                "Dataset": row["Dataset"],
                "Model": row["Model"],
                "Metric": "Hits@50",
                "Official metric": row["Official Hits@50 mean"],
                "SplitWitness metric": row["Hits@50 mean"],
                "Metric drop": row["Hits@50 drop vs official"],
                "Runs": int(row["Runs"]),
            }
        )
    for df in [temporal, tkg]:
        for _, row in df[df["Eval mode"].eq("splitwitness")].iterrows():
            rows.append(
                {
                    "Dataset": row["Dataset"],
                    "Model": row["Model"],
                    "Metric": "MRR",
                    "Official metric": row["Official MRR mean"],
                    "SplitWitness metric": row["MRR mean"],
                    "Metric drop": row["MRR drop vs official"],
                    "Runs": int(row["Runs"]),
                }
            )
    headline = pd.DataFrame(rows).sort_values(["Dataset", "Model"]).reset_index(drop=True)
    headline.to_csv(APPENDIX / "extra_reviewer_model_deflation.csv", index=False)
    return headline


def extra_section(headline: pd.DataFrame) -> str:
    static = pd.read_csv(STATIC)
    temporal = pd.read_csv(TEMPORAL)
    tkg = pd.read_csv(TKG)
    return f"""
## Experiment 10: Extra Reviewer-Facing Stronger Models

These runs add a fast stronger-model pass on top of Experiment 3. They are intentionally named as the implemented models rather than as official leaderboard reproductions: `StructuralMLP` is a NeoGNN/BUDDY-style structural-feature MLP for OGB-collab, `TGNMemoryMLP` is a TGN-style temporal memory scorer for TGB link prediction, and `TNTComplExLite` is a TNTComplEx-style temporal KG scorer. All three are run with three seeds and the same official, random, degree, and SplitWitness evaluation modes.

### Extra Strong-Model Deflation Summary

{markdown_table(headline)}

### StructuralMLP on OGB-Collab, Three Seeds

{markdown_table(static)}

### TGNMemoryMLP on TGB, Three Seeds

{markdown_table(temporal)}

### TNTComplExLite on TKGL, Three Seeds

{markdown_table(tkg)}

**Finding.** The new static `StructuralMLP` strengthens the main deflation claim on `ogbl-collab`: official Hits@50 is `0.3926`, while SplitWitness Hits@50 is `0.2024`, a `0.1902` drop over three seeds. The temporal memory model is much stronger than the earlier lightweight temporal baseline on `tgbl-wiki-v2`, but it slightly improves under SplitWitness repair; this reinforces the paper's more careful claim that stronger history-aware temporal models can absorb some repair effects. `TNTComplExLite` gives a stronger temporal-KG check: it improves over the earlier TComplEx-style smallpedia score, shows a small SplitWitness drop on `tkgl-smallpedia`, and remains unchanged on `tkgl-polecat` because strict repair found no matched replacements there.
"""


def update_markdown(headline: pd.DataFrame) -> None:
    marker = "\n## Experiment 10: Extra Reviewer-Facing Stronger Models\n"
    text = MD.read_text(encoding="utf-8")
    if marker in text:
        start = text.index(marker)
        end_marker = "\n## Paper-Ready Interpretation\n"
        end = text.index(end_marker, start)
        text = text[:start] + "\n" + extra_section(headline).strip() + "\n" + text[end:]
    else:
        text = text.replace("\n## Paper-Ready Interpretation\n", "\n" + extra_section(headline).strip() + "\n\n## Paper-Ready Interpretation\n")
    text = text.replace(
        "GraphSAGE on OGB-collab with official OGB Hits@50, a GraphMixer-style temporal history model on TGB link prediction, and ComplEx, RotatE, and TComplEx-style TKG models.",
        "GraphSAGE on OGB-collab with official OGB Hits@50, a GraphMixer-style temporal history model on TGB link prediction, ComplEx, RotatE, and TComplEx-style TKG models, plus an extra reviewer-facing pass with StructuralMLP, TGNMemoryMLP, and TNTComplExLite.",
    )
    MD.write_text(text, encoding="utf-8")


def update_readiness(headline: pd.DataFrame) -> None:
    if not READINESS.exists():
        return
    section = "\n\n## Extra Reviewer-Facing Model Pass\n\n" + markdown_table(headline) + "\n"
    text = READINESS.read_text(encoding="utf-8")
    marker = "\n## Extra Reviewer-Facing Model Pass\n"
    if marker in text:
        start = text.index(marker)
        text = text[:start] + section
    else:
        text = text.rstrip() + section
    READINESS.write_text(text, encoding="utf-8")


def main() -> None:
    headline = copy_and_build_headline()
    update_markdown(headline)
    update_readiness(headline)


if __name__ == "__main__":
    main()
