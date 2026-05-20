#!/usr/bin/env python3
"""Package final learned-model witness-balanced results for the paper folder."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd


ROOT = Path("/home/ubuntu/splitwitness_runs")
SRC = ROOT / "paper_experiments" / "learned_witness_balanced_final"
FINAL = ROOT / "final_results_cikm_research"
TABLE_DIR = FINAL / "final_witness_balanced_tables"
APPENDIX_DIR = FINAL / "appendix_tables"
FINAL_MD = FINAL / "final_results_complete.md"


MAIN_COLS = [
    "Dataset",
    "Model",
    "Runs",
    "Eval edges",
    "Official pairwise accuracy",
    "Pairwise accuracy",
    "SRI accuracy",
    "SRI accuracy CI low",
    "SRI accuracy CI high",
    "Official pairwise MRR",
    "Pairwise MRR",
    "SRI MRR",
    "SRI MRR CI low",
    "SRI MRR CI high",
]

DATASET_ORDER = {
    "ogbl-collab": 0,
    "tgbl-wiki-v2": 1,
    "tgbl-review-v2": 2,
    "tkgl-smallpedia": 3,
    "tkgl-polecat": 4,
}

MODEL_ORDER = {
    "DotEmbedding": 0,
    "StructuralMLP": 1,
    "GraphSAGE": 2,
    "GraphMixerHistory": 3,
    "TGNMemoryMLP": 4,
    "ComplEx": 5,
    "RotatE": 6,
    "TComplEx": 7,
    "TNTComplExLite": 8,
}


def fmt(x: object, digits: int = 4) -> str:
    if pd.isna(x):
        return ""
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    try:
        return f"{float(x):.{digits}f}"
    except (TypeError, ValueError):
        return str(x)


def ci(row: pd.Series, metric: str) -> str:
    return f"{fmt(row[f'SRI {metric}'])} [{fmt(row[f'SRI {metric} CI low'])}, {fmt(row[f'SRI {metric} CI high'])}]"


def markdown_table(df: pd.DataFrame) -> str:
    headers = [
        "Dataset",
        "Model",
        "Runs",
        "Edges",
        "Official Acc",
        "WB Acc",
        "SRI Acc [95% CI]",
        "Official MRR",
        "WB MRR",
        "SRI MRR [95% CI]",
    ]
    rows = []
    for _, row in df.iterrows():
        rows.append(
            [
                row["Dataset"],
                row["Model"],
                str(int(row["Runs"])),
                str(int(row["Eval edges"])),
                fmt(row["Official pairwise accuracy"]),
                fmt(row["Pairwise accuracy"]),
                ci(row, "accuracy"),
                fmt(row["Official pairwise MRR"]),
                fmt(row["Pairwise MRR"]),
                ci(row, "MRR"),
            ]
        )

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def build_section(witness_df: pd.DataFrame) -> str:
    table = markdown_table(witness_df)
    return f"""<!-- LEARNED_WITNESS_BALANCED_START -->
## Final Addendum: Learned-Model Witness-Balanced SRI

This final pass evaluates actual learned models, not only shortcut proxies, on the corrected witness-balanced one-negative-per-positive evaluation. All rows use three seeds and all canonical test positives. Confidence intervals are paired bootstrap intervals over seed-averaged edge-level official-vs-evaluation deltas.

SRI is defined as official pairwise metric minus witness-balanced pairwise metric. Positive SRI means performance deflates under witness-balanced negatives; negative SRI means the witness-balanced negatives are easier for that learned score function than the official negatives.

{table}

**Finding.** Learned-model behavior is model-specific rather than a universal collapse story. On `ogbl-collab`, `DotEmbedding` has positive witness-balanced SRI while `GraphSAGE` is near zero and `StructuralMLP` improves under balanced negatives. On `tkgl-polecat`, all TKG models show positive SRI, with `RotatE` the largest. On the temporal datasets and `tkgl-smallpedia`, SRI is negative for these learned models, which is best interpreted as a negative-set diagnostic: once negatives are matched to witness signatures, they become easier for those score functions than the official negatives. The paper should use this table as learned-model evidence that SplitWitness-G diagnoses shortcut reliance and negative-set pathologies, not as a claim that every benchmark/model pair deflates.
<!-- LEARNED_WITNESS_BALANCED_END -->
"""


def replace_section(text: str, section: str) -> str:
    start = "<!-- LEARNED_WITNESS_BALANCED_START -->"
    end = "<!-- LEARNED_WITNESS_BALANCED_END -->"
    if start in text and end in text:
        before = text.split(start, 1)[0].rstrip()
        after = text.split(end, 1)[1].lstrip()
        return f"{before}\n\n{section.rstrip()}\n\n{after}"
    return f"{text.rstrip()}\n\n{section.rstrip()}\n"


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    APPENDIX_DIR.mkdir(parents=True, exist_ok=True)

    for name in [
        "learned_witness_balanced_summary_all.csv",
        "learned_witness_balanced_main.csv",
        "learned_witness_balanced_seed_summary_all.csv",
    ]:
        shutil.copy2(SRC / name, APPENDIX_DIR / name)

    main_df = pd.read_csv(SRC / "learned_witness_balanced_main.csv")
    witness_df = (
        main_df[main_df["Eval set"].eq("witness_balanced")]
        .copy()
        .sort_values(
            by=["Dataset", "Model"],
            key=lambda s: s.map(DATASET_ORDER).fillna(s.map(MODEL_ORDER)).fillna(999)
            if s.name == "Dataset"
            else s.map(MODEL_ORDER).fillna(999),
        )
    )
    witness_df = witness_df[MAIN_COLS]

    table_csv = TABLE_DIR / "table11_learned_model_witness_balanced_sri.csv"
    table_md = TABLE_DIR / "table11_learned_model_witness_balanced_sri.md"
    witness_df.to_csv(table_csv, index=False)
    table_md.write_text(markdown_table(witness_df) + "\n", encoding="utf-8")

    section = build_section(witness_df)
    FINAL_MD.write_text(replace_section(FINAL_MD.read_text(encoding="utf-8"), section), encoding="utf-8")

    print(f"Wrote {table_csv}")
    print(f"Wrote {table_md}")
    print(f"Copied learned appendix CSVs to {APPENDIX_DIR}")
    print(f"Updated {FINAL_MD}")


if __name__ == "__main__":
    main()
