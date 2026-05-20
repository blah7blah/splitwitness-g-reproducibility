#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from paper_common import BASE, DATASETS, load_scores, parse_witness_types, write_csv


WITNESS_FAMILIES = {
    "duplicate": ["duplicate"],
    "inverse": ["inverse"],
    "composition": ["composition"],
    "recurrence": ["recurrence"],
    "popularity": ["degree_popularity", "popularity"],
    "negative": ["negative", "invalid"],
}


def has_family(types: list[str], family: str) -> bool:
    needles = WITNESS_FAMILIES[family]
    return any(any(n in t for n in needles) for t in types)


def ablation_for_dataset(base: Path, model_dir: Path, dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores = load_scores(base, dataset)
    scores["type_list"] = scores.witness_types.map(parse_witness_types)
    for family in WITNESS_FAMILIES:
        scores[f"has_{family}"] = scores.type_list.map(lambda xs, f=family: has_family(xs, f))
    rows = []
    for family in WITNESS_FAMILIES:
        present = scores[f"has_{family}"]
        strongest = scores.strongest_witness_type.fillna("").astype(str).map(lambda x, f=family: any(n in x for n in WITNESS_FAMILIES[f]))
        removed_strength = scores.witness_strength.copy()
        removed_strength[strongest] = 0.0
        rows.append(
            {
                "Dataset": dataset,
                "Ablation": f"remove_{family}_as_strongest",
                "Edges with family present": int(present.sum()),
                "Edges with family strongest": int(strongest.sum()),
                "Certified leakage % before": 100.0 * scores.certified.astype(bool).mean() if "certified" in scores else 100.0 * (scores.witness_strength > 0).mean(),
                "Certified leakage % after": 100.0 * (removed_strength > 0).mean(),
                "High-leak % before": 100.0 * (scores.witness_strength >= 0.7).mean(),
                "High-leak % after": 100.0 * (removed_strength >= 0.7).mean(),
                "Mean leak before": float(scores.witness_strength.mean()),
                "Mean leak after": float(removed_strength.mean()),
                "Mean leak drop": float(scores.witness_strength.mean() - removed_strength.mean()),
            }
        )
    per_path = model_dir / "per_edge" / f"{dataset}_per_edge_model_scores.csv.gz"
    corr_rows = []
    if per_path.exists():
        per = pd.read_csv(per_path)
        per = per[per.eval_mode.eq("official")].copy()
        flags = scores[["edge_id"] + [f"has_{f}" for f in WITNESS_FAMILIES]].copy()
        merged = per.merge(flags, on="edge_id", how="left")
        for (model, family), g in merged.melt(
            id_vars=["dataset", "model", "edge_id", "mrr", "hits10"],
            value_vars=[f"has_{f}" for f in WITNESS_FAMILIES],
            var_name="family",
            value_name="present",
        ).groupby(["model", "family"]):
            if g.present.nunique() < 2:
                continue
            rho, p = spearmanr(g.present.astype(float), g.mrr.astype(float))
            corr_rows.append(
                {
                    "Dataset": dataset,
                    "Model": model,
                    "Witness family": family.replace("has_", ""),
                    "Edges": len(g),
                    "Mean MRR with witness": g[g.present.astype(bool)].mrr.mean(),
                    "Mean MRR without witness": g[~g.present.astype(bool)].mrr.mean(),
                    "MRR gap": g[g.present.astype(bool)].mrr.mean() - g[~g.present.astype(bool)].mrr.mean(),
                    "Spearman flag vs MRR": rho,
                    "p-value": p,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(corr_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--model-dir", type=Path, default=BASE / "paper_model_results_cikm_dedup")
    parser.add_argument("--out", type=Path, default=BASE / "paper_experiments" / "witness_ablation")
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    args = parser.parse_args()

    ablations = []
    correlations = []
    for dataset in args.datasets:
        a, c = ablation_for_dataset(args.base, args.model_dir, dataset)
        ablations.append(a)
        if not c.empty:
            correlations.append(c)
    write_csv(args.out / "witness_family_ablation.csv", pd.concat(ablations, ignore_index=True))
    if correlations:
        write_csv(args.out / "witness_family_model_gaps.csv", pd.concat(correlations, ignore_index=True))


if __name__ == "__main__":
    main()
