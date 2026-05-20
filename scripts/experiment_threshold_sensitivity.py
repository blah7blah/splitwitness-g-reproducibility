#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from paper_common import BASE, DATASETS, load_repair_plan, load_scores, write_csv


def threshold_rows(base: Path, model_dir: Path, dataset: str, thresholds: list[float]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    scores = load_scores(base, dataset)
    plan = load_repair_plan(base, dataset)
    matched = pd.DataFrame([p for p in plan if p.get("repair_status") == "matched" and p.get("replacement_edge_id")])
    replacement_scores = {}
    if not matched.empty:
        score_map = dict(zip(scores.edge_id.astype(str), scores.witness_strength.astype(float)))
        replacement_scores = {str(r.remove_edge_id): score_map.get(str(r.replacement_edge_id), np.nan) for _, r in matched.iterrows()}
    model_path = model_dir / "per_edge" / f"{dataset}_per_edge_model_scores.csv.gz"
    per_edge = pd.read_csv(model_path) if model_path.exists() else pd.DataFrame()
    if not per_edge.empty:
        per_edge = per_edge[per_edge.eval_mode.eq("official")].copy()
    audit_rows = []
    model_rows = []
    total = len(scores)
    for th in thresholds:
        high_ids = set(scores.loc[scores.witness_strength >= th, "edge_id"].astype(str))
        low_ids = set(scores.loc[scores.witness_strength <= 0.2, "edge_id"].astype(str))
        matched_high = {str(k) for k in replacement_scores if str(k) in high_ids and not np.isnan(replacement_scores[str(k)])}
        official_mean = float(scores.witness_strength.mean())
        repaired = scores.copy()
        if matched_high:
            repl = pd.Series(replacement_scores)
            delta = scores.set_index("edge_id").loc[list(matched_high), "witness_strength"].sum() - repl.loc[list(matched_high)].sum()
            repaired_mean = official_mean - float(delta) / total
        else:
            repaired_mean = official_mean
        audit_rows.append(
            {
                "Dataset": dataset,
                "Threshold": th,
                "High-leak edges": len(high_ids),
                "High-leak %": 100.0 * len(high_ids) / max(1, total),
                "Low-leak reservoir": len(low_ids),
                "Matched high-leak repairs": len(matched_high),
                "Matched repair coverage %": 100.0 * len(matched_high) / max(1, len(high_ids)),
                "Official mean leak": official_mean,
                "Repaired mean leak": repaired_mean,
                "Mean leak reduction": official_mean - repaired_mean,
            }
        )
        if not per_edge.empty:
            for model, g in per_edge.groupby("model"):
                h = g[g.edge_id.astype(str).isin(high_ids)]
                l = g[~g.edge_id.astype(str).isin(high_ids)]
                model_rows.append(
                    {
                        "Dataset": dataset,
                        "Model": model,
                        "Threshold": th,
                        "High edges evaluated": len(h),
                        "Non-high edges evaluated": len(l),
                        "High MRR": h.mrr.mean(),
                        "Non-high MRR": l.mrr.mean(),
                        "High minus non-high MRR": h.mrr.mean() - l.mrr.mean(),
                        "High Hits@10": h.hits10.mean(),
                        "Non-high Hits@10": l.hits10.mean(),
                    }
                )
    return audit_rows, model_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--model-dir", type=Path, default=BASE / "paper_model_results_cikm_dedup")
    parser.add_argument("--out", type=Path, default=BASE / "paper_experiments" / "threshold_sensitivity")
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--thresholds", nargs="*", type=float, default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    args = parser.parse_args()

    audits = []
    models = []
    for dataset in args.datasets:
        ar, mr = threshold_rows(args.base, args.model_dir, dataset, args.thresholds)
        audits.extend(ar)
        models.extend(mr)
    write_csv(args.out / "threshold_repair_sensitivity.csv", pd.DataFrame(audits))
    write_csv(args.out / "threshold_model_sensitivity.csv", pd.DataFrame(models))


if __name__ == "__main__":
    main()
