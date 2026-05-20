#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from paper_common import BASE, DATASETS, eval_frame, js_divergence, load_edges, load_scores, write_csv


def quantile_row(dataset: str, mode: str, official: pd.DataFrame, frame: pd.DataFrame, col: str) -> dict[str, float | str | int]:
    oq = official[col].astype(float).quantile([0.1, 0.25, 0.5, 0.75, 0.9]).to_dict()
    rq = frame[col].astype(float).quantile([0.1, 0.25, 0.5, 0.75, 0.9]).to_dict()
    return {
        "Dataset": dataset,
        "Repair": mode,
        "Feature": col,
        "Official q10": oq.get(0.1, np.nan),
        "Official q25": oq.get(0.25, np.nan),
        "Official median": oq.get(0.5, np.nan),
        "Official q75": oq.get(0.75, np.nan),
        "Official q90": oq.get(0.9, np.nan),
        "Repaired q10": rq.get(0.1, np.nan),
        "Repaired q25": rq.get(0.25, np.nan),
        "Repaired median": rq.get(0.5, np.nan),
        "Repaired q75": rq.get(0.75, np.nan),
        "Repaired q90": rq.get(0.9, np.nan),
    }


def ks(a: pd.Series, b: pd.Series) -> float:
    va = np.sort(a.dropna().astype(float).to_numpy())
    vb = np.sort(b.dropna().astype(float).to_numpy())
    if len(va) == 0 or len(vb) == 0:
        return float("nan")
    grid = np.unique(np.concatenate([va, vb]))
    return float(np.max(np.abs(np.searchsorted(va, grid, side="right") / len(va) - np.searchsorted(vb, grid, side="right") / len(vb))))


def node_overlap(frame: pd.DataFrame, reference: pd.DataFrame) -> tuple[float, float]:
    ref_nodes = set(reference.src.astype(int)).union(set(reference.dst.astype(int)))
    nodes = set(frame.src.astype(int)).union(set(frame.dst.astype(int)))
    if not nodes:
        return float("nan"), float("nan")
    return len(nodes & ref_nodes) / len(nodes), len(nodes - ref_nodes) / len(nodes)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, default=BASE / "paper_experiments" / "distribution")
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    args = parser.parse_args()

    summary_rows = []
    quantile_rows = []
    coverage_rows = []
    for dataset in args.datasets:
        edges = load_edges(args.base, dataset)
        scores = load_scores(args.base, dataset)
        official = eval_frame(args.base, dataset, "official")
        train = edges["train"]
        for mode in ["random", "degree", "splitwitness"]:
            frame = eval_frame(args.base, dataset, mode)
            official_nodes = set(official.src.astype(int)).union(set(official.dst.astype(int)))
            frame_nodes = set(frame.src.astype(int)).union(set(frame.dst.astype(int)))
            train_overlap, train_unseen = node_overlap(frame, train)
            summary_rows.append(
                {
                    "Dataset": dataset,
                    "Repair": mode,
                    "Official edges": len(official),
                    "Repaired edges": len(frame),
                    "Mean leak official": official.witness_strength.mean(),
                    "Mean leak repaired": frame.witness_strength.mean(),
                    "Leak reduction": official.witness_strength.mean() - frame.witness_strength.mean(),
                    "Relation JS": js_divergence(official.relation, frame.relation),
                    "Timestamp KS": ks(official.timestamp, frame.timestamp),
                    "Src-degree KS": ks(official.src_train_degree.fillna(0), frame.src_train_degree.fillna(0)),
                    "Dst-degree KS": ks(official.dst_train_degree.fillna(0), frame.dst_train_degree.fillna(0)),
                    "Witness-type JS": js_divergence(official.strongest_witness_type.fillna("none"), frame.strongest_witness_type.fillna("none")),
                    "Node Jaccard vs official": len(official_nodes & frame_nodes) / max(1, len(official_nodes | frame_nodes)),
                    "Train-node coverage": train_overlap,
                    "Unseen node rate vs train": train_unseen,
                    "Relation coverage": frame.relation.nunique() / max(1, official.relation.nunique()),
                    "Timestamp coverage": frame.timestamp.nunique() / max(1, official.timestamp.nunique()),
                }
            )
            for col in ["timestamp", "src_train_degree", "dst_train_degree", "witness_strength"]:
                quantile_rows.append(quantile_row(dataset, mode, official, frame, col))

            for key in ["relation", "timestamp", "strongest_witness_type", "src_degree_bucket", "dst_degree_bucket"]:
                if key in official.columns and key in frame.columns:
                    o = set(official[key].dropna().astype(str))
                    r = set(frame[key].dropna().astype(str))
                    coverage_rows.append(
                        {
                            "Dataset": dataset,
                            "Repair": mode,
                            "Attribute": key,
                            "Official support": len(o),
                            "Repaired support": len(r),
                            "Support retained %": 100.0 * len(o & r) / max(1, len(o)),
                            "New support values": len(r - o),
                        }
                    )

    summary = pd.DataFrame(summary_rows)
    summary["Max structural divergence"] = summary[["Relation JS", "Timestamp KS", "Src-degree KS", "Dst-degree KS"]].max(axis=1)
    write_csv(args.out / "distribution_preservation_summary.csv", summary)
    write_csv(args.out / "distribution_quantiles.csv", pd.DataFrame(quantile_rows))
    write_csv(args.out / "distribution_support_coverage.csv", pd.DataFrame(coverage_rows))


if __name__ == "__main__":
    main()
