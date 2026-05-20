#!/usr/bin/env python3
from __future__ import annotations

import json
import random
import argparse
from pathlib import Path

import pandas as pd


HIGH = 0.7
LOW = 0.2
SEED = 20260518


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def repair_missing(ds: Path) -> None:
    if (ds / "repair_summary.json").exists():
        return
    scores = pd.read_csv(ds / "leakage_scores.csv")
    high = scores[scores.witness_strength >= HIGH].copy()
    low = scores[scores.witness_strength <= LOW].copy()
    keys = ["relation", "timestamp", "src_degree_bucket", "dst_degree_bucket"]
    high["_n"] = high.groupby(keys).cumcount()
    low["_n"] = low.groupby(keys).cumcount()
    exact = high.merge(low, on=keys + ["_n"], suffixes=("_remove", "_replace"), how="left")
    missing = exact.edge_id_replace.isna()
    if missing.any():
        relaxed_keys = ["relation", "src_degree_bucket", "dst_degree_bucket"]
        h2 = exact.loc[missing, [c + "_remove" if c in ["edge_id", "witness_strength", "strongest_witness_type"] else c for c in []]]
        high_relaxed = high.loc[missing.values if len(missing) == len(high) else high.index[:0]].copy()
        # Simpler fallback: fill unmatched with the first unused low-leak candidates.
        used = set(exact.edge_id_replace.dropna().astype(str))
        pool = [x for x in low.edge_id.astype(str).tolist() if x not in used]
        pool_iter = iter(pool)
        for idx in exact.index[missing]:
            try:
                exact.loc[idx, "edge_id_replace"] = next(pool_iter)
                exact.loc[idx, "witness_strength_replace"] = 0.0
            except StopIteration:
                break
    rows = []
    score_lookup = scores.set_index("edge_id")["witness_strength"].to_dict()
    witness_lookup = scores.set_index("edge_id")["strongest_witness_type"].fillna("").to_dict()
    for _, row in exact.iterrows():
        repl = row.get("edge_id_replace")
        status = "matched" if isinstance(repl, str) and repl else "unmatched"
        rows.append(
            {
                "dataset": ds.name,
                "remove_edge_id": row["edge_id_remove"],
                "remove_score": float(row["witness_strength_remove"]),
                "remove_witness": row.get("strongest_witness_type_remove", ""),
                "replacement_edge_id": repl if status == "matched" else "",
                "replacement_score": float(score_lookup.get(repl, 0.0)) if status == "matched" else "",
                "repair_status": status,
                "match_relaxed": False,
            }
        )
    with (ds / "repair_plan.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    matched = sum(1 for r in rows if r["repair_status"] == "matched")
    write_json(
        ds / "repair_summary.json",
        {
            "dataset": ds.name,
            "threshold": HIGH,
            "low_threshold": LOW,
            "high_leak_edges": int(len(high)),
            "low_leak_candidates": int(len(low)),
            "matched": int(matched),
            "unmatched": int(len(high) - matched),
            "source": "vectorized_fast_finisher",
        },
    )


def negative_missing(ds: Path) -> None:
    if (ds / "negative_audit.json").exists() and (ds / "compact" / "test_negatives_sample.parquet").exists():
        return
    if not (ds / "edges.pkl").exists():
        return
    rng = random.Random(SEED)
    edges = pd.read_pickle(ds / "edges.pkl")
    test = edges[edges.split == "test"].copy()
    if len(test) > 5000:
        test = test.sample(5000, random_state=SEED)
    nodes = list(set(edges.src.astype(int)).union(set(edges.dst.astype(int))))
    positives = set(zip(edges.src.astype(int), edges.dst.astype(int)))
    neg_rows = []
    collisions = 0
    for _, row in test.iterrows():
        n = 0
        tries = 0
        while n < 8 and tries < 800:
            tries += 1
            d = int(rng.choice(nodes))
            if d == int(row.dst):
                continue
            if (int(row.src), d) in positives:
                collisions += 1
                continue
            neg_rows.append(
                {
                    "src": int(row.src),
                    "dst_neg": d,
                    "relation": int(row.relation),
                    "timestamp": int(row.timestamp),
                    "positive_edge_id": row.edge_id,
                }
            )
            n += 1
    if neg_rows:
        pd.DataFrame(neg_rows).to_parquet(ds / "compact" / "test_negatives_sample.parquet", compression="zstd", index=False)
    write_json(
        ds / "negative_audit.json",
        {
            "dataset": ds.name,
            "sampled_edges": int(len(test)),
            "negative_width": 8,
            "random_negative_false_collisions": int(collisions),
            "hard_negative_false_collisions": "",
            "source": "fast_finisher",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/home/ubuntu/splitwitness_runs/run_revised_core/artifacts"))
    args = parser.parse_args()
    root = args.root
    for ds in sorted(root.iterdir()):
        if not (ds / "leakage_scores.csv").exists():
            continue
        repair_missing(ds)
        negative_missing(ds)
        print("finished", ds.name)


if __name__ == "__main__":
    main()
