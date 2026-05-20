#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from paper_common import (
    BASE,
    DATASETS,
    DATA_ROOT,
    load_edges,
    load_tgb_negatives,
    ogb_collab_negative_edges,
    write_csv,
)


def audit_ogb(base: Path, data_root: Path) -> dict[str, object]:
    dataset = "ogbl-collab"
    edges = load_edges(base, dataset)
    neg = ogb_collab_negative_edges(data_root)
    train_pairs = set(zip(edges["train"].src.astype(int), edges["train"].dst.astype(int)))
    valid_pairs = set(zip(edges["valid"].src.astype(int), edges["valid"].dst.astype(int)))
    test_pairs = set(zip(edges["test"].src.astype(int), edges["test"].dst.astype(int)))
    train_inv = set((d, s) for s, d in train_pairs)
    rows = len(neg)
    train_collision = sum((int(s), int(d)) in train_pairs for s, d in neg)
    valid_collision = sum((int(s), int(d)) in valid_pairs for s, d in neg)
    test_collision = sum((int(s), int(d)) in test_pairs for s, d in neg)
    inverse_train = sum((int(s), int(d)) in train_inv for s, d in neg)
    return {
        "Dataset": dataset,
        "Negative source": "official_ogb_global",
        "Queries audited": 1,
        "Negatives audited": rows,
        "Mean negatives per query": rows,
        "Positive tail included %": 0.0,
        "Train collision %": 100.0 * train_collision / max(1, rows),
        "Valid collision %": 100.0 * valid_collision / max(1, rows),
        "Test collision %": 100.0 * test_collision / max(1, rows),
        "Inverse train collision %": 100.0 * inverse_train / max(1, rows),
        "Duplicate negatives %": 100.0 * (rows - len(set(map(tuple, neg)))) / max(1, rows),
    }


def audit_tgb_dataset(base: Path, data_root: Path, dataset: str, max_queries: int | None, sampled_negatives_per_query: int) -> dict[str, object]:
    edges = load_edges(base, dataset)
    ns = load_tgb_negatives(data_root, dataset)
    if max_queries is not None and max_queries > 0 and len(ns) > max_queries:
        keys = list(ns)[:max_queries]
    else:
        keys = list(ns)
    train_pairs = set(zip(edges["train"].src.astype(int), edges["train"].dst.astype(int)))
    valid_pairs = set(zip(edges["valid"].src.astype(int), edges["valid"].dst.astype(int)))
    test_pairs = set(zip(edges["test"].src.astype(int), edges["test"].dst.astype(int)))
    train_triples = set(zip(edges["train"].src.astype(int), edges["train"].relation.astype(int), edges["train"].dst.astype(int)))
    valid_triples = set(zip(edges["valid"].src.astype(int), edges["valid"].relation.astype(int), edges["valid"].dst.astype(int)))
    test_triples = set(zip(edges["test"].src.astype(int), edges["test"].relation.astype(int), edges["test"].dst.astype(int)))
    train_inverse_pairs = set((d, s) for s, d in train_pairs)
    true_by_key = {}
    if dataset.startswith("tgbl"):
        for s, d, t in edges["test"][["src", "dst", "timestamp"]].astype(int).itertuples(index=False, name=None):
            true_by_key[(s, d, t)] = d
    else:
        # Multiple true tails can share a (time, source, relation) key.
        tmp: dict[tuple[int, int, int], set[int]] = {}
        for s, r, d, t in edges["test"][["src", "relation", "dst", "timestamp"]].astype(int).itertuples(index=False, name=None):
            tmp.setdefault((t, s, r), set()).add(d)
        true_by_key = tmp

    candidate_tails = np.array(sorted(set(pd.concat([edges[x]["dst"] for x in edges]).astype(int).tolist())), dtype=np.int64)
    total = 0
    positive_included = 0
    conflict_true_tail_entries = 0
    train_pair_collision = 0
    valid_pair_collision = 0
    test_pair_collision = 0
    train_triple_collision = 0
    valid_triple_collision = 0
    test_triple_collision = 0
    inverse_train_collision = 0
    duplicate_negatives = 0
    min_width = None
    max_width = 0
    rng = np.random.default_rng(20260518 + abs(hash(dataset)) % 1_000_000)
    for key in keys:
        arr = np.asarray(ns[key], dtype=np.int64)
        if len(arr) == 0:
            continue
        if dataset.startswith("tgbl"):
            s, d, _t = key
            r = -1
            true_tail = {int(d)}
            neg_arr = arr
        else:
            _t, s, r = key
            true_tail = set(int(x) for x in true_by_key.get(key, set()))
            conflict = set(int(x) for x in arr)
            sampled = []
            tries = 0
            while len(sampled) < sampled_negatives_per_query and tries < sampled_negatives_per_query * 100:
                tries += 1
                cand = int(candidate_tails[rng.integers(0, len(candidate_tails))])
                if cand in conflict or cand in true_tail:
                    continue
                sampled.append(cand)
            neg_arr = np.asarray(sampled, dtype=np.int64)
            # The TKGL pickle is a conflict set, not a negative set. Count whether
            # true tails are correctly present in that conflict set.
            conflict_true_tail_entries += sum(int(x) in conflict for x in true_tail)
        min_width = len(neg_arr) if min_width is None else min(min_width, len(neg_arr))
        max_width = max(max_width, len(neg_arr))
        total += len(neg_arr)
        duplicate_negatives += len(neg_arr) - len(set(int(x) for x in neg_arr))
        if dataset.startswith("tgbl"):
            positive_included += sum(int(x) in true_tail for x in neg_arr)
        for cand in neg_arr:
            cand = int(cand)
            pair = (int(s), cand)
            triple = (int(s), int(r), cand)
            if pair in train_pairs:
                train_pair_collision += 1
            if pair in valid_pairs:
                valid_pair_collision += 1
            if pair in test_pairs:
                test_pair_collision += 1
            if triple in train_triples:
                train_triple_collision += 1
            if triple in valid_triples:
                valid_triple_collision += 1
            if triple in test_triples:
                test_triple_collision += 1
            if pair in train_inverse_pairs:
                inverse_train_collision += 1
    return {
        "Dataset": dataset,
        "Negative source": "official_tgb" if dataset.startswith("tgbl") else "official_tgb_time_filtered_sampled",
        "Queries audited": len(keys),
        "Negatives audited": total,
        "Mean negatives per query": total / max(1, len(keys)),
        "Min negatives per query": 0 if min_width is None else min_width,
        "Max negatives per query": max_width,
        "Positive tail included %": 100.0 * positive_included / max(1, total if dataset.startswith("tgbl") else len(keys)),
        "Mean TKG true tails in conflict set": "" if dataset.startswith("tgbl") else conflict_true_tail_entries / max(1, len(keys)),
        "Sampled negative positive-tail collision %": 100.0 * positive_included / max(1, total),
        "Train pair collision %": 100.0 * train_pair_collision / max(1, total),
        "Valid pair collision %": 100.0 * valid_pair_collision / max(1, total),
        "Test pair collision %": 100.0 * test_pair_collision / max(1, total),
        "Train triple collision %": 100.0 * train_triple_collision / max(1, total),
        "Valid triple collision %": 100.0 * valid_triple_collision / max(1, total),
        "Test triple collision %": 100.0 * test_triple_collision / max(1, total),
        "Inverse train collision %": 100.0 * inverse_train_collision / max(1, total),
        "Duplicate negatives %": 100.0 * duplicate_negatives / max(1, total),
        "TKG conflict-set semantics": "no" if dataset.startswith("tgbl") else "yes",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out", type=Path, default=BASE / "paper_experiments" / "negative_audit")
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--max-queries", type=int, default=0, help="0 audits all queries.")
    parser.add_argument("--sampled-negatives-per-query", type=int, default=100)
    args = parser.parse_args()

    rows = []
    for dataset in args.datasets:
        if dataset == "ogbl-collab":
            rows.append(audit_ogb(args.base, args.data_root))
        else:
            rows.append(audit_tgb_dataset(args.base, args.data_root, dataset, None if args.max_queries == 0 else args.max_queries, args.sampled_negatives_per_query))
    write_csv(args.out / "negative_set_audit.csv", pd.DataFrame(rows))


if __name__ == "__main__":
    main()
