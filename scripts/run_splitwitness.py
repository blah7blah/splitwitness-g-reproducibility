#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gzip
import hashlib
import json
import math
import os
import random
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SEED = 20260518
HIGH = 0.7
LOW = 0.2
MAX_COMPOSITION_TEST = 250_000
MAX_NEIGHBORS = 800
EVAL_NEGATIVES = 8
EVAL_MAX_EDGES = 500
RANK_MODELS = ["EdgeBank", "DegreePop", "CommonNeighbors", "AdamicAdar", "Path2", "SplitWitness"]
TGB_NAME_MAP = {
    "tgbl-wiki-v2": "tgbl-wiki",
    "tgbl-review-v2": "tgbl-review",
}


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def pct(x: float) -> float:
    return round(100.0 * float(x), 4)


def load_triples(path: Path, split: str, dataset: str) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                parts = line.strip().split()
            if len(parts) < 3:
                continue
            rows.append((dataset, f"{dataset}:{split}:{i}", split, parts[0], parts[1], parts[2], -1, "", "", 1.0))
    return pd.DataFrame(
        rows,
        columns=["dataset", "edge_id", "split", "src_raw", "relation_raw", "dst_raw", "timestamp", "src_type", "dst_type", "weight"],
    )


def encode_edges(df: pd.DataFrame) -> pd.DataFrame:
    node_values = pd.concat([df["src_raw"], df["dst_raw"]], ignore_index=True).astype(str).unique()
    rel_values = df["relation_raw"].astype(str).unique()
    node_map = {v: i for i, v in enumerate(node_values)}
    rel_map = {v: i for i, v in enumerate(rel_values)}
    df = df.copy()
    df["src"] = df["src_raw"].astype(str).map(node_map).astype(np.int64)
    df["dst"] = df["dst_raw"].astype(str).map(node_map).astype(np.int64)
    df["relation"] = df["relation_raw"].astype(str).map(rel_map).astype(np.int64)
    return df[["dataset", "edge_id", "split", "src", "relation", "dst", "timestamp", "src_type", "dst_type", "weight"]]


def load_historical(data_root: Path) -> dict[str, pd.DataFrame]:
    specs = {
        "FB15k": data_root / "FB15k" / "manual",
        "WN18": data_root / "WN18" / "manual",
        "WN18RR": data_root / "WN18RR" / "wn18rr",
    }
    out = {}
    for name, root in specs.items():
        files = {s: root / f"{'valid' if s == 'valid' else s}.txt" for s in ["train", "valid", "test"]}
        if all(p.exists() for p in files.values()):
            parts = [load_triples(files[s], s, name) for s in ["train", "valid", "test"]]
            out[name] = encode_edges(pd.concat(parts, ignore_index=True))
    # Corrupt FB15k-237 zips are skipped, but a valid extracted copy is used if present.
    fb237 = data_root / "FB15k_237"
    candidates = list(fb237.rglob("train.txt"))
    for train in candidates:
        root = train.parent
        valid = root / "valid.txt"
        test = root / "test.txt"
        if valid.exists() and test.exists():
            parts = [load_triples(root / f, s, "FB15k-237") for f, s in [("train.txt", "train"), ("valid.txt", "valid"), ("test.txt", "test")]]
            out["FB15k-237"] = encode_edges(pd.concat(parts, ignore_index=True))
            break
    return out


def load_ogb(name: str, data_dir: Path) -> pd.DataFrame:
    import torch
    from ogb.linkproppred import LinkPropPredDataset

    old_load = torch.load
    def trusted_load(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("weights_only", False)
        return old_load(*args, **kwargs)
    torch.load = trusted_load
    ds = LinkPropPredDataset(name=name, root=str(data_dir))
    split = ds.get_edge_split()
    rows = []
    for split_name in ["train", "valid", "test"]:
        item = split[split_name]
        if "edge" in item:
            edge = np.asarray(item["edge"])
            years = np.asarray(item.get("year", np.full(len(edge), -1))).reshape(-1)
            for i, ((s, d), t) in enumerate(zip(edge, years)):
                rows.append((name, f"{name}:{split_name}:{i}", split_name, int(s), -1, int(d), int(t), "", "", 1.0))
        elif "source_node" in item and "target_node" in item:
            src = np.asarray(item["source_node"]).reshape(-1)
            dst = np.asarray(item["target_node"]).reshape(-1)
            for i, (s, d) in enumerate(zip(src, dst)):
                rows.append((name, f"{name}:{split_name}:{i}", split_name, int(s), -1, int(d), -1, "", "", 1.0))
    return pd.DataFrame(rows, columns=["dataset", "edge_id", "split", "src", "relation", "dst", "timestamp", "src_type", "dst_type", "weight"])


def write_compact_tables(name: str, df: pd.DataFrame, ds_dir: Path) -> None:
    compact = df[["edge_id", "src", "dst", "relation", "timestamp", "split"]].copy()
    compact["label"] = 1
    compact_dir = ds_dir / "compact"
    compact_dir.mkdir(parents=True, exist_ok=True)
    for split, out_name in [("train", "train_edges.parquet"), ("valid", "val_edges.parquet"), ("test", "test_edges.parquet")]:
        compact[compact.split == split].drop(columns=["split"]).to_parquet(compact_dir / out_name, compression="zstd", index=False)
    metadata = {
        "dataset": name,
        "rows": int(len(compact)),
        "splits": {str(k): int(v) for k, v in compact["split"].value_counts().to_dict().items()},
        "schema": {
            "src": "int",
            "dst": "int",
            "relation": "int",
            "timestamp": "int",
            "split": "str",
            "label": "int",
        },
    }
    write_json(compact_dir / "metadata.json", metadata)


def load_tgb(name: str, data_dir: Path) -> pd.DataFrame:
    from tgb.linkproppred import dataset as tgb_dataset_mod

    public_name = name
    tgb_name = TGB_NAME_MAP.get(name, name)
    tgb_dataset_mod.PROJ_DIR = ""
    LinkPropPredDataset = tgb_dataset_mod.LinkPropPredDataset

    ds = LinkPropPredDataset(name=tgb_name, root=str(data_dir) + "/")
    full = ds.full_data
    src = np.asarray(full["sources"])
    dst = np.asarray(full["destinations"])
    ts = np.asarray(full["timestamps"]).astype(np.int64)
    rel = np.asarray(full.get("edge_type", np.full(len(src), -1))).astype(np.int64)
    train_mask = np.asarray(ds.train_mask)
    val_mask = np.asarray(ds.val_mask)
    test_mask = np.asarray(ds.test_mask)
    split = np.full(len(src), "unused", dtype=object)
    split[train_mask] = "train"
    split[val_mask] = "valid"
    split[test_mask] = "test"
    rows = []
    counters = Counter()
    for i in np.nonzero(split != "unused")[0]:
        sp = split[i]
        j = counters[sp]
        counters[sp] += 1
        rows.append((public_name, f"{public_name}:{sp}:{j}", sp, int(src[i]), int(rel[i]), int(dst[i]), int(ts[i]), "", "", 1.0))
    return pd.DataFrame(rows, columns=["dataset", "edge_id", "split", "src", "relation", "dst", "timestamp", "src_type", "dst_type", "weight"])


def deg_bucket(values: pd.Series) -> pd.Series:
    vals = values.fillna(0).astype(float)
    return pd.cut(vals, bins=[-1, 0, 5, 25, 100, float("inf")], labels=[0, 1, 2, 3, 4]).astype(int)


def build_context(df: pd.DataFrame) -> dict[str, Any]:
    train = df[df.split == "train"]
    exact = set(zip(train.src, train.relation, train.dst))
    pairs = set(zip(train.src, train.dst))
    rev_pairs = set(zip(train.dst, train.src))
    out_adj: dict[int, set[int]] = defaultdict(set)
    in_adj: dict[int, set[int]] = defaultdict(set)
    for s, d in zip(train.src.to_numpy(), train.dst.to_numpy()):
        if len(out_adj[int(s)]) < MAX_NEIGHBORS:
            out_adj[int(s)].add(int(d))
        if len(in_adj[int(d)]) < MAX_NEIGHBORS:
            in_adj[int(d)].add(int(s))
    src_deg = Counter(train.src.to_numpy())
    dst_deg = Counter(train.dst.to_numpy())
    all_dst_degrees = np.array(list(dst_deg.values()) or [0])
    pop_threshold = float(np.quantile(all_dst_degrees, 0.95))
    inv_rels = infer_inverse_relations(train)
    return {
        "train": train,
        "exact": exact,
        "pairs": pairs,
        "rev_pairs": rev_pairs,
        "out_adj": out_adj,
        "in_adj": in_adj,
        "src_deg": src_deg,
        "dst_deg": dst_deg,
        "pop_threshold": pop_threshold,
        "inverse_relations": inv_rels,
        "node_ids": np.array(sorted(set(df.src).union(set(df.dst))), dtype=np.int64),
        "node_list": sorted(set(df.src).union(set(df.dst))),
    }


def infer_inverse_relations(train: pd.DataFrame, max_pairs_per_rel: int = 50_000) -> dict[int, set[int]]:
    by_rel: dict[int, set[tuple[int, int]]] = defaultdict(set)
    for r, sub in train.groupby("relation"):
        sample = sub[["src", "dst"]].head(max_pairs_per_rel)
        by_rel[int(r)] = set(zip(sample.src.astype(int), sample.dst.astype(int)))
    rels = list(by_rel)
    inv: dict[int, set[int]] = defaultdict(set)
    for r1 in rels:
        p1 = by_rel[r1]
        if not p1:
            continue
        rev1 = {(d, s) for s, d in p1}
        for r2 in rels:
            if r1 == r2 and len(rels) > 1:
                continue
            p2 = by_rel[r2]
            denom = max(1, min(len(rev1), len(p2)))
            overlap = len(rev1 & p2) / denom
            if overlap >= 0.2 and len(rev1 & p2) >= 20:
                inv[r1].add(r2)
    return inv


def witness_certificate(row: Any, ctx: dict[str, Any], do_composition: bool = True) -> dict[str, Any]:
    s, r, d, t = int(row.src), int(row.relation), int(row.dst), int(row.timestamp)
    witness_types: list[str] = []
    paths: list[Any] = []
    strengths: dict[str, float] = {}
    support = 0
    temporal_gap = None
    if (s, r, d) in ctx["exact"]:
        witness_types.append("duplicate")
        strengths["duplicate"] = 1.0
        support += 1
    inv_hit = False
    for inv_r in ctx["inverse_relations"].get(r, set()):
        if (d, inv_r, s) in ctx["exact"]:
            inv_hit = True
            break
    if inv_hit:
        witness_types.append("inverse_exact_relation")
        strengths["inverse_exact_relation"] = 0.85
        support += 1
    elif (d, s) in ctx["pairs"] or (s, d) in ctx["rev_pairs"]:
        witness_types.append("inverse_or_reverse_pair")
        strengths["inverse_or_reverse_pair"] = 0.65
        support += 1
    if (s, d) in ctx["pairs"] and "duplicate" not in witness_types:
        witness_types.append("temporal_or_pair_recurrence")
        strengths["temporal_or_pair_recurrence"] = 0.9
        support += 1
        temporal_gap = -1
    if do_composition:
        left = ctx["out_adj"].get(s, set())
        right = ctx["in_adj"].get(d, set())
        if left and right:
            inter = left & right
            if inter:
                z = next(iter(inter))
                witness_types.append("composition_len2")
                strengths["composition_len2"] = 0.7
                paths.append([s, z, d])
                support += 1
    dst_train_degree = int(ctx["dst_deg"].get(d, 0))
    if dst_train_degree >= max(1.0, ctx["pop_threshold"]):
        witness_types.append("degree_popularity")
        strengths["degree_popularity"] = 0.4
    if strengths:
        strongest = max(strengths, key=strengths.get)
        strength = float(strengths[strongest])
    else:
        strongest = ""
        strength = 0.0
    return {
        "dataset": row.dataset,
        "edge_id": row.edge_id,
        "split": row.split,
        "src": s,
        "relation": r,
        "dst": d,
        "timestamp": t,
        "witness_types": witness_types,
        "strongest_witness_type": strongest,
        "witness_edges_or_paths": paths,
        "witness_strength": strength,
        "support_count": support,
        "rule_confidence": strength,
        "temporal_gap": temporal_gap,
        "negative_issue": None,
        "repair_action": "replace_with_distribution_matched_low_leak_edge" if strength >= HIGH else "keep",
        "dst_train_degree": dst_train_degree,
        "src_train_degree": int(ctx["src_deg"].get(s, 0)),
    }


def audit_dataset(name: str, df: pd.DataFrame, out_root: Path) -> dict[str, Any]:
    ds_dir = out_root / "artifacts" / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    write_compact_tables(name, df, ds_dir)
    df.to_pickle(ds_dir / "edges.pkl")
    df.to_csv(ds_dir / "edges.csv.gz", index=False)
    dup_same_split = int(df.duplicated(["split", "src", "relation", "dst", "timestamp"]).sum())
    dup_any_split = int(df.duplicated(["src", "relation", "dst", "timestamp"]).sum())
    ctx = build_context(df)
    test = df[df.split == "test"].copy()
    test["src_train_degree"] = test.src.map(lambda x: ctx["src_deg"].get(int(x), 0))
    test["dst_train_degree"] = test.dst.map(lambda x: ctx["dst_deg"].get(int(x), 0))
    test["src_degree_bucket"] = deg_bucket(test["src_train_degree"])
    test["dst_degree_bucket"] = deg_bucket(test["dst_train_degree"])
    do_comp = len(test) <= MAX_COMPOSITION_TEST
    certs = [witness_certificate(row, ctx, do_comp) for row in test.itertuples(index=False)]
    scores = pd.DataFrame(certs)
    if scores.empty:
        scores = pd.DataFrame(columns=["witness_strength", "strongest_witness_type", "witness_types"])
    scores["certified"] = scores.witness_strength.astype(float) > 0
    scores["src_degree_bucket"] = test["src_degree_bucket"].to_numpy() if len(test) else []
    scores["dst_degree_bucket"] = test["dst_degree_bucket"].to_numpy() if len(test) else []
    scores.to_csv(ds_dir / "leakage_scores.csv", index=False)
    with gzip.open(ds_dir / "certificates.jsonl.gz", "wt", encoding="utf-8") as f:
        for rec in certs:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    counts = Counter()
    for wlist in scores.get("witness_types", pd.Series(dtype=object)):
        for w in wlist:
            counts[w] += 1
    ntest = max(1, len(test))
    audit = {
        "dataset": name,
        "counts": {
            "test_edges": int(len(test)),
            "duplicate": counts["duplicate"],
            "inverse": counts["inverse_exact_relation"] + counts["inverse_or_reverse_pair"],
            "composition": counts["composition_len2"],
            "recurrence": counts["temporal_or_pair_recurrence"],
            "degree_popularity": counts["degree_popularity"],
        },
        "rates": {
            "duplicate": counts["duplicate"] / ntest,
            "inverse": (counts["inverse_exact_relation"] + counts["inverse_or_reverse_pair"]) / ntest,
            "composition": counts["composition_len2"] / ntest,
            "recurrence": counts["temporal_or_pair_recurrence"] / ntest,
            "degree_popularity": counts["degree_popularity"] / ntest,
        },
        "composition_enabled": do_comp,
        "duplicate_inventory": {
            "duplicate_rows_same_split": dup_same_split,
            "duplicate_rows_any_split": dup_any_split,
            "duplicate_edge_ids": int(df.edge_id.duplicated().sum()),
        },
    }
    score_summary = {
        "dataset": name,
        "test_edges": int(len(test)),
        "certified_edges": int(scores.certified.sum()) if len(scores) else 0,
        "certified_leakage_rate": float(scores.certified.mean()) if len(scores) else 0.0,
        "mean_leak_score": float(scores.witness_strength.mean()) if len(scores) else 0.0,
        "median_leak_score": float(scores.witness_strength.median()) if len(scores) else 0.0,
        "by_strongest_witness": {str(k): int(v) for k, v in Counter(scores.strongest_witness_type).items()},
    }
    write_json(ds_dir / "audit_summary.json", audit)
    write_json(ds_dir / "score_summary.json", score_summary)
    repair_summary, repair_plan = build_repair(scores, ds_dir)
    neg = negative_and_baselines(name, df, scores, ctx, ds_dir)
    dist = distribution_summary(name, df, scores, repair_plan, ds_dir)
    return {
        "dataset": name,
        "status": "ok",
        "audit": audit,
        "score": score_summary,
        "repair": repair_summary,
        "negative": neg["summary"],
        "model": neg["model_rows"],
        "distribution": dist,
    }


def match_key(row: pd.Series, relaxed: bool = False) -> tuple[Any, ...]:
    if relaxed:
        return (row["relation"], row["src_degree_bucket"], row["dst_degree_bucket"])
    return (row["relation"], row["timestamp"], row["src_degree_bucket"], row["dst_degree_bucket"])


def build_repair(scores: pd.DataFrame, ds_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if scores.empty:
        summary = {"high_leak_edges": 0, "low_leak_candidates": 0, "matched": 0, "unmatched": 0, "threshold": HIGH, "low_threshold": LOW}
        write_json(ds_dir / "repair_summary.json", summary)
        return summary, []
    high = scores[scores.witness_strength >= HIGH].copy()
    low = scores[scores.witness_strength <= LOW].copy()
    pools: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    pools_relaxed: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for _, row in low.iterrows():
        rec = row.to_dict()
        pools[match_key(row, False)].append(rec)
        pools_relaxed[match_key(row, True)].append(rec)
    used: set[str] = set()
    plan = []
    for _, row in high.iterrows():
        rec = row.to_dict()
        repl = None
        relaxed = False
        for cand in pools.get(match_key(row, False), []):
            if cand["edge_id"] not in used:
                repl = cand
                break
        if repl is None:
            relaxed = True
            for cand in pools_relaxed.get(match_key(row, True), []):
                if cand["edge_id"] not in used:
                    repl = cand
                    break
        if repl is not None:
            used.add(repl["edge_id"])
            plan.append(
                {
                    "dataset": row["dataset"],
                    "remove_edge_id": row["edge_id"],
                    "remove_score": float(row["witness_strength"]),
                    "remove_witness": row["strongest_witness_type"],
                    "replacement_edge_id": repl["edge_id"],
                    "replacement_score": float(repl["witness_strength"]),
                    "repair_status": "matched",
                    "match_relaxed": relaxed,
                }
            )
        else:
            plan.append(
                {
                    "dataset": row["dataset"],
                    "remove_edge_id": row["edge_id"],
                    "remove_score": float(row["witness_strength"]),
                    "remove_witness": row["strongest_witness_type"],
                    "replacement_edge_id": "",
                    "replacement_score": "",
                    "repair_status": "unmatched",
                    "match_relaxed": True,
                }
            )
    with (ds_dir / "repair_plan.jsonl").open("w", encoding="utf-8") as f:
        for row in plan:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    summary = {
        "dataset": scores.dataset.iloc[0] if len(scores) else ds_dir.name,
        "threshold": HIGH,
        "low_threshold": LOW,
        "high_leak_edges": int(len(high)),
        "low_leak_candidates": int(len(low)),
        "matched": sum(1 for row in plan if row["repair_status"] == "matched"),
        "unmatched": sum(1 for row in plan if row["repair_status"] != "matched"),
    }
    write_json(ds_dir / "repair_summary.json", summary)
    return summary, plan


def sample_negatives(row: pd.Series, node_ids: list[int], positives: set[tuple[int, int]], n: int, hard_nodes: list[int] | None = None) -> list[int]:
    rng = random.Random(SEED + hash(row.edge_id) % 1_000_000)
    pool = hard_nodes if hard_nodes else node_ids
    out = []
    tries = 0
    while len(out) < n and tries < n * 100:
        d = int(rng.choice(pool))
        tries += 1
        if d != int(row.dst) and (int(row.src), d) not in positives:
            out.append(d)
    return out


def score_edge(model: str, s: int, d: int, ctx: dict[str, Any]) -> float:
    if model == "EdgeBank":
        return 1.0 if (s, d) in ctx["pairs"] else 0.0
    if model == "DegreePop":
        return float(ctx["dst_deg"].get(d, 0))
    if model == "Path2":
        return 1.0 if (ctx["out_adj"].get(s, set()) & ctx["in_adj"].get(d, set())) else 0.0
    if model == "CommonNeighbors":
        return float(len(ctx["out_adj"].get(s, set()) & ctx["in_adj"].get(d, set())))
    if model == "AdamicAdar":
        score = 0.0
        for z in ctx["out_adj"].get(s, set()) & ctx["in_adj"].get(d, set()):
            deg = len(ctx["out_adj"].get(z, set())) + len(ctx["in_adj"].get(z, set()))
            if deg > 1:
                score += 1.0 / np.log(deg)
        return float(score)
    if model == "SplitWitness":
        val = 0.0
        if (s, d) in ctx["pairs"]:
            val = max(val, 0.9)
        if d in ctx["dst_deg"]:
            val = max(val, min(0.4, ctx["dst_deg"][d] / max(ctx["pop_threshold"], 1.0) * 0.4))
        if ctx["out_adj"].get(s, set()) & ctx["in_adj"].get(d, set()):
            val = max(val, 0.7)
        return val
    return 0.0


def eval_model(test: pd.DataFrame, ctx: dict[str, Any], model: str, mode: str = "random") -> dict[str, float]:
    if len(test) > EVAL_MAX_EDGES:
        test = test.sample(EVAL_MAX_EDGES, random_state=SEED)
    positives = set(zip(ctx["train"].src.astype(int), ctx["train"].dst.astype(int)))
    hard_nodes = [n for n, _ in ctx["dst_deg"].most_common(min(5000, len(ctx["dst_deg"])))]
    mrr = []
    hits1 = hits10 = 0
    for _, row in test.iterrows():
        neg_dst = sample_negatives(row, ctx["node_list"], positives, EVAL_NEGATIVES, hard_nodes if mode == "hard" else None)
        pos_score = score_edge(model, int(row.src), int(row.dst), ctx)
        neg_scores = [score_edge(model, int(row.src), int(d), ctx) for d in neg_dst]
        rank = 1 + sum(ns > pos_score for ns in neg_scores) + 0.5 * sum(ns == pos_score for ns in neg_scores)
        mrr.append(1.0 / rank)
        hits1 += rank <= 1
        hits10 += rank <= 10
    denom = max(1, len(mrr))
    return {"MRR": float(np.mean(mrr)) if mrr else 0.0, "Hits@1": hits1 / denom, "Hits@10": hits10 / denom, "eval_edges": int(len(mrr))}


def negative_and_baselines(name: str, df: pd.DataFrame, scores: pd.DataFrame, ctx: dict[str, Any], ds_dir: Path) -> dict[str, Any]:
    test = df[df.split == "test"].merge(scores[["edge_id", "witness_strength"]], on="edge_id", how="left")
    positives_all = set(zip(df.src.astype(int), df.dst.astype(int)))
    random_collisions = 0
    hard_collisions = 0
    hard_nodes = [n for n, _ in ctx["dst_deg"].most_common(min(5000, len(ctx["dst_deg"])))]
    audit_sample = test if len(test) <= 5_000 else test.sample(5_000, random_state=SEED)
    for _, row in audit_sample.iterrows():
        random_collisions += sum((int(row.src), d) in positives_all for d in sample_negatives(row, ctx["node_list"], positives_all, 8))
        hard_collisions += sum((int(row.src), d) in positives_all for d in sample_negatives(row, ctx["node_list"], positives_all, 8, hard_nodes))
    neg_rows = []
    neg_sample = audit_sample.head(50_000)
    for _, row in neg_sample.iterrows():
        for dneg in sample_negatives(row, ctx["node_list"], positives_all, min(20, EVAL_NEGATIVES)):
            neg_rows.append(
                {
                    "src": int(row.src),
                    "dst_neg": int(dneg),
                    "relation": int(row.relation),
                    "timestamp": int(row.timestamp),
                    "positive_edge_id": row.edge_id,
                }
            )
    if neg_rows:
        pd.DataFrame(neg_rows).to_parquet(ds_dir / "compact" / "test_negatives_sample.parquet", compression="zstd", index=False)
    neg_summary = {
        "dataset": name,
        "sampled_edges": int(len(audit_sample)),
        "random_negative_false_collisions": int(random_collisions),
        "hard_negative_false_collisions": int(hard_collisions),
        "negative_width": 8,
    }
    model_rows = []
    for model in RANK_MODELS:
        official = eval_model(test, ctx, model, "random")
        hard = eval_model(test, ctx, model, "hard")
        model_rows.append({"dataset": name, "model": model, "negative_set": "random", **official})
        model_rows.append({"dataset": name, "model": model, "negative_set": "hard", **hard})
        for bucket, sub in scores.assign(bucket=scores.witness_strength.map(lambda x: "low" if x < LOW else "medium" if x < HIGH else "high")).groupby("bucket"):
            ids = set(sub.edge_id)
            tsub = test[test.edge_id.isin(ids)]
            if len(tsub):
                res = eval_model(tsub, ctx, model, "random")
                model_rows.append({"dataset": name, "model": model, "negative_set": "random", "leak_bucket": bucket, **res})
    write_json(ds_dir / "negative_audit.json", neg_summary)
    write_csv(ds_dir / "model_baselines.csv", model_rows)
    return {"summary": neg_summary, "model_rows": model_rows}


def kl_counter(a: pd.Series, b: pd.Series) -> float:
    ca = a.value_counts(normalize=True)
    cb = b.value_counts(normalize=True)
    keys = ca.index.union(cb.index)
    pa = ca.reindex(keys, fill_value=0.0).to_numpy() + 1e-12
    pb = cb.reindex(keys, fill_value=0.0).to_numpy() + 1e-12
    return float(np.sum(pa * np.log(pa / pb)))


def ks(a: pd.Series, b: pd.Series) -> float:
    va = np.sort(a.astype(float).to_numpy())
    vb = np.sort(b.astype(float).to_numpy())
    if len(va) == 0 or len(vb) == 0:
        return 0.0
    grid = np.unique(np.concatenate([va, vb]))
    return float(np.max(np.abs(np.searchsorted(va, grid, side="right") / len(va) - np.searchsorted(vb, grid, side="right") / len(vb))))


def wdist_bucket(a: pd.Series, b: pd.Series) -> float:
    return float(abs(a.astype(float).mean() - b.astype(float).mean()))


def apply_repair(scores: pd.DataFrame, plan: list[dict[str, Any]], method: str) -> pd.DataFrame:
    rng = random.Random(SEED)
    if scores.empty:
        return scores
    high_ids = scores[scores.witness_strength >= HIGH].edge_id.tolist()
    low_ids = scores[scores.witness_strength <= LOW].edge_id.tolist()
    if not high_ids or not low_ids:
        return scores.copy()
    if method == "SplitWitness":
        remove = [p["remove_edge_id"] for p in plan if p["repair_status"] == "matched"]
        add = [p["replacement_edge_id"] for p in plan if p["repair_status"] == "matched"]
    elif method == "Random":
        n = min(len(high_ids), len(low_ids))
        remove = rng.sample(scores.edge_id.tolist(), n)
        add = rng.sample(low_ids, n)
    else:
        remove, add = [], []
        lows = scores[scores.edge_id.isin(low_ids)]
        used = set()
        groups = {k: list(v.edge_id) for k, v in lows.groupby(["src_degree_bucket", "dst_degree_bucket"])}
        for _, row in scores[scores.edge_id.isin(high_ids)].iterrows():
            cands = groups.get((row.src_degree_bucket, row.dst_degree_bucket), low_ids)
            pick = next((c for c in cands if c not in used), None)
            if pick:
                remove.append(row.edge_id)
                add.append(pick)
                used.add(pick)
    return pd.concat([scores[~scores.edge_id.isin(remove)], scores[scores.edge_id.isin(add)]], ignore_index=True)


def distribution_summary(name: str, df: pd.DataFrame, scores: pd.DataFrame, plan: list[dict[str, Any]], ds_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for method in ["Random", "Degree", "SplitWitness"]:
        repaired = apply_repair(scores, plan, method)
        rows.append(
            {
                "dataset": name,
                "repair_method": method,
                "relation_kl": round(kl_counter(scores.relation, repaired.relation), 6) if len(repaired) else 0.0,
                "time_ks": round(ks(scores.timestamp, repaired.timestamp), 6) if len(repaired) else 0.0,
                "degree_wdist": round((wdist_bucket(scores.src_degree_bucket, repaired.src_degree_bucket) + wdist_bucket(scores.dst_degree_bucket, repaired.dst_degree_bucket)) / 2, 6) if len(repaired) else 0.0,
                "type_kl": 0.0,
                "connectivity_change": round(abs(len(set(repaired.src).union(set(repaired.dst))) - len(set(scores.src).union(set(scores.dst)))) / max(1, len(set(scores.src).union(set(scores.dst)))), 6) if len(repaired) else 0.0,
                "official_mean_leak_score": round(float(scores.witness_strength.mean()), 6) if len(scores) else 0.0,
                "repaired_mean_leak_score": round(float(repaired.witness_strength.mean()), 6) if len(repaired) else 0.0,
            }
        )
    write_csv(ds_dir / "distribution_repair.csv", rows)
    return rows


def file_duplicates(root: Path, out_dir: Path) -> list[dict[str, Any]]:
    by_size: dict[int, list[Path]] = defaultdict(list)
    for p in root.rglob("*"):
        if p.is_file() and p.stat().st_size > 1024 * 1024:
            by_size[p.stat().st_size].append(p)
    rows = []
    for size, paths in by_size.items():
        if len(paths) < 2:
            continue
        hashes: dict[str, list[Path]] = defaultdict(list)
        for p in paths:
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            hashes[h.hexdigest()].append(p)
        for digest, group in hashes.items():
            if len(group) > 1:
                rows.append({"sha256": digest, "size_bytes": size, "copies": len(group), "paths": ";".join(str(p) for p in group)})
    write_csv(out_dir / "tables" / "duplicate_files.csv", rows)
    return rows


def render_report(out_dir: Path, results: list[dict[str, Any]], duplicate_files: list[dict[str, Any]]) -> None:
    exp1 = []
    exp3 = []
    exp5 = []
    exp4 = []
    model_rows = []
    dup_rows = []
    for res in results:
        if res.get("status") != "ok":
            continue
        a, s, r = res["audit"], res["score"], res["repair"]
        exp1.append(
            {
                "Dataset": res["dataset"],
                "Test edges": a["counts"]["test_edges"],
                "Duplicate %": pct(a["rates"]["duplicate"]),
                "Inverse %": pct(a["rates"]["inverse"]),
                "Composition %": pct(a["rates"]["composition"]),
                "Recurrence %": pct(a["rates"]["recurrence"]),
                "Certified leakage %": pct(s["certified_leakage_rate"]),
                "Mean leak": round(s["mean_leak_score"], 4),
            }
        )
        dup_rows.append({"Dataset": res["dataset"], **a["duplicate_inventory"]})
        exp4.append({"Dataset": res["dataset"], **res["negative"]})
        model_rows.extend(res["model"])
        for drow in res["distribution"]:
            exp5.append(drow)
            exp3.append(
                {
                    "Dataset": res["dataset"],
                    "Repair": drow["repair_method"],
                    "Official leak": drow["official_mean_leak_score"],
                    "Repaired leak": drow["repaired_mean_leak_score"],
                    "Deflation": round(drow["official_mean_leak_score"] - drow["repaired_mean_leak_score"], 6),
                    "Matched": r["matched"],
                    "Unmatched": r["unmatched"],
                }
            )
    write_csv(out_dir / "tables" / "experiment1_audit.csv", exp1)
    write_csv(out_dir / "tables" / "experiment2_model_buckets.csv", model_rows)
    write_csv(out_dir / "tables" / "experiment3_repair_deflation.csv", exp3)
    write_csv(out_dir / "tables" / "experiment4_negative_repair.csv", exp4)
    write_csv(out_dir / "tables" / "experiment5_distribution.csv", exp5)
    write_csv(out_dir / "tables" / "duplicate_data_inventory.csv", dup_rows)
    def md_table(rows: list[dict[str, Any]], limit: int | None = None) -> str:
        rows = rows[:limit] if limit else rows
        if not rows:
            return "_No rows._"
        keys = list(rows[0])
        lines = ["| " + " | ".join(keys) + " |", "| " + " | ".join(["---"] * len(keys)) + " |"]
        for row in rows:
            lines.append("| " + " | ".join(str(row.get(k, "")) for k in keys) + " |")
        return "\n".join(lines)
    report = [
        "# SplitWitness-G Fast Experiment Results",
        "",
        "Fresh run from `/home/ubuntu/plan1.md`. Output filenames avoid CPU/GPU names.",
        "",
        "## Experiment 1: Leakage Audit",
        md_table(exp1),
        "",
        "## Experiment 2: Model/Signal Baselines",
        "Rows include random and hard sampled negatives, plus leak-bucket rows where available.",
        md_table(model_rows, 60),
        "",
        "## Experiment 3: Repair Deflation",
        md_table(exp3),
        "",
        "## Experiment 4: Negative Repair",
        md_table(exp4),
        "",
        "## Experiment 5: Distribution Preservation",
        md_table(exp5),
        "",
        "## Duplicate Checks",
        md_table(dup_rows),
        "",
        f"Large duplicate file groups: {len(duplicate_files)}.",
        "",
        "## Loader Notes",
    ]
    for res in results:
        if res.get("status") != "ok":
            report.append(f"- {res.get('dataset')}: {res.get('status')} ({res.get('error', '')})")
    (out_dir / "paper_tables.md").write_text("\n".join(report), encoding="utf-8")


def run_one(args: tuple[str, pd.DataFrame, str]) -> dict[str, Any]:
    name, df, out_root_s = args
    out_root = Path(out_root_s)
    try:
        log(f"auditing {name}: {len(df):,} edges")
        return audit_dataset(name, df, out_root)
    except Exception as e:
        return {"dataset": name, "status": "error", "error": repr(e)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/home/ubuntu/splitwitness_runs/latest"))
    ap.add_argument("--data", type=Path, default=Path("/home/ubuntu/splitwitness_runs/data"))
    ap.add_argument("--historical", type=Path, default=Path("/home/ubuntu/historical_kg"))
    ap.add_argument("--no-historical", action="store_true")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--ogb", nargs="*", default=["ogbl-collab"])
    ap.add_argument("--tgb", nargs="*", default=[])
    args = ap.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    args.out.mkdir(parents=True, exist_ok=True)
    args.data.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "manifest.json", {"seed": SEED, "high_threshold": HIGH, "low_threshold": LOW, "started": now(), "gpu_visible": shutil.which("nvidia-smi") is not None})

    datasets: dict[str, pd.DataFrame] = {}
    if not args.no_historical:
        datasets.update(load_historical(args.historical))
    load_errors = []
    for name in args.ogb:
        try:
            log(f"loading OGB {name}")
            datasets[name] = load_ogb(name, args.data)
        except Exception as e:
            load_errors.append({"dataset": name, "status": "load_error", "error": repr(e)})
    for name in args.tgb:
        try:
            log(f"loading TGB {name}")
            datasets[name] = load_tgb(name, args.data)
        except Exception as e:
            load_errors.append({"dataset": name, "status": "load_error", "error": repr(e)})
    write_json(args.out / "load_errors.json", load_errors)
    work = [(name, df, str(args.out)) for name, df in datasets.items()]
    results = []
    with cf.ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(work) or 1))) as ex:
        for res in ex.map(run_one, work):
            log(f"finished {res.get('dataset')}: {res.get('status')}")
            results.append(res)
    results.extend(load_errors)
    write_json(args.out / "all_results.json", results)
    dups = file_duplicates(args.out, args.out)
    render_report(args.out, results, dups)
    write_json(args.out / "manifest.json", {"seed": SEED, "high_threshold": HIGH, "low_threshold": LOW, "finished": now(), "datasets": list(datasets), "load_errors": load_errors})
    log(f"done: {args.out}")


if __name__ == "__main__":
    main()
