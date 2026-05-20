#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
import math
import pickle
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn


SEED = 20260518
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATASETS = ["ogbl-collab", "tgbl-wiki-v2", "tgbl-review-v2", "tkgl-smallpedia", "tkgl-polecat"]
CORE_DATASETS = ["ogbl-collab", "tgbl-wiki-v2", "tgbl-review-v2", "tkgl-smallpedia"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def dataset_dir(base: Path, name: str) -> Path:
    core = base / "run_revised_core" / "artifacts" / name
    if core.exists():
        return core
    return base / "run_revised_polecat" / "artifacts" / name


def load_edges(ds_dir: Path) -> dict[str, pd.DataFrame]:
    compact = ds_dir / "compact"
    return {
        "train": pd.read_parquet(compact / "train_edges.parquet"),
        "valid": pd.read_parquet(compact / "val_edges.parquet"),
        "test": pd.read_parquet(compact / "test_edges.parquet"),
    }


def load_scores(ds_dir: Path) -> pd.DataFrame:
    return pd.read_csv(
        ds_dir / "leakage_scores.csv",
        usecols=["edge_id", "witness_strength", "strongest_witness_type", "src", "dst", "relation", "timestamp"],
    )


def load_repair_plan(ds_dir: Path) -> dict[str, str]:
    plan = {}
    p = ds_dir / "repair_plan.jsonl"
    if not p.exists():
        return plan
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("repair_status") == "matched" and row.get("replacement_edge_id"):
                plan[str(row["remove_edge_id"])] = str(row["replacement_edge_id"])
    return plan


def add_bucket(test: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    df = test.merge(scores[["edge_id", "witness_strength", "strongest_witness_type"]], on="edge_id", how="left")
    df["witness_strength"] = df["witness_strength"].fillna(0.0)
    qs = df["witness_strength"].quantile([1 / 3, 2 / 3]).to_list()
    if qs[0] == qs[1]:
        df["leak_bucket"] = pd.cut(
            df["witness_strength"],
            bins=[-1e-9, 0.2, 0.7, float("inf")],
            labels=["low", "medium", "high"],
        ).astype(str)
    else:
        df["leak_bucket"] = pd.cut(
            df["witness_strength"],
            bins=[-1e-9, qs[0], qs[1], float("inf")],
            labels=["low", "medium", "high"],
            include_lowest=True,
        ).astype(str)
    return df


def stratified_sample(df: pd.DataFrame, per_bucket: int, seed: int = SEED) -> pd.DataFrame:
    parts = []
    for bucket, g in df.groupby("leak_bucket"):
        n = min(per_bucket, len(g))
        if n:
            parts.append(g.sample(n=n, random_state=seed + len(parts)))
    if not parts:
        return df.head(0).copy()
    return pd.concat(parts, ignore_index=True)


def unique_edge_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates(subset=["edge_id"], keep="first").reset_index(drop=True)


def build_context(train: pd.DataFrame) -> dict[str, Any]:
    pair_set = set(zip(train.src.astype(int), train.dst.astype(int)))
    triple_set = set(zip(train.src.astype(int), train.relation.astype(int), train.dst.astype(int)))
    src_deg = Counter(train.src.astype(int).to_numpy())
    dst_deg = Counter(train.dst.astype(int).to_numpy())
    out_adj: dict[int, set[int]] = defaultdict(set)
    in_adj: dict[int, set[int]] = defaultdict(set)
    for s, d in zip(train.src.astype(int), train.dst.astype(int)):
        if len(out_adj[int(s)]) < 2000:
            out_adj[int(s)].add(int(d))
        if len(in_adj[int(d)]) < 2000:
            in_adj[int(d)].add(int(s))
    nodes = np.array(sorted(set(train.src.astype(int)).union(set(train.dst.astype(int)))), dtype=np.int64)
    popular = [n for n, _ in dst_deg.most_common(min(10000, len(dst_deg)))]
    return {
        "pair_set": pair_set,
        "triple_set": triple_set,
        "src_deg": src_deg,
        "dst_deg": dst_deg,
        "out_adj": out_adj,
        "in_adj": in_adj,
        "nodes": nodes,
        "node_list": nodes.tolist(),
        "popular": popular,
    }


def tgb_ns_path(data_root: Path, dataset: str) -> Path | None:
    mapping = {
        "tgbl-wiki-v2": data_root / "tgbl_wiki" / "tgbl-wiki_test_ns_v2.pkl",
        "tgbl-review-v2": data_root / "tgbl_review" / "tgbl-review_test_ns_v2.pkl",
        "tkgl-smallpedia": data_root / "tkgl_smallpedia" / "tkgl-smallpedia_test_ns.pkl",
        "tkgl-polecat": data_root / "tkgl_polecat" / "tkgl-polecat_test_ns.pkl",
    }
    p = mapping.get(dataset)
    return p if p and p.exists() else None


def load_tgb_negatives(data_root: Path, dataset: str) -> dict[tuple[int, int, int], np.ndarray]:
    p = tgb_ns_path(data_root, dataset)
    if not p:
        return {}
    with p.open("rb") as f:
        raw = pickle.load(f)
    out = {}
    for k, v in raw.items():
        kk = tuple(int(x) for x in k)
        out[kk] = np.asarray(v).astype(np.int64)
    return out


def official_negatives_for(row: pd.Series, dataset: str, ns: dict[tuple[int, int, int], np.ndarray]) -> np.ndarray | None:
    s, d, r, t = int(row.src), int(row.dst), int(row.relation), int(row.timestamp)
    if dataset.startswith("tgbl"):
        arr = ns.get((s, d, t))
    else:
        arr = ns.get((t, s, r))
    if arr is None:
        return None
    arr = arr[arr != d]
    return arr.astype(np.int64)


def generated_negatives(row: pd.Series, ctx: dict[str, Any], width: int, hard_frac: float = 0.5) -> np.ndarray:
    rng = random.Random(SEED + hash(str(row.edge_id)) % 1000000)
    out = []
    positives = ctx["pair_set"]
    hard_n = int(width * hard_frac)
    pools = [ctx["popular"], ctx["node_list"]]
    for pool_idx, pool in enumerate(pools):
        target = hard_n if pool_idx == 0 else width
        tries = 0
        while len(out) < target and tries < width * 200:
            tries += 1
            d = int(rng.choice(pool))
            if d == int(row.dst) or (int(row.src), d) in positives:
                continue
            out.append(d)
    return np.asarray(out[:width], dtype=np.int64)


def make_eval_frame(
    dataset: str,
    edges: dict[str, pd.DataFrame],
    scores: pd.DataFrame,
    repair_plan: dict[str, str],
    per_bucket: int,
    mode: str,
) -> pd.DataFrame:
    test = add_bucket(edges["test"], scores)
    if mode == "official":
        sample = stratified_sample(test, per_bucket)
    elif mode == "splitwitness":
        remove_ids = set(repair_plan)
        replacement_ids = set(repair_plan.values())
        repaired = test[~test.edge_id.astype(str).isin(remove_ids)].copy()
        replacements = test[test.edge_id.astype(str).isin(replacement_ids)].copy()
        repaired = unique_edge_rows(pd.concat([repaired, replacements], ignore_index=True))
        sample = stratified_sample(repaired, per_bucket)
    elif mode == "degree":
        high = test[test.witness_strength >= 0.7]
        low = test[test.witness_strength <= 0.2]
        remove = set(high.edge_id.head(min(len(high), len(low))).astype(str))
        add = set(low.edge_id.head(len(remove)).astype(str))
        repaired = unique_edge_rows(pd.concat([test[~test.edge_id.astype(str).isin(remove)], test[test.edge_id.astype(str).isin(add)]], ignore_index=True))
        sample = stratified_sample(repaired, per_bucket)
    elif mode == "random":
        high = test[test.witness_strength >= 0.7]
        low = test[test.witness_strength <= 0.2]
        n = min(len(high), len(low))
        remove = set(test.sample(n=n, random_state=SEED).edge_id.astype(str))
        add = set(low.sample(n=n, random_state=SEED + 1).edge_id.astype(str))
        repaired = unique_edge_rows(pd.concat([test[~test.edge_id.astype(str).isin(remove)], test[test.edge_id.astype(str).isin(add)]], ignore_index=True))
        sample = stratified_sample(repaired, per_bucket)
    else:
        raise ValueError(mode)
    sample["eval_mode"] = mode
    sample["dataset"] = dataset
    return sample.reset_index(drop=True)


def score_heuristic(model: str, row: pd.Series, neg: np.ndarray, ctx: dict[str, Any]) -> tuple[float, np.ndarray]:
    s, d, r = int(row.src), int(row.dst), int(row.relation)
    cands = np.concatenate([[d], neg])
    if model == "EdgeBank":
        if r >= 0:
            vals = np.array([1.0 if (s, r, int(x)) in ctx["triple_set"] or (s, int(x)) in ctx["pair_set"] else 0.0 for x in cands])
        else:
            vals = np.array([1.0 if (s, int(x)) in ctx["pair_set"] else 0.0 for x in cands])
    elif model == "DegreePop":
        vals = np.array([float(ctx["dst_deg"].get(int(x), 0)) for x in cands])
    elif model == "CommonNeighbors":
        left = ctx["out_adj"].get(s, set())
        vals = np.array([float(len(left & ctx["in_adj"].get(int(x), set()))) for x in cands])
    elif model == "AdamicAdar":
        left = ctx["out_adj"].get(s, set())
        vals = []
        for x in cands:
            score = 0.0
            for z in left & ctx["in_adj"].get(int(x), set()):
                deg = len(ctx["out_adj"].get(z, set())) + len(ctx["in_adj"].get(z, set()))
                if deg > 1:
                    score += 1.0 / math.log(deg)
            vals.append(score)
        vals = np.asarray(vals)
    else:
        raise ValueError(model)
    return float(vals[0]), vals[1:]


class DistMult(nn.Module):
    def __init__(self, n_nodes: int, n_rel: int, dim: int = 128):
        super().__init__()
        self.ent = nn.Embedding(n_nodes, dim)
        self.rel = nn.Embedding(max(n_rel, 1), dim)
        nn.init.xavier_uniform_(self.ent.weight)
        nn.init.xavier_uniform_(self.rel.weight)

    def score(self, s: torch.Tensor, r: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        return (self.ent(s) * self.rel(r.clamp_min(0)) * self.ent(d)).sum(-1)


class DotModel(nn.Module):
    def __init__(self, n_nodes: int, dim: int = 128):
        super().__init__()
        self.emb = nn.Embedding(n_nodes, dim)
        nn.init.xavier_uniform_(self.emb.weight)

    def score(self, s: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        return (self.emb(s) * self.emb(d)).sum(-1)


def id_maps(edges: dict[str, pd.DataFrame]) -> tuple[dict[int, int], dict[int, int]]:
    all_nodes = pd.concat([edges[x]["src"] for x in edges] + [edges[x]["dst"] for x in edges]).astype(int).unique()
    all_rel = pd.concat([edges[x]["relation"] for x in edges]).astype(int).unique()
    return {int(n): i for i, n in enumerate(all_nodes)}, {int(r): i for i, r in enumerate(all_rel)}


def train_distmult(edges: dict[str, pd.DataFrame], epochs: int, max_train: int, dim: int) -> tuple[DistMult, dict[int, int], dict[int, int]]:
    node_map, rel_map = id_maps(edges)
    train = edges["train"]
    if len(train) > max_train:
        train = train.sample(max_train, random_state=SEED)
    s = torch.tensor([node_map[int(x)] for x in train.src], dtype=torch.long, device=DEVICE)
    d = torch.tensor([node_map[int(x)] for x in train.dst], dtype=torch.long, device=DEVICE)
    r = torch.tensor([rel_map[int(x)] for x in train.relation], dtype=torch.long, device=DEVICE)
    model = DistMult(len(node_map), len(rel_map), dim).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
    batch = 8192
    bce = nn.BCEWithLogitsLoss()
    n = len(s)
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        total = 0.0
        for st in range(0, n, batch):
            idx = perm[st : st + batch]
            ss, rr, dd = s[idx], r[idx], d[idx]
            negd = torch.randint(0, len(node_map), (len(idx),), device=DEVICE)
            logits = torch.cat([model.score(ss, rr, dd), model.score(ss, rr, negd)])
            y = torch.cat([torch.ones(len(idx), device=DEVICE), torch.zeros(len(idx), device=DEVICE)])
            loss = bce(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        log(f"DistMult epoch {ep+1}/{epochs} loss={total/n:.4f}")
    model.eval()
    return model, node_map, rel_map


def train_dot(edges: dict[str, pd.DataFrame], epochs: int, max_train: int, dim: int) -> tuple[DotModel, dict[int, int]]:
    node_map, _ = id_maps(edges)
    train = edges["train"]
    if len(train) > max_train:
        train = train.sample(max_train, random_state=SEED)
    s = torch.tensor([node_map[int(x)] for x in train.src], dtype=torch.long, device=DEVICE)
    d = torch.tensor([node_map[int(x)] for x in train.dst], dtype=torch.long, device=DEVICE)
    model = DotModel(len(node_map), dim).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
    bce = nn.BCEWithLogitsLoss()
    batch = 8192
    n = len(s)
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        total = 0.0
        for st in range(0, n, batch):
            idx = perm[st : st + batch]
            ss, dd = s[idx], d[idx]
            negd = torch.randint(0, len(node_map), (len(idx),), device=DEVICE)
            logits = torch.cat([model.score(ss, dd), model.score(ss, negd)])
            y = torch.cat([torch.ones(len(idx), device=DEVICE), torch.zeros(len(idx), device=DEVICE)])
            loss = bce(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        log(f"Dot epoch {ep+1}/{epochs} loss={total/n:.4f}")
    model.eval()
    return model, node_map


@torch.no_grad()
def score_embedding(model_name: str, model: nn.Module, maps: tuple[Any, ...], row: pd.Series, neg: np.ndarray) -> tuple[float, np.ndarray]:
    d_all = [int(row.dst)] + [int(x) for x in neg]
    if model_name == "DistMult":
        node_map, rel_map = maps
        if int(row.src) not in node_map:
            return 0.0, np.zeros(len(neg))
        valid = [x if x in node_map else None for x in d_all]
        s = torch.full((len(d_all),), node_map[int(row.src)], dtype=torch.long, device=DEVICE)
        r = torch.full((len(d_all),), rel_map.get(int(row.relation), 0), dtype=torch.long, device=DEVICE)
        d = torch.tensor([node_map[x] if x is not None else 0 for x in valid], dtype=torch.long, device=DEVICE)
        vals = model.score(s, r, d).detach().cpu().numpy()
        vals = np.array([v if x is not None else -1e9 for v, x in zip(vals, valid)])
    else:
        (node_map,) = maps
        if int(row.src) not in node_map:
            return 0.0, np.zeros(len(neg))
        valid = [x if x in node_map else None for x in d_all]
        s = torch.full((len(d_all),), node_map[int(row.src)], dtype=torch.long, device=DEVICE)
        d = torch.tensor([node_map[x] if x is not None else 0 for x in valid], dtype=torch.long, device=DEVICE)
        vals = model.score(s, d).detach().cpu().numpy()
        vals = np.array([v if x is not None else -1e9 for v, x in zip(vals, valid)])
    return float(vals[0]), vals[1:]


def rank_metrics(pos: float, neg: np.ndarray) -> tuple[float, float, float, float]:
    # Optimistic tie break is avoided by assigning half credit to equal scores.
    rank = 1.0 + float((neg > pos).sum()) + 0.5 * float((neg == pos).sum())
    return 1.0 / rank, float(rank <= 1), float(rank <= 10), rank


def bootstrap_ci(values: np.ndarray, seed: int = SEED, reps: int = 300) -> tuple[float, float]:
    if len(values) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = []
    n = len(values)
    for _ in range(reps):
        means.append(float(values[rng.integers(0, n, size=n)].mean()))
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def evaluate_model(
    dataset: str,
    samples: pd.DataFrame,
    ctx: dict[str, Any],
    ns: dict[tuple[int, int, int], np.ndarray],
    model_name: str,
    emb_model: nn.Module | None = None,
    emb_maps: tuple[Any, ...] | None = None,
    neg_width: int = 100,
) -> pd.DataFrame:
    rows = []
    per_edge = []
    for _, row in samples.iterrows():
        neg = official_negatives_for(row, dataset, ns)
        neg_source = "official_tgb" if neg is not None else "generated_hard"
        if neg is None or len(neg) < 5:
            neg = generated_negatives(row, ctx, neg_width)
        else:
            neg = neg[:neg_width]
        if model_name in ["EdgeBank", "DegreePop", "CommonNeighbors", "AdamicAdar"]:
            pos, neg_scores = score_heuristic(model_name, row, neg, ctx)
        else:
            assert emb_model is not None and emb_maps is not None
            pos, neg_scores = score_embedding(model_name, emb_model, emb_maps, row, neg)
        mrr, h1, h10, rank = rank_metrics(pos, neg_scores)
        per_edge.append(
            {
                "dataset": dataset,
                "model": model_name,
                "eval_mode": row.eval_mode,
                "edge_id": row.edge_id,
                "leak_bucket": row.leak_bucket,
                "witness_strength": float(row.witness_strength),
                "mrr": mrr,
                "hits1": h1,
                "hits10": h10,
                "rank": rank,
                "negatives": len(neg),
                "negative_source": neg_source,
            }
        )
    edf = pd.DataFrame(per_edge)
    if edf.empty:
        return edf, pd.DataFrame()
    groups = ["dataset", "model", "eval_mode", "leak_bucket"]
    for keys, g in edf.groupby(groups):
        lo, hi = bootstrap_ci(g.mrr.to_numpy())
        rows.append(
            {
                "dataset": keys[0],
                "model": keys[1],
                "eval_mode": keys[2],
                "leak_bucket": keys[3],
                "MRR": float(g.mrr.mean()),
                "MRR_ci_low": lo,
                "MRR_ci_high": hi,
                "Hits@1": float(g.hits1.mean()),
                "Hits@10": float(g.hits10.mean()),
                "eval_edges": int(len(g)),
                "mean_negatives": float(g.negatives.mean()),
                "negative_source": ",".join(sorted(g.negative_source.unique())),
            }
        )
    # overall rows
    for keys, g in edf.groupby(["dataset", "model", "eval_mode"]):
        lo, hi = bootstrap_ci(g.mrr.to_numpy())
        rows.append(
            {
                "dataset": keys[0],
                "model": keys[1],
                "eval_mode": keys[2],
                "leak_bucket": "all",
                "MRR": float(g.mrr.mean()),
                "MRR_ci_low": lo,
                "MRR_ci_high": hi,
                "Hits@1": float(g.hits1.mean()),
                "Hits@10": float(g.hits10.mean()),
                "eval_edges": int(len(g)),
                "mean_negatives": float(g.negatives.mean()),
                "negative_source": ",".join(sorted(g.negative_source.unique())),
            }
        )
    return edf, pd.DataFrame(rows)


def run_dataset(base: Path, data_root: Path, out: Path, dataset: str, per_bucket: int, neg_width: int, train_epochs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    ds_dir = dataset_dir(base, dataset)
    log(f"loading {dataset}")
    edges = load_edges(ds_dir)
    scores = load_scores(ds_dir)
    repair = load_repair_plan(ds_dir)
    ctx = build_context(edges["train"])
    ns = load_tgb_negatives(data_root, dataset)
    modes = ["official", "random", "degree", "splitwitness"]
    samples = pd.concat([make_eval_frame(dataset, edges, scores, repair, per_bucket, mode) for mode in modes], ignore_index=True)
    write_csv(out / "samples" / f"{dataset}_eval_samples.csv", samples)
    model_names = ["EdgeBank", "DegreePop"]
    if dataset == "ogbl-collab":
        model_names += ["CommonNeighbors", "AdamicAdar", "DotEmbedding"]
    elif dataset in ["tkgl-smallpedia", "tkgl-polecat"]:
        model_names += ["CommonNeighbors", "AdamicAdar", "DistMult"]
    elif dataset.startswith("tgbl"):
        model_names += ["DotEmbedding"]
    edfs = []
    summaries = []
    emb_cache: dict[str, tuple[nn.Module, tuple[Any, ...]]] = {}
    if "DistMult" in model_names:
        log(f"training DistMult for {dataset} on {DEVICE}")
        model, node_map, rel_map = train_distmult(edges, epochs=train_epochs, max_train=700_000, dim=128)
        emb_cache["DistMult"] = (model, (node_map, rel_map))
    if "DotEmbedding" in model_names:
        log(f"training DotEmbedding for {dataset} on {DEVICE}")
        model, node_map = train_dot(edges, epochs=train_epochs, max_train=900_000, dim=128)
        emb_cache["DotEmbedding"] = (model, (node_map,))
    for model_name in model_names:
        log(f"evaluating {dataset} {model_name}")
        if model_name in emb_cache:
            edf, summary = evaluate_model(dataset, samples, ctx, ns, model_name, emb_cache[model_name][0], emb_cache[model_name][1], neg_width)
        else:
            edf, summary = evaluate_model(dataset, samples, ctx, ns, model_name, neg_width=neg_width)
        edfs.append(edf)
        summaries.append(summary)
    edge_df = pd.concat(edfs, ignore_index=True)
    summary_df = pd.concat(summaries, ignore_index=True)
    write_csv(out / "per_edge" / f"{dataset}_per_edge_model_scores.csv.gz", edge_df)
    write_csv(out / "summaries" / f"{dataset}_model_summary.csv", summary_df)
    return edge_df, summary_df


def deflation_table(summary: pd.DataFrame) -> pd.DataFrame:
    all_rows = summary[summary.leak_bucket == "all"].copy()
    official = all_rows[all_rows.eval_mode == "official"][["dataset", "model", "MRR"]].rename(columns={"MRR": "official_MRR"})
    merged = all_rows.merge(official, on=["dataset", "model"], how="left")
    merged["deflation_vs_official"] = merged["official_MRR"] - merged["MRR"]
    return merged.sort_values(["dataset", "model", "eval_mode"])


def bucket_gap_table(summary: pd.DataFrame) -> pd.DataFrame:
    b = summary[summary.eval_mode.eq("official") & summary.leak_bucket.isin(["low", "medium", "high"])]
    piv = b.pivot_table(index=["dataset", "model"], columns="leak_bucket", values="MRR", aggfunc="first").reset_index()
    piv["high_low_gap"] = piv.get("high", np.nan) - piv.get("low", np.nan)
    return piv.sort_values(["dataset", "model"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("/home/ubuntu/splitwitness_runs"))
    parser.add_argument("--data-root", type=Path, default=Path("/home/ubuntu/splitwitness_runs/data_revised"))
    parser.add_argument("--out", type=Path, default=Path("/home/ubuntu/splitwitness_runs/paper_model_results"))
    parser.add_argument("--datasets", nargs="*", default=CORE_DATASETS)
    parser.add_argument("--per-bucket", type=int, default=2500)
    parser.add_argument("--neg-width", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "manifest.json", {"datasets": args.datasets, "device": DEVICE, "per_bucket": args.per_bucket, "neg_width": args.neg_width, "epochs": args.epochs, "seed": SEED})
    all_edges = []
    all_summaries = []
    for dataset in args.datasets:
        edf, sdf = run_dataset(args.base, args.data_root, args.out, dataset, args.per_bucket, args.neg_width, args.epochs)
        all_edges.append(edf)
        all_summaries.append(sdf)
    edge_df = pd.concat(all_edges, ignore_index=True)
    summary_df = pd.concat(all_summaries, ignore_index=True)
    write_csv(args.out / "all_per_edge_model_scores.csv.gz", edge_df)
    write_csv(args.out / "all_model_summary.csv", summary_df)
    write_csv(args.out / "model_deflation_table.csv", deflation_table(summary_df))
    write_csv(args.out / "leak_bucket_gap_table.csv", bucket_gap_table(summary_df))
    log(f"done {args.out}")


if __name__ == "__main__":
    main()
