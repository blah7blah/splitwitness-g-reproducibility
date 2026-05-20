#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from paper_common import BASE, DATA_ROOT, DEVICE, build_context, id_maps, load_edges, load_scores, set_seed, write_csv, write_json
from paper_model_suite import train_dot
from experiment_extra_reviewer_models import (
    EdgeFeatureMLP,
    TemporalMemoryMLP,
    pair_stats,
    score_edge_mlp,
    structural_features,
    temporal_features,
    train_tntcomplex,
)
from experiment_graphsage_ogb import GraphSAGEEncoder, load_node_features, score_edges as score_graphsage_edges
from experiment_temporal_history_mlp import train_model as train_graphmixer
from experiment_tkg_complex import train_model as train_complex_model


SEEDS = [20260518, 20260519, 20260520]
EVAL_SETS = ["official", "random", "degree_balanced", "witness_balanced"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_pairs(base: Path, matched_dir: Path, dataset: str, eval_sets: list[str]) -> dict[str, pd.DataFrame]:
    path = matched_dir / dataset / "witness_matched_edges.parquet.csv.gz"
    usecols = ["edge_id", "src", "relation", "dst", "timestamp", "label", "eval_set"]
    df = pd.read_csv(path, usecols=usecols, compression="gzip")
    pos = df[df["label"].eq(1)].reset_index(drop=True)
    scores = load_scores(base, dataset, columns=["edge_id", "witness_strength", "strongest_witness_type"])
    pos = pos.merge(scores, on="edge_id", how="left")
    pos["witness_strength"] = pos["witness_strength"].fillna(0.0)
    out: dict[str, pd.DataFrame] = {}
    for eval_set in eval_sets:
        neg = df[(df["label"].eq(0)) & (df["eval_set"].eq(eval_set))].reset_index(drop=True)
        n = min(len(pos), len(neg))
        frame = pd.DataFrame(
            {
                "edge_id": pos.loc[: n - 1, "edge_id"].astype(str).to_numpy(),
                "src": pos.loc[: n - 1, "src"].astype(np.int64).to_numpy(),
                "relation": pos.loc[: n - 1, "relation"].astype(np.int64).to_numpy(),
                "dst_pos": pos.loc[: n - 1, "dst"].astype(np.int64).to_numpy(),
                "dst_neg": neg.loc[: n - 1, "dst"].astype(np.int64).to_numpy(),
                "timestamp": pos.loc[: n - 1, "timestamp"].astype(float).to_numpy(),
                "witness_strength": pos.loc[: n - 1, "witness_strength"].astype(float).to_numpy(),
                "strongest_witness_type": pos.loc[: n - 1, "strongest_witness_type"].fillna("").astype(str).to_numpy(),
            }
        )
        out[eval_set] = frame
    return out


def pair_metrics(pos_score: np.ndarray, neg_score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    acc = np.where(pos_score > neg_score, 1.0, np.where(pos_score == neg_score, 0.5, 0.0)).astype(np.float32)
    mrr = np.where(pos_score > neg_score, 1.0, np.where(pos_score == neg_score, 2.0 / 3.0, 0.5)).astype(np.float32)
    return acc, mrr


def bootstrap_ci(values: np.ndarray, reps: int, seed: int) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(reps, dtype=np.float64)
    for i in range(reps):
        means[i] = values[rng.integers(0, n, size=n)].mean()
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize_model(dataset: str, model: str, seed_eval_metrics: list[dict[str, np.ndarray]], reps: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    seed_rows = []
    for seed_idx, metrics in enumerate(seed_eval_metrics):
        seed = metrics["seed"]
        for eval_set in EVAL_SETS:
            seed_rows.append(
                {
                    "Dataset": dataset,
                    "Model": model,
                    "Seed": seed,
                    "Eval set": eval_set,
                    "Pairwise accuracy": float(metrics[f"{eval_set}_acc"].mean()),
                    "Pairwise MRR": float(metrics[f"{eval_set}_mrr"].mean()),
                    "Eval edges": int(len(metrics[f"{eval_set}_acc"])),
                }
            )
    seed_df = pd.DataFrame(seed_rows)
    rows = []
    official_acc = np.stack([m["official_acc"] for m in seed_eval_metrics], axis=0).mean(axis=0)
    official_mrr = np.stack([m["official_mrr"] for m in seed_eval_metrics], axis=0).mean(axis=0)
    for eval_set in EVAL_SETS:
        acc = np.stack([m[f"{eval_set}_acc"] for m in seed_eval_metrics], axis=0).mean(axis=0)
        mrr = np.stack([m[f"{eval_set}_mrr"] for m in seed_eval_metrics], axis=0).mean(axis=0)
        diff_acc = official_acc - acc
        diff_mrr = official_mrr - mrr
        acc_lo, acc_hi = bootstrap_ci(diff_acc, reps, seed=20260518 + len(rows))
        mrr_lo, mrr_hi = bootstrap_ci(diff_mrr, reps, seed=20260519 + len(rows))
        rows.append(
            {
                "Dataset": dataset,
                "Model": model,
                "Eval set": eval_set,
                "Runs": len(seed_eval_metrics),
                "Eval edges": int(len(acc)),
                "Official pairwise accuracy": float(official_acc.mean()),
                "Pairwise accuracy": float(acc.mean()),
                "SRI accuracy": float(diff_acc.mean()),
                "SRI accuracy CI low": acc_lo,
                "SRI accuracy CI high": acc_hi,
                "Official pairwise MRR": float(official_mrr.mean()),
                "Pairwise MRR": float(mrr.mean()),
                "SRI MRR": float(diff_mrr.mean()),
                "SRI MRR CI low": mrr_lo,
                "SRI MRR CI high": mrr_hi,
            }
        )
    return seed_df, pd.DataFrame(rows)


def score_dot_pairs(model: nn.Module, node_map: dict[int, int], frame: pd.DataFrame, batch: int = 262144) -> tuple[np.ndarray, np.ndarray]:
    pad = 0
    src = frame["src"].to_numpy(dtype=np.int64)
    pos = frame["dst_pos"].to_numpy(dtype=np.int64)
    neg = frame["dst_neg"].to_numpy(dtype=np.int64)
    out_pos = np.empty(len(frame), dtype=np.float32)
    out_neg = np.empty(len(frame), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, len(frame), batch):
            sl = slice(st, st + batch)
            s_idx = torch.tensor([node_map.get(int(x), pad) for x in src[sl]], dtype=torch.long, device=DEVICE)
            p_idx = torch.tensor([node_map.get(int(x), pad) for x in pos[sl]], dtype=torch.long, device=DEVICE)
            n_idx = torch.tensor([node_map.get(int(x), pad) for x in neg[sl]], dtype=torch.long, device=DEVICE)
            out_pos[sl] = model.score(s_idx, p_idx).detach().cpu().numpy()
            out_neg[sl] = model.score(s_idx, n_idx).detach().cpu().numpy()
    return out_pos, out_neg


def train_structural_mlp(edges: dict[str, pd.DataFrame], seed: int, epochs: int, dim: int, hidden: int, max_train: int):
    set_seed(seed)
    ctx = build_context(edges["train"], max_adj=2500)
    nodes = pd.concat([edges[x]["src"] for x in edges] + [edges[x]["dst"] for x in edges]).astype(int).unique()
    node_map = {int(n): i for i, n in enumerate(nodes)}
    train = edges["train"][["src", "dst"]].astype(int).drop_duplicates()
    if len(train) > max_train:
        train = train.sample(max_train, random_state=seed)
    pos_pairs = train.to_numpy(dtype=np.int64)
    rng = np.random.default_rng(seed)
    node_arr = np.asarray(list(node_map), dtype=np.int64)
    neg_pairs = pos_pairs.copy()
    neg_pairs[:, 1] = node_arr[rng.integers(0, len(node_arr), size=len(neg_pairs))]
    pairs = np.concatenate([pos_pairs, neg_pairs], axis=0)
    feats = structural_features(pairs, ctx, include_cn=True)
    labels = np.concatenate([np.ones(len(pos_pairs), dtype=np.float32), np.zeros(len(neg_pairs), dtype=np.float32)])
    model = EdgeFeatureMLP(len(node_map), feats.shape[1], emb_dim=dim, hidden=hidden).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    batch = 16384
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(labels))
        total = 0.0
        for st in range(0, len(order), batch):
            idx = order[st : st + batch]
            pp = pairs[idx]
            ss = torch.tensor([node_map.get(int(x), 0) for x in pp[:, 0]], dtype=torch.long, device=DEVICE)
            dd = torch.tensor([node_map.get(int(x), 0) for x in pp[:, 1]], dtype=torch.long, device=DEVICE)
            ff = torch.tensor(feats[idx], dtype=torch.float32, device=DEVICE)
            yy = torch.tensor(labels[idx], dtype=torch.float32, device=DEVICE)
            loss = F.binary_cross_entropy_with_logits(model(ss, dd, ff), yy)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach().cpu()) * len(idx)
        if epoch == 1 or epoch % 5 == 0:
            log(f"StructuralMLP seed={seed} epoch {epoch}/{epochs} loss={total/len(labels):.4f}")
    model.eval()
    return model, node_map, ctx


def score_structural_pairs(model: EdgeFeatureMLP, node_map: dict[int, int], ctx: dict, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    pos_pairs = frame[["src", "dst_pos"]].to_numpy(dtype=np.int64)
    neg_pairs = frame[["src", "dst_neg"]].to_numpy(dtype=np.int64)
    pfeat = structural_features(pos_pairs, ctx, include_cn=True)
    nfeat = structural_features(neg_pairs, ctx, include_cn=True)
    return score_edge_mlp(model, pos_pairs, pfeat, node_map), score_edge_mlp(model, neg_pairs, nfeat, node_map)


def train_graphsage_model(base: Path, data_root: Path, seed: int, epochs: int, hidden: int, dim: int, max_edges: int):
    set_seed(seed)
    edges = load_edges(base, "ogbl-collab")
    x = load_node_features(data_root)
    train = edges["train"][["src", "dst"]].astype(int).to_numpy()
    num_nodes = x.size(0)
    edge_index_np = np.concatenate([train.T, train[:, [1, 0]].T], axis=1)
    edge_index = torch.tensor(edge_index_np, dtype=torch.long, device=DEVICE)
    model = GraphSAGEEncoder(x.size(1), hidden, dim, dropout=0.2).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    batch_edges = min(max_edges, len(train))
    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        model.train()
        idx = rng.choice(len(train), size=batch_edges, replace=False)
        pos = train[idx]
        neg = pos.copy()
        neg[:, 1] = rng.integers(0, num_nodes, size=len(neg))
        z = model(x, edge_index)
        ps = torch.tensor(pos[:, 0], dtype=torch.long, device=DEVICE)
        pdst = torch.tensor(pos[:, 1], dtype=torch.long, device=DEVICE)
        ns = torch.tensor(neg[:, 0], dtype=torch.long, device=DEVICE)
        nd = torch.tensor(neg[:, 1], dtype=torch.long, device=DEVICE)
        logits = torch.cat([(z[ps] * z[pdst]).sum(-1), (z[ns] * z[nd]).sum(-1)])
        labels = torch.cat([torch.ones(len(pos), device=DEVICE), torch.zeros(len(neg), device=DEVICE)])
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if epoch == 1 or epoch % 10 == 0:
            log(f"GraphSAGE seed={seed} epoch {epoch}/{epochs} loss={float(loss.detach().cpu()):.4f}")
    model.eval()
    with torch.no_grad():
        z = model(x, edge_index)
    return z


def score_graphsage_pairs(z: torch.Tensor, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    pos_pairs = frame[["src", "dst_pos"]].to_numpy(dtype=np.int64)
    neg_pairs = frame[["src", "dst_neg"]].to_numpy(dtype=np.int64)
    return score_graphsage_edges(z, pos_pairs), score_graphsage_edges(z, neg_pairs)


def train_tgn_memory(edges: dict[str, pd.DataFrame], dataset: str, seed: int, epochs: int, dim: int, hidden: int, max_train: int):
    set_seed(seed)
    node_map, _ = id_maps(edges)
    stats = pair_stats(edges["train"])
    train = edges["train"].sort_values("timestamp")
    if len(train) > max_train:
        train = train.sample(max_train, random_state=seed).sort_values("timestamp")
    t_min = float(train.timestamp.min())
    t_den = max(1.0, float(train.timestamp.max()) - t_min)
    src = train.src.astype(int).to_numpy()
    dst = train.dst.astype(int).to_numpy()
    ts = train.timestamp.astype(float).to_numpy()
    rng = np.random.default_rng(seed)
    nodes = np.asarray(list(node_map), dtype=np.int64)
    neg_dst = nodes[rng.integers(0, len(nodes), size=len(dst))]
    pos_feat = temporal_features(src, dst, ts, stats)
    neg_feat = temporal_features(src, neg_dst, ts, stats)
    all_src = np.concatenate([src, src])
    all_dst = np.concatenate([dst, neg_dst])
    all_ts = np.concatenate([ts, ts])
    feats = np.concatenate([pos_feat, neg_feat], axis=0)
    labels = np.concatenate([np.ones(len(src), dtype=np.float32), np.zeros(len(src), dtype=np.float32)])
    model = TemporalMemoryMLP(len(node_map), feats.shape[1], emb_dim=dim, hidden=hidden).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    batch = 16384
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(labels))
        total = 0.0
        for st in range(0, len(order), batch):
            idx = order[st : st + batch]
            ss = torch.tensor([node_map.get(int(x), model.emb.padding_idx) for x in all_src[idx]], dtype=torch.long, device=DEVICE)
            dd = torch.tensor([node_map.get(int(x), model.emb.padding_idx) for x in all_dst[idx]], dtype=torch.long, device=DEVICE)
            tt = torch.tensor((all_ts[idx].astype(np.float32) - t_min) / t_den, dtype=torch.float32, device=DEVICE)
            ff = torch.tensor(feats[idx], dtype=torch.float32, device=DEVICE)
            yy = torch.tensor(labels[idx], dtype=torch.float32, device=DEVICE)
            loss = F.binary_cross_entropy_with_logits(model(ss, dd, tt, ff), yy)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach().cpu()) * len(idx)
        if epoch == 1 or epoch % 4 == 0:
            log(f"{dataset} TGNMemoryMLP seed={seed} epoch {epoch}/{epochs} loss={total/len(labels):.4f}")
    model.eval()
    return model, node_map, stats, t_min, t_den


@torch.no_grad()
def score_tgn_pairs(model: TemporalMemoryMLP, node_map: dict[int, int], stats, t_min: float, t_den: float, frame: pd.DataFrame, batch: int = 262144) -> tuple[np.ndarray, np.ndarray]:
    pad = model.emb.padding_idx
    src = frame["src"].to_numpy(dtype=np.int64)
    pos = frame["dst_pos"].to_numpy(dtype=np.int64)
    neg = frame["dst_neg"].to_numpy(dtype=np.int64)
    ts = frame["timestamp"].to_numpy(dtype=np.float32)
    out_pos = np.empty(len(frame), dtype=np.float32)
    out_neg = np.empty(len(frame), dtype=np.float32)
    for st in range(0, len(frame), batch):
        sl = slice(st, st + batch)
        for tails, out in [(pos, out_pos), (neg, out_neg)]:
            feats = temporal_features(src[sl], tails[sl], ts[sl], stats)
            ss = torch.tensor([node_map.get(int(x), pad) for x in src[sl]], dtype=torch.long, device=DEVICE)
            dd = torch.tensor([node_map.get(int(x), pad) for x in tails[sl]], dtype=torch.long, device=DEVICE)
            tt = torch.tensor((ts[sl] - t_min) / t_den, dtype=torch.float32, device=DEVICE)
            ff = torch.tensor(feats, dtype=torch.float32, device=DEVICE)
            vals = model(ss, dd, tt, ff).detach().cpu().numpy()
            vals[dd.detach().cpu().numpy() == pad] = -1e9
            out[sl] = vals
    return out_pos, out_neg


@torch.no_grad()
def score_graphmixer_pairs(model, node_map: dict[int, int], src_deg: dict[int, int], dst_deg: dict[int, int], t_min: float, t_den: float, frame: pd.DataFrame, batch: int = 262144) -> tuple[np.ndarray, np.ndarray]:
    pad = model.emb.padding_idx
    src = frame["src"].to_numpy(dtype=np.int64)
    pos = frame["dst_pos"].to_numpy(dtype=np.int64)
    neg = frame["dst_neg"].to_numpy(dtype=np.int64)
    ts = frame["timestamp"].to_numpy(dtype=np.float32)
    out_pos = np.empty(len(frame), dtype=np.float32)
    out_neg = np.empty(len(frame), dtype=np.float32)
    for st in range(0, len(frame), batch):
        sl = slice(st, st + batch)
        ss = torch.tensor([node_map.get(int(x), pad) for x in src[sl]], dtype=torch.long, device=DEVICE)
        tt = torch.tensor((ts[sl] - t_min) / t_den, dtype=torch.float32, device=DEVICE)
        sdeg = torch.tensor([float(src_deg.get(int(x), 0)) for x in src[sl]], dtype=torch.float32, device=DEVICE)
        for tails, out in [(pos, out_pos), (neg, out_neg)]:
            dd = torch.tensor([node_map.get(int(x), pad) for x in tails[sl]], dtype=torch.long, device=DEVICE)
            ddeg = torch.tensor([float(dst_deg.get(int(x), 0)) for x in tails[sl]], dtype=torch.float32, device=DEVICE)
            vals = model.score(ss, dd, tt, sdeg, ddeg).detach().cpu().numpy()
            vals[dd.detach().cpu().numpy() == pad] = -1e9
            out[sl] = vals
    return out_pos, out_neg


@torch.no_grad()
def score_complex_pairs(model, node_map: dict[int, int], rel_map: dict[int, int], time_map: dict[int, int], frame: pd.DataFrame, batch: int = 262144) -> tuple[np.ndarray, np.ndarray]:
    src = frame["src"].to_numpy(dtype=np.int64)
    rel = frame["relation"].to_numpy(dtype=np.int64)
    pos = frame["dst_pos"].to_numpy(dtype=np.int64)
    neg = frame["dst_neg"].to_numpy(dtype=np.int64)
    ts = frame["timestamp"].astype(int).to_numpy(dtype=np.int64)
    out_pos = np.empty(len(frame), dtype=np.float32)
    out_neg = np.empty(len(frame), dtype=np.float32)
    for st in range(0, len(frame), batch):
        sl = slice(st, st + batch)
        ss = torch.tensor([node_map.get(int(x), 0) for x in src[sl]], dtype=torch.long, device=DEVICE)
        rr = torch.tensor([rel_map.get(int(x), 0) for x in rel[sl]], dtype=torch.long, device=DEVICE)
        tt = torch.tensor([time_map.get(int(x), 0) for x in ts[sl]], dtype=torch.long, device=DEVICE)
        for tails, out in [(pos, out_pos), (neg, out_neg)]:
            valid = np.array([int(x) in node_map for x in tails[sl]], dtype=bool)
            dd = torch.tensor([node_map.get(int(x), 0) for x in tails[sl]], dtype=torch.long, device=DEVICE)
            vals = model.score(ss, rr, dd, tt).detach().cpu().numpy()
            vals[~valid] = -1e9
            out[sl] = vals
    return out_pos, out_neg


def run_seed_model(dataset: str, model_name: str, seed: int, base: Path, data_root: Path, pairs: dict[str, pd.DataFrame], args) -> dict[str, np.ndarray]:
    set_seed(seed)
    edges = load_edges(base, dataset)
    metrics: dict[str, np.ndarray] = {"seed": seed}
    log(f"{dataset} {model_name} seed={seed}: train")
    if model_name == "DotEmbedding":
        model, node_map = train_dot(edges, epochs=args.dot_epochs, max_train=args.max_train, dim=args.dot_dim)
        scorer: Callable[[pd.DataFrame], tuple[np.ndarray, np.ndarray]] = lambda frame: score_dot_pairs(model, node_map, frame)
    elif model_name == "StructuralMLP":
        model, node_map, ctx = train_structural_mlp(edges, seed, args.structural_epochs, args.structural_dim, args.structural_hidden, args.max_train)
        scorer = lambda frame: score_structural_pairs(model, node_map, ctx, frame)
    elif model_name == "GraphSAGE":
        z = train_graphsage_model(base, data_root, seed, args.graphsage_epochs, args.graphsage_hidden, args.graphsage_dim, args.graphsage_max_edges)
        scorer = lambda frame: score_graphsage_pairs(z, frame)
    elif model_name == "GraphMixerHistory":
        gm, node_map, src_deg, dst_deg, t_min, t_den = train_graphmixer(dataset, edges, seed, args.graphmixer_epochs, args.graphmixer_dim, args.graphmixer_hidden, args.max_train, args.hist_k)
        scorer = lambda frame: score_graphmixer_pairs(gm, node_map, src_deg, dst_deg, t_min, t_den, frame)
    elif model_name == "TGNMemoryMLP":
        tgn, node_map, stats, t_min, t_den = train_tgn_memory(edges, dataset, seed, args.tgn_epochs, args.tgn_dim, args.tgn_hidden, args.max_train)
        scorer = lambda frame: score_tgn_pairs(tgn, node_map, stats, t_min, t_den, frame)
    elif model_name in {"ComplEx", "RotatE", "TComplEx"}:
        cm, node_map, rel_map, time_map = train_complex_model(dataset, edges, model_name, seed, args.complex_epochs, args.complex_dim, args.max_train)
        scorer = lambda frame: score_complex_pairs(cm, node_map, rel_map, time_map, frame)
    elif model_name == "TNTComplExLite":
        tm, node_map, rel_map, time_map = train_tntcomplex(edges, dataset, seed, args.tnt_epochs, args.tnt_dim, args.max_train)
        scorer = lambda frame: score_complex_pairs(tm, node_map, rel_map, time_map, frame)
    else:
        raise ValueError(model_name)
    log(f"{dataset} {model_name} seed={seed}: score")
    for eval_set, frame in pairs.items():
        pos, neg = scorer(frame)
        acc, mrr = pair_metrics(pos, neg)
        metrics[f"{eval_set}_acc"] = acc
        metrics[f"{eval_set}_mrr"] = mrr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def task_models(task: str) -> list[tuple[str, list[str]]]:
    if task == "static":
        return [("ogbl-collab", ["DotEmbedding", "StructuralMLP", "GraphSAGE"])]
    if task == "temporal":
        return [
            ("tgbl-wiki-v2", ["GraphMixerHistory", "TGNMemoryMLP"]),
            ("tgbl-review-v2", ["GraphMixerHistory", "TGNMemoryMLP"]),
        ]
    if task == "tkg-smallpedia":
        return [("tkgl-smallpedia", ["ComplEx", "RotatE", "TComplEx", "TNTComplExLite"])]
    if task == "tkg-polecat":
        return [("tkgl-polecat", ["ComplEx", "RotatE", "TComplEx", "TNTComplExLite"])]
    if task == "review-tgn":
        return [("tgbl-review-v2", ["TGNMemoryMLP"])]
    if task == "all":
        return task_models("static") + task_models("temporal") + task_models("tkg-smallpedia") + task_models("tkg-polecat")
    raise ValueError(task)


def run_task(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / f"manifest_{args.task}.json", vars(args) | {"device": DEVICE, "eval_sets": EVAL_SETS})
    seed_summaries = []
    model_summaries = []
    for dataset, models in task_models(args.task):
        pairs = load_pairs(args.base, args.matched_dir, dataset, EVAL_SETS)
        for model_name in models:
            per_seed_metrics = []
            for seed in args.seeds:
                per_seed_metrics.append(run_seed_model(dataset, model_name, seed, args.base, args.data_root, pairs, args))
            seed_df, summary_df = summarize_model(dataset, model_name, per_seed_metrics, args.bootstrap_reps)
            write_csv(args.out / "seed_summaries" / f"{dataset}_{model_name}_seed_summary.csv", seed_df)
            write_csv(args.out / "model_summaries" / f"{dataset}_{model_name}_summary.csv", summary_df)
            seed_summaries.append(seed_df)
            model_summaries.append(summary_df)
    if seed_summaries:
        write_csv(args.out / f"{args.task}_learned_seed_summary.csv", pd.concat(seed_summaries, ignore_index=True))
        write_csv(args.out / f"{args.task}_learned_witness_balanced_summary.csv", pd.concat(model_summaries, ignore_index=True))


def collect(out: Path) -> None:
    parts = sorted((out / "model_summaries").glob("*_summary.csv"))
    seed_parts = sorted((out / "seed_summaries").glob("*_seed_summary.csv"))
    if parts:
        df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        write_csv(out / "learned_witness_balanced_summary_all.csv", df)
        main = df[df["Eval set"].isin(["official", "degree_balanced", "witness_balanced"])].copy()
        write_csv(out / "learned_witness_balanced_main.csv", main)
    if seed_parts:
        write_csv(out / "learned_witness_balanced_seed_summary_all.csv", pd.concat([pd.read_csv(p) for p in seed_parts], ignore_index=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--matched-dir", type=Path, default=BASE / "paper_experiments" / "witness_balanced_full_corrected")
    parser.add_argument("--out", type=Path, default=BASE / "paper_experiments" / "learned_witness_balanced_final")
    parser.add_argument("--task", choices=["static", "temporal", "tkg-smallpedia", "tkg-polecat", "review-tgn", "all"], default="all")
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    parser.add_argument("--bootstrap-reps", type=int, default=500)
    parser.add_argument("--max-train", type=int, default=10_000_000)
    parser.add_argument("--dot-epochs", type=int, default=8)
    parser.add_argument("--dot-dim", type=int, default=128)
    parser.add_argument("--structural-epochs", type=int, default=15)
    parser.add_argument("--structural-dim", type=int, default=64)
    parser.add_argument("--structural-hidden", type=int, default=256)
    parser.add_argument("--graphsage-epochs", type=int, default=80)
    parser.add_argument("--graphsage-hidden", type=int, default=256)
    parser.add_argument("--graphsage-dim", type=int, default=128)
    parser.add_argument("--graphsage-max-edges", type=int, default=600000)
    parser.add_argument("--graphmixer-epochs", type=int, default=25)
    parser.add_argument("--graphmixer-dim", type=int, default=128)
    parser.add_argument("--graphmixer-hidden", type=int, default=256)
    parser.add_argument("--hist-k", type=int, default=20)
    parser.add_argument("--tgn-epochs", type=int, default=10)
    parser.add_argument("--tgn-dim", type=int, default=96)
    parser.add_argument("--tgn-hidden", type=int, default=256)
    parser.add_argument("--complex-epochs", type=int, default=20)
    parser.add_argument("--complex-dim", type=int, default=200)
    parser.add_argument("--tnt-epochs", type=int, default=12)
    parser.add_argument("--tnt-dim", type=int, default=200)
    args = parser.parse_args()
    if args.collect_only:
        collect(args.out)
        return
    run_task(args)
    collect(args.out)


if __name__ == "__main__":
    main()
