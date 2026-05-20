#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from ogb.linkproppred import Evaluator
from torch import nn

from paper_common import (
    BASE,
    DATA_ROOT,
    DEVICE,
    build_context,
    eval_frame,
    generated_negatives,
    id_maps,
    load_edges,
    load_tgb_negatives,
    official_negatives_for,
    ogb_collab_negative_edges,
    rank_metrics,
    sampled_tkg_time_filtered_negatives,
    score_pairs_heuristic,
    set_seed,
    write_csv,
    write_json,
)


MODES = ["official", "random", "degree", "splitwitness"]


def np_log1p(values: np.ndarray) -> np.ndarray:
    return np.log1p(values.astype(np.float32))


def structural_features(pairs: np.ndarray, ctx: dict, include_cn: bool = True) -> np.ndarray:
    src = pairs[:, 0].astype(np.int64)
    dst = pairs[:, 1].astype(np.int64)
    src_deg = np.array([ctx["src_deg"].get(int(x), 0) for x in src], dtype=np.float32)
    dst_deg = np.array([ctx["dst_deg"].get(int(x), 0) for x in dst], dtype=np.float32)
    edgebank = score_pairs_heuristic("EdgeBank", pairs, ctx)
    pref = np_log1p(src_deg * dst_deg)
    feats = [edgebank, np_log1p(src_deg), np_log1p(dst_deg), pref]
    if include_cn:
        cn = score_pairs_heuristic("CommonNeighbors", pairs, ctx)
        aa = score_pairs_heuristic("AdamicAdar", pairs, ctx)
        feats.extend([np_log1p(cn), np_log1p(aa)])
    return np.stack(feats, axis=1).astype(np.float32)


class EdgeFeatureMLP(nn.Module):
    def __init__(self, n_nodes: int, feat_dim: int, emb_dim: int = 64, hidden: int = 256, dropout: float = 0.15):
        super().__init__()
        self.emb = nn.Embedding(n_nodes, emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim * 4 + feat_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        nn.init.xavier_uniform_(self.emb.weight)

    def forward(self, s: torch.Tensor, d: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        es = self.emb(s)
        ed = self.emb(d)
        x = torch.cat([es, ed, torch.abs(es - ed), es * ed, feats], dim=-1)
        return self.mlp(x).squeeze(-1)


def ogb_hits(pos: np.ndarray, neg: np.ndarray) -> dict[str, float]:
    evaluator = Evaluator(name="ogbl-collab")
    result = evaluator.eval({"y_pred_pos": torch.tensor(pos), "y_pred_neg": torch.tensor(neg)})
    return {
        "Hits@20": float((pos > np.sort(neg)[-20]).mean()),
        "Hits@50": float(result["hits@50"]),
        "Hits@100": float((pos > np.sort(neg)[-100]).mean()),
    }


@torch.no_grad()
def score_edge_mlp(model: EdgeFeatureMLP, pairs: np.ndarray, feats: np.ndarray, node_map: dict[int, int], batch: int = 262144) -> np.ndarray:
    out = np.empty(len(pairs), dtype=np.float32)
    for st in range(0, len(pairs), batch):
        chunk = pairs[st : st + batch]
        ff = feats[st : st + batch]
        s = torch.tensor([node_map.get(int(x), 0) for x in chunk[:, 0]], dtype=torch.long, device=DEVICE)
        d = torch.tensor([node_map.get(int(x), 0) for x in chunk[:, 1]], dtype=torch.long, device=DEVICE)
        f = torch.tensor(ff, dtype=torch.float32, device=DEVICE)
        out[st : st + batch] = model(s, d, f).detach().cpu().numpy()
    return out


def run_static_seed(base: Path, data_root: Path, seed: int, epochs: int, max_train: int, dim: int, hidden: int) -> pd.DataFrame:
    set_seed(seed)
    dataset = "ogbl-collab"
    edges = load_edges(base, dataset)
    ctx = build_context(edges["train"], max_adj=2500)
    node_values = pd.concat([edges[x]["src"] for x in edges] + [edges[x]["dst"] for x in edges]).astype(int).unique()
    node_map = {int(n): i for i, n in enumerate(node_values)}
    train = edges["train"][["src", "dst"]].astype(int).drop_duplicates()
    if len(train) > max_train:
        train = train.sample(max_train, random_state=seed)
    pos_pairs = train.to_numpy(dtype=np.int64)
    rng = np.random.default_rng(seed)
    neg_pairs = pos_pairs.copy()
    nodes = np.asarray(list(node_map), dtype=np.int64)
    neg_pairs[:, 1] = nodes[rng.integers(0, len(nodes), size=len(neg_pairs))]
    pairs = np.concatenate([pos_pairs, neg_pairs], axis=0)
    feats = structural_features(pairs, ctx, include_cn=True)
    labels = np.concatenate([np.ones(len(pos_pairs), dtype=np.float32), np.zeros(len(neg_pairs), dtype=np.float32)])
    order = rng.permutation(len(pairs))
    pairs, feats, labels = pairs[order], feats[order], labels[order]
    model = EdgeFeatureMLP(len(node_map), feats.shape[1], emb_dim=dim, hidden=hidden).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    batch = 16384
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(len(pairs))
        total = 0.0
        for st in range(0, len(pairs), batch):
            idx = perm[st : st + batch]
            pp = pairs[idx]
            ss = torch.tensor([node_map.get(int(x), 0) for x in pp[:, 0]], dtype=torch.long, device=DEVICE)
            dd = torch.tensor([node_map.get(int(x), 0) for x in pp[:, 1]], dtype=torch.long, device=DEVICE)
            ff = torch.tensor(feats[idx], dtype=torch.float32, device=DEVICE)
            yy = torch.tensor(labels[idx], dtype=torch.float32, device=DEVICE)
            logits = model(ss, dd, ff)
            loss = F.binary_cross_entropy_with_logits(logits, yy)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach().cpu()) * len(idx)
        if epoch == 1 or epoch % 5 == 0:
            print(f"[ogbl-collab StructuralMLP seed={seed}] epoch {epoch}/{epochs} loss={total/len(pairs):.4f}", flush=True)
    neg_edges = ogb_collab_negative_edges(data_root)
    neg_feats = structural_features(neg_edges, ctx, include_cn=True)
    neg_score = score_edge_mlp(model, neg_edges, neg_feats, node_map)
    rows = []
    for mode in MODES:
        frame = eval_frame(base, dataset, mode)
        pairs_eval = frame[["src", "dst"]].astype(int).to_numpy()
        feats_eval = structural_features(pairs_eval, ctx, include_cn=True)
        pos_score = score_edge_mlp(model, pairs_eval, feats_eval, node_map)
        h = ogb_hits(pos_score, neg_score)
        rows.append(
            {
                "Dataset": dataset,
                "Model": "StructuralMLP",
                "Seed": seed,
                "Eval mode": mode,
                "Positive edges": len(pairs_eval),
                "Negative edges": len(neg_edges),
                "Hits@20": h["Hits@20"],
                "Hits@50": h["Hits@50"],
                "Hits@100": h["Hits@100"],
                "Mean positive score": float(pos_score.mean()),
                "Mean negative score": float(neg_score.mean()),
            }
        )
    return pd.DataFrame(rows)


def pair_stats(train: pd.DataFrame) -> tuple[Counter, dict[tuple[int, int], float], Counter, Counter]:
    pair_count = Counter(zip(train.src.astype(int), train.dst.astype(int)))
    last_pair = {}
    for s, d, t in train[["src", "dst", "timestamp"]].astype(int).itertuples(index=False, name=None):
        last_pair[(s, d)] = float(t)
    return pair_count, last_pair, Counter(train.src.astype(int)), Counter(train.dst.astype(int))


def temporal_features(src: np.ndarray, dst: np.ndarray, ts: np.ndarray, stats: tuple[Counter, dict, Counter, Counter]) -> np.ndarray:
    pair_count, last_pair, src_deg, dst_deg = stats
    counts = np.array([pair_count.get((int(s), int(d)), 0) for s, d in zip(src, dst)], dtype=np.float32)
    last = np.array([last_pair.get((int(s), int(d)), -1.0) for s, d in zip(src, dst)], dtype=np.float32)
    recency = np.where(last >= 0, 1.0 / np.log2(2.0 + np.maximum(0.0, ts.astype(np.float32) - last)), 0.0)
    sd = np.array([src_deg.get(int(x), 0) for x in src], dtype=np.float32)
    dd = np.array([dst_deg.get(int(x), 0) for x in dst], dtype=np.float32)
    return np.stack([np_log1p(counts), recency.astype(np.float32), np_log1p(sd), np_log1p(dd)], axis=1).astype(np.float32)


class TemporalMemoryMLP(nn.Module):
    def __init__(self, n_nodes: int, feat_dim: int, emb_dim: int = 96, hidden: int = 256):
        super().__init__()
        self.emb = nn.Embedding(n_nodes + 1, emb_dim, padding_idx=n_nodes)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim * 4 + feat_dim + 8, hidden),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, 1),
        )
        nn.init.xavier_uniform_(self.emb.weight)

    def time_features(self, t_scaled: torch.Tensor) -> torch.Tensor:
        freqs = torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float32, device=t_scaled.device)
        x = t_scaled.unsqueeze(-1) * freqs
        return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)

    def forward(self, s: torch.Tensor, d: torch.Tensor, t_scaled: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        es = self.emb(s)
        ed = self.emb(d)
        x = torch.cat([es, ed, torch.abs(es - ed), es * ed, self.time_features(t_scaled), feats], dim=-1)
        return self.mlp(x).squeeze(-1)


@torch.no_grad()
def eval_temporal_model(dataset: str, model: TemporalMemoryMLP, node_map: dict[int, int], frame: pd.DataFrame, ns: dict, stats, t_min: float, t_den: float, seed: int, neg_width: int) -> pd.DataFrame:
    rows = []
    pad = model.emb.padding_idx
    for _, row in frame.iterrows():
        neg = official_negatives_for(row, dataset, ns)
        if neg is None or len(neg) == 0:
            continue
        neg = neg[:neg_width]
        cands = np.concatenate([[int(row.dst)], neg])
        src = np.full(len(cands), int(row.src), dtype=np.int64)
        ts = np.full(len(cands), float(row.timestamp), dtype=np.float32)
        feats = temporal_features(src, cands.astype(np.int64), ts, stats)
        ss = torch.full((len(cands),), node_map.get(int(row.src), pad), dtype=torch.long, device=DEVICE)
        dd = torch.tensor([node_map.get(int(x), pad) for x in cands], dtype=torch.long, device=DEVICE)
        tt = torch.tensor((ts - t_min) / t_den, dtype=torch.float32, device=DEVICE)
        ff = torch.tensor(feats, dtype=torch.float32, device=DEVICE)
        vals = model(ss, dd, tt, ff).detach().cpu().numpy()
        vals[dd.detach().cpu().numpy() == pad] = -1e9
        mrr, h1, h10, rank = rank_metrics(float(vals[0]), vals[1:])
        rows.append(
            {
                "Dataset": dataset,
                "Model": "TGNMemoryMLP",
                "Seed": seed,
                "Eval mode": row.eval_mode,
                "Edge id": row.edge_id,
                "MRR": mrr,
                "Hits@1": h1,
                "Hits@10": h10,
                "Rank": rank,
                "Negatives": len(neg),
            }
        )
    return pd.DataFrame(rows)


def run_temporal_dataset(base: Path, data_root: Path, dataset: str, seed: int, epochs: int, max_train: int, eval_per_bucket: int, neg_width: int) -> pd.DataFrame:
    set_seed(seed)
    edges = load_edges(base, dataset)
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
    model = TemporalMemoryMLP(len(node_map), feats.shape[1]).to(DEVICE)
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
            print(f"[{dataset} TGNMemoryMLP seed={seed}] epoch {epoch}/{epochs} loss={total/len(labels):.4f}", flush=True)
    ns = load_tgb_negatives(data_root, dataset)
    frames = pd.concat([eval_frame(base, dataset, mode, per_bucket=eval_per_bucket) for mode in MODES], ignore_index=True)
    return eval_temporal_model(dataset, model, node_map, frames, ns, stats, t_min, t_den, seed, neg_width)


class TNTComplExLite(nn.Module):
    def __init__(self, n_ent: int, n_rel: int, n_time: int, dim: int = 200):
        super().__init__()
        self.ent_re = nn.Embedding(n_ent, dim)
        self.ent_im = nn.Embedding(n_ent, dim)
        self.rel_re = nn.Embedding(max(1, n_rel), dim)
        self.rel_im = nn.Embedding(max(1, n_rel), dim)
        self.time_re = nn.Embedding(max(1, n_time), dim)
        self.time_im = nn.Embedding(max(1, n_time), dim)
        self.src_time = nn.Embedding(max(1, n_time), dim)
        self.dst_time = nn.Embedding(max(1, n_time), dim)
        for emb in [self.ent_re, self.ent_im, self.rel_re, self.rel_im, self.time_re, self.time_im, self.src_time, self.dst_time]:
            nn.init.xavier_uniform_(emb.weight)

    def complex_score(self, sr, si, rr, ri, dr, di):
        return (sr * rr * dr + si * rr * di + sr * ri * di - si * ri * dr).sum(-1)

    def score(self, s: torch.Tensor, r: torch.Tensor, d: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        sr, si = self.ent_re(s), self.ent_im(s)
        dr, di = self.ent_re(d), self.ent_im(d)
        rr, ri = self.rel_re(r), self.rel_im(r)
        tr, ti = self.time_re(t), self.time_im(t)
        base = self.complex_score(sr, si, rr, ri, dr, di)
        temporal_rel = self.complex_score(sr, si, rr + tr, ri + ti, dr, di)
        temporal_ent = (sr * self.src_time(t)).sum(-1) + (dr * self.dst_time(t)).sum(-1)
        return base + temporal_rel + 0.1 * temporal_ent


def tkg_maps(edges: dict[str, pd.DataFrame]) -> tuple[dict[int, int], dict[int, int], dict[int, int]]:
    node_map, rel_map = id_maps(edges)
    times = pd.concat([edges[x]["timestamp"] for x in edges]).astype(int).unique()
    return node_map, rel_map, {int(t): i for i, t in enumerate(times)}


def train_tntcomplex(edges: dict[str, pd.DataFrame], dataset: str, seed: int, epochs: int, dim: int, max_train: int):
    set_seed(seed)
    node_map, rel_map, time_map = tkg_maps(edges)
    train = edges["train"]
    if len(train) > max_train:
        train = train.sample(max_train, random_state=seed)
    train = train.sort_values("timestamp")
    s = torch.tensor([node_map[int(x)] for x in train.src], dtype=torch.long, device=DEVICE)
    d = torch.tensor([node_map[int(x)] for x in train.dst], dtype=torch.long, device=DEVICE)
    r = torch.tensor([rel_map[int(x)] for x in train.relation], dtype=torch.long, device=DEVICE)
    t = torch.tensor([time_map[int(x)] for x in train.timestamp], dtype=torch.long, device=DEVICE)
    model = TNTComplExLite(len(node_map), len(rel_map), len(time_map), dim=dim).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-6)
    batch = 8192
    n = len(s)
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n, device=DEVICE)
        total = 0.0
        for st in range(0, n, batch):
            idx = perm[st : st + batch]
            negd = torch.randint(0, len(node_map), (len(idx),), device=DEVICE)
            pos = model.score(s[idx], r[idx], d[idx], t[idx])
            neg = model.score(s[idx], r[idx], negd, t[idx])
            loss = F.binary_cross_entropy_with_logits(torch.cat([pos, neg]), torch.cat([torch.ones_like(pos), torch.zeros_like(neg)]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach().cpu()) * len(idx)
        if epoch == 1 or epoch % 4 == 0:
            print(f"[{dataset} TNTComplExLite seed={seed}] epoch {epoch}/{epochs} loss={total/n:.4f}", flush=True)
    model.eval()
    return model, node_map, rel_map, time_map


@torch.no_grad()
def eval_tntcomplex(base: Path, data_root: Path, dataset: str, model, node_map, rel_map, time_map, seed: int, eval_per_bucket: int, neg_width: int) -> pd.DataFrame:
    edges = load_edges(base, dataset)
    ns = load_tgb_negatives(data_root, dataset)
    tails = np.array(sorted(set(pd.concat([edges[x]["dst"] for x in edges]).astype(int).tolist())), dtype=np.int64)
    frames = pd.concat([eval_frame(base, dataset, mode, per_bucket=eval_per_bucket) for mode in MODES], ignore_index=True)
    rows = []
    for _, row in frames.iterrows():
        neg = sampled_tkg_time_filtered_negatives(row, ns, tails, neg_width, seed)
        if neg is None or len(neg) == 0:
            continue
        cands = np.concatenate([[int(row.dst)], neg])
        valid = np.array([int(x) in node_map for x in cands], dtype=bool)
        s_id = node_map.get(int(row.src))
        if s_id is None:
            vals = np.full(len(cands), -1e9, dtype=np.float32)
        else:
            ss = torch.full((len(cands),), s_id, dtype=torch.long, device=DEVICE)
            rr = torch.full((len(cands),), rel_map.get(int(row.relation), 0), dtype=torch.long, device=DEVICE)
            tt = torch.full((len(cands),), time_map.get(int(row.timestamp), 0), dtype=torch.long, device=DEVICE)
            dd = torch.tensor([node_map.get(int(x), 0) for x in cands], dtype=torch.long, device=DEVICE)
            vals = model.score(ss, rr, dd, tt).detach().cpu().numpy()
            vals[~valid] = -1e9
        mrr, h1, h10, rank = rank_metrics(float(vals[0]), vals[1:])
        rows.append(
            {
                "Dataset": dataset,
                "Model": "TNTComplExLite",
                "Seed": seed,
                "Eval mode": row.eval_mode,
                "Edge id": row.edge_id,
                "MRR": mrr,
                "Hits@1": h1,
                "Hits@10": h10,
                "Rank": rank,
                "Negatives": len(neg),
            }
        )
    return pd.DataFrame(rows)


def summarize_rank(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(["Dataset", "Model", "Eval mode"]):
        seed_mrr = g.groupby("Seed").MRR.mean()
        rows.append(
            {
                "Dataset": keys[0],
                "Model": keys[1],
                "Eval mode": keys[2],
                "Runs": g.Seed.nunique(),
                "MRR mean": seed_mrr.mean(),
                "MRR std": seed_mrr.std(ddof=1),
                "Hits@1 mean": g["Hits@1"].mean(),
                "Hits@10 mean": g["Hits@10"].mean(),
                "Eval edges": g["Edge id"].nunique(),
                "Mean negatives": g.Negatives.mean(),
            }
        )
    out = pd.DataFrame(rows)
    official = out[out["Eval mode"].eq("official")][["Dataset", "Model", "MRR mean"]].rename(columns={"MRR mean": "Official MRR mean"})
    out = out.merge(official, on=["Dataset", "Model"], how="left")
    out["MRR drop vs official"] = out["Official MRR mean"] - out["MRR mean"]
    return out.sort_values(["Dataset", "Model", "Eval mode"])


def summarize_hits(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(["Dataset", "Model", "Eval mode"]):
        rows.append(
            {
                "Dataset": keys[0],
                "Model": keys[1],
                "Eval mode": keys[2],
                "Runs": g.Seed.nunique(),
                "Hits@50 mean": g["Hits@50"].mean(),
                "Hits@50 std": g["Hits@50"].std(ddof=1),
                "Hits@20 mean": g["Hits@20"].mean(),
                "Hits@100 mean": g["Hits@100"].mean(),
                "Positive edges": int(g["Positive edges"].iloc[0]),
                "Negative edges": int(g["Negative edges"].iloc[0]),
            }
        )
    out = pd.DataFrame(rows)
    official = out[out["Eval mode"].eq("official")][["Dataset", "Model", "Hits@50 mean"]].rename(columns={"Hits@50 mean": "Official Hits@50 mean"})
    out = out.merge(official, on=["Dataset", "Model"], how="left")
    out["Hits@50 drop vs official"] = out["Official Hits@50 mean"] - out["Hits@50 mean"]
    return out.sort_values(["Dataset", "Model", "Eval mode"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out", type=Path, default=BASE / "paper_experiments" / "strong_models" / "extra_reviewer")
    parser.add_argument("--tasks", nargs="*", default=["static", "temporal", "tkg"])
    parser.add_argument("--seeds", nargs="*", type=int, default=[20260518, 20260519, 20260520])
    parser.add_argument("--static-epochs", type=int, default=15)
    parser.add_argument("--static-max-train", type=int, default=350000)
    parser.add_argument("--temporal-epochs", type=int, default=10)
    parser.add_argument("--temporal-max-train", type=int, default=500000)
    parser.add_argument("--tkg-epochs", type=int, default=12)
    parser.add_argument("--tkg-max-train", type=int, default=900000)
    parser.add_argument("--eval-per-bucket", type=int, default=5000)
    parser.add_argument("--neg-width", type=int, default=100)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "manifest.json", vars(args) | {"device": DEVICE})

    if "static" in args.tasks:
        rows = [run_static_seed(args.base, args.data_root, seed, args.static_epochs, args.static_max_train, dim=64, hidden=256) for seed in args.seeds]
        raw = pd.concat(rows, ignore_index=True)
        write_csv(args.out / "static_structural_mlp_raw.csv", raw)
        write_csv(args.out / "static_structural_mlp_summary.csv", summarize_hits(raw))

    if "temporal" in args.tasks:
        rows = []
        for dataset in ["tgbl-wiki-v2", "tgbl-review-v2"]:
            for seed in args.seeds:
                rows.append(run_temporal_dataset(args.base, args.data_root, dataset, seed, args.temporal_epochs, args.temporal_max_train, args.eval_per_bucket, args.neg_width))
        raw = pd.concat(rows, ignore_index=True)
        write_csv(args.out / "temporal_tgn_memory_raw.csv.gz", raw)
        write_csv(args.out / "temporal_tgn_memory_summary.csv", summarize_rank(raw))

    if "tkg" in args.tasks:
        rows = []
        for dataset in ["tkgl-smallpedia", "tkgl-polecat"]:
            edges = load_edges(args.base, dataset)
            for seed in args.seeds:
                model, node_map, rel_map, time_map = train_tntcomplex(edges, dataset, seed, args.tkg_epochs, dim=200, max_train=args.tkg_max_train)
                rows.append(eval_tntcomplex(args.base, args.data_root, dataset, model, node_map, rel_map, time_map, seed, args.eval_per_bucket, args.neg_width))
        raw = pd.concat(rows, ignore_index=True)
        write_csv(args.out / "tkg_tntcomplex_raw.csv.gz", raw)
        write_csv(args.out / "tkg_tntcomplex_summary.csv", summarize_rank(raw))


if __name__ == "__main__":
    main()
