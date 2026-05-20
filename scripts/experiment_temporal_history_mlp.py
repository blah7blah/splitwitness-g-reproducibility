#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from paper_common import (
    BASE,
    DATA_ROOT,
    DEVICE,
    eval_frame,
    id_maps,
    load_edges,
    load_tgb_negatives,
    official_negatives_for,
    rank_metrics,
    set_seed,
    write_csv,
    write_json,
)


class GraphMixerHistory(nn.Module):
    def __init__(self, n_nodes: int, hist_ids: torch.Tensor, dim: int = 128, hidden: int = 256, time_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.emb = nn.Embedding(n_nodes + 1, dim, padding_idx=n_nodes)
        self.register_buffer("hist_ids", hist_ids)
        self.time_freq = nn.Parameter(torch.randn(time_dim // 2) * 0.1)
        in_dim = dim * 6 + time_dim + 4
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        nn.init.xavier_uniform_(self.emb.weight)

    def history(self, node: torch.Tensor) -> torch.Tensor:
        ids = self.hist_ids[node]
        emb = self.emb(ids)
        mask = (ids != self.emb.padding_idx).float().unsqueeze(-1)
        denom = mask.sum(1).clamp_min(1.0)
        return (emb * mask).sum(1) / denom

    def time_features(self, t: torch.Tensor) -> torch.Tensor:
        x = t.float().unsqueeze(-1) * self.time_freq.unsqueeze(0)
        return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)

    def score(self, s: torch.Tensor, d: torch.Tensor, t_scaled: torch.Tensor, src_deg: torch.Tensor, dst_deg: torch.Tensor) -> torch.Tensor:
        es, ed = self.emb(s), self.emb(d)
        hs, hd = self.history(s), self.history(d)
        tf = self.time_features(t_scaled)
        deg = torch.stack([torch.log1p(src_deg), torch.log1p(dst_deg), src_deg > 0, dst_deg > 0], dim=-1).float()
        x = torch.cat([es, ed, hs, hd, torch.abs(es - ed), es * ed, tf, deg], dim=-1)
        return self.mlp(x).squeeze(-1)


def build_history(train: pd.DataFrame, node_map: dict[int, int], k: int) -> torch.Tensor:
    hist: dict[int, list[int]] = {v: [] for v in node_map.values()}
    train = train.sort_values("timestamp")
    for s, d in train[["src", "dst"]].astype(int).itertuples(index=False, name=None):
        if s in node_map and d in node_map:
            si, di = node_map[s], node_map[d]
            hist[si].append(di)
            hist[di].append(si)
    pad = len(node_map)
    arr = np.full((len(node_map), k), pad, dtype=np.int64)
    for n, vals in hist.items():
        vals = vals[-k:]
        if vals:
            arr[n, : len(vals)] = vals
    return torch.tensor(arr, dtype=torch.long, device=DEVICE)


def degree_maps(train: pd.DataFrame) -> tuple[dict[int, int], dict[int, int]]:
    return train.src.astype(int).value_counts().to_dict(), train.dst.astype(int).value_counts().to_dict()


def train_model(dataset: str, edges: dict[str, pd.DataFrame], seed: int, epochs: int, dim: int, hidden: int, max_train: int, hist_k: int):
    set_seed(seed)
    node_map, _ = id_maps(edges)
    hist_ids = build_history(edges["train"], node_map, hist_k)
    src_deg, dst_deg = degree_maps(edges["train"])
    train = edges["train"].sort_values("timestamp")
    if len(train) > max_train:
        train = train.sample(max_train, random_state=seed).sort_values("timestamp")
    t_min, t_max = float(train.timestamp.min()), float(train.timestamp.max())
    t_den = max(1.0, t_max - t_min)
    s = torch.tensor([node_map[int(x)] for x in train.src], dtype=torch.long, device=DEVICE)
    d = torch.tensor([node_map[int(x)] for x in train.dst], dtype=torch.long, device=DEVICE)
    ts = torch.tensor(((train.timestamp.astype(float).to_numpy() - t_min) / t_den), dtype=torch.float32, device=DEVICE)
    sd = torch.tensor([src_deg.get(int(x), 0) for x in train.src], dtype=torch.float32, device=DEVICE)
    dd = torch.tensor([dst_deg.get(int(x), 0) for x in train.dst], dtype=torch.float32, device=DEVICE)
    model = GraphMixerHistory(len(node_map), hist_ids, dim=dim, hidden=hidden).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    batch = 8192
    n = len(s)
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n, device=DEVICE)
        total = 0.0
        for st in range(0, n, batch):
            idx = perm[st : st + batch]
            ss, ddst, tt = s[idx], d[idx], ts[idx]
            negd = torch.randint(0, len(node_map), (len(idx),), device=DEVICE)
            sdeg = sd[idx]
            ddeg = dd[idx]
            neg_ddeg = torch.zeros_like(ddeg)
            pos = model.score(ss, ddst, tt, sdeg, ddeg)
            neg = model.score(ss, negd, tt, sdeg, neg_ddeg)
            logits = torch.cat([pos, neg])
            labels = torch.cat([torch.ones_like(pos), torch.zeros_like(neg)])
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach().cpu()) * len(idx)
        if epoch == 1 or epoch % 5 == 0:
            print(f"[{dataset} GraphMixerHistory seed={seed}] epoch {epoch}/{epochs} loss={total/n:.4f}", flush=True)
    model.eval()
    return model, node_map, src_deg, dst_deg, t_min, t_den


@torch.no_grad()
def evaluate(dataset: str, model: GraphMixerHistory, node_map: dict[int, int], src_deg: dict[int, int], dst_deg: dict[int, int], t_min: float, t_den: float, frame: pd.DataFrame, ns: dict, seed: int, neg_width: int) -> pd.DataFrame:
    rows = []
    pad = model.emb.padding_idx
    for _, row in frame.iterrows():
        neg = official_negatives_for(row, dataset, ns)
        if neg is None or len(neg) == 0:
            continue
        neg = neg[:neg_width]
        cands = np.concatenate([[int(row.dst)], neg])
        s_idx = node_map.get(int(row.src), pad)
        cand_idx = np.array([node_map.get(int(x), pad) for x in cands], dtype=np.int64)
        ss = torch.full((len(cands),), s_idx, dtype=torch.long, device=DEVICE)
        dd = torch.tensor(cand_idx, dtype=torch.long, device=DEVICE)
        tt = torch.full((len(cands),), (float(row.timestamp) - t_min) / t_den, dtype=torch.float32, device=DEVICE)
        sdeg = torch.full((len(cands),), float(src_deg.get(int(row.src), 0)), dtype=torch.float32, device=DEVICE)
        ddeg = torch.tensor([float(dst_deg.get(int(x), 0)) for x in cands], dtype=torch.float32, device=DEVICE)
        vals = model.score(ss, dd, tt, sdeg, ddeg).detach().cpu().numpy()
        vals[cand_idx == pad] = -1e9
        mrr, h1, h10, rank = rank_metrics(float(vals[0]), vals[1:])
        rows.append(
            {
                "Dataset": dataset,
                "Model": "GraphMixerHistory",
                "Seed": seed,
                "Eval mode": row.eval_mode,
                "Edge id": row.edge_id,
                "Leak bucket": row.leak_bucket,
                "Witness strength": row.witness_strength,
                "MRR": mrr,
                "Hits@1": h1,
                "Hits@10": h10,
                "Rank": rank,
                "Negatives": len(neg),
                "Negative source": "official_tgb",
            }
        )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(["Dataset", "Model", "Eval mode"]):
        seed_means = g.groupby("Seed").MRR.mean()
        rows.append(
            {
                "Dataset": keys[0],
                "Model": keys[1],
                "Eval mode": keys[2],
                "Runs": g.Seed.nunique(),
                "MRR mean": seed_means.mean(),
                "MRR std": seed_means.std(ddof=1),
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out", type=Path, default=BASE / "paper_experiments" / "strong_models" / "temporal_history")
    parser.add_argument("--datasets", nargs="*", default=["tgbl-wiki-v2", "tgbl-review-v2"])
    parser.add_argument("--seeds", nargs="*", type=int, default=[20260518, 20260519, 20260520])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--max-train", type=int, default=1_200_000)
    parser.add_argument("--hist-k", type=int, default=20)
    parser.add_argument("--eval-per-bucket", type=int, default=5000)
    parser.add_argument("--neg-width", type=int, default=100)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "manifest.json", vars(args) | {"device": DEVICE})
    all_rows = []
    for dataset in args.datasets:
        edges = load_edges(args.base, dataset)
        ns = load_tgb_negatives(args.data_root, dataset)
        frames = pd.concat(
            [eval_frame(args.base, dataset, mode, per_bucket=args.eval_per_bucket) for mode in ["official", "random", "degree", "splitwitness"]],
            ignore_index=True,
        )
        for seed in args.seeds:
            model, node_map, src_deg, dst_deg, t_min, t_den = train_model(dataset, edges, seed, args.epochs, args.dim, args.hidden, args.max_train, args.hist_k)
            edf = evaluate(dataset, model, node_map, src_deg, dst_deg, t_min, t_den, frames, ns, seed, args.neg_width)
            write_csv(args.out / "per_edge" / f"{dataset}_graphmixerhistory_seed{seed}.csv.gz", edf)
            all_rows.append(edf)
    raw = pd.concat(all_rows, ignore_index=True)
    write_csv(args.out / "temporal_history_raw.csv.gz", raw)
    write_csv(args.out / "temporal_history_summary.csv", summarize(raw))


if __name__ == "__main__":
    main()
