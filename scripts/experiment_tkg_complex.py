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
    sampled_tkg_time_filtered_negatives,
    set_seed,
    write_csv,
    write_json,
)


class ComplexModel(nn.Module):
    def __init__(self, n_ent: int, n_rel: int, n_time: int, dim: int, temporal: bool, rotate: bool):
        super().__init__()
        self.temporal = temporal
        self.rotate = rotate
        self.ent_re = nn.Embedding(n_ent, dim)
        self.ent_im = nn.Embedding(n_ent, dim)
        self.rel_re = nn.Embedding(max(1, n_rel), dim)
        self.rel_im = nn.Embedding(max(1, n_rel), dim)
        self.time_re = nn.Embedding(max(1, n_time), dim)
        self.time_im = nn.Embedding(max(1, n_time), dim)
        for emb in [self.ent_re, self.ent_im, self.rel_re, self.rel_im, self.time_re, self.time_im]:
            nn.init.xavier_uniform_(emb.weight)

    def score(self, s: torch.Tensor, r: torch.Tensor, d: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        sr, si = self.ent_re(s), self.ent_im(s)
        dr, di = self.ent_re(d), self.ent_im(d)
        rr, ri = self.rel_re(r), self.rel_im(r)
        if self.temporal:
            tr, ti = self.time_re(t), self.time_im(t)
            rr, ri = rr + tr, ri + ti
        if self.rotate:
            phase = torch.atan2(ri, rr)
            rr, ri = torch.cos(phase), torch.sin(phase)
            pr = sr * rr - si * ri
            pi = sr * ri + si * rr
            return -torch.linalg.vector_norm(torch.cat([pr - dr, pi - di], dim=-1), ord=1, dim=-1)
        return (sr * rr * dr + si * rr * di + sr * ri * di - si * ri * dr).sum(-1)


def maps_for(edges: dict[str, pd.DataFrame]) -> tuple[dict[int, int], dict[int, int], dict[int, int]]:
    node_map, rel_map = id_maps(edges)
    all_t = pd.concat([edges[x]["timestamp"] for x in edges]).astype(int).unique()
    return node_map, rel_map, {int(t): i for i, t in enumerate(all_t)}


def train_model(
    dataset: str,
    edges: dict[str, pd.DataFrame],
    model_name: str,
    seed: int,
    epochs: int,
    dim: int,
    max_train: int,
) -> tuple[ComplexModel, dict[int, int], dict[int, int], dict[int, int]]:
    set_seed(seed)
    node_map, rel_map, time_map = maps_for(edges)
    train = edges["train"]
    if len(train) > max_train:
        train = train.sample(max_train, random_state=seed)
    train = train.sort_values("timestamp")
    s = torch.tensor([node_map[int(x)] for x in train.src], dtype=torch.long, device=DEVICE)
    d = torch.tensor([node_map[int(x)] for x in train.dst], dtype=torch.long, device=DEVICE)
    r = torch.tensor([rel_map[int(x)] for x in train.relation], dtype=torch.long, device=DEVICE)
    t = torch.tensor([time_map[int(x)] for x in train.timestamp], dtype=torch.long, device=DEVICE)
    temporal = model_name == "TComplEx"
    rotate = model_name == "RotatE"
    model = ComplexModel(len(node_map), len(rel_map), len(time_map), dim, temporal=temporal, rotate=rotate).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-6)
    batch = 8192
    n = len(s)
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n, device=DEVICE)
        total = 0.0
        for st in range(0, n, batch):
            idx = perm[st : st + batch]
            ss, rr, dd, tt = s[idx], r[idx], d[idx], t[idx]
            negd = torch.randint(0, len(node_map), (len(idx),), device=DEVICE)
            pos = model.score(ss, rr, dd, tt)
            neg = model.score(ss, rr, negd, tt)
            logits = torch.cat([pos, neg])
            labels = torch.cat([torch.ones_like(pos), torch.zeros_like(neg)])
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach().cpu()) * len(idx)
        if epoch == 1 or epoch % 5 == 0:
            print(f"[{dataset} {model_name} seed={seed}] epoch {epoch}/{epochs} loss={total/n:.4f}", flush=True)
    model.eval()
    return model, node_map, rel_map, time_map


@torch.no_grad()
def evaluate_frame(
    dataset: str,
    model_name: str,
    model: ComplexModel,
    node_map: dict[int, int],
    rel_map: dict[int, int],
    time_map: dict[int, int],
    frame: pd.DataFrame,
    ns: dict[tuple[int, int, int], np.ndarray],
    candidate_tails: np.ndarray,
    neg_width: int,
    seed: int,
) -> pd.DataFrame:
    rows = []
    for _, row in frame.iterrows():
        neg = sampled_tkg_time_filtered_negatives(row, ns, candidate_tails, neg_width, seed)
        if neg is None or len(neg) == 0:
            continue
        cands = np.concatenate([[int(row.dst)], neg])
        valid = np.array([int(x) in node_map for x in cands], dtype=bool)
        s_id = node_map.get(int(row.src))
        r_id = rel_map.get(int(row.relation), 0)
        t_id = time_map.get(int(row.timestamp), 0)
        if s_id is None:
            vals = np.full(len(cands), -1e9, dtype=np.float32)
        else:
            ss = torch.full((len(cands),), s_id, dtype=torch.long, device=DEVICE)
            rr = torch.full((len(cands),), r_id, dtype=torch.long, device=DEVICE)
            tt = torch.full((len(cands),), t_id, dtype=torch.long, device=DEVICE)
            dd = torch.tensor([node_map.get(int(x), 0) for x in cands], dtype=torch.long, device=DEVICE)
            vals = model.score(ss, rr, dd, tt).detach().cpu().numpy()
            vals[~valid] = -1e9
        mrr, h1, h10, rank = rank_metrics(float(vals[0]), vals[1:])
        rows.append(
            {
                "Dataset": dataset,
                "Model": model_name,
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
                "Negative source": "official_tgb_time_filtered_sampled",
            }
        )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = ["Dataset", "Model", "Eval mode"]
    for keys, g in df.groupby(groups):
        rows.append(
            {
                "Dataset": keys[0],
                "Model": keys[1],
                "Eval mode": keys[2],
                "Runs": g.Seed.nunique(),
                "MRR mean": g.MRR.mean(),
                "MRR std": g.groupby("Seed").MRR.mean().std(ddof=1),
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
    parser.add_argument("--out", type=Path, default=BASE / "paper_experiments" / "strong_models" / "tkg_complex")
    parser.add_argument("--datasets", nargs="*", default=["tkgl-smallpedia", "tkgl-polecat"])
    parser.add_argument("--models", nargs="*", default=["ComplEx", "RotatE", "TComplEx"])
    parser.add_argument("--seeds", nargs="*", type=int, default=[20260518, 20260519, 20260520])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--dim", type=int, default=200)
    parser.add_argument("--max-train", type=int, default=1_200_000)
    parser.add_argument("--eval-per-bucket", type=int, default=5000)
    parser.add_argument("--neg-width", type=int, default=100)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "manifest.json", vars(args) | {"device": DEVICE})
    all_rows = []
    for dataset in args.datasets:
        edges = load_edges(args.base, dataset)
        ns = load_tgb_negatives(args.data_root, dataset)
        candidate_tails = np.array(
            sorted(set(pd.concat([edges[x]["dst"] for x in edges]).astype(int).tolist())),
            dtype=np.int64,
        )
        frames = pd.concat(
            [eval_frame(args.base, dataset, mode, per_bucket=args.eval_per_bucket) for mode in ["official", "random", "degree", "splitwitness"]],
            ignore_index=True,
        )
        for model_name in args.models:
            for seed in args.seeds:
                model, node_map, rel_map, time_map = train_model(dataset, edges, model_name, seed, args.epochs, args.dim, args.max_train)
                edf = evaluate_frame(dataset, model_name, model, node_map, rel_map, time_map, frames, ns, candidate_tails, args.neg_width, seed)
                write_csv(args.out / "per_edge" / f"{dataset}_{model_name}_seed{seed}.csv.gz", edf)
                all_rows.append(edf)
    raw = pd.concat(all_rows, ignore_index=True)
    write_csv(args.out / "tkg_complex_raw.csv.gz", raw)
    write_csv(args.out / "tkg_complex_summary.csv", summarize(raw))


if __name__ == "__main__":
    main()
