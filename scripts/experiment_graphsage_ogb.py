#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from ogb.linkproppred import Evaluator
from torch import nn
from torch_geometric.nn import SAGEConv

from paper_common import BASE, DATA_ROOT, DEVICE, eval_frame, load_edges, ogb_collab_negative_edges, set_seed, write_csv, write_json


class GraphSAGEEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float):
        super().__init__()
        self.input = nn.Linear(in_dim, hidden)
        self.conv1 = SAGEConv(hidden, hidden)
        self.conv2 = SAGEConv(hidden, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.input(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.conv1(h, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index)
        return F.normalize(h, dim=-1)


def score_edges(z: torch.Tensor, pairs: np.ndarray, batch: int = 1_000_000) -> np.ndarray:
    vals = np.empty(len(pairs), dtype=np.float32)
    for st in range(0, len(pairs), batch):
        chunk = pairs[st : st + batch]
        s = torch.tensor(chunk[:, 0], dtype=torch.long, device=z.device)
        d = torch.tensor(chunk[:, 1], dtype=torch.long, device=z.device)
        vals[st : st + batch] = (z[s] * z[d]).sum(-1).detach().cpu().numpy()
    return vals


def hits(pos: np.ndarray, neg: np.ndarray, evaluator: Evaluator) -> dict[str, float]:
    res = evaluator.eval({"y_pred_pos": torch.tensor(pos), "y_pred_neg": torch.tensor(neg)})
    threshold20 = np.sort(neg)[-20]
    threshold100 = np.sort(neg)[-100]
    return {
        "Hits@20": float((pos > threshold20).mean()),
        "Hits@50": float(res["hits@50"]),
        "Hits@100": float((pos > threshold100).mean()),
    }


def load_node_features(data_root: Path) -> torch.Tensor:
    p = data_root / "ogbl_collab" / "raw" / "node-feat.csv.gz"
    feat = pd.read_csv(p, header=None).astype(np.float32).to_numpy()
    return torch.tensor(feat, dtype=torch.float32, device=DEVICE)


def run_seed(base: Path, data_root: Path, out: Path, seed: int, epochs: int, hidden: int, dim: int, max_edges: int) -> pd.DataFrame:
    set_seed(seed)
    dataset = "ogbl-collab"
    edges = load_edges(base, dataset)
    x = load_node_features(data_root)
    train = edges["train"][["src", "dst"]].astype(int).to_numpy()
    num_nodes = x.size(0)
    edge_index_np = np.concatenate([train.T, train[:, [1, 0]].T], axis=1)
    edge_index = torch.tensor(edge_index_np, dtype=torch.long, device=DEVICE)
    model = GraphSAGEEncoder(x.size(1), hidden, dim, dropout=0.2).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    batch_edges = min(max_edges, len(train))
    rng = np.random.default_rng(seed)
    losses = []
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
        losses.append({"seed": seed, "epoch": epoch, "loss": float(loss.detach().cpu())})
        if epoch % 10 == 0 or epoch == 1:
            print(f"[GraphSAGE seed={seed}] epoch {epoch}/{epochs} loss={losses[-1]['loss']:.4f}", flush=True)
    write_csv(out / "training_curves" / f"graphsage_seed{seed}_loss.csv", pd.DataFrame(losses))
    model.eval()
    with torch.no_grad():
        z = model(x, edge_index)
    neg_edges = ogb_collab_negative_edges(data_root)
    neg_score = score_edges(z, neg_edges)
    evaluator = Evaluator(name="ogbl-collab")
    rows = []
    for mode in ["official", "random", "degree", "splitwitness"]:
        frame = eval_frame(base, dataset, mode)
        pos_pairs = frame[["src", "dst"]].astype(int).to_numpy()
        pos_score = score_edges(z, pos_pairs)
        h = hits(pos_score, neg_score, evaluator)
        rows.append(
            {
                "Dataset": dataset,
                "Model": "GraphSAGE",
                "Seed": seed,
                "Eval mode": mode,
                "Positive edges": len(pos_pairs),
                "Negative edges": len(neg_edges),
                "Hits@20": h["Hits@20"],
                "Hits@50": h["Hits@50"],
                "Hits@100": h["Hits@100"],
                "Mean positive score": float(pos_score.mean()),
                "Mean negative score": float(neg_score.mean()),
            }
        )
        for bucket, g in frame.groupby("leak_bucket"):
            b_score = score_edges(z, g[["src", "dst"]].astype(int).to_numpy())
            bh = hits(b_score, neg_score, evaluator)
            rows.append(
                {
                    "Dataset": dataset,
                    "Model": "GraphSAGE",
                    "Seed": seed,
                    "Eval mode": f"official_bucket_{bucket}" if mode == "official" else f"{mode}_bucket_{bucket}",
                    "Positive edges": len(g),
                    "Negative edges": len(neg_edges),
                    "Hits@20": bh["Hits@20"],
                    "Hits@50": bh["Hits@50"],
                    "Hits@100": bh["Hits@100"],
                    "Mean positive score": float(b_score.mean()),
                    "Mean negative score": float(neg_score.mean()),
                }
            )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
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
    parser.add_argument("--out", type=Path, default=BASE / "paper_experiments" / "strong_models" / "graphsage_ogb")
    parser.add_argument("--seeds", nargs="*", type=int, default=[20260518, 20260519, 20260520])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--max-train-edges-per-epoch", type=int, default=600000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "manifest.json", vars(args) | {"device": DEVICE})
    frames = []
    for seed in args.seeds:
        frames.append(run_seed(args.base, args.data_root, args.out, seed, args.epochs, args.hidden, args.dim, args.max_train_edges_per_epoch))
    raw = pd.concat(frames, ignore_index=True)
    write_csv(args.out / "graphsage_ogb_raw.csv", raw)
    write_csv(args.out / "graphsage_ogb_summary.csv", summarize(raw))


if __name__ == "__main__":
    main()
