#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from ogb.linkproppred import Evaluator

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from paper_model_suite import (  # noqa: E402
    DEVICE,
    SEED,
    add_bucket,
    build_context,
    load_edges,
    load_repair_plan,
    load_scores,
    train_dot,
    unique_edge_rows,
)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def full_eval_frame(
    edges: dict[str, pd.DataFrame],
    scores: pd.DataFrame,
    repair_plan: dict[str, str],
    mode: str,
) -> pd.DataFrame:
    test = add_bucket(edges["test"], scores)
    if mode == "official":
        return unique_edge_rows(test)
    if mode == "splitwitness":
        remove_ids = set(repair_plan)
        replacement_ids = set(repair_plan.values())
        repaired = pd.concat(
            [
                test[~test.edge_id.astype(str).isin(remove_ids)],
                test[test.edge_id.astype(str).isin(replacement_ids)],
            ],
            ignore_index=True,
        )
        return unique_edge_rows(repaired)
    if mode == "degree":
        high = test[test.witness_strength >= 0.7]
        low = test[test.witness_strength <= 0.2]
        remove = set(high.edge_id.head(min(len(high), len(low))).astype(str))
        add = set(low.edge_id.head(len(remove)).astype(str))
        repaired = pd.concat(
            [test[~test.edge_id.astype(str).isin(remove)], test[test.edge_id.astype(str).isin(add)]],
            ignore_index=True,
        )
        return unique_edge_rows(repaired)
    if mode == "random":
        high = test[test.witness_strength >= 0.7]
        low = test[test.witness_strength <= 0.2]
        n = min(len(high), len(low))
        remove = set(test.sample(n=n, random_state=SEED).edge_id.astype(str))
        add = set(low.sample(n=n, random_state=SEED + 1).edge_id.astype(str))
        repaired = pd.concat(
            [test[~test.edge_id.astype(str).isin(remove)], test[test.edge_id.astype(str).isin(add)]],
            ignore_index=True,
        )
        return unique_edge_rows(repaired)
    raise ValueError(mode)


def load_ogb_negative_edges(data_root: Path) -> np.ndarray:
    split_path = data_root / "ogbl_collab" / "split" / "time" / "test.pt"
    payload = torch.load(split_path, map_location="cpu", weights_only=False)
    return np.asarray(payload["edge_neg"], dtype=np.int64)


def manual_hits(pos: np.ndarray, neg: np.ndarray, k: int) -> float:
    threshold = np.sort(neg)[-k]
    return float((pos > threshold).mean())


def score_pairs(model_name: str, pairs: np.ndarray, ctx: dict[str, Any]) -> np.ndarray:
    out = np.zeros(len(pairs), dtype=np.float32)
    if model_name == "EdgeBank":
        pair_set = ctx["pair_set"]
        for i, (s, d) in enumerate(pairs):
            out[i] = 1.0 if (int(s), int(d)) in pair_set else 0.0
    elif model_name == "DegreePop":
        dst_deg = ctx["dst_deg"]
        for i, (_, d) in enumerate(pairs):
            out[i] = float(dst_deg.get(int(d), 0))
    elif model_name == "CommonNeighbors":
        out_adj = ctx["out_adj"]
        in_adj = ctx["in_adj"]
        for i, (s, d) in enumerate(pairs):
            out[i] = float(len(out_adj.get(int(s), set()) & in_adj.get(int(d), set())))
    elif model_name == "AdamicAdar":
        out_adj = ctx["out_adj"]
        in_adj = ctx["in_adj"]
        for i, (s, d) in enumerate(pairs):
            score = 0.0
            for z in out_adj.get(int(s), set()) & in_adj.get(int(d), set()):
                deg = len(out_adj.get(z, set())) + len(in_adj.get(z, set()))
                if deg > 1:
                    score += 1.0 / np.log(deg)
            out[i] = score
    else:
        raise ValueError(model_name)
    return out


@torch.no_grad()
def score_dot_pairs(model: torch.nn.Module, node_map: dict[int, int], pairs: np.ndarray, batch_size: int = 262_144) -> np.ndarray:
    vals = np.full(len(pairs), -1e9, dtype=np.float32)
    for st in range(0, len(pairs), batch_size):
        chunk = pairs[st : st + batch_size]
        mask = np.array([(int(s) in node_map and int(d) in node_map) for s, d in chunk], dtype=bool)
        if not mask.any():
            continue
        s = torch.tensor([node_map[int(x)] for x in chunk[mask, 0]], dtype=torch.long, device=DEVICE)
        d = torch.tensor([node_map[int(x)] for x in chunk[mask, 1]], dtype=torch.long, device=DEVICE)
        vals[st : st + batch_size][mask] = model.score(s, d).detach().cpu().numpy()
    return vals


def eval_ogb(pos: np.ndarray, neg: np.ndarray, evaluator: Evaluator) -> dict[str, float]:
    payload = {"y_pred_pos": torch.tensor(pos), "y_pred_neg": torch.tensor(neg)}
    res = evaluator.eval(payload)
    return {
        "Hits@20": manual_hits(pos, neg, 20),
        "Hits@50": float(res["hits@50"]),
        "Hits@100": manual_hits(pos, neg, 100),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("/home/ubuntu/splitwitness_runs"))
    parser.add_argument("--data-root", type=Path, default=Path("/home/ubuntu/splitwitness_runs/data_revised"))
    parser.add_argument("--out", type=Path, default=Path("/home/ubuntu/splitwitness_runs/paper_model_results_cikm_dedup/ogb_official"))
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    ds_dir = args.base / "run_revised_core" / "artifacts" / "ogbl-collab"
    edges = load_edges(ds_dir)
    scores = load_scores(ds_dir)
    repair = load_repair_plan(ds_dir)
    ctx = build_context(edges["train"])
    neg_edges = load_ogb_negative_edges(args.data_root)
    evaluator = Evaluator(name="ogbl-collab")

    frames = {mode: full_eval_frame(edges, scores, repair, mode) for mode in ["official", "random", "degree", "splitwitness"]}
    for mode, frame in frames.items():
        if frame.duplicated("edge_id").sum():
            raise RuntimeError(f"{mode} frame has duplicated edge_id rows")

    dot_model, node_map = train_dot(edges, epochs=args.epochs, max_train=900_000, dim=128)
    model_names = ["EdgeBank", "DegreePop", "CommonNeighbors", "AdamicAdar", "DotEmbedding"]
    neg_scores: dict[str, np.ndarray] = {}
    rows = []
    bucket_rows = []

    for model_name in model_names:
        if model_name == "DotEmbedding":
            neg_scores[model_name] = score_dot_pairs(dot_model, node_map, neg_edges)
        else:
            neg_scores[model_name] = score_pairs(model_name, neg_edges, ctx)

        official_hits50 = None
        for mode, frame in frames.items():
            pos_pairs = frame[["src", "dst"]].astype(int).to_numpy()
            if model_name == "DotEmbedding":
                pos = score_dot_pairs(dot_model, node_map, pos_pairs)
            else:
                pos = score_pairs(model_name, pos_pairs, ctx)
            metrics = eval_ogb(pos, neg_scores[model_name], evaluator)
            if mode == "official":
                official_hits50 = metrics["Hits@50"]
            rows.append(
                {
                    "dataset": "ogbl-collab",
                    "model": model_name,
                    "eval_mode": mode,
                    "positive_edges": int(len(pos)),
                    "negative_edges": int(len(neg_scores[model_name])),
                    "Hits@20": metrics["Hits@20"],
                    "Hits@50": metrics["Hits@50"],
                    "Hits@100": metrics["Hits@100"],
                    "mean_pos_score": float(pos.mean()),
                    "mean_neg_score": float(neg_scores[model_name].mean()),
                    "official_Hits@50": official_hits50,
                    "deflation_Hits@50_vs_official": None if official_hits50 is None else official_hits50 - metrics["Hits@50"],
                }
            )

            if mode == "official":
                for bucket, g in frame.groupby("leak_bucket"):
                    b_pairs = g[["src", "dst"]].astype(int).to_numpy()
                    if model_name == "DotEmbedding":
                        b_pos = score_dot_pairs(dot_model, node_map, b_pairs)
                    else:
                        b_pos = score_pairs(model_name, b_pairs, ctx)
                    b_metrics = eval_ogb(b_pos, neg_scores[model_name], evaluator)
                    bucket_rows.append(
                        {
                            "dataset": "ogbl-collab",
                            "model": model_name,
                            "leak_bucket": bucket,
                            "positive_edges": int(len(b_pos)),
                            "Hits@50": b_metrics["Hits@50"],
                            "mean_pos_score": float(b_pos.mean()),
                        }
                    )

    summary = pd.DataFrame(rows)
    for model_name, g in summary.groupby("model"):
        official = float(g[g.eval_mode.eq("official")]["Hits@50"].iloc[0])
        summary.loc[summary.model.eq(model_name), "official_Hits@50"] = official
        summary.loc[summary.model.eq(model_name), "deflation_Hits@50_vs_official"] = official - summary.loc[summary.model.eq(model_name), "Hits@50"]

    write_csv(args.out / "ogbl_collab_official_hits.csv", summary)
    write_csv(args.out / "ogbl_collab_official_bucket_hits.csv", pd.DataFrame(bucket_rows))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump({"dataset": "ogbl-collab", "device": DEVICE, "epochs": args.epochs, "seed": SEED}, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
