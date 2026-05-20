#!/usr/bin/env python3
from __future__ import annotations

import ast
import gzip
import json
import math
import pickle
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch


SEED = 20260518
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATASETS = ["ogbl-collab", "tgbl-wiki-v2", "tgbl-review-v2", "tkgl-smallpedia", "tkgl-polecat"]
CORE_DATASETS = ["ogbl-collab", "tgbl-wiki-v2", "tgbl-review-v2", "tkgl-smallpedia"]
BASE = Path("/home/ubuntu/splitwitness_runs")
DATA_ROOT = BASE / "data_revised"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=str)
        f.write("\n")


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dataset_dir(base: Path, dataset: str) -> Path:
    core = base / "run_revised_core" / "artifacts" / dataset
    if core.exists():
        return core
    polecat = base / "run_revised_polecat" / "artifacts" / dataset
    if polecat.exists():
        return polecat
    final_check = base / "run_final_check_sixth" / "artifacts" / dataset
    if final_check.exists():
        return final_check
    raise FileNotFoundError(dataset)


def compact_dir(base: Path, dataset: str) -> Path:
    return dataset_dir(base, dataset) / "compact"


def load_edges(base: Path, dataset: str) -> dict[str, pd.DataFrame]:
    c = compact_dir(base, dataset)
    return {
        "train": pd.read_parquet(c / "train_edges.parquet"),
        "valid": pd.read_parquet(c / "val_edges.parquet"),
        "test": pd.read_parquet(c / "test_edges.parquet"),
    }


def load_scores(base: Path, dataset: str, columns: list[str] | None = None) -> pd.DataFrame:
    p = dataset_dir(base, dataset) / "leakage_scores.csv"
    return pd.read_csv(p, usecols=columns)


def load_repair_plan(base: Path, dataset: str) -> list[dict[str, Any]]:
    p = dataset_dir(base, dataset) / "repair_plan.jsonl"
    rows: list[dict[str, Any]] = []
    if not p.exists():
        return rows
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def repair_mapping(base: Path, dataset: str) -> dict[str, str]:
    return {
        str(row["remove_edge_id"]): str(row["replacement_edge_id"])
        for row in load_repair_plan(base, dataset)
        if row.get("repair_status") == "matched" and row.get("replacement_edge_id")
    }


def parse_witness_types(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(x) for x in value]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value)
    if not text or text == "nan":
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    except Exception:
        pass
    return [x.strip() for x in text.split(",") if x.strip()]


def unique_edge_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates(subset=["edge_id"], keep="first").reset_index(drop=True)


def add_leak_columns(test: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "edge_id",
        "witness_strength",
        "witness_types",
        "strongest_witness_type",
        "support_count",
        "rule_confidence",
        "src_train_degree",
        "dst_train_degree",
        "src_degree_bucket",
        "dst_degree_bucket",
        "certified",
    ]
    keep = [c for c in keep if c in scores.columns]
    df = test.merge(scores[keep], on="edge_id", how="left")
    df["witness_strength"] = df["witness_strength"].fillna(0.0)
    if "strongest_witness_type" not in df:
        df["strongest_witness_type"] = ""
    df["strongest_witness_type"] = df["strongest_witness_type"].fillna("")
    if "witness_types" in df:
        df["witness_type_list"] = df["witness_types"].map(parse_witness_types)
    else:
        df["witness_type_list"] = [[] for _ in range(len(df))]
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
    for i, (_, g) in enumerate(df.groupby("leak_bucket", dropna=False)):
        n = min(per_bucket, len(g))
        if n:
            parts.append(g.sample(n=n, random_state=seed + i))
    if not parts:
        return df.head(0).copy()
    return pd.concat(parts, ignore_index=True)


def eval_frame(base: Path, dataset: str, mode: str, per_bucket: int | None = None, seed: int = SEED) -> pd.DataFrame:
    edges = load_edges(base, dataset)
    scores = load_scores(base, dataset)
    test = add_leak_columns(edges["test"], scores)
    if mode == "official":
        frame = unique_edge_rows(test)
    elif mode == "splitwitness":
        mapping = repair_mapping(base, dataset)
        remove_ids = set(mapping)
        add_ids = set(mapping.values())
        frame = unique_edge_rows(
            pd.concat(
                [
                    test[~test.edge_id.astype(str).isin(remove_ids)],
                    test[test.edge_id.astype(str).isin(add_ids)],
                ],
                ignore_index=True,
            )
        )
    elif mode == "degree":
        high = test[test.witness_strength >= 0.7]
        low = test[test.witness_strength <= 0.2]
        remove = set(high.edge_id.head(min(len(high), len(low))).astype(str))
        add = set(low.edge_id.head(len(remove)).astype(str))
        frame = unique_edge_rows(pd.concat([test[~test.edge_id.astype(str).isin(remove)], test[test.edge_id.astype(str).isin(add)]], ignore_index=True))
    elif mode == "random":
        high = test[test.witness_strength >= 0.7]
        low = test[test.witness_strength <= 0.2]
        n = min(len(high), len(low))
        remove = set(test.sample(n=n, random_state=seed).edge_id.astype(str))
        add = set(low.sample(n=n, random_state=seed + 1).edge_id.astype(str))
        frame = unique_edge_rows(pd.concat([test[~test.edge_id.astype(str).isin(remove)], test[test.edge_id.astype(str).isin(add)]], ignore_index=True))
    else:
        raise ValueError(mode)
    frame["dataset"] = dataset
    frame["eval_mode"] = mode
    if per_bucket is not None:
        frame = stratified_sample(frame, per_bucket, seed=seed)
        frame["dataset"] = dataset
        frame["eval_mode"] = mode
    if frame.duplicated(["edge_id"]).any():
        raise RuntimeError(f"{dataset} {mode} has duplicated edge_id rows")
    return frame.reset_index(drop=True)


def build_context(train: pd.DataFrame, max_adj: int = 5000) -> dict[str, Any]:
    pair_set = set(zip(train.src.astype(int), train.dst.astype(int)))
    triple_set = set(zip(train.src.astype(int), train.relation.astype(int), train.dst.astype(int)))
    src_deg = Counter(train.src.astype(int).to_numpy())
    dst_deg = Counter(train.dst.astype(int).to_numpy())
    out_adj: dict[int, set[int]] = defaultdict(set)
    in_adj: dict[int, set[int]] = defaultdict(set)
    for s, d in zip(train.src.astype(int), train.dst.astype(int)):
        if len(out_adj[int(s)]) < max_adj:
            out_adj[int(s)].add(int(d))
        if len(in_adj[int(d)]) < max_adj:
            in_adj[int(d)].add(int(s))
    nodes = np.array(sorted(set(train.src.astype(int)).union(set(train.dst.astype(int)))), dtype=np.int64)
    popular = [int(n) for n, _ in dst_deg.most_common(min(10000, len(dst_deg)))]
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


def id_maps(edges: dict[str, pd.DataFrame]) -> tuple[dict[int, int], dict[int, int]]:
    all_nodes = pd.concat([edges[x]["src"] for x in edges] + [edges[x]["dst"] for x in edges]).astype(int).unique()
    all_rel = pd.concat([edges[x]["relation"] for x in edges]).astype(int).unique()
    return {int(n): i for i, n in enumerate(all_nodes)}, {int(r): i for i, r in enumerate(all_rel)}


def tgb_ns_path(data_root: Path, dataset: str) -> Path | None:
    mapping = {
        "tgbl-wiki-v2": data_root / "tgbl_wiki" / "tgbl-wiki_test_ns_v2.pkl",
        "tgbl-review-v2": data_root / "tgbl_review" / "tgbl-review_test_ns_v2.pkl",
        "tgbl-uci": data_root / "tgbl_uci" / "tgbl-uci_test_ns.pkl",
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
    out: dict[tuple[int, int, int], np.ndarray] = {}
    for k, v in raw.items():
        out[tuple(int(x) for x in k)] = np.asarray(v, dtype=np.int64)
    return out


def official_negatives_for(row: pd.Series, dataset: str, ns: dict[tuple[int, int, int], np.ndarray]) -> np.ndarray | None:
    s, d, r, t = int(row.src), int(row.dst), int(row.relation), int(row.timestamp)
    if dataset.startswith("tgbl"):
        arr = ns.get((s, d, t))
    else:
        arr = ns.get((t, s, r))
    if arr is None:
        return None
    return np.asarray(arr[arr != d], dtype=np.int64)


def sampled_tkg_time_filtered_negatives(
    row: pd.Series,
    conflict_sets: dict[tuple[int, int, int], np.ndarray],
    candidate_tails: np.ndarray,
    width: int,
    seed: int = SEED,
) -> np.ndarray | None:
    key = (int(row.timestamp), int(row.src), int(row.relation))
    if key not in conflict_sets:
        return None
    conflict = set(int(x) for x in np.asarray(conflict_sets[key], dtype=np.int64))
    conflict.add(int(row.dst))
    rng = np.random.default_rng(seed + abs(hash(str(row.edge_id))) % 1_000_000)
    out: list[int] = []
    attempts = 0
    while len(out) < width and attempts < width * 500:
        attempts += 1
        cand = int(candidate_tails[rng.integers(0, len(candidate_tails))])
        if cand in conflict:
            continue
        out.append(cand)
    if len(out) < max(5, min(width, 10)):
        for cand in candidate_tails:
            cand = int(cand)
            if cand not in conflict:
                out.append(cand)
            if len(out) >= width:
                break
    return np.asarray(out[:width], dtype=np.int64)


def generated_negatives(row: pd.Series, ctx: dict[str, Any], width: int, hard_frac: float = 0.5) -> np.ndarray:
    rng = random.Random(SEED + hash(str(row.edge_id)) % 1000000)
    out: list[int] = []
    positives = ctx["pair_set"]
    hard_n = int(width * hard_frac)
    for pool_idx, pool in enumerate([ctx["popular"], ctx["node_list"]]):
        target = hard_n if pool_idx == 0 else width
        tries = 0
        while len(out) < target and tries < width * 300:
            tries += 1
            d = int(rng.choice(pool))
            if d == int(row.dst) or (int(row.src), d) in positives:
                continue
            out.append(d)
    return np.asarray(out[:width], dtype=np.int64)


def rank_metrics(pos: float, neg: np.ndarray) -> tuple[float, float, float, float]:
    rank = 1.0 + float((neg > pos).sum()) + 0.5 * float((neg == pos).sum())
    return 1.0 / rank, float(rank <= 1), float(rank <= 10), rank


def bootstrap_ci(values: Iterable[float], seed: int = SEED, reps: int = 500) -> tuple[float, float]:
    arr = np.asarray(list(values), dtype=float)
    if len(arr) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(reps, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def ks_stat(a: pd.Series | np.ndarray, b: pd.Series | np.ndarray) -> float:
    va = np.sort(pd.Series(a).dropna().astype(float).to_numpy())
    vb = np.sort(pd.Series(b).dropna().astype(float).to_numpy())
    if len(va) == 0 or len(vb) == 0:
        return float("nan")
    grid = np.unique(np.concatenate([va, vb]))
    return float(np.max(np.abs(np.searchsorted(va, grid, side="right") / len(va) - np.searchsorted(vb, grid, side="right") / len(vb))))


def js_divergence(a: pd.Series, b: pd.Series) -> float:
    ca = a.fillna("__NA__").astype(str).value_counts(normalize=True)
    cb = b.fillna("__NA__").astype(str).value_counts(normalize=True)
    keys = ca.index.union(cb.index)
    p = ca.reindex(keys, fill_value=0.0).to_numpy(dtype=float)
    q = cb.reindex(keys, fill_value=0.0).to_numpy(dtype=float)
    m = 0.5 * (p + q)
    eps = 1e-12
    kl_pm = np.sum(np.where(p > 0, p * np.log((p + eps) / (m + eps)), 0.0))
    kl_qm = np.sum(np.where(q > 0, q * np.log((q + eps) / (m + eps)), 0.0))
    return float(0.5 * (kl_pm + kl_qm))


def read_certificates(base: Path, dataset: str, max_rows: int | None = None) -> list[dict[str, Any]]:
    p = dataset_dir(base, dataset) / "certificates.jsonl.gz"
    rows: list[dict[str, Any]] = []
    if not p.exists():
        return rows
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if max_rows is not None and len(rows) >= max_rows:
                break
    return rows


def relation_frequency(train: pd.DataFrame) -> dict[int, int]:
    return Counter(train.relation.astype(int).to_numpy())


def log1p_array(values: Iterable[Any]) -> np.ndarray:
    return np.log1p(pd.Series(values).fillna(0).astype(float).to_numpy())


def safe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def ogb_collab_negative_edges(data_root: Path) -> np.ndarray:
    p = data_root / "ogbl_collab" / "split" / "time" / "test.pt"
    payload = torch.load(p, map_location="cpu", weights_only=False)
    return np.asarray(payload["edge_neg"], dtype=np.int64)


def score_pairs_heuristic(model_name: str, pairs: np.ndarray, ctx: dict[str, Any]) -> np.ndarray:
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
                    score += 1.0 / math.log(deg)
            out[i] = score
    else:
        raise ValueError(model_name)
    return out
