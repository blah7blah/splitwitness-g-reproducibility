#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import json
import math
import pickle
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from paper_common import (
    BASE,
    DATA_ROOT,
    load_edges,
    load_scores,
    load_tgb_negatives,
    ogb_collab_negative_edges,
    sampled_tkg_time_filtered_negatives,
    set_seed,
    write_csv,
    write_json,
)


SEED = 20260518
DATASETS = ["ogbl-collab", "tgbl-wiki-v2", "tgbl-review-v2", "tkgl-smallpedia", "tkgl-polecat"]
FEATURES = [
    "src_degree_log",
    "dst_degree_log",
    "duplicate",
    "recurrence",
    "inverse",
    "composition",
    "popularity",
    "relation_frequency_log",
    "temporal_recency",
    "negative_collision",
]
CORE_FEATURES = [c for c in FEATURES if c != "negative_collision"]
FEATURE_SETS = {
    "degree_only": ["src_degree_log", "dst_degree_log", "popularity"],
    "recurrence_only": ["duplicate", "recurrence", "temporal_recency"],
    "inverse_composition": ["inverse", "composition", "relation_frequency_log"],
    "negative_validity": ["negative_collision"],
    "all_witness": CORE_FEATURES,
    "all_witness_with_validity": FEATURES,
}
MATCH_FEATURE_SETS = {
    "official": [],
    "random": [],
    "degree_only": FEATURE_SETS["degree_only"],
    "recurrence_only": FEATURE_SETS["recurrence_only"],
    "popularity_only": ["popularity", "dst_degree_log"],
    "joint_witness": CORE_FEATURES,
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_witness_types(value: Any) -> set[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return set()
    if isinstance(value, list):
        return {str(x) for x in value}
    text = str(value)
    if not text or text == "nan":
        return set()
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return {str(x) for x in parsed}
    except Exception:
        pass
    return {x.strip() for x in text.split(",") if x.strip()}


def dataset_artifact_dir(base: Path, dataset: str) -> Path:
    core = base / "run_revised_core" / "artifacts" / dataset
    if core.exists():
        return core
    pole = base / "run_revised_polecat" / "artifacts" / dataset
    if pole.exists():
        return pole
    raise FileNotFoundError(dataset)


@dataclass
class Context:
    train_pair: set[tuple[int, int]]
    train_triple: set[tuple[int, int, int]]
    known_pair: set[tuple[int, int]]
    known_triple: set[tuple[int, int, int]]
    src_deg: Counter
    dst_deg: Counter
    rel_freq: Counter
    pair_count: Counter
    triple_count: Counter
    last_pair_time: dict[tuple[int, int], float]
    out_adj: dict[int, set[int]]
    in_adj: dict[int, set[int]]
    nodes: np.ndarray
    dst_nodes: np.ndarray
    max_src_deg: float
    max_dst_deg: float


def build_context(edges: dict[str, pd.DataFrame]) -> Context:
    train = edges["train"]
    train_pair = set(zip(train.src.astype(int), train.dst.astype(int)))
    train_triple = set(zip(train.src.astype(int), train.relation.astype(int), train.dst.astype(int)))
    all_pos = pd.concat([edges["train"], edges["valid"], edges["test"]], ignore_index=True)
    known_pair = set(zip(all_pos.src.astype(int), all_pos.dst.astype(int)))
    known_triple = set(zip(all_pos.src.astype(int), all_pos.relation.astype(int), all_pos.dst.astype(int)))
    src_deg = Counter(train.src.astype(int).to_numpy())
    dst_deg = Counter(train.dst.astype(int).to_numpy())
    rel_freq = Counter(train.relation.astype(int).to_numpy())
    pair_count = Counter(zip(train.src.astype(int), train.dst.astype(int)))
    triple_count = Counter(zip(train.src.astype(int), train.relation.astype(int), train.dst.astype(int)))
    last_pair_time: dict[tuple[int, int], float] = {}
    for s, d, t in train[["src", "dst", "timestamp"]].astype(int).itertuples(index=False, name=None):
        last_pair_time[(int(s), int(d))] = float(t)
    out_adj: dict[int, set[int]] = defaultdict(set)
    in_adj: dict[int, set[int]] = defaultdict(set)
    for s, d in train[["src", "dst"]].astype(int).itertuples(index=False, name=None):
        if len(out_adj[int(s)]) < 2500:
            out_adj[int(s)].add(int(d))
        if len(in_adj[int(d)]) < 2500:
            in_adj[int(d)].add(int(s))
    nodes = np.array(sorted(set(all_pos.src.astype(int)).union(set(all_pos.dst.astype(int)))), dtype=np.int64)
    dst_nodes = np.array(sorted(set(all_pos.dst.astype(int))), dtype=np.int64)
    return Context(
        train_pair=train_pair,
        train_triple=train_triple,
        known_pair=known_pair,
        known_triple=known_triple,
        src_deg=src_deg,
        dst_deg=dst_deg,
        rel_freq=rel_freq,
        pair_count=pair_count,
        triple_count=triple_count,
        last_pair_time=last_pair_time,
        out_adj=out_adj,
        in_adj=in_adj,
        nodes=nodes,
        dst_nodes=dst_nodes,
        max_src_deg=float(max(src_deg.values()) if src_deg else 1),
        max_dst_deg=float(max(dst_deg.values()) if dst_deg else 1),
    )


def witness_family_vector(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in scores.itertuples(index=False):
        wt = parse_witness_types(getattr(row, "witness_types", None))
        strongest = str(getattr(row, "strongest_witness_type", "") or "")
        all_types = wt | ({strongest} if strongest and strongest != "nan" else set())
        rows.append(
            {
                "edge_id": str(row.edge_id),
                "duplicate_w": float(any("duplicate" in x for x in all_types)),
                "recurrence_w": float(any("recurrence" in x for x in all_types)),
                "inverse_w": float(any("inverse" in x or "reverse" in x for x in all_types)),
                "composition_w": float(any("composition" in x for x in all_types)),
                "popularity_w": float(any("popularity" in x or "degree" in x for x in all_types)),
                "negative_w": float(bool(str(getattr(row, "negative_issue", "") or "").strip())),
            }
        )
    return pd.DataFrame(rows)


def positive_features(test: pd.DataFrame, scores: pd.DataFrame, ctx: Context) -> pd.DataFrame:
    keep = [
        "edge_id",
        "witness_strength",
        "witness_types",
        "strongest_witness_type",
        "negative_issue",
        "src_train_degree",
        "dst_train_degree",
        "temporal_gap",
    ]
    keep = [c for c in keep if c in scores.columns]
    df = test.merge(scores[keep], on="edge_id", how="left")
    fam = witness_family_vector(scores[keep + ["src", "dst", "relation", "timestamp"] if all(c in scores.columns for c in ["src", "dst", "relation", "timestamp"]) else keep].copy())
    fam = fam.drop_duplicates("edge_id")
    df = df.merge(fam, on="edge_id", how="left")
    for c in ["duplicate_w", "recurrence_w", "inverse_w", "composition_w", "popularity_w", "negative_w"]:
        df[c] = df[c].fillna(0.0)
    src_deg = df.get("src_train_degree", pd.Series([np.nan] * len(df))).fillna(df.src.map(lambda x: ctx.src_deg.get(int(x), 0)))
    dst_deg = df.get("dst_train_degree", pd.Series([np.nan] * len(df))).fillna(df.dst.map(lambda x: ctx.dst_deg.get(int(x), 0)))
    rel_freq = df.relation.map(lambda x: ctx.rel_freq.get(int(x), 0))
    temporal_gap = df.get("temporal_gap", pd.Series([np.nan] * len(df))).fillna(-1)
    out = pd.DataFrame(
        {
            "edge_id": df.edge_id.astype(str),
            "src": df.src.astype(int),
            "relation": df.relation.astype(int),
            "dst": df.dst.astype(int),
            "timestamp": df.timestamp.astype(float),
            "src_degree_log": np.log1p(src_deg.astype(float)),
            "dst_degree_log": np.log1p(dst_deg.astype(float)),
            "duplicate": df["duplicate_w"].astype(float),
            "recurrence": np.maximum(df["duplicate_w"].astype(float), df["recurrence_w"].astype(float)),
            "inverse": df["inverse_w"].astype(float),
            "composition": df["composition_w"].astype(float),
            "popularity": np.log1p(dst_deg.astype(float)) / max(1.0, math.log1p(ctx.max_dst_deg)),
            "relation_frequency_log": np.log1p(rel_freq.astype(float)),
            "temporal_recency": np.where(temporal_gap.astype(float) >= 0, 1.0 / np.log2(2.0 + temporal_gap.astype(float)), 0.0),
            # Negative validity is a property of negative candidates. Setting it
            # on held-out positives would trivially reveal the label.
            "negative_collision": 0.0,
            "label": 1,
        }
    )
    return out


def candidate_features(src: int, relation: int, dsts: np.ndarray, timestamp: float, ctx: Context, compute_composition: bool) -> np.ndarray:
    src_log = math.log1p(ctx.src_deg.get(src, 0))
    rel_log = math.log1p(ctx.rel_freq.get(relation, 0))
    out = np.zeros((len(dsts), len(FEATURES)), dtype=np.float32)
    left = ctx.out_adj.get(src, set()) if compute_composition else set()
    for i, d0 in enumerate(dsts):
        d = int(d0)
        pair = (src, d)
        triple = (src, relation, d)
        rev_pair = (d, src)
        last = ctx.last_pair_time.get(pair)
        dst_deg = ctx.dst_deg.get(d, 0)
        duplicate = float(pair in ctx.train_pair or triple in ctx.train_triple)
        recurrence = float(ctx.pair_count.get(pair, 0) > 0 or ctx.triple_count.get(triple, 0) > 0)
        inverse = float(rev_pair in ctx.train_pair or (d, relation, src) in ctx.train_triple)
        composition = 0.0
        if compute_composition and left:
            composition = float(bool(left & ctx.in_adj.get(d, set())))
        recency = 0.0 if last is None else 1.0 / math.log2(2.0 + max(0.0, float(timestamp) - float(last)))
        collision = float(pair in ctx.known_pair or triple in ctx.known_triple)
        out[i, :] = [
            src_log,
            math.log1p(dst_deg),
            duplicate,
            recurrence,
            inverse,
            composition,
            math.log1p(dst_deg) / max(1.0, math.log1p(ctx.max_dst_deg)),
            rel_log,
            recency,
            collision,
        ]
    return out


def features_to_frame(base: pd.DataFrame, x: np.ndarray, label: int, mode: str, match_family: str, distances: np.ndarray | None = None) -> pd.DataFrame:
    out = base[["edge_id", "src", "relation", "dst", "timestamp"]].copy()
    for i, c in enumerate(FEATURES):
        out[c] = x[:, i]
    out["label"] = label
    out["eval_set"] = mode
    out["match_family"] = match_family
    out["match_distance"] = distances if distances is not None else np.nan
    return out


def official_negatives_for(row: Any, dataset: str, ns: dict[tuple[int, int, int], np.ndarray]) -> np.ndarray | None:
    s, d, r, t = int(row.src), int(row.dst), int(row.relation), int(row.timestamp)
    if dataset.startswith("tgbl"):
        arr = ns.get((s, d, t))
        if arr is None:
            return None
        return np.asarray(arr[arr != d], dtype=np.int64)
    key = (t, s, r)
    if key not in ns:
        return None
    return np.asarray(ns[key], dtype=np.int64)


def generated_random_tail(row: Any, ctx: Context, rng: np.random.Generator) -> int:
    src = int(row.src)
    rel = int(row.relation)
    true_dst = int(row.dst)
    pool = ctx.dst_nodes if len(ctx.dst_nodes) else ctx.nodes
    for _ in range(1000):
        d = int(pool[rng.integers(0, len(pool))])
        if d != true_dst and (src, d) not in ctx.known_pair and (src, rel, d) not in ctx.known_triple:
            return d
    return int(pool[rng.integers(0, len(pool))])


def tkg_candidate_tails(row: Any, ns: dict[tuple[int, int, int], np.ndarray], ctx: Context, width: int, seed: int) -> np.ndarray:
    tails = sampled_tkg_time_filtered_negatives(pd.Series({"timestamp": row.timestamp, "src": row.src, "relation": row.relation, "dst": row.dst, "edge_id": row.edge_id}), ns, ctx.dst_nodes, width, seed)
    if tails is None or len(tails) == 0:
        rng = np.random.default_rng(seed + abs(hash(str(row.edge_id))) % 1_000_000)
        return np.array([generated_random_tail(row, ctx, rng)], dtype=np.int64)
    return np.asarray(tails, dtype=np.int64)


def select_row_negative(
    row: Any,
    pos_x: np.ndarray,
    dataset: str,
    ctx: Context,
    ns: dict[tuple[int, int, int], np.ndarray],
    mode: str,
    match_features: list[str],
    scaler: StandardScaler,
    rng: np.random.Generator,
    candidate_width: int,
) -> tuple[int, np.ndarray, float]:
    if mode == "random":
        d = generated_random_tail(row, ctx, rng)
        x = candidate_features(int(row.src), int(row.relation), np.array([d], dtype=np.int64), float(row.timestamp), ctx, compute_composition=False)[0]
        return d, x, float("nan")
    if dataset.startswith("tkgl"):
        cand = tkg_candidate_tails(row, ns, ctx, candidate_width, SEED)
    else:
        cand = official_negatives_for(row, dataset, ns)
        if cand is None or len(cand) == 0:
            cand = np.array([generated_random_tail(row, ctx, rng)], dtype=np.int64)
    if mode == "official":
        d = int(cand[0])
        x = candidate_features(int(row.src), int(row.relation), np.array([d], dtype=np.int64), float(row.timestamp), ctx, compute_composition=False)[0]
        return d, x, float("nan")
    if len(cand) > candidate_width:
        cand = cand[:candidate_width]
    cand_x = candidate_features(int(row.src), int(row.relation), cand, float(row.timestamp), ctx, compute_composition=False)
    valid = cand_x[:, FEATURES.index("negative_collision")] == 0
    if valid.any():
        cand = cand[valid]
        cand_x = cand_x[valid]
    else:
        d = generated_random_tail(row, ctx, rng)
        x = candidate_features(int(row.src), int(row.relation), np.array([d], dtype=np.int64), float(row.timestamp), ctx, compute_composition=False)[0]
        return d, x, float("nan")
    cols = [FEATURES.index(c) for c in match_features]
    if not cols:
        j = int(rng.integers(0, len(cand)))
        return int(cand[j]), cand_x[j], float("nan")
    px = scaler.transform(pos_x.reshape(1, -1))[:, cols]
    cx = scaler.transform(cand_x)[:, cols]
    dist = np.linalg.norm(cx - px, axis=1)
    j = int(np.argmin(dist))
    return int(cand[j]), cand_x[j], float(dist[j])


def select_ogb_negatives(
    pos: pd.DataFrame,
    pos_x: np.ndarray,
    ctx: Context,
    data_root: Path,
    mode: str,
    match_features: list[str],
    scaler: StandardScaler,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    neg_edges = ogb_collab_negative_edges(data_root)
    # Official OGB negatives are global source-destination pairs. We preserve their source and destination.
    neg_base = pd.DataFrame(
        {
            "edge_id": [f"ogbl-collab:neg:{i}" for i in range(len(neg_edges))],
            "src": neg_edges[:, 0].astype(np.int64),
            "relation": -1,
            "dst": neg_edges[:, 1].astype(np.int64),
            "timestamp": float(pos.timestamp.iloc[0]) if len(pos) else 2019.0,
        }
    )
    neg_x_all = np.vstack(
        [
            candidate_features(int(r.src), int(r.relation), np.array([int(r.dst)], dtype=np.int64), float(r.timestamp), ctx, compute_composition=True)[0]
            for r in neg_base.itertuples(index=False)
        ]
    ).astype(np.float32)
    if mode == "official":
        idx = np.arange(len(pos)) % len(neg_base)
        dist = np.full(len(pos), np.nan)
    elif mode == "random":
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, len(neg_base), size=len(pos))
        dist = np.full(len(pos), np.nan)
    else:
        cols = [FEATURES.index(c) for c in match_features]
        valid = neg_x_all[:, FEATURES.index("negative_collision")] == 0
        fit_x = neg_x_all[valid] if valid.any() else neg_x_all
        fit_idx = np.flatnonzero(valid) if valid.any() else np.arange(len(neg_x_all))
        nn = NearestNeighbors(n_neighbors=1, algorithm="auto", n_jobs=-1)
        nn.fit(scaler.transform(fit_x)[:, cols])
        dist2, idx2 = nn.kneighbors(scaler.transform(pos_x)[:, cols], return_distance=True)
        idx = fit_idx[idx2[:, 0]]
        dist = dist2[:, 0]
    picked = neg_base.iloc[idx].reset_index(drop=True)
    return picked, neg_x_all[idx], dist


def build_matched_sets(base: Path, data_root: Path, dataset: str, candidate_width: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    edges = load_edges(base, dataset)
    scores = load_scores(base, dataset)
    ctx = build_context(edges)
    test = edges["test"].drop_duplicates("edge_id", keep="first").reset_index(drop=True)
    pos = positive_features(test, scores, ctx).reset_index(drop=True)
    pos_x = pos[FEATURES].to_numpy(dtype=np.float32)
    scaler = StandardScaler().fit(pos_x)
    ns = load_tgb_negatives(data_root, dataset)
    rng = np.random.default_rng(SEED)
    all_frames = [features_to_frame(pos, pos_x, 1, "positive", "positive")]
    match_rows = []
    for mode, mfeatures in MATCH_FEATURE_SETS.items():
        eval_name = "witness_balanced" if mode == "joint_witness" else ("degree_balanced" if mode == "degree_only" else mode)
        log(f"{dataset}: constructing {eval_name}")
        if dataset == "ogbl-collab":
            neg_base, neg_x, dist = select_ogb_negatives(pos, pos_x, ctx, data_root, "witness" if mode == "joint_witness" else mode, mfeatures, scaler)
            neg_frame = features_to_frame(neg_base, neg_x, 0, eval_name, mode, dist)
        else:
            neg_rows = []
            neg_x = np.zeros_like(pos_x)
            dist = np.full(len(pos), np.nan, dtype=np.float32)
            for i, row in enumerate(pos.itertuples(index=False)):
                d, x, dd = select_row_negative(row, pos_x[i], dataset, ctx, ns, "witness" if mode == "joint_witness" else mode, mfeatures, scaler, rng, candidate_width)
                neg_rows.append(
                    {
                        "edge_id": f"{row.edge_id}:neg:{eval_name}",
                        "src": int(row.src),
                        "relation": int(row.relation),
                        "dst": int(d),
                        "timestamp": float(row.timestamp),
                    }
                )
                neg_x[i] = x
                dist[i] = dd if not math.isnan(dd) else np.nan
                if (i + 1) % 100000 == 0:
                    log(f"{dataset}: {eval_name} matched {i+1}/{len(pos)}")
            neg_base = pd.DataFrame(neg_rows)
            neg_frame = features_to_frame(neg_base, neg_x, 0, eval_name, mode, dist)
        all_frames.append(neg_frame)
        match_rows.append(
            {
                "Dataset": dataset,
                "Eval set": eval_name,
                "Match family": mode,
                "Positive edges": len(pos),
                "Matched negatives": len(neg_frame),
                "Coverage %": 100.0 * len(neg_frame) / max(1, len(pos)),
                "Mean match distance": float(np.nanmean(dist)) if np.isfinite(dist).any() else np.nan,
                "Median match distance": float(np.nanmedian(dist)) if np.isfinite(dist).any() else np.nan,
                "P90 match distance": float(np.nanquantile(dist, 0.9)) if np.isfinite(dist).any() else np.nan,
            }
        )
    return pd.concat(all_frames, ignore_index=True), pd.DataFrame(match_rows)


def smd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    den = np.sqrt(0.5 * (np.var(a, axis=0) + np.var(b, axis=0)))
    den = np.where(den == 0, 1.0, den)
    return np.abs(np.mean(a, axis=0) - np.mean(b, axis=0)) / den


def classifier_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pos = df[df.label == 1].copy()
    for eval_set, neg in df[df.label == 0].groupby("eval_set"):
        data = pd.concat([pos, neg], ignore_index=True)
        y = data.label.to_numpy(dtype=int)
        for feature_set, cols in FEATURE_SETS.items():
            x = data[cols].to_numpy(dtype=np.float32)
            x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=SEED, stratify=y)
            clf = LogisticRegression(max_iter=300, class_weight="balanced", solver="lbfgs", n_jobs=1)
            clf.fit(x_train, y_train)
            prob = clf.predict_proba(x_test)[:, 1]
            pred = (prob >= 0.5).astype(int)
            rows.append(
                {
                    "Dataset": str(data.edge_id.iloc[0]).split(":")[0] if len(data) else "",
                    "Eval set": eval_set,
                    "Feature set": feature_set,
                    "Classifier": "logistic_regression",
                    "Examples": len(data),
                    "ROC-AUC": roc_auc_score(y_test, prob),
                    "PR-AUC": average_precision_score(y_test, prob),
                    "Balanced accuracy": balanced_accuracy_score(y_test, pred),
                }
            )
    return pd.DataFrame(rows)


def balance_diagnostics(df: pd.DataFrame, match_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pos = df[df.label == 1]
    px = pos[CORE_FEATURES].to_numpy(dtype=np.float32)
    for eval_set, neg in df[df.label == 0].groupby("eval_set"):
        nx = neg[CORE_FEATURES].to_numpy(dtype=np.float32)
        vals = smd(px, nx)
        rel_js = js_divergence(pos["relation"], neg["relation"])
        time_ks = float(ks_2samp(pos["timestamp"].astype(float), neg["timestamp"].astype(float)).statistic)
        src_ks = float(ks_2samp(pos["src_degree_log"].astype(float), neg["src_degree_log"].astype(float)).statistic)
        dst_ks = float(ks_2samp(pos["dst_degree_log"].astype(float), neg["dst_degree_log"].astype(float)).statistic)
        # A simple separability score: logistic core-witness AUC from the full matched set.
        cdf = classifier_metrics(pd.concat([pos, neg], ignore_index=True))
        auc = float(cdf[cdf["Feature set"].eq("all_witness")]["ROC-AUC"].iloc[0])
        mrow = match_summary[match_summary["Eval set"].eq(eval_set)]
        rows.append(
            {
                "Dataset": str(pos.edge_id.iloc[0]).split(":")[0] if len(pos) else "",
                "Eval set": eval_set,
                "Coverage %": float(mrow["Coverage %"].iloc[0]) if len(mrow) else 100.0,
                "Max SMD": float(vals.max()),
                "Mean SMD": float(vals.mean()),
                "Witness-only AUC": auc,
                "Relation JS": rel_js,
                "Timestamp KS": time_ks,
                "Src-degree KS": src_ks,
                "Dst-degree KS": dst_ks,
            }
        )
    return pd.DataFrame(rows)


def js_divergence(a: pd.Series, b: pd.Series) -> float:
    ca = a.astype(str).value_counts(normalize=True)
    cb = b.astype(str).value_counts(normalize=True)
    keys = ca.index.union(cb.index)
    p = ca.reindex(keys, fill_value=0).to_numpy(dtype=float)
    q = cb.reindex(keys, fill_value=0).to_numpy(dtype=float)
    m = 0.5 * (p + q)
    eps = 1e-12
    return float(0.5 * np.sum(np.where(p > 0, p * np.log((p + eps) / (m + eps)), 0)) + 0.5 * np.sum(np.where(q > 0, q * np.log((q + eps) / (m + eps)), 0)))


def pairwise_score_rows(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pos = df[df.label == 1].reset_index(drop=True)
    for eval_set, neg in df[df.label == 0].groupby("eval_set"):
        neg = neg.reset_index(drop=True)
        n = min(len(pos), len(neg))
        p = pos.iloc[:n]
        q = neg.iloc[:n]
        models = {
            "EdgeBank": ("duplicate",),
            "DegreePop": ("dst_degree_log",),
            "CommonNeighborsProxy": ("composition",),
            "InverseProxy": ("inverse",),
            "AllWitnessLinear": tuple(CORE_FEATURES),
        }
        for model, cols in models.items():
            ps = p[list(cols)].sum(axis=1).to_numpy(dtype=float)
            ns = q[list(cols)].sum(axis=1).to_numpy(dtype=float)
            pair_acc = float(((ps > ns) + 0.5 * (ps == ns)).mean())
            mrr = float(np.where(ps > ns, 1.0, np.where(ps == ns, 2.0 / 3.0, 0.5)).mean())
            rows.append(
                {
                    "Dataset": str(p.edge_id.iloc[0]).split(":")[0] if len(p) else "",
                    "Model": model,
                    "Eval set": eval_set,
                    "Pairwise accuracy": pair_acc,
                    "Pairwise MRR": mrr,
                    "Eval edges": n,
                }
            )
    out = pd.DataFrame(rows)
    official = out[out["Eval set"].eq("official")][["Dataset", "Model", "Pairwise accuracy", "Pairwise MRR"]].rename(
        columns={"Pairwise accuracy": "Official pairwise accuracy", "Pairwise MRR": "Official pairwise MRR"}
    )
    out = out.merge(official, on=["Dataset", "Model"], how="left")
    out["SRI accuracy"] = out["Official pairwise accuracy"] - out["Pairwise accuracy"]
    out["SRI MRR"] = out["Official pairwise MRR"] - out["Pairwise MRR"]
    return out


def matching_sensitivity(match_summary: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for eval_set, neg in df[(df.label == 0) & df.eval_set.eq("witness_balanced")].groupby("eval_set"):
        dist = neg["match_distance"].dropna().to_numpy(dtype=float)
        if len(dist) == 0:
            continue
        for q in [0.5, 0.75, 0.9, 0.95, 1.0]:
            cal = float(np.quantile(dist, q))
            rows.append(
                {
                    "Dataset": str(neg.edge_id.iloc[0]).split(":")[0] if len(neg) else "",
                    "Constraint": f"distance_caliper_q{q:.2f}",
                    "Caliper": cal,
                    "Coverage %": float((dist <= cal).mean() * 100.0),
                    "Median distance": float(np.median(dist)),
                    "P90 distance": float(np.quantile(dist, 0.9)),
                }
            )
    return pd.DataFrame(rows)


def channel_ablation(balance: pd.DataFrame, sri: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, b in balance.iterrows():
        eval_set = b["Eval set"]
        if eval_set not in {"random", "degree_balanced", "recurrence_only", "popularity_only", "witness_balanced"}:
            continue
        s = sri[(sri["Eval set"].eq(eval_set)) & (sri["Model"].eq("AllWitnessLinear"))]
        rows.append(
            {
                "Dataset": b["Dataset"],
                "Balancing": eval_set,
                "Max SMD": b["Max SMD"],
                "Mean SMD": b["Mean SMD"],
                "Witness-only AUC": b["Witness-only AUC"],
                "AllWitness SRI accuracy": float(s["SRI accuracy"].iloc[0]) if len(s) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def run_dataset(base: Path, data_root: Path, out: Path, dataset: str, candidate_width: int) -> None:
    log(f"{dataset}: loading/building matched sets")
    df, match = build_matched_sets(base, data_root, dataset, candidate_width)
    df["dataset"] = dataset
    for frame in [match]:
        frame["Dataset"] = dataset
    out_ds = out / dataset
    out_ds.mkdir(parents=True, exist_ok=True)
    write_csv(out_ds / "witness_matched_edges.parquet.csv.gz", df)
    write_csv(out_ds / "matching_summary.csv", match)
    log(f"{dataset}: classifier metrics")
    clf = classifier_metrics(df)
    clf["Dataset"] = dataset
    write_csv(out_ds / "shortcut_separability.csv", clf)
    log(f"{dataset}: balance diagnostics")
    bal = balance_diagnostics(df, match)
    bal["Dataset"] = dataset
    write_csv(out_ds / "balance_diagnostics.csv", bal)
    log(f"{dataset}: pairwise SRI")
    sri = pairwise_score_rows(df)
    sri["Dataset"] = dataset
    write_csv(out_ds / "model_sri_pairwise.csv", sri)
    sens = matching_sensitivity(match, df)
    sens["Dataset"] = dataset
    write_csv(out_ds / "matching_sensitivity.csv", sens)
    abl = channel_ablation(bal, sri)
    abl["Dataset"] = dataset
    write_csv(out_ds / "channel_ablation.csv", abl)


def collect(out: Path, datasets: list[str]) -> None:
    frames: dict[str, list[pd.DataFrame]] = defaultdict(list)
    for dataset in datasets:
        ds = out / dataset
        for name in [
            "matching_summary",
            "shortcut_separability",
            "balance_diagnostics",
            "model_sri_pairwise",
            "matching_sensitivity",
            "channel_ablation",
        ]:
            p = ds / f"{name}.csv"
            if p.exists():
                frames[name].append(pd.read_csv(p))
    for name, parts in frames.items():
        if parts:
            write_csv(out / f"{name}_all.csv", pd.concat(parts, ignore_index=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out", type=Path, default=BASE / "paper_experiments" / "witness_balanced_full")
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--candidate-width", type=int, default=128)
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    set_seed(SEED)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "manifest.json", {"datasets": args.datasets, "candidate_width": args.candidate_width, "seed": SEED, "full_test_positives": True, "note": "One-to-one witness-balanced matching uses every canonical test positive edge."})
    if not args.collect_only:
        for dataset in args.datasets:
            run_dataset(args.base, args.data_root, args.out, dataset, args.candidate_width)
    collect(args.out, args.datasets)


if __name__ == "__main__":
    main()
