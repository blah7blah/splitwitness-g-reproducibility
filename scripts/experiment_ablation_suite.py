#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import os
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "paper_experiments" / "ablation_suite"
FINAL = BASE / "final_results_cikm_research"
WB_DIR = BASE / "paper_experiments" / "witness_balanced_full_corrected"
LEARNED_DIR = BASE / "paper_experiments" / "learned_witness_balanced_final"
SEED = 20260518

DATASETS = ["ogbl-collab", "tgbl-wiki-v2", "tgbl-review-v2", "tkgl-smallpedia", "tkgl-polecat"]
CORE_FEATURES = [
    "src_degree_log",
    "dst_degree_log",
    "duplicate",
    "recurrence",
    "inverse",
    "composition",
    "popularity",
    "relation_frequency_log",
    "temporal_recency",
]
DROP_FAMILIES = {
    "drop_degree": ["src_degree_log", "dst_degree_log"],
    "drop_duplicate": ["duplicate"],
    "drop_inverse": ["inverse"],
    "drop_composition": ["composition"],
    "drop_recurrence": ["recurrence"],
    "drop_popularity": ["popularity"],
    "drop_temporal_recency": ["temporal_recency"],
}
FEATURE_FAMILIES = {
    "degree": ["src_degree_log", "dst_degree_log"],
    "duplicate": ["duplicate"],
    "inverse": ["inverse"],
    "composition": ["composition"],
    "recurrence": ["recurrence"],
    "popularity": ["popularity"],
    "relation_frequency": ["relation_frequency_log"],
    "temporal_recency": ["temporal_recency"],
    "all_witness": CORE_FEATURES,
}
CALIPERS = [0.05, 0.10, 0.25, 0.50, 1.00]
THRESHOLDS = [0.10, 0.25, 0.50, 0.75]
REPRESENTATIVE_MODELS = {
    "ogbl-collab": "DotEmbedding",
    "tgbl-wiki-v2": "TGNMemoryMLP",
    "tgbl-review-v2": "TGNMemoryMLP",
    "tkgl-smallpedia": "RotatE",
    "tkgl-polecat": "RotatE",
}
MAX_WORKERS = int(os.environ.get("SWG_ABLATION_WORKERS", min(8, os.cpu_count() or 1, len(DATASETS))))
MAX_FIT_ROWS = int(os.environ.get("SWG_ABLATION_MAX_FIT", "10000000"))


def log(msg: str) -> None:
    print(msg, flush=True)


def write_csv(df: pd.DataFrame, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    df.to_csv(path, index=False)
    return path


def artifact_dir(dataset: str) -> Path:
    p = BASE / "run_revised_core" / "artifacts" / dataset
    if p.exists():
        return p
    p = BASE / "run_revised_polecat" / "artifacts" / dataset
    if p.exists():
        return p
    raise FileNotFoundError(dataset)


def load_matched(dataset: str) -> pd.DataFrame:
    path = WB_DIR / dataset / "witness_matched_edges.parquet.csv.gz"
    usecols = [
        "edge_id",
        "src",
        "relation",
        "dst",
        "timestamp",
        *CORE_FEATURES,
        "label",
        "eval_set",
        "match_distance",
    ]
    df = pd.read_csv(path, usecols=usecols)
    df["dataset"] = dataset
    return df


def stable_hash01(values: pd.Series) -> np.ndarray:
    out = np.empty(len(values), dtype=np.float32)
    for i, value in enumerate(values.astype(str)):
        h = hashlib.md5(value.encode("utf-8")).hexdigest()
        out[i] = (int(h[:8], 16) % 100) / 99.0
    return out


def eval_frame(df: pd.DataFrame, eval_set: str) -> pd.DataFrame:
    pos = df[df["label"].eq(1)].copy()
    neg = df[(df["label"].eq(0)) & (df["eval_set"].eq(eval_set))].copy()
    n = min(len(pos), len(neg))
    pos = pos.iloc[:n].reset_index(drop=True)
    neg = neg.iloc[:n].reset_index(drop=True)
    return pd.concat([pos, neg], ignore_index=True)


def fit_indices(y: np.ndarray, max_fit: int | None = None) -> np.ndarray:
    if max_fit is None:
        max_fit = MAX_FIT_ROWS
    rng = np.random.default_rng(SEED)
    if len(y) <= max_fit:
        return np.arange(len(y))
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    half = max_fit // 2
    p = rng.choice(pos, size=min(half, len(pos)), replace=False)
    n = rng.choice(neg, size=min(max_fit - len(p), len(neg)), replace=False)
    return rng.permutation(np.concatenate([p, n]))


def logistic_auc(frame: pd.DataFrame, features: list[str]) -> float:
    y = frame["label"].to_numpy(dtype=int)
    if len(np.unique(y)) < 2:
        return float("nan")
    x = frame[features].fillna(0.0).to_numpy(dtype=np.float32)
    idx = fit_indices(y)
    x_fit = x[idx]
    y_fit = y[idx]
    if len(np.unique(y_fit)) < 2:
        return float("nan")
    scaler = StandardScaler()
    x_fit = scaler.fit_transform(x_fit)
    x_all = scaler.transform(x)
    clf = LogisticRegression(max_iter=300, class_weight="balanced", solver="lbfgs")
    clf.fit(x_fit, y_fit)
    prob = clf.predict_proba(x_all)[:, 1]
    return float(roc_auc_score(y, prob))


def tree_auc(frame: pd.DataFrame, features: list[str]) -> float:
    y = frame["label"].to_numpy(dtype=int)
    if len(np.unique(y)) < 2:
        return float("nan")
    x = frame[features].fillna(0.0).to_numpy(dtype=np.float32)
    idx = fit_indices(y)
    clf = HistGradientBoostingClassifier(max_iter=50, learning_rate=0.08, max_leaf_nodes=31, random_state=SEED)
    clf.fit(x[idx], y[idx])
    prob = clf.predict_proba(x)[:, 1]
    return float(roc_auc_score(y, prob))


def train_shortcut_model(frame: pd.DataFrame, features: list[str]) -> tuple[StandardScaler, LogisticRegression]:
    y = frame["label"].to_numpy(dtype=int)
    x = frame[features].fillna(0.0).to_numpy(dtype=np.float32)
    idx = fit_indices(y)
    scaler = StandardScaler()
    x_fit = scaler.fit_transform(x[idx])
    clf = LogisticRegression(max_iter=300, class_weight="balanced", solver="lbfgs")
    clf.fit(x_fit, y[idx])
    return scaler, clf


def score_model(frame: pd.DataFrame, features: list[str], scaler: StandardScaler, clf: LogisticRegression) -> np.ndarray:
    x = frame[features].fillna(0.0).to_numpy(dtype=np.float32)
    return clf.predict_proba(scaler.transform(x))[:, 1]


def pair_arrays(df: pd.DataFrame, eval_set: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    pos = df[df["label"].eq(1)].reset_index(drop=True)
    neg = df[(df["label"].eq(0)) & (df["eval_set"].eq(eval_set))].reset_index(drop=True)
    n = min(len(pos), len(neg))
    return pos.iloc[:n].reset_index(drop=True), neg.iloc[:n].reset_index(drop=True)


def pairwise_accuracy(pos_score: np.ndarray, neg_score: np.ndarray) -> np.ndarray:
    return np.where(pos_score > neg_score, 1.0, np.where(pos_score == neg_score, 0.5, 0.0)).astype(np.float32)


def pairwise_mrr(pos_score: np.ndarray, neg_score: np.ndarray) -> np.ndarray:
    return np.where(pos_score > neg_score, 1.0, np.where(pos_score == neg_score, 2.0 / 3.0, 0.5)).astype(np.float32)


def shortcut_sri(df: pd.DataFrame, features: list[str], eval_set: str) -> dict[str, float]:
    train = eval_frame(df, "official")
    scaler, clf = train_shortcut_model(train, features)
    p_off, n_off = pair_arrays(df, "official")
    p_eval, n_eval = pair_arrays(df, eval_set)
    off_acc = pairwise_accuracy(score_model(p_off, features, scaler, clf), score_model(n_off, features, scaler, clf))
    ev_acc = pairwise_accuracy(score_model(p_eval, features, scaler, clf), score_model(n_eval, features, scaler, clf))
    off_mrr = pairwise_mrr(score_model(p_off, features, scaler, clf), score_model(n_off, features, scaler, clf))
    ev_mrr = pairwise_mrr(score_model(p_eval, features, scaler, clf), score_model(n_eval, features, scaler, clf))
    return {
        "official_acc": float(off_acc.mean()),
        "eval_acc": float(ev_acc.mean()),
        "sri_acc": float((off_acc - ev_acc).mean()),
        "official_mrr": float(off_mrr.mean()),
        "eval_mrr": float(ev_mrr.mean()),
        "sri_mrr": float((off_mrr - ev_mrr).mean()),
        "edges": int(len(ev_acc)),
    }


def smd(pos: pd.DataFrame, neg: pd.DataFrame, features: list[str] = CORE_FEATURES) -> np.ndarray:
    a = pos[features].fillna(0).to_numpy(dtype=np.float32)
    b = neg[features].fillna(0).to_numpy(dtype=np.float32)
    den = np.sqrt(0.5 * (np.var(a, axis=0) + np.var(b, axis=0)))
    den = np.where(den == 0, 1.0, den)
    return np.abs(np.mean(a, axis=0) - np.mean(b, axis=0)) / den


def auc_by_dataset_and_eval(dfs: dict[str, pd.DataFrame], eval_set: str, features: list[str]) -> dict[str, float]:
    return {d: logistic_auc(eval_frame(df, eval_set), features) for d, df in dfs.items()}


def ablation_a1(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for dataset, df in dfs.items():
        full_off = logistic_auc(eval_frame(df, "official"), CORE_FEATURES)
        full_wb = logistic_auc(eval_frame(df, "witness_balanced"), CORE_FEATURES)
        full_sri = shortcut_sri(df, CORE_FEATURES, "witness_balanced")
        rows.append(
            {
                "Dataset": dataset,
                "Ablation": "full_signature",
                "Features dropped": "",
                "Official witness AUC": full_off,
                "Witness-balanced AUC": full_wb,
                "Official AUC change vs full": 0.0,
                "WB AUC change vs full": 0.0,
                "Signature-learned SRI accuracy": full_sri["sri_acc"],
                "Signature-learned SRI MRR": full_sri["sri_mrr"],
            }
        )
        for ablation, dropped in DROP_FAMILIES.items():
            features = [f for f in CORE_FEATURES if f not in dropped]
            off_auc = logistic_auc(eval_frame(df, "official"), features)
            wb_auc = logistic_auc(eval_frame(df, "witness_balanced"), features)
            sri = shortcut_sri(df, features, "witness_balanced")
            rows.append(
                {
                    "Dataset": dataset,
                    "Ablation": ablation,
                    "Features dropped": ",".join(dropped),
                    "Official witness AUC": off_auc,
                    "Witness-balanced AUC": wb_auc,
                    "Official AUC change vs full": off_auc - full_off,
                    "WB AUC change vs full": wb_auc - full_wb,
                    "Signature-learned SRI accuracy": sri["sri_acc"],
                    "Signature-learned SRI MRR": sri["sri_mrr"],
                }
            )
    return pd.DataFrame(rows)


def ablation_a1_single_family(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for dataset, df in dfs.items():
        full_off = logistic_auc(eval_frame(df, "official"), CORE_FEATURES)
        full_wb = logistic_auc(eval_frame(df, "witness_balanced"), CORE_FEATURES)
        for family, features in FEATURE_FAMILIES.items():
            off_auc = logistic_auc(eval_frame(df, "official"), features)
            wb_auc = logistic_auc(eval_frame(df, "witness_balanced"), features)
            rows.append(
                {
                    "Dataset": dataset,
                    "Family": family,
                    "Features": ",".join(features),
                    "Official AUC": off_auc,
                    "Official AUC share vs full": (off_auc - 0.5) / max(1e-12, full_off - 0.5),
                    "Witness-balanced AUC": wb_auc,
                    "WB AUC share vs full": (wb_auc - 0.5) / max(1e-12, full_wb - 0.5),
                }
            )
    return pd.DataFrame(rows)


def feature_balance_diagnostics(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for dataset, df in dfs.items():
        pos_all = df[df["label"].eq(1)].reset_index(drop=True)
        for eval_set in ["official", "witness_balanced"]:
            neg_all = df[(df["label"].eq(0)) & (df["eval_set"].eq(eval_set))].reset_index(drop=True)
            n = min(len(pos_all), len(neg_all))
            pos = pos_all.iloc[:n].reset_index(drop=True)
            neg = neg_all.iloc[:n].reset_index(drop=True)
            for feature in CORE_FEATURES:
                a = pos[feature].fillna(0).to_numpy(dtype=np.float64)
                b = neg[feature].fillna(0).to_numpy(dtype=np.float64)
                pooled = math.sqrt(0.5 * (float(np.var(a)) + float(np.var(b))))
                smd_val = abs(float(np.mean(a)) - float(np.mean(b))) / (pooled if pooled > 0 else 1.0)
                rows.append(
                    {
                        "Dataset": dataset,
                        "Eval set": eval_set,
                        "Feature": feature,
                        "Positive mean": float(np.mean(a)),
                        "Negative mean": float(np.mean(b)),
                        "SMD": smd_val,
                        "Positive nonzero %": 100.0 * float(np.mean(a != 0)),
                        "Negative nonzero %": 100.0 * float(np.mean(b != 0)),
                        "Nonzero gap pct-pts": 100.0 * float(np.mean(a != 0) - np.mean(b != 0)),
                        "Positive unique": int(pd.Series(a).nunique()),
                        "Negative unique": int(pd.Series(b).nunique()),
                        "Pooled SD": pooled,
                    }
                )
    return pd.DataFrame(rows)


def ablation_a2(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for dataset, df in dfs.items():
        pos = df[df["label"].eq(1)].reset_index(drop=True)
        neg_all = df[(df["label"].eq(0)) & (df["eval_set"].eq("witness_balanced"))].reset_index(drop=True)
        full_train = eval_frame(df, "official")
        scaler, clf = train_shortcut_model(full_train, CORE_FEATURES)
        distances = neg_all["match_distance"].fillna(np.inf).to_numpy(dtype=float)
        for cal in [*CALIPERS, np.inf]:
            mask = np.ones(len(neg_all), dtype=bool) if np.isinf(cal) else distances <= cal
            n = int(mask.sum())
            if n == 0:
                rows.append(
                    {
                        "Dataset": dataset,
                        "Caliper": "all" if np.isinf(cal) else cal,
                        "Coverage %": 0.0,
                        "Mean match distance": np.nan,
                        "P90 match distance": np.nan,
                        "Mean SMD": np.nan,
                        "Witness-only AUC": np.nan,
                        "ShortcutOnly SRI accuracy": np.nan,
                        "ShortcutOnly SRI MRR": np.nan,
                        "Edges": 0,
                    }
                )
                continue
            pos_sub = pos.loc[mask].reset_index(drop=True)
            neg_sub = neg_all.loc[mask].reset_index(drop=True)
            dist_sub = neg_sub["match_distance"].fillna(np.inf).to_numpy(dtype=float)
            finite_dist = dist_sub[np.isfinite(dist_sub)]
            frame = pd.concat([pos_sub, neg_sub], ignore_index=True)
            auc = logistic_auc(frame, CORE_FEATURES)
            p_off, n_off = pair_arrays(df, "official")
            off_acc = pairwise_accuracy(score_model(p_off, CORE_FEATURES, scaler, clf), score_model(n_off, CORE_FEATURES, scaler, clf))
            off_mrr = pairwise_mrr(score_model(p_off, CORE_FEATURES, scaler, clf), score_model(n_off, CORE_FEATURES, scaler, clf))
            ev_acc = pairwise_accuracy(score_model(pos_sub, CORE_FEATURES, scaler, clf), score_model(neg_sub, CORE_FEATURES, scaler, clf))
            ev_mrr = pairwise_mrr(score_model(pos_sub, CORE_FEATURES, scaler, clf), score_model(neg_sub, CORE_FEATURES, scaler, clf))
            rows.append(
                {
                    "Dataset": dataset,
                    "Caliper": "all" if np.isinf(cal) else cal,
                    "Coverage %": 100.0 * n / max(1, len(neg_all)),
                    "Mean match distance": float(np.mean(finite_dist)) if len(finite_dist) else np.nan,
                    "P90 match distance": float(np.quantile(finite_dist, 0.9)) if len(finite_dist) else np.nan,
                    "Mean SMD": float(smd(pos_sub, neg_sub).mean()),
                    "Witness-only AUC": auc,
                    "ShortcutOnly SRI accuracy": float(off_acc.mean() - ev_acc.mean()),
                    "ShortcutOnly SRI MRR": float(off_mrr.mean() - ev_mrr.mean()),
                    "Edges": n,
                }
            )
    return pd.DataFrame(rows)


def sanity_check_noise_injection(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(SEED)
    for dataset, df in dfs.items():
        for eval_set in ["official", "witness_balanced"]:
            frame = eval_frame(df, eval_set).copy()
            y = frame["label"].to_numpy(dtype=int)
            random_noise = rng.normal(size=len(frame))
            injected = y.astype(float) + rng.normal(0.0, 0.05, size=len(frame))
            frame["injected_label_shortcut"] = injected
            rows.append(
                {
                    "Dataset": dataset,
                    "Eval set": eval_set,
                    "Core witness AUC": logistic_auc(frame, CORE_FEATURES),
                    "Random-noise score AUC": float(roc_auc_score(y, random_noise)),
                    "Injected-shortcut score AUC": float(roc_auc_score(y, injected)),
                    "Core plus injected-shortcut AUC": logistic_auc(frame, CORE_FEATURES + ["injected_label_shortcut"]),
                }
            )
    return pd.DataFrame(rows)


def ablation_a3(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for dataset, df in dfs.items():
        pos_off, neg_off = pair_arrays(df, "official")
        pos_wb, neg_wb = pair_arrays(df, "witness_balanced")

        # Shortcut-only learned control.
        short = shortcut_sri(df, CORE_FEATURES, "witness_balanced")
        rows.append(
            {
                "Dataset": dataset,
                "Control model": "ShortcutOnlyLogistic",
                "Official accuracy": short["official_acc"],
                "WB accuracy": short["eval_acc"],
                "SRI accuracy": short["sri_acc"],
                "Official MRR": short["official_mrr"],
                "WB MRR": short["eval_mrr"],
                "SRI MRR": short["sri_mrr"],
                "Edges": short["edges"],
            }
        )

        # Anti-shortcut control: only nuisance features after witness signal is removed.
        for frame in [pos_off, neg_off, pos_wb, neg_wb]:
            frame["edge_hash_mod100"] = stable_hash01(frame["edge_id"])
            frame["noise"] = np.random.default_rng(SEED).normal(0, 1, size=len(frame))
            frame["constant"] = 1.0
        nuisance = ["edge_hash_mod100", "noise", "constant"]
        train = pd.concat([pos_off, neg_off], ignore_index=True)
        scaler, clf = train_shortcut_model(train, nuisance)
        off_acc = pairwise_accuracy(score_model(pos_off, nuisance, scaler, clf), score_model(neg_off, nuisance, scaler, clf))
        wb_acc = pairwise_accuracy(score_model(pos_wb, nuisance, scaler, clf), score_model(neg_wb, nuisance, scaler, clf))
        off_mrr = pairwise_mrr(score_model(pos_off, nuisance, scaler, clf), score_model(neg_off, nuisance, scaler, clf))
        wb_mrr = pairwise_mrr(score_model(pos_wb, nuisance, scaler, clf), score_model(neg_wb, nuisance, scaler, clf))
        rows.append(
            {
                "Dataset": dataset,
                "Control model": "AntiShortcutNuisance",
                "Official accuracy": float(off_acc.mean()),
                "WB accuracy": float(wb_acc.mean()),
                "SRI accuracy": float((off_acc - wb_acc).mean()),
                "Official MRR": float(off_mrr.mean()),
                "WB MRR": float(wb_mrr.mean()),
                "SRI MRR": float((off_mrr - wb_mrr).mean()),
                "Edges": int(len(wb_acc)),
            }
        )

        rng = np.random.default_rng(SEED)
        off_pos = rng.normal(size=len(pos_off))
        off_neg = rng.normal(size=len(neg_off))
        wb_pos = rng.normal(size=len(pos_wb))
        wb_neg = rng.normal(size=len(neg_wb))
        off_acc = pairwise_accuracy(off_pos, off_neg)
        wb_acc = pairwise_accuracy(wb_pos, wb_neg)
        off_mrr = pairwise_mrr(off_pos, off_neg)
        wb_mrr = pairwise_mrr(wb_pos, wb_neg)
        rows.append(
            {
                "Dataset": dataset,
                "Control model": "RandomScorer",
                "Official accuracy": float(off_acc.mean()),
                "WB accuracy": float(wb_acc.mean()),
                "SRI accuracy": float((off_acc - wb_acc).mean()),
                "Official MRR": float(off_mrr.mean()),
                "WB MRR": float(wb_mrr.mean()),
                "SRI MRR": float((off_mrr - wb_mrr).mean()),
                "Edges": int(len(wb_acc)),
            }
        )
    return pd.DataFrame(rows)


def ablation_a4(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    subst = {
        "official": "official_tgb",
        "random": "uniform_random",
        "popularity_only": "popularity_matched",
        "recurrence_only": "historical_coactivity",
        "witness_balanced": "joint_witness_balanced",
    }
    for dataset in ["tgbl-review-v2", "tgbl-wiki-v2"]:
        df = dfs[dataset]
        for eval_set, name in subst.items():
            frame = eval_frame(df, eval_set)
            auc = logistic_auc(frame, CORE_FEATURES)
            sri = shortcut_sri(df, CORE_FEATURES, eval_set)
            rows.append(
                {
                    "Dataset": dataset,
                    "Negative set": name,
                    "Eval set": eval_set,
                    "Witness-only AUC": auc,
                    "ShortcutOnly SRI accuracy": sri["sri_acc"],
                    "ShortcutOnly SRI MRR": sri["sri_mrr"],
                    "Edges": sri["edges"],
                }
            )
    return pd.DataFrame(rows)


def ablation_a4_dataset(dataset: str, df: pd.DataFrame) -> pd.DataFrame:
    if dataset not in {"tgbl-review-v2", "tgbl-wiki-v2"}:
        return pd.DataFrame()
    rows = []
    subst = {
        "official": "official_tgb",
        "random": "uniform_random",
        "popularity_only": "popularity_matched",
        "recurrence_only": "historical_coactivity",
        "witness_balanced": "joint_witness_balanced",
    }
    for eval_set, name in subst.items():
        frame = eval_frame(df, eval_set)
        auc = logistic_auc(frame, CORE_FEATURES)
        sri = shortcut_sri(df, CORE_FEATURES, eval_set)
        rows.append(
            {
                "Dataset": dataset,
                "Negative set": name,
                "Eval set": eval_set,
                "Witness-only AUC": auc,
                "ShortcutOnly SRI accuracy": sri["sri_acc"],
                "ShortcutOnly SRI MRR": sri["sri_mrr"],
                "Edges": sri["edges"],
            }
        )
    return pd.DataFrame(rows)


def read_scores(dataset: str) -> pd.DataFrame:
    return pd.read_csv(artifact_dir(dataset) / "leakage_scores.csv")


def read_repair_plan(dataset: str) -> pd.DataFrame:
    path = artifact_dir(dataset) / "repair_plan.jsonl"
    if not path.exists():
        return pd.DataFrame()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return pd.DataFrame(rows)


def ablation_a5() -> pd.DataFrame:
    rows = []
    model_def = BASE / "paper_model_results_cikm_dedup" / "all_per_edge_model_scores.csv.gz"
    per_edge = pd.read_csv(model_def, usecols=["dataset", "model", "eval_mode", "edge_id", "mrr", "hits10"])
    per_edge = per_edge[per_edge["eval_mode"].eq("official")].copy()
    per_edge["edge_id"] = per_edge["edge_id"].astype(str)
    for dataset in DATASETS:
        scores = read_scores(dataset)
        scores["edge_id"] = scores["edge_id"].astype(str)
        n = len(scores)
        plan = read_repair_plan(dataset)
        matched_ids = set(plan.loc[plan.get("repair_status", pd.Series(dtype=str)).eq("matched"), "remove_edge_id"].astype(str)) if len(plan) else set()
        ds_edge = per_edge[per_edge["dataset"].eq(dataset)].merge(
            scores[["edge_id", "witness_strength"]], on="edge_id", how="inner"
        )
        for th in THRESHOLDS:
            high = scores[scores["witness_strength"].ge(th)].copy()
            high_ids = set(high["edge_id"].astype(str))
            matched = len(high_ids & matched_ids)
            coverage = 100.0 * matched / max(1, len(high_ids))
            gaps = []
            high_means = []
            non_high_means = []
            evaluated_edges = 0
            if len(ds_edge):
                for _, g in ds_edge.groupby("model"):
                    hi = g[g["witness_strength"].ge(th)]
                    lo = g[g["witness_strength"].lt(th)]
                    if len(hi) and len(lo):
                        gaps.append(float(hi["mrr"].mean() - lo["mrr"].mean()))
                        high_means.append(float(hi["mrr"].mean()))
                        non_high_means.append(float(lo["mrr"].mean()))
                        evaluated_edges += int(len(hi) + len(lo))
            rows.append(
                {
                    "Dataset": dataset,
                    "Threshold": th,
                    "Certified leakage %": 100.0 * len(high) / max(1, n),
                    "High-leak edges": len(high),
                    "Matched repairs": matched,
                    "Repair coverage %": coverage,
                    "Mean high MRR": float(np.nanmean(high_means)) if high_means else np.nan,
                    "Mean non-high MRR": float(np.nanmean(non_high_means)) if non_high_means else np.nan,
                    "Mean high-minus-non-high MRR": float(np.nanmean(gaps)) if gaps else np.nan,
                    "Models contributing": len(gaps),
                    "Per-edge scores evaluated": evaluated_edges,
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
    return float(0.5 * np.sum(np.where(p > 0, p * np.log((p + eps) / (m + eps)), 0.0)) + 0.5 * np.sum(np.where(q > 0, q * np.log((q + eps) / (m + eps)), 0.0)))


def relaxed_match(scores: pd.DataFrame, keys: list[str], threshold: float = 0.5, low_threshold: float = 0.2) -> dict[str, float]:
    high = scores[scores["witness_strength"].ge(threshold)].copy().reset_index(drop=True)
    low = scores[scores["witness_strength"].le(low_threshold)].copy().reset_index(drop=True)
    used: set[int] = set()
    replacements = []
    if not len(high) or not len(low):
        return {"matched": 0, "leak_reduction": 0.0, "relation_js": np.nan, "timestamp_ks": np.nan, "src_degree_ks": np.nan, "dst_degree_ks": np.nan, "max_structural_divergence": np.nan}
    if keys:
        groups = {}
        for k, g in low.groupby(keys, dropna=False):
            if not isinstance(k, tuple):
                k = (k,)
            groups[k] = g.index.to_list()
    else:
        groups = {("__any__",): low.index.to_list()}
    cursors = {k: 0 for k in groups}
    for i, row in high.iterrows():
        key = tuple(row[k] for k in keys) if keys else ("__any__",)
        candidates = groups.get(key, [])
        pick = None
        cursor = cursors.get(key, 0)
        while cursor < len(candidates):
            idx = candidates[cursor]
            cursor += 1
            if idx not in used:
                pick = idx
                break
        cursors[key] = cursor
        if pick is None:
            continue
        used.add(pick)
        replacements.append((i, pick))
    if not replacements:
        return {"matched": 0, "leak_reduction": 0.0, "relation_js": np.nan, "timestamp_ks": np.nan, "src_degree_ks": np.nan, "dst_degree_ks": np.nan, "max_structural_divergence": np.nan}
    hidx = [a for a, _ in replacements]
    lidx = [b for _, b in replacements]
    h = high.iloc[hidx]
    l = low.iloc[lidx]
    rel_js = js_divergence(h["relation"], l["relation"]) if "relation" in h.columns else np.nan
    time_ks = float(ks_2samp(h["timestamp"].astype(float), l["timestamp"].astype(float)).statistic) if "timestamp" in h.columns else np.nan
    src_ks = float(ks_2samp(h["src_train_degree"].astype(float), l["src_train_degree"].astype(float)).statistic) if "src_train_degree" in h.columns else np.nan
    dst_ks = float(ks_2samp(h["dst_train_degree"].astype(float), l["dst_train_degree"].astype(float)).statistic) if "dst_train_degree" in h.columns else np.nan
    divs = [x for x in [rel_js, time_ks, src_ks, dst_ks] if np.isfinite(x)]
    return {
        "matched": len(replacements),
        "leak_reduction": float((h["witness_strength"].to_numpy() - l["witness_strength"].to_numpy()).sum() / max(1, len(scores))),
        "relation_js": rel_js,
        "timestamp_ks": time_ks,
        "src_degree_ks": src_ks,
        "dst_degree_ks": dst_ks,
        "max_structural_divergence": float(max(divs)) if divs else np.nan,
    }


def ablation_a6() -> pd.DataFrame:
    scores = read_scores("tkgl-polecat")
    plans = [
        ("strict_relation_time_degree", ["relation", "timestamp", "src_degree_bucket", "dst_degree_bucket"]),
        ("drop_timestamp", ["relation", "src_degree_bucket", "dst_degree_bucket"]),
        ("drop_degree", ["relation"]),
        ("drop_relation", []),
    ]
    rows = []
    for name, keys in plans:
        res = relaxed_match(scores, keys)
        rows.append({"Dataset": "tkgl-polecat", "Relaxation": name, "Keys kept": ",".join(keys), **res})
    return pd.DataFrame(rows)


def ablation_a7() -> pd.DataFrame:
    summary = pd.read_csv(LEARNED_DIR / "learned_witness_balanced_summary_all.csv")
    seed = pd.read_csv(LEARNED_DIR / "learned_witness_balanced_seed_summary_all.csv")
    rows = []
    for _, row in summary[summary["Eval set"].eq("witness_balanced")].iterrows():
        dataset, model = row["Dataset"], row["Model"]
        g = seed[(seed["Dataset"].eq(dataset)) & (seed["Model"].eq(model))]
        piv_acc = g.pivot_table(index="Seed", columns="Eval set", values="Pairwise accuracy", aggfunc="mean")
        piv_mrr = g.pivot_table(index="Seed", columns="Eval set", values="Pairwise MRR", aggfunc="mean")
        if {"official", "witness_balanced"}.issubset(piv_acc.columns):
            seed_diff_acc = piv_acc["official"] - piv_acc["witness_balanced"]
            seed_var_acc = float(seed_diff_acc.var(ddof=1)) if len(seed_diff_acc) > 1 else 0.0
        else:
            seed_var_acc = np.nan
        if {"official", "witness_balanced"}.issubset(piv_mrr.columns):
            seed_diff_mrr = piv_mrr["official"] - piv_mrr["witness_balanced"]
            seed_var_mrr = float(seed_diff_mrr.var(ddof=1)) if len(seed_diff_mrr) > 1 else 0.0
        else:
            seed_var_mrr = np.nan
        boot_var_acc = float(((row["SRI accuracy CI high"] - row["SRI accuracy CI low"]) / (2 * 1.96)) ** 2)
        boot_var_mrr = float(((row["SRI MRR CI high"] - row["SRI MRR CI low"]) / (2 * 1.96)) ** 2)
        rows.append(
            {
                "Dataset": dataset,
                "Model": model,
                "Runs": row["Runs"],
                "Eval edges": row["Eval edges"],
                "SRI accuracy": row["SRI accuracy"],
                "Seed SD accuracy": math.sqrt(seed_var_acc) if np.isfinite(seed_var_acc) else np.nan,
                "Seed variance accuracy": seed_var_acc,
                "Bootstrap SE accuracy": math.sqrt(boot_var_acc),
                "Bootstrap variance accuracy": boot_var_acc,
                "Interaction variance accuracy": np.nan,
                "SRI MRR": row["SRI MRR"],
                "Seed SD MRR": math.sqrt(seed_var_mrr) if np.isfinite(seed_var_mrr) else np.nan,
                "Seed variance MRR": seed_var_mrr,
                "Bootstrap SE MRR": math.sqrt(boot_var_mrr),
                "Bootstrap variance MRR": boot_var_mrr,
                "Interaction variance MRR": np.nan,
            }
        )
    return pd.DataFrame(rows)


def add_nonsense(frame: pd.DataFrame, dataset: str) -> pd.DataFrame:
    out = frame.copy()
    rng = np.random.default_rng(SEED + abs(hash(dataset)) % 10000)
    out["random_gaussian_noise"] = rng.normal(size=len(out)).astype(np.float32)
    out["edge_hash_mod100"] = stable_hash01(out["edge_id"])
    out["constant_feature"] = 1.0
    return out


def ablation_a8(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    settings = {
        "base_signature": CORE_FEATURES,
        "base_plus_noise_hash_constant": CORE_FEATURES + ["random_gaussian_noise", "edge_hash_mod100", "constant_feature"],
        "drop_degree": [f for f in CORE_FEATURES if f not in DROP_FAMILIES["drop_degree"]],
        "drop_duplicate": [f for f in CORE_FEATURES if f not in DROP_FAMILIES["drop_duplicate"]],
        "drop_popularity": [f for f in CORE_FEATURES if f not in DROP_FAMILIES["drop_popularity"]],
        "drop_temporal_recency": [f for f in CORE_FEATURES if f not in DROP_FAMILIES["drop_temporal_recency"]],
    }
    for dataset, df0 in dfs.items():
        for eval_set in ["official", "witness_balanced"]:
            frame = add_nonsense(eval_frame(df0, eval_set), dataset)
            base_log = logistic_auc(frame, CORE_FEATURES)
            base_tree = tree_auc(frame, CORE_FEATURES)
            for setting, features in settings.items():
                log_auc = logistic_auc(frame, features)
                tr_auc = tree_auc(frame, features)
                rows.append(
                    {
                        "Dataset": dataset,
                        "Eval set": eval_set,
                        "Signature": setting,
                        "Logistic AUC": log_auc,
                        "Logistic AUC change vs base": log_auc - base_log,
                        "Tree AUC": tr_auc,
                        "Tree AUC change vs base": tr_auc - base_tree,
                    }
                )
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame, max_rows: int = 20, floatfmt: str = ".4f") -> str:
    if len(df) > max_rows:
        df = df.head(max_rows)
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except ImportError:
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, row in df.iterrows():
            vals = []
            for col in cols:
                val = row[col]
                if isinstance(val, float):
                    vals.append(format(val, floatfmt))
                else:
                    vals.append(str(val))
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)


def dataset_ablation_bundle(dataset: str) -> dict[str, pd.DataFrame]:
    log(f"worker loading {dataset}")
    df = load_matched(dataset)
    return {
        "a1_witness_family_leave_one_out": ablation_a1({dataset: df}),
        "a1_single_family_auc": ablation_a1_single_family({dataset: df}),
        "a1_feature_balance_diagnostics": feature_balance_diagnostics({dataset: df}),
        "a2_matching_caliper_sensitivity": ablation_a2({dataset: df}),
        "a2_sanity_noise_injection": sanity_check_noise_injection({dataset: df}),
        "a3_synthetic_control_models": ablation_a3({dataset: df}),
        "a4_negative_set_substitution": ablation_a4_dataset(dataset, df),
        "a8_witness_signature_dimensionality": ablation_a8({dataset: df}),
    }


def run_parallel_dataset_ablations() -> dict[str, pd.DataFrame]:
    log(f"parallel dataset ablations with {MAX_WORKERS} workers")
    parts: dict[str, list[pd.DataFrame]] = {
        "a1_witness_family_leave_one_out": [],
        "a1_single_family_auc": [],
        "a1_feature_balance_diagnostics": [],
        "a2_matching_caliper_sensitivity": [],
        "a2_sanity_noise_injection": [],
        "a3_synthetic_control_models": [],
        "a4_negative_set_substitution": [],
        "a8_witness_signature_dimensionality": [],
    }
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(dataset_ablation_bundle, dataset): dataset for dataset in DATASETS}
        for future in as_completed(futures):
            dataset = futures[future]
            bundle = future.result()
            log(f"finished dataset bundle {dataset}")
            for key, df in bundle.items():
                if len(df):
                    parts[key].append(df)
    return {key: pd.concat(value, ignore_index=True) if value else pd.DataFrame() for key, value in parts.items()}


def load_existing_tables(names: list[str]) -> dict[str, pd.DataFrame] | None:
    tables: dict[str, pd.DataFrame] = {}
    for name in names:
        path = OUT / f"{name}.csv"
        if not path.exists():
            return None
        tables[name] = pd.read_csv(path)
    return tables


def write_report(tables: dict[str, pd.DataFrame]) -> None:
    lines: list[str] = []
    lines.append("# SplitWitness-G Ablation Suite Results\n")
    lines.append("This document reports A1-A8 ablations over the completed SplitWitness-G artifacts. The suite separates true witness-signature diagnostics, matching-caliper diagnostics, synthetic controls, negative-set substitutions, threshold sensitivity, repair-constraint relaxation, variance decomposition, and feature-dimensionality checks.\n")
    lines.append(f"Execution note: dataset-level A1/A2/A3/A4/A8 jobs ran with `{MAX_WORKERS}` process workers. Classifier fitting used all available rows unless `SWG_ABLATION_MAX_FIT` is explicitly set below the frame size; the completed run used the default cap of `{MAX_FIT_ROWS}`, which exceeds every ablation frame in this package.\n")
    lines.append("## Output Files\n")
    for name in tables:
        lines.append(f"- `{OUT.relative_to(BASE)}/{name}.csv`")
    lines.append("")
    lines.append("## A1. Witness-Family Leave-One-Out\n")
    lines.append("The leave-one-out table removes one witness family at a time from the Method 2 signature. It reports official and witness-balanced witness-only AUC plus a signature-learned SRI from a logistic scorer trained on the ablated signature. The small leave-one-out deltas below are not treated as evidence that all channels are independently important; they show that after matching, several channels are inactive or collinear with the remaining signature.\n")
    key = tables["a1_witness_family_leave_one_out"].copy()
    key["abs_wb_change"] = key["WB AUC change vs full"].abs()
    show = key[key["Ablation"].ne("full_signature")].sort_values(["Dataset", "abs_wb_change"], ascending=[True, False])
    lines.append(md_table(show[["Dataset", "Ablation", "Official witness AUC", "Official AUC change vs full", "Witness-balanced AUC", "WB AUC change vs full", "Signature-learned SRI accuracy"]], 35, ".6f"))
    lines.append("\nSingle-family AUC shows which channels can separate labels by themselves.\n")
    sf = tables["a1_single_family_auc"].copy()
    sf = sf.sort_values(["Dataset", "WB AUC share vs full"], ascending=[True, False])
    lines.append(md_table(sf[["Dataset", "Family", "Official AUC", "Official AUC share vs full", "Witness-balanced AUC", "WB AUC share vs full"]], 45, ".6f"))
    lines.append("\nFeature-balance diagnostics expose why many leave-one-out rows have near-zero deltas. Channels with near-zero pooled variance, zero nonzero gap, or exact matching cannot affect a leave-one-out classifier even if they are meaningful audit witnesses in Method 1.\n")
    diag = tables["a1_feature_balance_diagnostics"].copy()
    diag["abs_smd"] = diag["SMD"].abs()
    diag_show = diag.sort_values(["Dataset", "Eval set", "abs_smd"], ascending=[True, True, False])
    lines.append(md_table(diag_show[["Dataset", "Eval set", "Feature", "SMD", "Positive nonzero %", "Negative nonzero %", "Nonzero gap pct-pts", "Positive unique", "Negative unique"]], 60, ".6f"))
    lines.append("\nInterpretation: the witness-balanced signature is empirically dominated by a small number of active channels per dataset. Degree remains a strong channel for collab, polecat, review, and smallpedia; temporal recency is decisive for official wiki but is neutralized in the matched subset; composition is the clearest non-degree channel for collab. This narrows the Method 2 wording to observed shortcut balancing rather than nine independent predictive dimensions.\n")
    lines.append("## A2. Matching-Caliper Sensitivity\n")
    lines.append("Calipers are applied to the existing joint witness-balanced match distances. The fixed calipers keep only near-exact matches; therefore witness-only AUC near 0.5 is expected for those rows. The `all` row reports the complete witness-balanced evaluation set and recovers the residual separability seen in the main results.\n")
    lines.append(md_table(tables["a2_matching_caliper_sensitivity"], 45, ".6f"))
    lines.append("\nSanity checks verify that the AUC code is not locked at 0.5: random noise stays near 0.5, injected label shortcuts reach nearly 1.0, and the core witness AUC matches the ordinary evaluation.\n")
    lines.append(md_table(tables["a2_sanity_noise_injection"], 20, ".6f"))
    lines.append("\nInterpretation: the caliper rows show the behavior of the best-matched subset, not the entire witness-balanced set. Stable ShortcutOnly SRI across calipers remains useful, but the AUC-at-0.5 rows should be read as evidence of exact local balance among accepted pairs.\n")
    lines.append("## A3. Synthetic-Control Models\n")
    lines.append("ShortcutOnlyLogistic uses only witness features. AntiShortcutNuisance uses only noise/hash/constant nuisance features. RandomScorer uses random scores.\n")
    lines.append(md_table(tables["a3_synthetic_control_models"], 30))
    lines.append("\nInterpretation: ShortcutOnlyLogistic should show positive SRI where official labels are shortcut-separable. AntiShortcutNuisance and RandomScorer near zero show that the SRI machinery itself does not force deflation.\n")
    lines.append("## A4. Negative-Set Substitution\n")
    lines.append("For `tgbl-review-v2` and `tgbl-wiki-v2`, official negatives are compared with uniform random, popularity-matched, historical-coactivity, and joint witness-balanced negatives.\n")
    lines.append(md_table(tables["a4_negative_set_substitution"], 30))
    lines.append("\nInterpretation: if random or popularity-matched negatives still leave high separability, witness balancing is doing more than merely replacing broken official negatives.\n")
    lines.append("## A5. Certificate Threshold Sensitivity\n")
    lines.append("Certificate thresholds sweep over 0.10, 0.25, 0.50, and 0.75. Repair coverage is measured against the available matched repair plan. Model impact is reported as official high-leak versus non-high MRR gap, not as a paired repair drop, because repaired splits change the evaluated edge set.\n")
    lines.append(md_table(tables["a5_certificate_threshold_sensitivity"], 40, ".6f"))
    lines.append("\nInterpretation: dataset ordering remains qualitatively stable: polecat/wiki/collab stay high-leak, smallpedia remains lower, and review is dominated by lower-strength popularity leakage except at strict thresholds. Positive high-minus-non-high gaps show that high-leak edges are easier for the available models; this replaces the previous invalid all-zero repair-drop column.\n")
    lines.append("## A6. Polecat Repair Constraint Relaxation\n")
    lines.append("Repair is rerun as a greedy low-leak replacement search on `tkgl-polecat` while progressively relaxing timestamp, degree, and relation constraints.\n")
    lines.append(md_table(tables["a6_polecat_repair_relaxation"], 20))
    lines.append("\nInterpretation: increasing matched counts under relaxed constraints reveals which preservation constraint blocks repair, while structural divergence quantifies the cost of relaxing it.\n")
    lines.append("## A7. Seed and Bootstrap Variance Breakdown\n")
    lines.append("Seed variance is computed from the three learned-model seed summaries. Bootstrap standard errors are approximated from the reported 95% paired bootstrap confidence intervals. Interaction variance is marked unavailable because the completed artifacts do not store seed-by-bootstrap tensors.\n")
    a7_cols = ["Dataset", "Model", "Runs", "Eval edges", "SRI accuracy", "Seed SD accuracy", "Bootstrap SE accuracy", "Seed variance accuracy", "Bootstrap variance accuracy", "SRI MRR", "Seed SD MRR", "Bootstrap SE MRR"]
    lines.append(md_table(tables["a7_seed_bootstrap_variance"][a7_cols], 40, ".8f"))
    lines.append("\nInterpretation: the earlier four-decimal table hid the variance scale. The standard-error columns make small but nonzero variation visible. Polecat RotatE remains the clearest positive learned-model SRI; very small effects such as TNTComplExLite should be interpreted with the reported variance scale.\n")
    lines.append("## A8. Witness-Signature Dimensionality\n")
    lines.append("Nonsense features are random Gaussian noise, edge-ID hash modulo 100, and a constant. Critical-feature drops remove selected real witness channels.\n")
    lines.append(md_table(tables["a8_witness_signature_dimensionality"], 50))
    lines.append("\nInterpretation: nonsense features should leave AUC nearly unchanged. Critical-feature drops reveal whether performance depends on real witness channels rather than arbitrary dimensionality.\n")
    (FINAL / "ablation_results.md").write_text("\n".join(lines))


def main() -> None:
    parallel_names = [
        "a1_witness_family_leave_one_out",
        "a1_single_family_auc",
        "a1_feature_balance_diagnostics",
        "a2_matching_caliper_sensitivity",
        "a2_sanity_noise_injection",
        "a3_synthetic_control_models",
        "a4_negative_set_substitution",
        "a8_witness_signature_dimensionality",
    ]
    tables = load_existing_tables(parallel_names)
    if tables is None or os.environ.get("SWG_ABLATION_FORCE", "0") == "1":
        tables = run_parallel_dataset_ablations()
        for name, df in tables.items():
            write_csv(df, f"{name}.csv")
    else:
        log("reusing checkpointed parallel ablation tables")
    log("A5 certificate thresholds")
    existing_a5 = load_existing_tables(["a5_certificate_threshold_sensitivity"])
    if existing_a5 is not None and os.environ.get("SWG_ABLATION_FORCE", "0") != "1":
        tables.update(existing_a5)
        log("reusing checkpointed A5 table")
    else:
        tables["a5_certificate_threshold_sensitivity"] = ablation_a5()
        write_csv(tables["a5_certificate_threshold_sensitivity"], "a5_certificate_threshold_sensitivity.csv")
    log("A6 repair relaxation")
    tables["a6_polecat_repair_relaxation"] = ablation_a6()
    write_csv(tables["a6_polecat_repair_relaxation"], "a6_polecat_repair_relaxation.csv")
    log("A7 variance decomposition")
    tables["a7_seed_bootstrap_variance"] = ablation_a7()
    write_csv(tables["a7_seed_bootstrap_variance"], "a7_seed_bootstrap_variance.csv")
    for name, df in tables.items():
        write_csv(df, f"{name}.csv")
    write_report(tables)
    log(f"wrote {FINAL / 'ablation_results.md'}")


if __name__ == "__main__":
    main()
