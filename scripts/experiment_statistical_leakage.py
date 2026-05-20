#!/usr/bin/env python3
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from paper_common import BASE, DATASETS, load_edges, load_scores, write_csv


def enrich_per_edge(base: Path, model_dir: Path, dataset: str) -> pd.DataFrame:
    per_edge = pd.read_csv(model_dir / "per_edge" / f"{dataset}_per_edge_model_scores.csv.gz")
    per_edge = per_edge[per_edge.eval_mode.eq("official")].copy()
    scores = load_scores(base, dataset)
    keep = [
        "edge_id",
        "src",
        "dst",
        "relation",
        "timestamp",
        "witness_strength",
        "strongest_witness_type",
        "support_count",
        "rule_confidence",
        "src_train_degree",
        "dst_train_degree",
        "src_degree_bucket",
        "dst_degree_bucket",
    ]
    keep = [c for c in keep if c in scores.columns]
    df = per_edge.merge(scores[keep], on="edge_id", how="left", suffixes=("", "_score"))
    edges = load_edges(base, dataset)
    rel_counts = edges["train"].relation.astype(int).value_counts().to_dict()
    src_counts = edges["train"].src.astype(int).value_counts().to_dict()
    dst_counts = edges["train"].dst.astype(int).value_counts().to_dict()
    df["relation_frequency"] = df.relation.map(lambda x: rel_counts.get(int(x), 0))
    df["src_frequency"] = df.src.map(lambda x: src_counts.get(int(x), 0))
    df["dst_frequency"] = df.dst.map(lambda x: dst_counts.get(int(x), 0))
    t = df.timestamp.astype(float)
    denom = max(1.0, float(t.max() - t.min()))
    df["timestamp_scaled"] = (t - float(t.min())) / denom
    df["log_src_degree"] = np.log1p(df.src_train_degree.fillna(0).astype(float))
    df["log_dst_degree"] = np.log1p(df.dst_train_degree.fillna(0).astype(float))
    df["log_relation_frequency"] = np.log1p(df.relation_frequency.fillna(0).astype(float))
    df["log_src_frequency"] = np.log1p(df.src_frequency.fillna(0).astype(float))
    df["log_dst_frequency"] = np.log1p(df.dst_frequency.fillna(0).astype(float))
    df["success_h10"] = df.hits10.astype(float)
    df["reciprocal_rank"] = df.mrr.astype(float)
    df["strongest_witness_type"] = df.strongest_witness_type.fillna("none").replace("", "none")
    return df


def correlation_rows(df: pd.DataFrame) -> list[dict[str, object]]:
    rows = []
    for (dataset, model), g in df.groupby(["dataset", "model"]):
        if len(g) < 20 or g.witness_strength.nunique() < 2:
            continue
        rho, p = spearmanr(g.witness_strength, g.reciprocal_rank)
        rho_h10, p_h10 = spearmanr(g.witness_strength, g.success_h10)
        rows.append(
            {
                "Dataset": dataset,
                "Model": model,
                "Edges": len(g),
                "Spearman leak vs MRR": rho,
                "p-value MRR": p,
                "Spearman leak vs Hits@10": rho_h10,
                "p-value Hits@10": p_h10,
                "Mean low-bucket MRR": g[g.leak_bucket.eq("low")].reciprocal_rank.mean(),
                "Mean high-bucket MRR": g[g.leak_bucket.eq("high")].reciprocal_rank.mean(),
                "High-low MRR gap": g[g.leak_bucket.eq("high")].reciprocal_rank.mean() - g[g.leak_bucket.eq("low")].reciprocal_rank.mean(),
            }
        )
    return rows


def regression_rows(df: pd.DataFrame, max_rows: int, seed: int) -> list[dict[str, object]]:
    rows = []
    rng = np.random.default_rng(seed)
    for (dataset, model), g0 in df.groupby(["dataset", "model"]):
        g = g0.copy()
        if len(g) > max_rows:
            g = g.sample(max_rows, random_state=seed)
        if len(g) < 100 or g.witness_strength.nunique() < 2:
            continue
        formula = (
            "reciprocal_rank ~ witness_strength + log_src_degree + log_dst_degree + "
            "log_relation_frequency + timestamp_scaled + C(strongest_witness_type)"
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = smf.ols(formula=formula, data=g).fit(cov_type="HC3")
            rows.append(
                {
                    "Dataset": dataset,
                    "Model": model,
                    "Edges": len(g),
                    "Outcome": "MRR",
                    "Leak coef": fit.params.get("witness_strength", np.nan),
                    "Leak p-value": fit.pvalues.get("witness_strength", np.nan),
                    "Leak CI low": fit.conf_int().loc["witness_strength", 0] if "witness_strength" in fit.params else np.nan,
                    "Leak CI high": fit.conf_int().loc["witness_strength", 1] if "witness_strength" in fit.params else np.nan,
                    "R2": fit.rsquared,
                    "Controls": "degree, relation frequency, timestamp, strongest witness type",
                }
            )
        except Exception as exc:
            rows.append({"Dataset": dataset, "Model": model, "Edges": len(g), "Outcome": "MRR", "Error": repr(exc)})
    return rows


def predictive_rows(df: pd.DataFrame, max_rows: int, seed: int) -> list[dict[str, object]]:
    rows = []
    numeric = ["witness_strength", "log_src_degree", "log_dst_degree", "log_relation_frequency", "timestamp_scaled"]
    for dataset, g0 in df.groupby("dataset"):
        g = g0.copy()
        if len(g) > max_rows:
            g = g.sample(max_rows, random_state=seed)
        if len(g) < 500:
            continue
        y = g.reciprocal_rank.astype(float).to_numpy()
        base_num = g[numeric[1:]].fillna(0).astype(float).to_numpy()
        leak_num = g[numeric].fillna(0).astype(float).to_numpy()
        cat = g[["model", "strongest_witness_type"]].fillna("none").astype(str)
        try:
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=30)
        except TypeError:
            enc = OneHotEncoder(handle_unknown="ignore", sparse=False)
        cat_x = enc.fit_transform(cat)
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        for name, xnum in [("controls_only", base_num), ("controls_plus_leak", leak_num)]:
            x = np.hstack([StandardScaler().fit_transform(xnum), cat_x])
            preds = np.zeros_like(y)
            for train_idx, test_idx in kf.split(x):
                model = Ridge(alpha=1.0)
                model.fit(x[train_idx], y[train_idx])
                preds[test_idx] = model.predict(x[test_idx])
            rows.append({"Dataset": dataset, "Feature set": name, "Rows": len(g), "CV R2": r2_score(y, preds)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--model-dir", type=Path, default=BASE / "paper_model_results_cikm_dedup")
    parser.add_argument("--out", type=Path, default=BASE / "paper_experiments" / "statistics")
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--max-regression-rows", type=int, default=50000)
    parser.add_argument("--max-predictive-rows", type=int, default=120000)
    parser.add_argument("--seed", type=int, default=20260518)
    args = parser.parse_args()

    frames = []
    for dataset in args.datasets:
        p = args.model_dir / "per_edge" / f"{dataset}_per_edge_model_scores.csv.gz"
        if p.exists():
            frames.append(enrich_per_edge(args.base, args.model_dir, dataset))
    df = pd.concat(frames, ignore_index=True)
    write_csv(args.out / "official_per_edge_enriched.csv.gz", df)
    write_csv(args.out / "leakage_model_success_correlations.csv", pd.DataFrame(correlation_rows(df)))
    write_csv(args.out / "leakage_model_success_regressions.csv", pd.DataFrame(regression_rows(df, args.max_regression_rows, args.seed)))
    write_csv(args.out / "leakage_predictive_cv.csv", pd.DataFrame(predictive_rows(df, args.max_predictive_rows, args.seed)))


if __name__ == "__main__":
    main()
