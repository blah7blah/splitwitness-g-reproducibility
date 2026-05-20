#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


BASE = Path("/home/ubuntu/splitwitness_runs")
OUT = BASE / "paper_experiments" / "final_check"
FINAL = BASE / "final_results_cikm_research"
WB_DIR = BASE / "paper_experiments" / "witness_balanced_full_corrected"
SIXTH_OUT = BASE / "run_final_check_sixth"
SIXTH_WB_OUT = BASE / "paper_experiments" / "final_check_sixth_witness_balanced"
SIXTH_DATASET = os.environ.get("SWG_FINAL_CHECK_SIXTH_DATASET", "tgbl-uci")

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
EVAL_SETS = ["official", "witness_balanced"]
SEED = 20260518
MAX_WORKERS = int(os.environ.get("SWG_FINAL_CHECK_WORKERS", min(len(DATASETS), os.cpu_count() or 1)))
MAX_FIT_ROWS = int(os.environ.get("SWG_FINAL_CHECK_MAX_FIT", "10000000"))


def log(msg: str) -> None:
    print(msg, flush=True)


def write_csv(df: pd.DataFrame, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    df.to_csv(path, index=False)
    return path


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_matched(dataset: str, usecols: list[str] | None = None) -> pd.DataFrame:
    path = WB_DIR / dataset / "witness_matched_edges.parquet.csv.gz"
    if usecols is None:
        usecols = [*CORE_FEATURES, "label", "eval_set", "dataset"]
    return pd.read_csv(path, usecols=usecols)


def eval_frame(df: pd.DataFrame, eval_set: str) -> pd.DataFrame:
    pos = df[df["label"].eq(1)].copy()
    neg = df[(df["label"].eq(0)) & (df["eval_set"].eq(eval_set))].copy()
    n = min(len(pos), len(neg))
    if n == 0:
        return df.head(0).copy()
    return pd.concat([pos.iloc[:n], neg.iloc[:n]], ignore_index=True)


def fit_indices(y: np.ndarray) -> np.ndarray:
    if len(y) <= MAX_FIT_ROWS:
        return np.arange(len(y))
    rng = np.random.default_rng(SEED)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    half = MAX_FIT_ROWS // 2
    p = rng.choice(pos, size=min(half, len(pos)), replace=False)
    n = rng.choice(neg, size=min(MAX_FIT_ROWS - len(p), len(neg)), replace=False)
    return rng.permutation(np.concatenate([p, n]))


def fit_source_model(frame: pd.DataFrame) -> tuple[StandardScaler, LogisticRegression]:
    y = frame["label"].to_numpy(dtype=int)
    x = frame[CORE_FEATURES].fillna(0.0).to_numpy(dtype=np.float32)
    idx = fit_indices(y)
    scaler = StandardScaler()
    x_fit = scaler.fit_transform(x[idx])
    clf = LogisticRegression(max_iter=500, class_weight="balanced", solver="lbfgs")
    clf.fit(x_fit, y[idx])
    return scaler, clf


def classifier_scores(frame: pd.DataFrame, scaler: StandardScaler, clf: LogisticRegression) -> np.ndarray:
    x = frame[CORE_FEATURES].fillna(0.0).to_numpy(dtype=np.float32)
    return clf.predict_proba(scaler.transform(x))[:, 1]


def metric_row(source: str, target: str, eval_set: str, frame: pd.DataFrame, prob: np.ndarray) -> dict[str, Any]:
    y = frame["label"].to_numpy(dtype=int)
    pred = (prob >= 0.5).astype(int)
    pos_prob = prob[y == 1]
    neg_prob = prob[y == 0]
    return {
        "Source dataset": source,
        "Target dataset": target,
        "Eval set": eval_set,
        "Examples": int(len(frame)),
        "Positive examples": int((y == 1).sum()),
        "Negative examples": int((y == 0).sum()),
        "ROC-AUC": float(roc_auc_score(y, prob)),
        "PR-AUC": float(average_precision_score(y, prob)),
        "Accuracy@0.5": float(accuracy_score(y, pred)),
        "Balanced accuracy@0.5": float(balanced_accuracy_score(y, pred)),
        "Mean positive score": float(pos_prob.mean()) if len(pos_prob) else math.nan,
        "Mean negative score": float(neg_prob.mean()) if len(neg_prob) else math.nan,
        "Mean score gap": float(pos_prob.mean() - neg_prob.mean()) if len(pos_prob) and len(neg_prob) else math.nan,
    }


def transfer_worker(source: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    log(f"worker training transfer source {source}")
    source_df = load_matched(source)
    source_frame = eval_frame(source_df, "official")
    scaler, clf = fit_source_model(source_frame)
    coef_rows = [
        {
            "Source dataset": source,
            "Feature": feat,
            "Coefficient": float(coef),
            "Abs coefficient": float(abs(coef)),
            "Source scaler mean": float(mean),
            "Source scaler scale": float(scale),
        }
        for feat, coef, mean, scale in zip(CORE_FEATURES, clf.coef_[0], scaler.mean_, scaler.scale_)
    ]
    rows: list[dict[str, Any]] = []
    for target in DATASETS:
        target_df = load_matched(target)
        for eval_set in EVAL_SETS:
            frame = eval_frame(target_df, eval_set)
            prob = classifier_scores(frame, scaler, clf)
            rows.append(metric_row(source, target, eval_set, frame, prob))
    return rows, coef_rows


def run_cross_vocabulary_transfer() -> dict[str, pd.DataFrame]:
    log(f"cross-vocabulary transfer with {MAX_WORKERS} workers")
    metric_rows: list[dict[str, Any]] = []
    coef_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(transfer_worker, source): source for source in DATASETS}
        for future in as_completed(futures):
            source = futures[future]
            rows, coefs = future.result()
            metric_rows.extend(rows)
            coef_rows.extend(coefs)
            log(f"finished transfer source {source}")
    metrics = pd.DataFrame(metric_rows).sort_values(["Source dataset", "Target dataset", "Eval set"]).reset_index(drop=True)
    coefs = pd.DataFrame(coef_rows).sort_values(["Source dataset", "Abs coefficient"], ascending=[True, False]).reset_index(drop=True)
    official_matrix = (
        metrics[metrics["Eval set"].eq("official")]
        .pivot(index="Source dataset", columns="Target dataset", values="ROC-AUC")
        .reset_index()
    )
    wb_matrix = (
        metrics[metrics["Eval set"].eq("witness_balanced")]
        .pivot(index="Source dataset", columns="Target dataset", values="ROC-AUC")
        .reset_index()
    )
    summary_rows = []
    for source in DATASETS:
        sub = metrics[(metrics["Source dataset"].eq(source)) & (metrics["Eval set"].eq("official"))]
        off_diag = sub[~sub["Target dataset"].eq(source)]
        wb = metrics[(metrics["Source dataset"].eq(source)) & (metrics["Eval set"].eq("witness_balanced"))]
        wb_off_diag = wb[~wb["Target dataset"].eq(source)]
        summary_rows.append(
            {
                "Dataset role": "source",
                "Dataset": source,
                "Mean official transfer AUC excl. self": float(off_diag["ROC-AUC"].mean()),
                "Min official transfer AUC excl. self": float(off_diag["ROC-AUC"].min()),
                "Pairs >=0.70 official AUC excl. self": int((off_diag["ROC-AUC"] >= 0.70).sum()),
                "Mean WB transfer AUC excl. self": float(wb_off_diag["ROC-AUC"].mean()),
                "Mean official-to-WB AUC drop excl. self": float((off_diag["ROC-AUC"].to_numpy() - wb_off_diag["ROC-AUC"].to_numpy()).mean()),
            }
        )
    for target in DATASETS:
        sub = metrics[(metrics["Target dataset"].eq(target)) & (metrics["Eval set"].eq("official"))]
        off_diag = sub[~sub["Source dataset"].eq(target)]
        wb = metrics[(metrics["Target dataset"].eq(target)) & (metrics["Eval set"].eq("witness_balanced"))]
        wb_off_diag = wb[~wb["Source dataset"].eq(target)]
        summary_rows.append(
            {
                "Dataset role": "target",
                "Dataset": target,
                "Mean official transfer AUC excl. self": float(off_diag["ROC-AUC"].mean()),
                "Min official transfer AUC excl. self": float(off_diag["ROC-AUC"].min()),
                "Pairs >=0.70 official AUC excl. self": int((off_diag["ROC-AUC"] >= 0.70).sum()),
                "Mean WB transfer AUC excl. self": float(wb_off_diag["ROC-AUC"].mean()),
                "Mean official-to-WB AUC drop excl. self": float((off_diag["ROC-AUC"].to_numpy() - wb_off_diag["ROC-AUC"].to_numpy()).mean()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    return {
        "cross_vocabulary_transfer": metrics,
        "cross_vocabulary_coefficients": coefs,
        "cross_vocabulary_matrix_official": official_matrix,
        "cross_vocabulary_matrix_witness_balanced": wb_matrix,
        "cross_vocabulary_summary": summary,
    }


def sixth_dataset_method1_summary(dataset: str = SIXTH_DATASET) -> pd.DataFrame:
    ds = SIXTH_OUT / "artifacts" / dataset
    if not ds.exists():
        return pd.DataFrame(
            [
                {
                    "Dataset": dataset,
                    "Status": "not_run",
                    "Note": f"Missing artifacts directory: {ds}",
                }
            ]
        )
    audit = read_json(ds / "audit_summary.json")
    score = read_json(ds / "score_summary.json")
    repair = read_json(ds / "repair_summary.json")
    return pd.DataFrame(
        [
            {
                "Dataset": dataset,
                "Status": "ok" if score else "missing_summary",
                "Test edges": score.get("test_edges", math.nan),
                "Certified leakage %": 100.0 * float(score.get("certified_leakage_rate", math.nan)),
                "Mean leak score": score.get("mean_leak_score", math.nan),
                "Duplicate %": 100.0 * float(audit.get("rates", {}).get("duplicate", math.nan)),
                "Inverse %": 100.0 * float(audit.get("rates", {}).get("inverse", math.nan)),
                "Composition %": 100.0 * float(audit.get("rates", {}).get("composition", math.nan)),
                "Recurrence %": 100.0 * float(audit.get("rates", {}).get("recurrence", math.nan)),
                "Popularity %": 100.0 * float(audit.get("rates", {}).get("degree_popularity", math.nan)),
                "Repair matched": repair.get("matched", math.nan),
                "Repair unmatched": repair.get("unmatched", math.nan),
            }
        ]
    )


def sixth_dataset_method2_summary(dataset: str = SIXTH_DATASET) -> dict[str, pd.DataFrame]:
    ds = SIXTH_WB_OUT / dataset
    files = {
        "matching": ds / "matching_summary.csv",
        "separability": ds / "shortcut_separability.csv",
        "balance": ds / "balance_diagnostics.csv",
        "sri": ds / "model_sri_pairwise.csv",
    }
    if not all(path.exists() for path in files.values()):
        return {
            "sixth_method2_status": pd.DataFrame(
                [
                    {
                        "Dataset": dataset,
                        "Status": "not_run",
                        "Note": "Method 2 outputs not found under paper_experiments/final_check_sixth_witness_balanced.",
                    }
                ]
            )
        }
    sep = pd.read_csv(files["separability"])
    bal = pd.read_csv(files["balance"])
    match = pd.read_csv(files["matching"])
    sri = pd.read_csv(files["sri"])
    sep_core = sep[sep["Feature set"].eq("all_witness")].copy()
    return {
        "sixth_method2_status": pd.DataFrame([{"Dataset": dataset, "Status": "ok", "Note": "Method 2 completed."}]),
        "sixth_method2_separability": sep_core[
            ["Dataset", "Eval set", "Feature set", "Examples", "ROC-AUC", "PR-AUC", "Balanced accuracy"]
        ],
        "sixth_method2_balance": bal,
        "sixth_method2_matching": match,
        "sixth_method2_sri": sri[sri["Model"].isin(["AllWitnessLinear", "DegreePop", "EdgeBank"])],
    }


def md_table(df: pd.DataFrame, max_rows: int = 25, floatfmt: str = ".4f") -> str:
    if df.empty:
        return "_No rows._"
    show = df.head(max_rows)
    try:
        return show.to_markdown(index=False, floatfmt=floatfmt)
    except ImportError:
        cols = list(show.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, row in show.iterrows():
            vals = []
            for col in cols:
                value = row[col]
                vals.append(format(value, floatfmt) if isinstance(value, float) else str(value))
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)


def write_report(tables: dict[str, pd.DataFrame]) -> None:
    metrics = tables["cross_vocabulary_transfer"]
    official = metrics[metrics["Eval set"].eq("official")]
    wb = metrics[metrics["Eval set"].eq("witness_balanced")]
    off_diag = official[official["Source dataset"] != official["Target dataset"]]
    wb_diag = wb[wb["Source dataset"] != wb["Target dataset"]]
    portable_pairs = int((off_diag["ROC-AUC"] >= 0.70).sum())
    total_pairs = int(len(off_diag))
    mean_drop = float((off_diag["ROC-AUC"].to_numpy() - wb_diag["ROC-AUC"].to_numpy()).mean())
    lines: list[str] = []
    lines.append("# SplitWitness-G Final_check\n")
    lines.append("This document reports the final portability and sixth-dataset checks. The cross-vocabulary transfer check trains a witness-only logistic classifier on one dataset and applies it directly to the candidate examples from every other dataset without refitting.\n")
    lines.append("## Output Files\n")
    for name in tables:
        path = OUT / f"{name}.csv"
        if path.exists():
            lines.append(f"- `{path.relative_to(BASE)}`")
    lines.append("")
    lines.append("## Option A: Cross-Vocabulary Transfer\n")
    lines.append(f"Across the `{total_pairs}` off-diagonal source-target pairs, `{portable_pairs}` have official ROC-AUC >= 0.70. The mean off-diagonal official-to-witness-balanced AUC drop is `{mean_drop:.4f}`.\n")
    lines.append("### Official Transfer AUC Matrix\n")
    lines.append(md_table(tables["cross_vocabulary_matrix_official"], 10, ".4f"))
    lines.append("\n### Witness-Balanced Transfer AUC Matrix\n")
    lines.append(md_table(tables["cross_vocabulary_matrix_witness_balanced"], 10, ".4f"))
    lines.append("\n### Transfer Summary\n")
    lines.append(md_table(tables["cross_vocabulary_summary"], 20, ".4f"))
    lines.append("\n### Strongest Source Coefficients\n")
    coef = tables["cross_vocabulary_coefficients"].copy()
    coef = coef.sort_values(["Source dataset", "Abs coefficient"], ascending=[True, False])
    lines.append(md_table(coef.groupby("Source dataset").head(4), 30, ".6f"))
    lines.append("\nInterpretation: the witness vocabulary is partially portable. Cross-dataset AUC remains high for several targets, especially when the target's official labels are separated by degree, popularity, or temporal-recency channels learned elsewhere. Witness-balanced evaluation usually lowers transfer AUC, which indicates that balancing removes part of the portable shortcut signal. Low-transfer pairs remain informative because they show domain-specific witness semantics rather than a universal shortcut classifier.\n")
    lines.append("## Option B: Sixth Dataset Check\n")
    lines.append(f"The sixth-dataset path records Method 1 and Method 2 results for `{SIXTH_DATASET}` when the corresponding artifacts are available.\n")
    lines.append("### Method 1 Audit Summary\n")
    lines.append(md_table(tables.get("sixth_method1_summary", pd.DataFrame()), 10, ".4f"))
    lines.append("\n### Method 2 Status\n")
    lines.append(md_table(tables.get("sixth_method2_status", pd.DataFrame()), 10, ".4f"))
    if "sixth_method2_separability" in tables:
        lines.append("\n### Method 2 Separability\n")
        lines.append(md_table(tables["sixth_method2_separability"], 20, ".4f"))
    if "sixth_method2_balance" in tables:
        lines.append("\n### Method 2 Balance Diagnostics\n")
        lines.append(md_table(tables["sixth_method2_balance"], 20, ".4f"))
    if "sixth_method2_sri" in tables:
        lines.append("\n### Method 2 Pairwise SRI Diagnostics\n")
        lines.append(md_table(tables["sixth_method2_sri"], 30, ".4f"))
    lines.append("\nInterpretation: Method 1 and Method 2 are evaluated separately. Method 1 summarizes positive-side certificates and repair feasibility. Method 2 summarizes positive-negative shortcut separability and witness-balanced matching behavior.\n")
    report = "\n".join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "FINAL_CHECK.md").write_text(report, encoding="utf-8")
    (FINAL / "FINAL_CHECK.md").write_text(report, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tables = run_cross_vocabulary_transfer()
    tables["sixth_method1_summary"] = sixth_dataset_method1_summary()
    tables.update(sixth_dataset_method2_summary())
    for name, df in tables.items():
        write_csv(df, f"{name}.csv")
    write_report(tables)
    log(f"wrote {FINAL / 'FINAL_CHECK.md'}")


if __name__ == "__main__":
    main()
