#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split


SEED = 20260518
DATASETS = ["ogbl-collab", "tgbl-wiki-v2", "tgbl-review-v2", "tkgl-smallpedia", "tkgl-polecat"]
EVAL_SETS = ["official", "degree_balanced", "witness_balanced"]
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


def run_dataset(out: Path, dataset: str, n_jobs: int) -> pd.DataFrame:
    path = out / dataset / "witness_matched_edges.parquet.csv.gz"
    usecols = ["label", "eval_set", *CORE_FEATURES]
    df = pd.read_csv(path, usecols=usecols, compression="gzip")
    pos = df[df["label"].eq(1)]
    rows = []
    for eval_set in EVAL_SETS:
        neg = df[df["eval_set"].eq(eval_set)]
        data = pd.concat([pos, neg], ignore_index=True)
        x = data[CORE_FEATURES].to_numpy(dtype="float32")
        y = data["label"].to_numpy(dtype="int8")
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=SEED, stratify=y)
        clf = RandomForestClassifier(
            n_estimators=96,
            max_depth=14,
            min_samples_leaf=64,
            class_weight="balanced_subsample",
            n_jobs=n_jobs,
            random_state=SEED,
        )
        clf.fit(x_train, y_train)
        prob = clf.predict_proba(x_test)[:, 1]
        pred = (prob >= 0.5).astype("int8")
        rows.append(
            {
                "Dataset": dataset,
                "Eval set": eval_set,
                "Feature set": "all_witness",
                "Classifier": "random_forest",
                "Examples": len(data),
                "ROC-AUC": roc_auc_score(y_test, prob),
                "PR-AUC": average_precision_score(y_test, prob),
                "Balanced accuracy": balanced_accuracy_score(y_test, pred),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("/home/ubuntu/splitwitness_runs/paper_experiments/witness_balanced_full_corrected"))
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()
    frames = []
    for dataset in args.datasets:
        print(f"{dataset}: random forest separability", flush=True)
        frame = run_dataset(args.out, dataset, args.n_jobs)
        frame.to_csv(args.out / dataset / "tree_shortcut_separability.csv", index=False)
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_csv(args.out / "tree_shortcut_separability_all.csv", index=False)


if __name__ == "__main__":
    main()
