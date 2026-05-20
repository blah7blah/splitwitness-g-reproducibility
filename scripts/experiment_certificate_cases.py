#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from paper_common import BASE, DATASETS, read_certificates, write_csv


def short_reason(row: dict) -> str:
    wt = str(row.get("strongest_witness_type") or "")
    if "duplicate" in wt:
        return "The same source-target relation is already observed in the training graph."
    if "inverse" in wt:
        return "The reverse relation/pair is present in the training graph, making the held-out edge inferable."
    if "composition" in wt:
        return "A short train-only path composes into the held-out relation."
    if "recurrence" in wt:
        return "The interaction recurs over time, so history alone reveals the future edge."
    if "degree" in wt or "popularity" in wt:
        return "The target is highly popular in training and can be guessed by popularity-biased models."
    if "negative" in wt:
        return "The supplied negative set contains an invalid or contaminated candidate."
    return "The certificate records train-only support for this test edge."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, default=BASE / "paper_experiments" / "certificate_cases")
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--per-type", type=int, default=3)
    parser.add_argument("--scan-rows", type=int, default=250000)
    args = parser.parse_args()

    rows = []
    for dataset in args.datasets:
        certs = read_certificates(args.base, dataset, max_rows=args.scan_rows)
        by_type: dict[str, list[dict]] = {}
        for row in certs:
            wt = str(row.get("strongest_witness_type") or "none")
            if wt == "none":
                continue
            by_type.setdefault(wt, []).append(row)
        for wt, examples in sorted(by_type.items()):
            examples = sorted(examples, key=lambda r: (-float(r.get("witness_strength") or 0), -int(r.get("support_count") or 0)))[: args.per_type]
            for ex in examples:
                rows.append(
                    {
                        "Dataset": dataset,
                        "Edge id": ex.get("edge_id"),
                        "Source": ex.get("src"),
                        "Relation": ex.get("relation"),
                        "Target": ex.get("dst"),
                        "Timestamp": ex.get("timestamp"),
                        "Witness type": wt,
                        "All witness types": ",".join(ex.get("witness_types") or []),
                        "Strength": ex.get("witness_strength"),
                        "Support count": ex.get("support_count"),
                        "Rule confidence": ex.get("rule_confidence"),
                        "Train evidence": str(ex.get("witness_edges_or_paths") or [])[:300],
                        "Plain-language interpretation": short_reason(ex),
                    }
                )
    df = pd.DataFrame(rows)
    write_csv(args.out / "certificate_case_studies.csv", df)
    lines = ["# Certificate Case Studies", ""]
    for dataset, g in df.groupby("Dataset"):
        lines.extend([f"## {dataset}", ""])
        for _, row in g.head(12).iterrows():
            lines.append(
                f"- `{row['Edge id']}`: {row['Witness type']} strength={row['Strength']}; "
                f"{row['Plain-language interpretation']}"
            )
        lines.append("")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "certificate_case_studies.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
