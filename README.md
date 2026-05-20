# SplitWitness-G Reproducibility Artifact

This repository provides the anonymous reproducibility artifact for
**SplitWitness-G**, a witness-based framework for auditing and evaluating
graph link-prediction benchmarks. The artifact contains the code, processed
tables, plotting inputs, and figure outputs needed to inspect and reproduce the
reported results.

The repository is prepared for double-blind review. It contains no author
names, affiliations, or named-repository metadata.

## Artifact Scope

SplitWitness-G evaluates benchmark quality through two complementary modules:

1. **Certificate audit and split repair**: mines train-only evidence for held-out
   positive edges and reports leakage certificates, repair coverage, and
   distribution-preservation diagnostics.
2. **Witness-balanced evaluation**: constructs positive-negative evaluation
   sets by matching positives to valid negatives with similar train-only witness
   signatures, then reports shortcut separability and model-specific response
   diagnostics.

The artifact includes all compact CSV tables and figures used for these
analyses, including leakage audit summaries, split-repair diagnostics,
negative-set audits, witness-balanced separability, learned-model SRI summaries,
and ablation outputs.

## Repository Layout

```text
.
├── README.md
├── data_manifest.md
├── requirements.txt
├── scripts/
├── results/
│   ├── main_tables/
│   ├── appendix_tables/
│   ├── final_witness_balanced_tables/
│   └── paper_experiments/
├── figures/
│   ├── main_figures/
│   └── appendix_figures/
└── paper/
```

Key directories:

- `scripts/`: experiment, table-packaging, and plotting scripts.
- `results/main_tables/`: compact tables corresponding to the main reported
  results.
- `results/appendix_tables/`: extended audit, repair, model, negative-set,
  ablation, and witness-balanced result tables.
- `results/final_witness_balanced_tables/`: final witness-balanced summaries.
- `results/paper_experiments/`: compact CSV/JSON/Markdown outputs from
  experiment runs, including ablations and final checks.
- `figures/`: rendered main and appendix figures in PDF/PNG/SVG formats.
- `paper/`: anonymous TeX source snapshot and bibliography.
- `data_manifest.md`: dataset inventory and artifact inclusion policy.

## Datasets

The experiments use public OGB/TGB benchmarks:

- `ogbl-collab`
- `tgbl-wiki-v2`
- `tgbl-review-v2`
- `tkgl-smallpedia`
- `tkgl-polecat`
- `tgbl-uci` for the smaller sixth-dataset final check

Raw benchmark files are not redistributed here. They should be obtained from
the official OGB/TGB sources. The processed result tables and rendered figures
used for reporting are included directly.

## Installation

Create a Python environment and install the required scientific packages:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The package relies primarily on `numpy`, `pandas`, `scipy`,
`scikit-learn`, `matplotlib`, `seaborn`, `networkx`, `pyarrow`, and `torch`.

## Inspecting the Reported Results

The fastest way to inspect the reported results is to open the included tables
and figures:

```text
results/main_tables/
results/appendix_tables/
results/final_witness_balanced_tables/
figures/main_figures/
figures/appendix_figures/
```

These files are the compact artifacts used to report the leakage audit,
witness-balanced evaluation, learned-model diagnostics, negative-set audit,
and ablation suite.

## Regenerating Tables and Figures

From the repository root, the following scripts regenerate the packaged
Markdown summaries and figures from the processed result tables:

```bash
python scripts/experiment_figures.py
python scripts/write_methodology_results_md.py
python scripts/write_final_results_complete.py
```

The scripts expect the directory structure in this repository. If raw datasets
are available locally, the experiment scripts can also be run end-to-end to
recompute certificates, witness-balanced matches, and ablation summaries.

## Full Experiment Entry Points

The main experiment entry points are:

```bash
python scripts/run_splitwitness.py
python scripts/experiment_witness_balanced_full.py
python scripts/experiment_learned_witness_balanced.py
python scripts/experiment_ablation_suite.py
python scripts/experiment_final_check.py
```

Full reruns may require substantial compute and local dataset downloads. The
included processed outputs are intended to make the reported tables and figures
auditable without requiring reviewers to rerun every expensive model experiment.

## Omitted Large Artifacts

Very large per-edge matched-negative files are omitted from this compact
artifact. The manuscript-level and appendix-level tables derived from those
files are included, and the scripts document the corresponding regeneration
path. This keeps the review artifact lightweight while preserving the reported
result trail.

## Reproducibility Checklist

- Public benchmark datasets are identified in `data_manifest.md`.
- Processed result tables are included under `results/`.
- Rendered figures are included under `figures/`.
- Experiment and packaging scripts are included under `scripts/`.
- The anonymous TeX source snapshot is included under `paper/`.
- Large generated intermediates are documented but not redistributed.

